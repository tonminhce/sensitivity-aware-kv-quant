# Learning Guide 07 — Weight Quantization (`Q8_0`, `Q4_0`, `Q6_K`), Native Low-Precision, and GGUF

---

## 1. Mathematical Foundations

During single-sequence autoregressive decode ($B=1$), every Transformer linear layer executes a **matrix-vector product** $y = W x$ where $W \in \mathbb{R}^{O \times I}$ and $x \in \mathbb{R}^I$. As derived in Guide 00, arithmetic intensity is $\approx 2$ FLOPs/weight — deeply **memory-bandwidth bound**. Quantizing $W$ from 32-bit floats (`4.0 bytes/weight`) to compact block-scaled integers shrinks both DRAM residency and memory traffic by **3.8x–7.1x**.

### Block-Scaled Symmetric & Super-Block Formats

1. **`F16` / `BF16` (Native 16-bit, 2.0 bytes/weight):**
   - `BF16`: 1 sign bit, 8 exponent bits (same dynamic range $\approx \pm 3.4 \times 10^{38}$ as `FP32`), 7 mantissa bits ($\approx 0.8\%$ precision).
   - `F16`: 1 sign bit, 5 exponent bits (range $\pm 65504.0$), 10 mantissa bits ($\approx 0.1\%$ precision).

2. **`Q8_0` (8-bit symmetric block, 32 weights / 34 bytes = `1.0625 B/weight` = `8.5 bpw`):**
   Divide each contiguous group of 32 weights $w_0, \dots, w_{31}$ by its absolute maximum scale:
   $$d = \frac{\max_i |w_i|}{127}, \qquad q_i = \text{round}\!\left(\frac{w_i}{d}\right) \in \{-127, \dots, 127\}, \qquad \hat{w}_i = d_{\text{f16}} \cdot q_i$$

3. **`Q4_0` (4-bit symmetric zero-point-8 block, 32 weights / 18 bytes = `0.5625 B/weight` = `4.5 bpw`):**
   Using signed range $[-8, +7]$ stored biased by $+8$ in unsigned 4-bit nibbles $q_i \in \{0, \dots, 15\}$:
   $$d = \frac{w_{\arg\max |w_i|}}{-8}, \qquad \hat{w}_i = d_{\text{f16}} \cdot (q_i - 8)$$

4. **`Q6_K` (6-bit GGML super-block, 256 weights / 210 bytes = `0.820 B/weight` = `6.5625 bpw`):**
   A two-level hierarchy protects sensitive layers (such as 151,936-row `output.weight` LM heads in `Qwen2.5-3B/7B`) against quantization collapse:
   - One outer `f16` super-scale $d$ per 256 weights.
   - Sixteen signed 8-bit sub-scales $s_k \in [-127, 127]$ (one per 16 weights).
   - Six-bit weights $q_i \in [0, 63]$ shifted by $-32$:
   $$\hat{w}_i = d_{\text{f16}} \cdot s_{\lfloor i / 16 \rfloor} \cdot (q_i - 32)$$

### Integer-Quantized Activation Dot Product (`W_q4_0 · X_q8_0`)

For CPU SIMD integer execution (`avx2` `vpmaddubsw` + `vpmaddwd`), input activation $x \in \mathbb{R}^I$ is quantized **once per token** into `Q8_0` blocks $(d_x, x^{\text{int8}}_0 \dots x^{\text{int8}}_{31})$, turning 32 floating-point multiply-adds into pure integer arithmetic:
$$w_{\text{blk}} \cdot x_{\text{blk}} \approx (d_w \cdot d_x) \sum_{j=0}^{15} \Big[(q_{w,j}^{\text{lo}} - 8) x_j + (q_{w,j}^{\text{hi}} - 8) x_{j+16}\Big]$$

---

## 2. Tensor Dimensions & GGUF Axis Order

- **Row-Major Mnemosyne Convention:** Weight matrices have logical shape `[out_features, in_features]`. Each row is an independent multiple of `block_len` (`32` for `Q8_0`/`Q4_0`, `256` for `Q6_K`) so row dot products never straddle block boundaries.
- **GGUF / GGML Dimension Reversal:** GGUF stores dimensions **innermost-first**: a weight of shape `[out_features, in_features]` appears in the GGUF header as `dims = [in_features, out_features]`. `GgufArchive` reverses `dims` on read and checks `info.shape == [rows, cols]` strictly before streaming bytes!

---

## 3. Memory Representation & Bit Layouts

### `Q4_0` Block (18 bytes -> 32 elements)
```text
Bytes [0..2)   : f16 scale d (little-endian IEEE 754 binary16)
Bytes [2..18)  : 16 bytes of packed nibbles:
                   low nibble  (byte[j] & 0x0F) - 8  --> weight[j]       (j = 0..15)
                   high nibble (byte[j] >> 4)   - 8  --> weight[j + 16]  (j = 0..15)
```
*Crucial pitfall:* `Q4_0` does **not** store elements `(2j, 2j+1)` side-by-side! Elements `0..16` occupy the low nibbles of bytes `2..18`, and `16..32` occupy the high nibbles—so two 16-byte SIMD vector shifts unpack 32 weights without permute shuffles.

### `Q6_K` Super-Block (210 bytes -> 256 elements)
```text
Bytes [0..128)   : ql[128]     (lower 4 bits of each 6-bit quant)
Bytes [128..192) : qh[64]      (upper 2 bits, 4 weights packed per byte)
Bytes [192..208) : scales[16]  (signed int8 sub-block scales for groups of 16 weights)
Bytes [208..210) : f16 d       (super-block scale, little-endian)
```
Total: $128 + 64 + 16 + 2 = 210$ bytes (`210 * 8 / 256 = 6.5625` bits/weight).

### `GGUF` File Layout & Alignment
```text
[ "GGUF" magic (4B) | version (u32: 2 or 3) | tensor_count (u64) | kv_count (u64) ]
[ Metadata KVs (general.architecture, hparams, tokenizer.ggml.*, chat_template) ]
[ Tensor Info headers (name, n_dims, reversed shape, ggml_type, rel_offset) ]
[ zero padding up to multiple of general.alignment (default 32 bytes) ]
[ Tensor raw data payloads starting at data_section_offset + rel_offset ]
```
Multi-shard files (`*-00001-of-00002.gguf`, e.g., `Qwen2.5-7B-Instruct-Q4_0`) are automatically discovered and bounds-checked without `unsafe` or `mmap`.

---

## 4. Numerical Stability & Fused Dot Accumulation

1. **Zero Permanent FP32 Weight Expansion:** Unlike naive loaders that decompress quantized weights into an intermediate `Vec<f32>` buffer (which would explode `MemoryLedger` to 28 GB on a 7B model), Mnemosyne streams raw bytes straight into `QuantizedTensor::from_blocks_writer` (pre-reserved in `MemoryLedger`).
2. **`vpmaddubsw` Signedness Pitfall on AVX2 (`simd_x86.rs`):**
   Intel AVX2 `_mm256_maddubs_epi16(u8_vec, i8_vec)` multiplies **unsigned** bytes `[0..255]` (`0..=15` nibbles for `Q4_0`) by **signed** `i8` bytes (`[-127..=127]` activations `X_q8`). To handle the zero-point offset `-8` cleanly in integer arithmetic, either subtract `8 * sum(x_j)` after unsigned accumulation or subtract `0` after shifting `u8` nibbles with signed bias correction carefully without overflowing `i16` (`15 * 127 = 1905` fits safely, while summing pairs `1905 * 2 = 3810` fits comfortably inside signed `i16` max `32767`!).
3. **Never Dequantize Embedding Tables Whole:** `embedding_lookup_quantized` dequantizes *only* the requested prompt token rows `[S, hidden]` on demand into an activation tensor, keeping 151,936-row vocab tables compressed in `MemoryLedger`.

---

## 5. Computational Complexity

Let a dense linear projection be $W \in \mathbb{R}^{O \times I}$ and batch length $M$.
- **Scalar / Dequantize-Dot FLOPs:** $2 M O I$ MAC ops plus $O \cdot (I / B)$ block scale multiplies.
- **On-The-Fly Activation Quantization (`M = 1`):** Quantizing $x \in \mathbb{R}^I$ into `Q8_0` once before scanning $O$ rows costs $O(I)$ work, amortized over $O$ rows ($O \gg 1000$). When $O = 151{,}936$ (LM head), quantizing $x$ once adds $<0.01\%$ overhead while cutting inner-loop multiply cost dramatically.

---

## 6. Memory Bandwidth & Compression Measurements (Observed on Windows x86-64)

Real weight footprints & held-out passage perplexities measured via `mnemosyne.exe run --eval-ppl`:

| Model | Precision | Weights Memory | Compression vs F32 | Passage Perplexity |
|---|---|---:|---:|---:|
| `SmolLM2-135M-Instruct` | `f32` | 513.13 MiB | 1.00x | 65.7649 |
| `SmolLM2-135M-Instruct` | `bf16` | 256.63 MiB | 2.00x | 65.7649 |
| `SmolLM2-135M-Instruct` | `q8_0` | 136.40 MiB | 3.76x | 66.6887 |
| `SmolLM2-135M-Instruct` | `q4_0` | 72.27 MiB | 7.10x | 87.5744 |
| `Qwen2.5-0.5B-Instruct` | `f32` | 1,884.59 MiB | 1.00x | 49.1171 |
| `Qwen2.5-0.5B-Instruct` | `bf16` | 942.43 MiB | 2.00x | 49.1171 |
| `Qwen2.5-0.5B-Instruct` | `q8_0` | 500.79 MiB | 3.76x | 48.9629 |
| `Qwen2.5-0.5B-GGUF` | `q4_0` (`output`=`Q8_0`) | 403.20 MiB | 4.67x | 53.3497 |
| `Qwen2.5-1.5B-GGUF` | `q4_0` (`output`=`Q6_K`) | 1,011.16 MiB | ~7.0x vs F32 | 31.4165 |
| `Qwen2.5-3B-GGUF` | `q4_0` (`output`=`Q6_K`) | 1,899.65 MiB | ~7.0x vs F32 | 26.9701 |
| `Qwen2.5-7B-GGUF` (2 shards) | `q4_0` (`output`=`Q6_K`) | 4,220.43 MiB | ~7.0x vs F32 | **22.3865** |

Notice the core research insight visible directly in the table: **`Qwen2.5-1.5B-Q4_0` (`1,011 MiB`, PPL `31.42`) destroys `Qwen2.5-0.5B-BF16` (`942 MiB`, PPL `49.12`) at virtually identical RAM usage**, and **`Qwen2.5-7B-Q4_0` (`4,220 MiB`, PPL `22.39`) fits easily inside a 6 GiB memory budget** on a 16 GB laptop!

---

## 7. Hardware-Specific Optimization Opportunities

1. **x86-64 (`simd_x86.rs`, verified):**
   - `F16` weights convert 8 elements at once with `_mm256_cvtph_ps` (`f16c` hardware instruction).
   - `BF16` weights shift left 16 bits via `_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16)`.
   - `Q8_0` and `Q4_0` unpack nibbles/bytes in AVX2 and issue `_mm256_maddubs_epi16` + `_mm256_madd_epi16` integer dot accumulates.
2. **ARM64 NEON (`simd_arm.rs`, `Pending (macOS ARM64)`):**
   - Uses `vld1q` + `vmull_s8` pairwise widening integer products and `vpaddlq_s16` horizontal sums (and `vdotq_s32` dot-product extension on Apple Silicon M1–M4!).
3. **Why Hybrid Intel P/E-Cores Need Asymmetric Threading (`--prefill-threads` / `--decode-threads`):**
   - Prefill computes matrix-matrix products with higher arithmetic intensity and scales monotonically across all 20 hardware threads.
   - Single-token decode saturates DRAM channels with only 2–6 Performance cores; adding slower Efficiency cores adds thread-pool barrier synchronization latency while waiting for main memory!

---

## 8. Trade-Offs (Speed, Memory, Accuracy)

- **RTN Safetensors Quantization vs Pre-Quantized GGUF Checkpoints:** Quantizing Safetensors on load cleanly avoids downloading duplicate files, but naive RTN `Q4_0` on small models (`135M`) loses noticeable perplexity (`65.76 -> 87.57`) compared to larger GGUFs (`7B Q4_0` = `22.39`) or keeping `output.weight` at higher precision (`Q8_0` or `Q6_K`).
- **Safety over Speed in GGUF Loading:** Streaming via `BufReader` instead of `unsafe` `mmap` avoids undefined behavior if a GGUF file is truncated or externally modified, paying a predictable ~1.2–6.3 s cold load cost once at startup.

---

## Code Walkthrough

1. [crates/mnemosyne-quant/src/scalar.rs](file:///c:/Users/tonminh123/Documents/llm/crates/mnemosyne-quant/src/scalar.rs): Scalar reference `quantize_row_*`, `dequantize_row_*`, and `dot_*` for `F16`, `BF16`, `Q8_0`, `Q4_0`, and `Q6_K`.
2. [crates/mnemosyne-quant/src/simd_x86.rs](file:///c:/Users/tonminh123/Documents/llm/crates/mnemosyne-quant/src/simd_x86.rs): Isolated AVX2/FMA/F16C/`maddubs_epi16` dot kernels.
3. [crates/mnemosyne-models/src/gguf/mod.rs](file:///c:/Users/tonminh123/Documents/llm/crates/mnemosyne-models/src/gguf/mod.rs): Zero-`unsafe` GGUF v2/v3 single- and split-shard parser, bounds validator, embedded tokenizer/chat-template extractor, and native weight streamer.
4. [tests/phase7_quantization.rs](file:///c:/Users/tonminh123/Documents/llm/tests/phase7_quantization.rs) & [tests/phase7_gguf_loader.rs](file:///c:/Users/tonminh123/Documents/llm/tests/phase7_gguf_loader.rs): Unit/integration parity and error-matrix tests.

---

## Review Questions & Hands-On Exercises

1. **Compute:** Calculate the exact byte size and effective bits-per-weight of a `Q6_K` matrix of shape `[4096, 4096]` vs `Q4_0` and `BF16`.
2. **Trace:** Why do tiny (`135M`) models suffer a much larger relative perplexity jump under `Q4_0` than larger (`1.5B`–`7B`) models under the exact same 4-bit block format?
3. **Experiment:** Run `mnemosyne run --model models/Qwen2.5-3B-Instruct-GGUF/qwen2.5-3b-instruct-q4_0.gguf --prefill-threads 20 --decode-threads 6` vs uniform `--threads 14` and observe how TTFT vs TPOT respond!
