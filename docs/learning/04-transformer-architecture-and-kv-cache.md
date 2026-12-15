# 04 — Explicit Transformer Architecture, Residual Stream, SwiGLU, and KV Cache

> **Phase:** Phase 4 (`mnemosyne-nn`)
> **Prerequisite Reading:**
> [02b — Batched Matmul, Masking, and SDPA](02b-batched-matmul-masking-and-attention.md),
> [03b — AVX2+FMA, ARM64 NEON, and Dispatch](03b-simd-avx2-neon-and-dispatch.md)

Every modern causal decoder-only Transformer (`Llama`, `SmolLM2`, `Qwen2`, `Mistral`) is a surprisingly compact loop over identical residual blocks. Implementing it cleanly in Rust exposes the exact shapes, parameter shares, numerical stability boundaries, and memory bandwidth shifts between **prefill** (compute-bound matrix multiplications) and **autoregressive decode** (memory-bandwidth-bound `matvec` + KV-cache streaming).

---

## 1. End-to-End Decoder Architecture & Dataflow

Given token sequence $\mathbf{t} = (t_0, \dots, t_{S-1}) \in \mathbb{Z}^{1 \times S}$ and KV-cache offset $p_{\text{past}}$:

1. **Embedding Lookup (`embed_tokens`):**
   $$X^{(0)} = W_{\text{emb}}[\mathbf{t}] \in \mathbb{R}^{1 \times S \times H}$$
2. **Decoder Layers ($\ell = 0, \dots, L - 1$):**
   Each layer mutates the **residual stream** $X^{(\ell)}$ via two additive sub-blocks:
   - **Pre-Attention Normalization + GQA + Residual:**
     $$\tilde{X} = \text{RMSNorm}(X^{(\ell)}, \gamma_{\text{attn}}^{(\ell)}, \epsilon)$$
     $$Q = \tilde{X} W_Q^\top (+ b_Q), \quad K = \tilde{X} W_K^\top (+ b_K), \quad V = \tilde{X} W_V^\top (+ b_V)$$
     Reshape & transpose to $[1, H_q, S, d_h]$ and $[1, H_{\text{kv}}, S, d_h]$; apply `RoPE` (`SplitHalf`, `Offset(p_past)`) to $Q$ and $K$; append $(K, V)$ into `LayerKvCache` (now length $T = p_{\text{past}} + S$); evaluate GQA causal SDPA against cached $[0..T]$ slices; project back with $W_O^\top$:
     $$Y^{(\ell)} = X^{(\ell)} + \text{GQA}(Q, K_{0:T}, V_{0:T}) W_O^\top$$
   - **Pre-MLP Normalization + SwiGLU + Residual:**
     $$\hat{Y} = \text{RMSNorm}(Y^{(\ell)}, \gamma_{\text{mlp}}^{(\ell)}, \epsilon)$$
     $$X^{(\ell+1)} = Y^{(\ell)} + \bigl(\text{SiLU}(\hat{Y} W_{\text{gate}}^\top) \odot (\hat{Y} W_{\text{up}}^\top)\bigr) W_{\text{down}}^\top$$
3. **Final Normalization & LM Head:**
   $$Z = \text{RMSNorm}(X^{(L)}, \gamma_{\text{final}}, \epsilon) W_{\text{lm\_head}}^\top \in \mathbb{R}^{1 \times S_{\text{out}} \times V}$$
   During generation/prefill where only the next token prediction matters (`last_token_only = true`), slicing `[1, S-1..S, H]` *before* $W_{\text{lm\_head}}^\top$ avoids multiplying $[S-1, H] \times [H, V]$ (huge savings when vocabulary $V = 49{,}152\text{–}151{,}936$!).

---

## 2. Llama vs Qwen2 Architectural Differences Handled by `TransformerConfig`

| Feature | Llama / `SmolLM2-135M` | `Qwen2` / `Qwen2.5-0.5B` | Implemented Support |
| :--- | :--- | :--- | :--- |
| `attention_bias` (Q/K/V) | `false` (`o_proj` also bias-free) | `true` on `q_proj`, `k_proj`, `v_proj`; `false` on `o_proj` | Explicit `Option<Tensor>` per `Linear` |
| `tie_word_embeddings` | `true` (`lm_head` shares `embed_tokens`) | `true` (or `false` on larger variants) | Zero-copy `Arc` clone (`has_tied_embeddings()`) |
| `rms_norm_eps` | `1e-5` | `1e-6` | Parameterized in `TransformerConfig` |
| `rope_theta` | `100_000.0` (SmolLM2) | `1_000_000.0` | `f64` frequency trig prevents phase drift |
| `RoPE` pairing | `SplitHalf` (`rotate_half`) | `SplitHalf` (`rotate_half`) | `RopePairing::SplitHalf` |

---

## 3. KV Cache Memory Representation & Decode Arithmetic Intensity

### Why `[n_kv_heads, max_seq_len, head_dim]`?
[`LayerKvCache`](../../crates/mnemosyne-nn/src/kv_cache.rs) stores K and V in flat pre-allocated `Vec<f32>` buffers of layout `[n_kv_heads, max_seq_len, head_dim]` backed by `MemoryCategory::KvCache`:
1. **Zero reallocation during decode:** Appending token $t$ copies `[n_kv_heads][1][head_dim]` into reserved slots via contiguous `copy_from_slice` without calling the allocator or triggering page faults.
2. **Contiguous SIMD dot products:** For each head `kv_h`, all historical key vectors $k_0, \dots, k_{T-1}$ lie contiguously along `head_dim`, letting `sdpa_with_scratch` call `mnemosyne_cpu::{dot_f32, axpy_f32}` directly with unit stride and **zero `repeat_kv` head expansion**.

### Concrete Memory Footprint Example (`SmolLM2-135M`, `F32`)
- `30 layers`, `3 KV heads`, `head_dim = 64`:
  - Per token (K + V): $30 \times 2 \times 3 \times 64 \times 4 = \mathbf{46{,}080\text{ B}} \approx \mathbf{45\text{ KB / token}}$.
  - At `max_seq_len = 2048`: $\approx \mathbf{90\text{ MB}}$ total KV cache (alongside ~538 MB FP32 weights).
- By contrast, storing $H_q = 9$ heads (`repeat_kv` materialized) would triple KV memory to `270 MB` and triple attention KV DRAM reads!

---

## 4. Prefill vs Decode Roofline Shift

- **Prefill ($S$ prompt tokens):** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` execute `linear` -> **`matmul_2d_transposed_rhs`** across $S$ rows simultaneously (`AI` scales with $S$, compute-bound on AVX2+FMA / NEON).
- **Decode ($S = 1$ token per step):** Every projection has `outer_count = 1` (`linear` -> **`matvec_unit_rows`**), reading every weight matrix once for 1 activation vector (`AI = 0.5` FLOP/B, strictly DRAM bandwidth bound!). Furthermore, as context length $T$ grows into thousands of tokens, `LayerKvCache` scans ($4 \cdot L \cdot 2 \cdot H_{\text{kv}} \cdot T \cdot d_h$) add linearly to decode latency—motivating Paged KV (Phase 9), KIVI 2/4-bit KV quantization (Phase 10), and SnapKV compression (Phase 11).

---


---

## 4b. Measured Confirmation: Quantized KV Trades Prefill Speed for Decode Speed

Section 4 argues from the roofline that prefill is compute-bound and decode is bandwidth-bound. That argument predicts a specific, testable asymmetry: **shrinking the KV cache should speed up decode (less DRAM traffic per generated token) and slow down prefill (more dequantization work per prompt token)**. The Milestone 4 evaluation measured exactly that, and the asymmetry is visible in both directions.

### Measurement design (`Qwen2.5-1.5B-Q4_0`, t=14, Windows x86-64 AVX2+FMA+F16C)

- 5 repetitions per variant (warm-up 1), **64** generated tokens per repetition.
- The bench binary records the **raw per-repetition samples**, so the analysis can compute intervals rather than quote a median.
- The system-wide CPU busy fraction is sampled over every measurement window as a control.

### Decode throughput (median of 5 repetitions)

| ctx | `f32` | `f16` | `bf16` | `int8` | `int8k4v` | `pyramid_int8_4v` | `int4` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 17.12 | 19.22 | 18.60 | 18.09 | 17.79 | 18.78 | 18.44 |
| 4096 | **15.84** | 16.23 | 16.69 | 16.77 | 17.05 | 17.37 | **18.35** |

### Prefill throughput (median of 5 repetitions)

| ctx | `f32` | `f16` | `bf16` | `int8` | `int8k4v` | `pyramid_int8_4v` | `int4` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | **66.42** | 66.02 | 64.95 | 62.89 | 61.98 | 63.04 | 63.10 |
| 4096 | **62.29** | 59.10 | 61.77 | 60.12 | 58.26 | 60.32 | 60.24 |

### The two orderings, as rank correlations

Spearman correlation between managed KV bytes per token and the throughput median (bootstrapped over the per-repetition samples, 95% percentile interval):

| ctx | metric | rho | 95% CI | reading |
| :--- | :--- | ---: | :--- | :--- |
| 2048 | decode | -0.036 | [-0.523, +0.595] | **no relationship** |
| 2048 | prefill | +0.739 | [+0.559, +0.955] | prefill falls as the cache shrinks |
| 4096 | decode | -0.955 | [-0.955, -0.342] | decode rises as the cache shrinks |
| 4096 | prefill | +0.505 | [+0.198, +0.847] | prefill falls as the cache shrinks |

### What the numbers say

1. **At ctx 4096 the decode benefit is real and monotone.** `f32` is the slowest decoder and `int4` the fastest, a 15.9% spread that is *ordered* by cache size across all seven variants.
2. **At ctx 2048 the decode benefit is absent.** The correlation is essentially zero. At that length the F32 KV cache is 58 KB/token against ~1.06 GiB of weights, so the cache is not yet the bottleneck the decode phase is stalling on.
3. **Prefill always pays for the compression.** At both contexts, and with the sign consistent across every variant, prefill is *slower* with a compressed cache. This is the dequantization cost: during prefill every prompt token pays it, per layer.

### Why this matters for a systems design

The two phases pull in opposite directions, and a serving system that reports one aggregate "tokens/s" number hides the trade. A **prefill-heavy** workload (long prompts, few generated tokens) should prefer the *least* compression that fits. A **decode-heavy** workload (long contexts, many generated tokens) should prefer the *most* compression that fits — but, if the task needs retrieval, not `int4`: in this measurement the fastest rung is the one that fails exact needle retrieval 0/3, while the retrieval-safe `int8` and `int8k4v` give up roughly half the decode gain.

*Caveats:* one host, one model, one thread count; n = 5 per variant; the comparison is unpaired (all repetitions of a variant run consecutively); the host-load control measures total system utilization and therefore mostly reflects the benchmark itself. Full detail and the raw artifacts are in [`research/RESULTS.md`](../../research/RESULTS.md) §4.3.

## 5. Verification Results (`tests/phase4_transformer_parity.rs`)

- Verified **both** synthetic 2-layer Llama (tied, no bias, $\theta = 100{,}000$) and Qwen2 (untied, QKV bias, $\theta = 1{,}000{,}000$) against PyTorch:
  - `embed_out`: `max_abs = 0.0`
  - All layer outputs, `final_norm`, 5-token `prefill_logits`, and 4 autoregressive `decode` steps: **`max_abs <= 1.48e-6`** (vs `5e-4` ceiling), KL divergence `< 1e-6`, `100%` greedy token ID match.
  - KV-cache decode vs full-recompute logits: **`max_abs = 0.0` bit-identical**.
  - `mnemosyne verify-tiny`: `PASS` (`peak = 92,564 B`, `after_drop = 0 B`).

---

## Review Questions & Exercises

1. Why does slicing `final_norm` to `[1, seq_len - 1..seq_len, hidden_size]` before `lm_head` change zero output predictions while saving huge compute on `vocab_size = 151,936`?
2. Compute the FP32 `KvCache` bytes for `Qwen2.5-0.5B` (`24 layers, 2 KV heads, head_dim = 64`) at `max_seq_len = 4096`.
3. **Exercise:** Trace `LayerKvCache::sdpa_with_scratch` in [`crates/mnemosyne-nn/src/kv_cache.rs`](../../crates/mnemosyne-nn/src/kv_cache.rs) and explain why rotating `(max_seq_len, head_dim)` into `[n_kv_heads, max_seq_len, head_dim]` avoids `2x` strided copies during decode compared to `[seq, n_kv_heads, head_dim]`.
