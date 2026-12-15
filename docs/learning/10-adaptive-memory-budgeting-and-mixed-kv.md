# 10 — Phase 12: Closed-Loop Adaptive Memory Budgeting, `Int8KInt4V`, Pyramid KV, & SIMD KV Attention

> Companion guide to `crates/mnemosyne-engine/src/{controller.rs, session.rs}`, `crates/mnemosyne-cpu/src/kernels/{scalar.rs, simd_x86.rs, simd_arm.rs}`, `crates/mnemosyne-nn/src/kv/{quantized.rs, snapkv.rs, mod.rs}`, and [ADR-0017](../adr/0017-adaptive-memory-budgeting-and-mixed-precision-kv.md).

---

## 1. Mathematical Foundations

### A. Why Keys Need More Precision Than Values (`Int8KInt4V`)
In single-head scaled dot-product attention at step $t$:
$$s_j = \frac{q_t \cdot k_j}{\sqrt{d}}, \qquad p_j = \frac{e^{s_j}}{\sum_u e^{s_u}}, \qquad o_t = \sum_j p_j v_j$$

Suppose Key and Value vectors incur zero-mean quantization noise $\delta k_j$ and $\delta v_j$:
1. **Key Sensitivity (Exponential Amplification):** A score error $\delta s_j = \frac{q_t \cdot \delta k_j}{\sqrt{d}}$ perturbs attention probabilities via the softmax Jacobian:
   $$\frac{\partial p_i}{\partial s_j} = p_i (\mathbb{1}_{i=j} - p_j) \implies \Delta p_j \approx p_j (1 - p_j) \delta s_j \quad \text{and } e^{\delta s_j} \text{ skews sharp spikes!}$$
   Empirical transformer keys also carry persistent high-magnitude outlier channels (Liu et al., *KIVI*; Hooper et al., *KVQuant*). Rounding keys to coarse `Int4` levels (`[-8, 7]`) distorts dominant attention weights and collapses needle retrieval.
2. **Value Resilience (Linear Convex Smoothing):** Since $\sum_j p_j = 1$ with $p_j \ge 0$, value error enters linearly:
   $$\delta o_t = \sum_j p_j \delta v_j$$
   Zero-mean errors across attended tokens average down with $\sqrt{\sum p_j^2} \le 1$, and there is no exponential amplification. Pairing **`Int8` Keys** with **packed `Int4` Values** (`Int8KInt4V`) captures ~95% of `Int8` attention fidelity while cutting Value payload bytes in half.

### B. Layer-Wise Pyramid Sensitivity (`Pyramid { edge, interior }`)
Prior work (*PyramidKV*, *AdaKV*) observes that early layers (`layer 0`) extract broad lexical/positional context and final layers (`layer L - 1`) shape output token logits directly, whereas middle layers exhibit more redundant attention patterns. Protecting `layer 0` and `layer L - 1` at `Int8` while storing `1..L-2` at `Int8KInt4V` (or `Int4`) focuses quantization error budget where attention sinks and logit sharpness are least exposed.

### C. Closed-Loop Pressure Control with Hysteresis
Given hard limit $B_{\max}$, current live bytes $B_{\text{live}}$, and projected next-step delta $\Delta B_{\text{proj}}$ (activations for chunk $C$ plus upcoming KV growth):
$$u = \frac{B_{\text{live}} + \Delta B_{\text{proj}}}{B_{\max}}$$
- `Normal`: $u < w_{\text{soft}}$ (`0.70`)
- `Elevated`: $w_{\text{soft}} \le u < w_{\text{high}}$ (`0.82`)
- `High`: $w_{\text{high}} \le u < w_{\text{crit}}$ (`0.90`)
- `Critical`: $u \ge w_{\text{crit}}$

To avoid rapid oscillation (thrashing between transitions), non-critical actions obey a monotonic sequence cooldown $p_{\text{rope}} - p_{\text{last}} \ge \Delta_{\text{cooldown}}$ (`32` tokens), bypassed immediately when $u \ge w_{\text{crit}}$.

---

## 2. Tensor Dimensions & Heterogeneous Per-Layer Shapes

For a model with $L$ layers, $H_{kv}$ key/value heads, and head dimension $D$:
- Unlike uniform caches where every layer uses shape/dtype $\mathcal{T}$, a `Pyramid` schedule stores heterogeneous `QuantizedLayerKvCache` instances:
  - Layer $l \in \{0, L-1\}$: $K_q \in \mathbb{Z}_8^{S \times H_{kv} \times D}$, $K_{\text{scale}} \in \mathbb{R}^{S \times H_{kv}}$, $V_q \in \mathbb{Z}_8^{S \times H_{kv} \times D}$ (or `Int8KInt4V`).
  - Layer $l \in \{1 \dots L-2\}$: $K_q \in \mathbb{Z}_8^{S \times H_{kv} \times D}$, packed $V_q \in \mathbb{Z}_4^{S \times H_{kv} \times \lceil D/2 \rceil}$.
- All layers share identical **logical dimensions** $[S, H_{kv}, D]$ and query inputs $[1, H_q, q_{\text{len}}, D]$, so `GroupedQueryAttention` requires zero structural changes.

---

## 3. Memory Representation & Live $O(1/L)$ Transcoding Peak

### `Int8KInt4V` Byte Accounting per Token (All $L$ Layers)
- Symmetric `Int8` Keys: $L \cdot H_{kv} \cdot (D \cdot 1 + 4)$ bytes (1 byte/elem + 1 `f32` scale per `(tok, head)`).
- Symmetric packed `Int4` Values (low nibble = even index $2j$, high nibble = odd index $2j+1$, stored as `q_i + 8` in `0..15`): $L \cdot H_{kv} \cdot (\lceil D/2 \rceil + 4)$ bytes.
- Total `Int8KInt4V` bytes/token:
  $$B_{\text{Int8K4V}} = L \cdot H_{kv} \cdot \left( D + \left\lceil \frac{D}{2} \right\rceil + 8 \right)$$

For **`Qwen2.5-1.5B`** ($L = 28, H_{kv} = 2, D = 128$):
- `F32`: `28 * 2 * (2 * 128 * 4) = 57,344 B/tok` (`56.0 KiB/tok`)
- `F16`: `28 * 2 * (2 * 128 * 2) = 28,672 B/tok` (**`2.00x`**)
- `Int8`: `28 * 2 * (128 + 128 + 8) = 14,784 B/tok` (**`3.88x`**)
- **`Pyramid(edge=Int8, interior=Int8KInt4V)`** (`2` edge layers + `26` interior layers): `(2 * 264 + 26 * 200) * 2 = 11,456 B/tok` (**`5.01x`**)
- **`Int8KInt4V` (Uniform)**: `28 * 2 * (128 + 64 + 8) = 11,200 B/tok` (**`5.12x`**)
- `Int4` (Uniform): `28 * 2 * (64 + 64 + 8) = 7,616 B/tok` (**`7.53x`**)

### Bounded Transient Spike During Live Transcoding
Naively rebuilding all $L$ layers before dropping the old cache would require peak memory $B_{\text{old}} + B_{\text{new}}$. Instead, `ManagedKvCache::downgrade_precision_schedule` iterates layer-by-layer ($l = 0 \dots L-1$):
1. Allocate **only layer $l$'s** compressed buffers (`~B_new / L` bytes, using $O(D)$ stack/head dequant scratch), reserved temporarily in `MemoryLedger`.
2. Swap `layer[l].storage = new_storage`, drop old layer $l$ storage, and call `reservation.try_shrink_to(new_bytes_l)`.
3. Total transient peak above $B_{\text{old}}$ is at most $\frac{1}{L} B_{\text{new}}$ (~`1/28` = `3.5%` on `1.5B` or `~1.8%` with `Int8KInt4V`), preserving hard budget compliance cleanly!

### When KIVI 2-Bit Is Actually Smaller (Fixed Overhead Caveat)
`Kivi2Bit` keeps up to `kivi_residual_len` tokens per layer in an FP32 residual tail and stores per-channel scales/zeros for each flushed group. On short sequences (or small `head_dim`) this fixed metadata plus FP32 tail can make `Kivi2Bit` **larger** than `Int8`/`Int4`: with $H_{kv}=2, D=16, \text{residual}=4$, `Int8` at $S=6$ is `480 B` while `Kivi2Bit` is `896 B`; at $S=64, \text{residual}=32$, `Int8` is `4,608 B` and `Kivi2Bit` drops to `2,560 B`. This is why tests exercise KIVI with a realistic sequence length and why the controller treats its compressed-byte estimate as a planning hint while the live `MemoryLedger` remains the source of truth.

---

## 4. Numerical Stability & Quantization Interaction

1. **Offset-Binary `Int4` Encoding:** Packed nibbles represent $q \in \{-8 \dots +7\}$ stored as unsigned `u = (q + 8) as u8` $\in \{0 \dots 15\}$. Reconstructing via `(byte & 0x0F) as i32 - 8` avoids sign-extension branching and maps `0` cleanly when `max_abs == 0` (`scale = 1.0`).
2. **Exact Dequantization Preceding Fused Dot/Axpy:** Factoring scalar `scale` outside the inner `dot(q, k_q)` and scaling `alpha = weight * v_scale` outside `axpy(alpha, v_q, out)` reduces `D` multiplications per vector to **1** scale multiply while avoiding intermediate overflow in `f32` accumulators.
3. **Downstream `Q8ActBlock` Boundary Sensitivity:** Changing KV rounding perturbs attention outputs by $\sim 10^{-3}$; when subsequent linear projections quantize activations dynamically into discrete 8-bit bins (`Q8ActBlock`), borderline elements can step by $\pm 1$ ULP of activation scale. Keeping edge layers and Key projections in `Int8` stabilizes these boundaries.

---

## 5. Computational Complexity & Amortization

- **Online Fused SDPA:** Remains $O(H_q \cdot q_{\text{len}} \cdot S \cdot D)$ FLOPs, matching uncompressed attention arithmetic count while slashing DRAM reads.
- **Amortized Live Transcoding Cost:** Compressing all $L$ layers at token cursor $S$ touches $2 L S H_{kv} D$ scalars once ($O(L S H_{kv} D)$ linear pass). Amortized across long prefill/decode sequences ($T \gg 1$), this one-time pass is $< 1\%$ of total decode GEMV work, while cutting all future attention steps' memory traffic by `2x–5.1x`.

---

## 6. Memory Bandwidth & SIMD Roofline (`mnemosyne-cpu`)

At decode (`q_len = 1`), loading each KV entry has arithmetic intensity $\le 0.5\text{ FLOP/B}$ in `F32`—purely DRAM-bandwidth bound. Scalar bit-unpacking in Milestone 3 shifted quantized decode from DRAM-bound to **ALU-bound**. Phase 12 restores bandwidth-bound scaling via isolated vector kernels:

- **`F16` (`AVX2+FMA+F16C`):** `_mm256_cvtph_ps` converts 8 `u16` IEEE-FP16 halves loaded via `_mm_loadu_si128` into `256`-bit `f32` in a single hardware instruction (`vcvtph2ps`), unrolled 2x (`16` elements/iter), guarded at runtime by `cached_cpu_features().f16c`.
- **`BF16` (`AVX2+FMA`):** Zero-extends 8 `u16` values (`_mm256_cvtepu16_epi32`), shifts left 16 bits (`_mm256_slli_epi32::<16>`), and casts to `__m256`—zero table lookups needed!
- **`Int8` (`AVX2+FMA`):** Loads 8 signed bytes (`_mm_loadl_epi64`), sign-extends to `i32` (`_mm256_cvtepi8_epi32`), converts to `f32` (`_mm256_cvtepi32_ps`), and FMA-accumulates.
- **`Int4` (`AVX2+FMA` Sequential Nibble Trick):** Loads 4 packed bytes (`_mm_cvtsi32_si128`), splits `lo = v & 0x0F` and `hi = (v >> 4) & 0x0F`, then calls **`_mm_unpacklo_epi8(lo, hi)`** which interleaves `[even0, odd0, even1, odd1, ...]` into exact sequential order matching `q[0..8]` in **1 shuffle instruction**—requiring zero permutation of the query vector `q`!

---

## 7. Cross-Platform Optimization Strategy

| Architecture | Quantized KV Kernel Path | Execution Thread Policy | Status |
|---|---|---|---|
| **Intel i5-14600K (`x86_64`)** | AVX2+FMA (`Int8`, `Int4`, `BF16`) + F16C (`F16`) | Prefill `14` threads; Decode capped `1..=6` (P-cores) | **Verified (Windows x86-64)** |
| **Apple M4 (`aarch64`)** | NEON `vmovl`/`vcvtq_f32_s32`/`vfmaq_f32` (`simd_arm.rs`) + Metal unified GPU | All perf cores / unified GPU | **Implemented; Pending Mac mini M4** |

---

## 8. Speed, Memory, & Accuracy Pareto Trade-Offs (Empirical Measurements)

Measured 2026-12-15 on the Windows x86-64 host (i5-14600K, `x86_64-avx2-fma`, 14 threads, tiled attention, prefill chunk 256). Full tables, provenance, and caveats: [`research/RESULTS.md`](../../research/RESULTS.md). Raw data: `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json`.

### 8.1 KV quality at a glance (`Qwen2.5-0.5B-Q4_0`, 3 held-out passages)

| Variant | K | V | mean KL | mean dPPL | worst cosine | needle pass (1.5B) |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `f16` | FP16 | FP16 | 0.0011 | -0.26 | 0.999542 | 3/3 |
| `int8` | Int8 | Int8 | 0.0158 | 4.26 | 0.987715 | 3/3 |
| `pyramid_int8_4v` | Int8/Int8 | Int8/Int4 | 0.0248 | 4.30 | 0.974234 | 3/3 |
| `int8k4v` | Int8 | Int4 | 0.0281 | 5.52 | 0.968491 | 3/3 |
| `kivi2` | 2-bit chan | 2-bit tok | 0.4779 | 226.91 | 0.839728 | not tested |
| `pyramid_int8_4` | Int8/Int4 | Int4 | 0.5877 | 152.39 | 0.821970 | not tested |
| `int4` | Int4 | Int4 | 1.0984 | 479.56 | 0.797689 | **0/3** |

**Pedagogical takeaway.** The error budget is governed by the **value** path, not the key path: `pyramid_int8_4` keeps `Int8` keys on the two edge layers and still collapses, while `int8k4v` (which spends its bits asymmetrically) stays within KL 0.03 of the F32 reference. This is the empirical shadow of the KIVI/KVTuner asymmetry argument, and it is why the Mnemosyne controller's ladder treats `Int8KInt4V` as the *last safe* rung before the 2-bit steps.

### 8.2 Throughput and footprint (`Qwen2.5-1.5B-Q4_0`)

| Variant | ctx | prefill tok/s | decode tok/s | KV B/token | OS peak RSS (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `f32` | 2,048 | 79.66 | 21.42 | 58,237 | 1,197.6 |
| `f16` | 2,048 | 73.10 | 20.89 | 28,672 | 1,146.8 |
| `int8` | 2,048 | 61.10 | 17.22 | 14,784 | 1,146.9 |
| `int8k4v` | 2,048 | 65.90 | 20.66 | 11,200 | 1,146.8 |
| `int4` | 2,048 | 64.80 | 20.51 | 7,616 | 1,146.9 |
| `f32` | 4,096 | 62.46 | 16.03 | 57,792 | 1,309.7 |
| `int8k4v` | 4,096 | 56.82 | 15.73 | 11,200 | 1,146.8 |
| `int4` | 4,096 | 56.32 | 16.82 | 7,616 | 1,146.7 |

**Pedagogical takeaway.** The measured **capacity** win is large and unambiguous (5.2x fewer KV bytes; 12.5% lower OS RSS at ctx 4096). The measured **speed** win is *not* established: F32 decode was fastest at ctx 2048, and the ordering flipped between two runs of the same protocol (see [`research/RESULTS.md`](../../research/RESULTS.md) §3.6). The correct pedagogical statement is therefore: *on this CPU path, KV compression buys memory capacity first and speed only if — and only if — the dequantization kernel is not the bottleneck; a bandwidth-bound decode kernel turns bytes into speed, an ALU-bound one does not.* This is exactly the roofline argument of §6, and it is why the SIMD KV kernels are necessary but not sufficient.

### 8.3 Hard-budget survival (closed loop, `--adaptive --allow-lossy-kv`)

| Scenario | Static F32 | Adaptive (lossless only) | Adaptive (lossy) | Final KV | Tracked peak / ceiling |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `0.5B` ctx 4096, 432 MiB | rejected | rejected | **completed** | `kivi2` | 417.1 / 432 MiB |
| `1.5B` ctx 4096, 1056 MiB | rejected | rejected | **completed** | `kivi2` | 1040.3 / 1056 MiB |
| `7B` ctx 1024, 4288 MiB | rejected | rejected | **completed** | `kivi2` | 4241.3 / 4288 MiB |

**Pedagogical takeaway.** Two lessons, one positive and one negative.

*Positive:* the guardrail works. Without `--allow-lossy-kv` the controller refuses to run rather than silently degrading the model, which is the property that separates a memory **controller** from a memory **compressor**.

*Negative:* every successful run descended to the most aggressive rung (`kivi2`), even in the 0.5B and 7B scenarios where a uniform `Int8` KV cache would have fitted inside the headroom. The cause is structural: with weights occupying 93-98% of the ceiling, the pressure metric `(live + projected) / hard_limit` is already above the critical watermark at token 0. A control law that divides by the *total* ceiling cannot distinguish "the budget is nearly full" from "the budget is nearly full **with respect to the part that can still grow**".

### 8.4 The fix: headroom-relative pressure (ablation A8)

`mnemosyne-engine` now implements two pressure metrics:

- `TotalBudgetFraction`: $u = (B_{live} + \Delta B_{proj}) / B_{max}$
- `HeadroomRelative`: $u = ((B_{live} - B_W) + \Delta B_{proj}) / (B_{max} - B_W)$

where $B_W$ is the **fixed** weight footprint. The second form measures pressure against the bytes that KV cache, activations, and scratch can actually compete for, with the weights excluded from both numerator and denominator. It reduces to the first when weights are negligible.

Measured on the same three survival scenarios with every other policy parameter fixed:

| Scenario | Metric | Final KV | Events | Decode tok/s | Tracked peak | Compliant |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `0.5B` ctx 4096, 432 MiB | total | `kivi2` | 6 | 23.26 | 417.1 MiB | yes |
| `0.5B` ctx 4096, 432 MiB | **headroom** | **`int8k4v`** | **3** | **33.48** | 431.3 MiB | yes |
| `1.5B` ctx 4096, 1056 MiB | total | `kivi2` | 5 | 14.43 | 1040.3 MiB | yes |
| `1.5B` ctx 4096, 1056 MiB | **headroom** | **`int4`** | **4** | **18.35** | 1053.1 MiB | yes |
| `7B` ctx 1024, 4288 MiB | total | `kivi2` | 6 | 6.87 | 4241.3 MiB | yes |
| `7B` ctx 1024, 4288 MiB | **headroom** | **`int8`** | **1** | **6.96** | 4282.3 MiB | yes |

*Pedagogical takeaway.* This is the clearest control-design lesson in the project. The **normalization constant** of a pressure signal determines behaviour as strongly as the thresholds do. Dividing by the total ceiling conflates "occupied" with "contested"; dividing by the growable headroom separates them. The 7B case is the extreme: $B_W / B_{max} \approx 98\%$, so the total-fraction metric is pinned near the critical watermark for the entire run, whereas the headroom metric sees a nearly empty growth pool. The result is a controller that does one initial precision choice instead of a six-step cascade of live transcodes.

`TotalBudgetFraction` remains the default so that behaviour is unchanged unless the operator opts in with `--pressure-metric headroom`.

### 8.5 The ladder must be ordered by quality, not by bytes

The 0.5B run in Section 8.4 lands on `int8k4v` and the 7B run on `int8` — both good outcomes. The 1.5B run lands on **`int4`**, and Section 8.1 explains why that is the worst possible choice: `int4` has mean KL 1.0984 (vs `kivi2` 0.4779), it occupies *more* bytes than `kivi2` (3,456 vs 2,688 B/token), and it is the only tested format that fails needle retrieval (0/3).

The cause is a property of the *ladder*, not of the pressure signal. The ladder was ordered by `compression_rank`, so the controller's "walk down the ladder until it fits" rule reaches `int4` before `kivi2`. **Quality is not monotone in compression ratio**, so a byte-ordered ladder can step through the worst rung on its way to a better one.

`mnemosyne-engine` therefore exposes two orderings:

$$\text{CompressionRank}:\; F32 \to F16 \to \text{Int8} \to \text{Int8KInt4V} \to \text{Int4} \to \text{Kivi2Bit}$$
$$\text{QualityPerByte}:\; F32 \to F16 \to \text{Int8} \to \text{Int8KInt4V} \to \text{Kivi2Bit} \to \text{Int4}$$

Measured effect on the 1.5B survival scenario (identical tracked peak, identical event count, both compliant):

| Ladder | Final KV | Prefill tok/s | Decode tok/s | mean KL (0.5B) | needle (1.5B) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `CompressionRank` | `int4` | 66.46 | 18.07 | 1.0984 | **0/3** |
| `QualityPerByte` | `kivi2` | 54.49 | 13.34 | **0.4779** | not measured |

*Pedagogical takeaway.* Two lessons. First, **a compression ladder encodes a quality claim that must be measured, not assumed**: any ordering that is used to decide *how much* to degrade must be validated against a quality metric, because the bytes you save are not a proxy for the quality you lose. Second, the fix is not free: `kivi2` buys the quality back with ~20% throughput on this CPU, because per-channel key groups plus per-token scale/zero metadata cost more per byte than symmetric per-token `int4`. That is exactly the situation the still-unimplemented `QualityConstraints.max_relative_ppl_delta` is meant to arbitrate — and it is why the ladder ordering is exposed as a knob (`--ladder-ordering quality|compression`) rather than being hard-coded.

### 8.6 The measured limit: 2-bit KV is not retrieval-safe on small GQA models

The `kivi2` rung was then added to the needle suite, because the ladder argument above rested on `kivi2` never having been evaluated there. The result contradicts the hopeful reading:

| Variant | ctx~512 d=0.15 | d=0.50 | d=0.85 | ctx~1024 d=0.50 | Passes |
| :--- | :--- | :--- | :--- | :--- | ---: |
| `f32` | pass | pass | pass | pass | 4/4 |
| `int8` | pass | pass | pass | pass | 4/4 |
| `int8k4v` (uniform and pyramid) | pass | pass | pass | pass | 4/4 |
| `kivi2` | fail | fail | fail | fail | **0/4** |
| `int4` | fail | fail | fail | fail | **0/3** |

The *failure modes* differ, and the difference matters:

- `int4` degenerates into filler (`' 4   4   to4'`, `' background background...'`) — an obvious collapse that a caller can detect.
- `kivi2` emits fluent, well-formed, **wrong** answers: `'Answer provided: The secret vault passkey is 791.'`, `'707-288-168-288.'`, `'ALPHA-789-234-678-900.'`. It recovers the *shape* of the answer and then confabulates the digits.

*Pedagogical takeaway.* This is the sharpest numerical lesson in the project. The compression ladder was reordered by a **logit-divergence** criterion, and that reordering improved exactly the metric it was derived from. It did **not** make the model retrieval-safe, because retrieval depends on the preserved structure of the key vectors rather than on average logit error. Two consequences follow for any memory-adaptive runtime:

1. **A quality metric is only a proxy for the property you actually care about.** Perplexity and logit KL said `kivi2` (KL 0.478) was 2.3x better than `int4` (KL 1.098); the needle test said they were *equally* broken. The proxy was directionally right and operationally insufficient.
2. **A runtime that degrades quality on the user's behalf must be able to detect the degradation it caused.** On this model no tested 2-bit rung is retrieval-safe, so in the 1.5B tight-budget scenario there is *no* compliant configuration that satisfies a retrieval requirement. A controller with only a memory constraint will happily return a model that cannot retrieve; a controller with an explicit quality constraint could refuse instead. That is the argument for implementing `QualityConstraints.max_relative_ppl_delta` — and, more ambitiously, for a retrieval-sensitive guardrail, since perplexity alone would not flag the failure above.

---

## Worked Example: Sizing a Tight 1 GiB Budget for `Qwen2.5-1.5B-Q4_0` at `ctx = 4096`

- Model `Q4_0` weights (`--budget-mb 1024` = `1,073,741,824 B`): `~892 MiB` (`~935 MB`), leaving only **`~132 MiB`** of managed headroom for KV cache + activations + scratch!
- **Under Static `F32` KV:** `4,096 * 57,344 B = 234,881,024 B` (`224.0 MiB`) $> 132\text{ MiB} \implies$ **`MemoryBudgetExceeded`**.
- **Under Closed-Loop `AdaptiveSession` (`--adaptive --allow-lossy-kv`):**
  - Chunked prefill (`C <= 256`) + tiled attention (`8 KiB` scratch) keeps activation/scratch overhead small (`< 16 MiB`).
  - `Int8` KV for `4,096` tokens needs `4,096 * 14,784 B = 57.75 MiB` (or `F16` hits soft watermark mid-prefill and seamlessly layer-by-layer transcodes `F16 -> Int8` or `Pyramid(Int8, Int8KInt4V)` `44.75 MiB`), staying safely below `1,024 MiB` with `~60–75 MiB` peak margin!

---

## Review Questions & Hands-On Exercises

1. **Math Check:** Why does `_mm_unpacklo_epi8(lo_nibbles, hi_nibbles)` preserve exact query element order `q[0..8]` when each byte stores `even | (odd << 4)`? What would happen if you instead processed all low nibbles followed by all high nibbles without deinterleaving `q`?
2. **Transcoding Peak Calculation:** Compute the transient extra memory (in MiB) during `transcode_to(Int8KInt4V)` for `Qwen2.5-7B` (`L = 28`, `H_kv = 4`, `D = 128`) at `S = 4096` starting from `F16`. Why is layer-by-layer transcoding safe at `82%` utilization when full-cache replacement would OOM?
3. **CLI Exercise (Lossless vs Opt-In Guardrail):** Run `mnemosyne run` on `Qwen2.5-0.5B-Q4_0` with `--max-context 4096 --budget-mb 380` first with `--adaptive` alone, then with `--adaptive --allow-lossy-kv`. Inspect the JSON `"adaptive"` event log and verify zero silent lossy downgrades occur without `--allow-lossy-kv`.

### 8.7 Making the quality guardrail real — refusing instead of degrading

The `QualityConstraints::max_relative_ppl_delta` field existed in the interface but nothing consumed it. Sections 8.5 and 8.6 explain why that mattered: the ladder could pick a rung that was worse on every measured axis, and **both** 2-bit rungs failed exact retrieval even though one of them had a much better perplexity score.

The guardrail is now implemented around what the measurements actually support:

$$Q(\text{precision}) = \Big[ \text{worst-passage relative PPL delta},\; \text{retrieval verdict} \Big]$$

| Piece | What it does |
| :--- | :--- |
| `QualityCalibration` (offline, per model) | One measured record per KV precision: mean relative PPL delta, **worst-passage** relative PPL delta, needle-retrieval verdict |
| `max_relative_ppl_delta` | Rejects any rung whose **worst-passage** relative PPL delta exceeds the threshold |
| `require_retrieval_safe` | Rejects any rung that failed the exact needle probe |
| `quality_refusal` / `RefuseQualityDegradation` | When every fitting rung is rejected, the controller **refuses** and says so, instead of degrading silently |

Two design choices are worth dwelling on, because both came from data rather than taste.

**Why the worst passage and not the mean.** Measured relative PPL deltas on the 0.5B model over three passages:

| Format | mean | worst passage | best passage |
| :--- | ---: | ---: | ---: |
| `int8` | +0.027 | +0.054 | -0.012 |
| `int8k4v` | +0.045 | +0.101 | -0.061 |
| `kivi2` | +1.470 | +1.654 | +1.140 |
| `int4` | +5.284 | **+11.486** | +2.170 |

Uniform `int4` is **5.3x worse on the worst passage than on the best one**. A mean-based threshold would have admitted it at a threshold that the worst passage clearly violates. Guardrails must be evaluated against the tail, not the centre — the same principle that makes perplexity an inadequate proxy in the first place.

**Why retrieval is a separate constraint from perplexity.** `kivi2` and `int4` are separated by a factor of 2.3 in mean KL, but by **nothing at all** in retrieval: both fail every probe. If the guardrail had only a perplexity knob, setting it to "allow up to 1.5x PPL" would permit `kivi2` and silently produce a model that cannot retrieve the needle. A separate boolean constraint is the minimum needed to express what was measured.

*Pedagogical takeaway.* The interesting lesson is not about quantization — it is about **how a system should behave when it cannot satisfy all of its constraints at once**. A memory budget and a quality floor can be jointly unsatisfiable (the 1.5B scenario: weights leave 44.8 MiB, `Int8` KV at 4096 tokens needs 57.8 MiB, and every 2-bit rung fails retrieval). There are exactly three honest behaviours: silently degrade (what the runtime did before), fail the request (what a strict system does), or **degrade and report it loudly**. The guardrail implements the third: the controller keeps the quality floor, the budget may be exceeded or the request refused, and the operator gets an explicit event saying which rung was blocked and why.

There is a cost, and it should be stated: the calibration is **offline and model-specific**. The runtime cannot cheaply measure the retrieval quality of its own KV cache, so the guardrail consumes numbers measured offline and must be re-measured for every new model. A precision missing from the calibration is rejected, because an unmeasured rung cannot be shown to satisfy a constraint. This is a real engineering cost, and it is the price of making the constraint enforceable at all.
