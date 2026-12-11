# 08 — Phase 8: IO-Aware Tiled Online-Softmax Attention (`FlashAttention-2` Style)

> Companion guide to `crates/mnemosyne-cpu/src/kernels/tiled_attention.rs`, `crates/mnemosyne-nn/src/kv_cache.rs`, `crates/mnemosyne-metal/shaders/mnemosyne_kernels.metal`, and [ADR-0015](../adr/0015-io-aware-tiled-online-softmax-attention.md).

---

## 1. Mathematical Foundations: Exact Online Softmax

Standard scaled dot-product attention computes for query row $q \in \mathbb{R}^d$, keys $K \in \mathbb{R}^{S \times d}$, and values $V \in \mathbb{R}^{S \times d_v}$:
$$S_j = \frac{q \cdot K_j}{\sqrt{d}} + M_j, \qquad m = \max_j S_j, \qquad \ell = \sum_{j=0}^{S-1} e^{S_j - m}, \qquad O = \frac{1}{\ell} \sum_{j=0}^{S-1} e^{S_j - m} V_j$$

Computing `m` over all $S$ keys before accumulating `V_j` normally forces two passes over $S$ scores—either storing `[B, H_q, Q, K]` ($O(S^2)$ bytes!) or $O(K)$ scores (`scaled_dot_product_attention`).

**Milakov–Gimelshein / FlashAttention-2 Online Softmax** processes keys in tiles $B^{(t)} = [k_{\text{start}}, k_{\text{end}})$ of width $B_c$:
Maintain running per-query state $(m^{(t-1)}, \ell^{(t-1)}, \tilde{O}^{(t-1)})$ where $\tilde{O}$ is **unnormalized**:
1. Compute tile max: $m_{\text{tile}} = \max_{c \in B^{(t)}} S_c$.
2. New global max: $m^{(t)} = \max(m^{(t-1)}, m_{\text{tile}})$.
3. Rescale factor: $\alpha = \exp(m^{(t-1)} - m^{(t)})$ (if $m^{(t-1)} = -\infty$, $\alpha = 0$; if $m_{\text{tile}} \le m^{(t-1)}$, $\alpha = 1$).
4. Tile exponential sum & update:
   $$\ell^{(t)} = \alpha\, \ell^{(t-1)} + \sum_{c \in B^{(t)}} e^{S_c - m^{(t)}}, \qquad \tilde{O}^{(t)} = \alpha\, \tilde{O}^{(t-1)} + \sum_{c \in B^{(t)}} e^{S_c - m^{(t)}} V_c$$
5. Single division at end:
   $$O = \tilde{O}^{(T)} / \ell^{(T)}$$

### Worked Algebraic Proof (`2 + 2` Keys)
Suppose scores are $[1.0, 3.0 \mid 2.0, 5.0]$ and values are scalars $[v_0, v_1 \mid v_2, v_3]$ (`B_c = 2`):
- **Tile 0 (`[1.0, 3.0]`):** $m^{(0)} = 3.0$, $\ell^{(0)} = e^{-2} + 1$, $\tilde{O}^{(0)} = e^{-2}v_0 + v_1$.
- **Tile 1 (`[2.0, 5.0]`):** $m_{\text{tile}} = 5.0 \implies m^{(1)} = 5.0$, $\alpha = e^{3.0 - 5.0} = e^{-2}$.
  $$\ell^{(1)} = e^{-2}(e^{-2} + 1) + e^{-3} + 1 = e^{-4} + e^{-2} + e^{-3} + 1$$
  $$\tilde{O}^{(1)} = e^{-2}(e^{-2}v_0 + v_1) + e^{-3}v_2 + v_3 = e^{-4}v_0 + e^{-2}v_1 + e^{-3}v_2 + v_3$$
Dividing $\tilde{O}^{(1)} / \ell^{(1)}$ yields **algebraically identical** weights $\frac{e^{S_j - 5.0}}{\sum e^{S_i - 5.0}}$ without ever storing more than 2 scores at once!

---

## 2. Tensor Dimensions & GQA Mapping

- `Q`: `[B, H_q, Q_len, D]` (`H_q` query heads)
- `K`: `[B, H_kv, K_len, D]`, `V`: `[B, H_kv, K_len, D_v]` where $H_q = n_{\text{rep}} \cdot H_{\text{kv}}$
- Group head index mapping without expanding K/V: `kv_head = q_head / n_rep`.
- Output: `[B, H_q, Q_len, D_v]` written directly per disjoint `(b, q_h, q_tile)` output slice!

---

## 3. Memory Representation & Scratch Bound

`TiledAttentionConfig { block_q: 32, block_kv: 64 }`:
- Score tile buffer size = `32 * 64 * 4 = 8,192 B` (`8 KiB`), fitting completely inside a single CPU core's `32-48 KiB` L1 data cache regardless of whether `seq_len` is `128` or `32,768`!
- Output accumulation occurs directly in the caller's pre-allocated `out[q_tile]` slice (zero extra `[Q, D_v]` heap buffer).

---

## 4. Numerical Stability & Masking Semantics

- **Causal tile skipping caveat:** In causal attention **without** an additive `attn_mask`, any tile with `k_start > past_len + q_end - 1` contributes $e^{-\infty} = 0$ identically and is skipped early (`break`). **Pitfall avoided in Mnemosyne:** when `attn_mask.is_some()`, all tiles must still be inspected because an explicit `+inf` or `NaN` inside a future masked element must poison that query row to `NaN` identically to standard PyTorch/Mnemosyne SDPA.
- **Explicit non-finite & empty rules:**
  - Any `NaN` or `+inf` score -> row fills `f32::NAN`.
  - All scores `-inf` -> `l == 0.0` -> row fills `0.0` (never divides `0/0`).
  - `kv_len == 0` -> fills `f32::NAN`; `q_len == 0` -> empty `[B, H_q, 0, D_v]` without reading K/V.
- **Measured error:** `MaxAbsErr <= 5.44e-7` vs standard FP32 SDPA across all sequence lengths `128..4096`.

---

## 5. Computational Complexity

**Crucial distinction:** Online-softmax tiling **does NOT reduce quadratic arithmetic complexity**!
- Exact FLOP count remains $\approx 4 H_q Q K D$ (`~2 H_q S^2 D` causal prefill).
- At `seq_len = 2048, H_q = 8, D = 64`: causal attention performs `~2.15 GFLOP` in BOTH `standard_o_k` and `tiled_32x64_simd_mt6`.

---

## 6. Memory Bandwidth & Lock-Contention Lesson (Why IO & Contention Matter)

During initial Phase 8 benchmarking, calling `dot_f32` inside the inner `(q, k)` loop acquired a global `RwLock::read()` (`active_kernel_tier()`) on every 64-float dot product—**4,096 atomic cache-line bounces per tile** across 6 threads—capping prefill at `2.29 GFLOP/s` (`1,875.6 ms` at `seq = 2048`).
Resolving `tier = active_kernel_tier()` **once** outside the loop and calling `dot_f32_with_tier` / `axpy_f32_with_tier` eliminated all atomic bouncing, raising prefill to **`99.30 GFLOP/s` (`43.25 ms`, a 28.6x speedup over scalar $O(K)$-scratch SDPA)** while holding scratch fixed at `8,192 B`!

---

## 7. Hardware-Specific Optimizations

- **x86-64 CPU (`tiled_attention.rs`, `kv_cache.rs`):** Dispatches disjoint `(b, q_h, q_tile)` tiles across Rayon `with_execution_pool`, pairing AVX2+FMA `dot_f32_with_tier` & `axpy_f32_with_tier` with L1-resident `8 KiB` score tiles.
- **Apple Silicon Metal (`gqa_tiled_attention_f32` in `mnemosyne_kernels.metal`):** Threadgroups hold `q_shared[256]` and `score_tile[32]` in fast SRAM threadgroup memory across `TILE_KV = 32` passes (`Pending (macOS ARM64 / Mac mini M4)` for hardware execution).

---

## 8. Trade-Offs (Speed, Memory, Accuracy)

| Metric | Standard `O(K)` Scalar SDPA | Tiled Online-Softmax (`32 x 64`, `t=6`) |
|---|---|---|
| Scratch memory (`seq=4096`) | `16,384 B` (grows linearly `4 * K`) | `8,192 B` (constant `4 * B_r * B_c`) |
| Prefill `seq=2048` latency | `1,238.8 ms` (`3.47 GFLOP/s`) | `43.25 ms` (`99.30 GFLOP/s`, **28.6x faster**) |
| Decode `seq=4096` latency | `2,184.1 us` | `209.4 us` (`40.07 GFLOP/s`, **10.4x faster**) |
| Numeric drift vs standard | `0` (ref) | `<= 5.44e-7` max abs diff |

---

## Review Questions & Mini-Exercise
1. Why must $\tilde{O}$ stay *unnormalized* across tiles until the final division $O = \tilde{O}^{(T)} / \ell^{(T)}$ instead of normalizing after every tile?
2. **Exercise:** Explain what breaks if you apply the `k_start > past_len + q_end - 1` causal early-break optimization when a caller supplies an `attn_mask` containing `f32::NAN` at a future key column.
