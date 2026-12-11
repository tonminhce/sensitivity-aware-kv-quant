# ADR-0015: Phase 8 IO-Aware Tiled Online-Softmax Attention (`O(block_q * block_kv)` Scratch)

- **Status:** Accepted and Verified on CPU (`Pending (macOS ARM64 / Mac mini M4)` for Metal shader execution)
- **Date:** 2026-12-11
- **Phase:** Phase 8 (Milestone 3 Stage M3.3)

## Context

Mnemosyne's Phase 2B/Phase 4 attention (`scaled_dot_product_attention` and `LayerKvCache::sdpa_with_scratch`) already avoided materializing quadratic `[B, H_q, Q, K]` attention score matrices by allocating a single `[kv_len]` scratch row per query vector. However, during batched prefill over long contexts, `O(K)` scratch scales linearly with sequence length, scores lack multi-row `(Q, KV)` cache tiling, and multi-head/multi-tile execution lacked Rayon dispatch inside `sdpa`.

## Decision

1. **Milakov–Gimelshein / FlashAttention-2 Online-Softmax Tiling (`mnemosyne-cpu/src/kernels/tiled_attention.rs`):**
   Process attention in tiles of size `(block_q, block_kv)` (`Default`: `32 x 64`) maintaining per-row running maximum `m_r`, denominator `l_r`, unnormalized output accumulator `o_r`, and explicit `has_nan` / `has_pos_inf` flags. Bound ledger-tracked `MemoryCategory::Scratch` strictly to `block_q * block_kv * 4` bytes (`8,192 B` at default `32 x 64`) independent of `seq_len`.
2. **Preserve exact edge-case & causal-mask semantics:**
   Only apply early causal block breaking (`k_start > past_len + q_end - 1`) when `attn_mask.is_none()` so explicit additive mask `NaN` or `+inf` entries propagate identically to `scaled_dot_product_attention` (`NaN` / `+inf -> NaN`, all `-inf -> 0.0`, `kv_len == 0 -> NaN`).
3. **Eliminate per-element `RwLock` tier lookup contention:**
   Resolve `active_kernel_tier()` once per operator invocation and pass it to `dot_f32_with_tier` / `axpy_f32_with_tier` across Rayon `(batch, q_head, q_tile)` tasks, preventing cache-line atomic bouncing across threads.
4. **Integrate across CPU Transformer & Metal shader catalog:**
   Expose `AttentionMode::{StandardSdpa, TiledOnlineSoftmax}` on `KvCache` (`LayerKvCache::sdpa_tiled_with_scratch`) defaulting to `StandardSdpa`, and add `gqa_tiled_attention_f32` to `crates/mnemosyne-metal/shaders/mnemosyne_kernels.metal` (`16` expected kernels).

## Consequences

- Verified sub-`1e-6` parity vs PyTorch and standard SDPA across causal/non-causal GQA, non-square `Q != K`, chunked `past_len > 0`, transposed/narrowed views, and non-finite edge cases.
- On `[1, 8, seq, 64]` vs `H_kv = 2`, tiled SIMD+MT (`t=6`) reaches **`99.30 GFLOP/s`** at `seq = 2048` (**28.6x faster** than Mnemosyne's $O(K)$-scratch scalar SDPA) while keeping scratch fixed at `8,192 B`.
- Exact online-softmax tiling still executes $O(S^2 d)$ arithmetic operations; it optimizes memory footprint, cache residency, and thread scaling rather than asymptotic FLOP count.
