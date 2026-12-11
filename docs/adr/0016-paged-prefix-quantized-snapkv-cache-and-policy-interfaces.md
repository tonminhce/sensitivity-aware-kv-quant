# ADR-0016: Phase 9 Paged, Prefix-Cached, Quantized/KIVI, & SnapKV Cache Architecture + Policy Interfaces

- **Status:** Accepted and Verified on Windows x86-64
- **Date:** 2026-12-11
- **Phase:** Phase 9A–9D + Adaptive Policy Interfaces (Milestone 3 Stage M3.4)

## Context

Pre-allocating contiguous FP32 `[n_kv_heads, max_seq_len, head_dim]` buffers (`KvCache`) wastes memory on short prompts, prevents sharing system prompts across sessions, limits maximum context length on 16 GB hosts, and cannot accommodate lossy KV compression or token eviction without corrupting RoPE positional encodings. Milestone 4 also requires explicit inspection contracts between memory budgets, quality constraints, and cache/execution selection.

## Decision

1. **Preserve lossless defaults and isolate advanced KV backends in `mnemosyne-nn/src/kv/`:**
   Keep existing `KvCache` intact and default `ManagedKvCache` to `KvMode::Contiguous`, `KvPrecision::F32`, and `AttentionMode::StandardSdpa`. Never silently enable lossy quantization or token eviction.
2. **Phase 9A Paged KV (`kv/paged.rs`):**
   Manage physical blocks in `BlockPool` (`MemoryCategory::KvCache` reservation per physical block, free-list reuse, `retain_block`/`release_block` reference counting, `fork_block_cow`, and `reclaim_free_blocks`) indexed per layer by `SequenceBlockTable`. Execute online-softmax GQA attention directly over scattered physical blocks without contiguous copying.
3. **Phase 9B Collision-Safe Prefix Cache (`kv/prefix.rs`):**
   Index full aligned prefix blocks by dual 64-bit hashes `(hash_hi, hash_lo)` AND require **exact `Vec<i32>` token slice equality** on every lookup (`collision_rejections` counter) so hash collisions never alias incompatible KV states.
4. **Phase 9C Quantized & KIVI 2-Bit KV (`kv/quantized.rs`):**
   Support `F16`, `Bf16`, per-token `Int8`, per-token packed `Int4`, and `Kivi2Bit` (**per-channel asymmetric 2-bit Keys** across flushed groups of `residual_len = 32` + **per-token asymmetric 2-bit Values** + FP32 residual tail). Track payload, metadata (scales/zeros), and residual bytes dynamically via `MemoryReservation::try_grow` / `try_shrink_to`, and run fused dequantization inside online-softmax attention without expanding `[seq_len, head_dim]` FP32 matrices.
5. **Phase 9D `SnapKV` Compression with Exact `RoPE` Tracking (`kv/snapkv.rs`):**
   Track `original_positions: Vec<usize>` alongside already-rotated keys and strictly monotonic `next_rope_position: usize`. Protect `[0..sink_tokens]` and `[tail - window_size..tail]`, pool observation-window attention importance with `1D` max-pooling (`pool_kernel_size`), compact retained slots chronologically, evaluate per-layer RoPE via `ManagedKvCache::layer_rope_position(layer_idx)` (fixing cross-layer offset drift during chunked prefill), and allow opt-out toggling back to exact lossless execution.
6. **Milestone 4 Policy Interfaces (`mnemosyne-nn/src/policy.rs`):**
   Define `MemoryBudgetSnapshot`, `WorkloadCharacteristics`, `KernelCapabilityMetadata`, `QualityConstraints`, `PolicyTelemetry`, `ExecutionPlanRecommendation`, and `trait MemoryPolicyAdvisor` with a conservative `StaticPolicyAdvisor` that refuses lossy compression unless `QualityConstraints` explicitly permits it.

## Consequences

- Enables long contexts (`16,384+` tokens on `Qwen2.5-0.5B-Q4_0` within a 16 GB machine) using bounded chunked prefill (`prefill_chunked`) and low-precision / compressed KV storage.
- Eliminates silent positional corruption after eviction (`next_rope_position` stays exact across all decoder layers and chunk boundaries).
- Cleanly separates lossless paged/prefix execution from opt-in lossy KIVI/SnapKV research experiments ahead of Milestone 4's closed-loop controller.
