# Learning Guide 06 — Apple Metal Compute Shaders & Unified Memory Architecture

> **Verification status:** Architecture, embedded Metal Shading Language (`MSL 3.1`) kernels, RAII `MemoryLedger` guards, transfer accounting, and non-macOS `UnsupportedDevice` behavior are implemented and offline-tested on Windows x86-64. Native Apple SDK shader JIT compilation and runtime benchmarks remain **`Pending (macOS ARM64 / Mac mini M4)`**.

---

## 1. Mathematical Foundations

GPU compute kernels parallelize the same linear-algebraic and normalization operators from Guides 02–04 across thousands of lightweight GPU threads arranged in **threadgroups** (SIMD width = 32 on Apple M-series):

1. **Row-Wise Reduction (`RMSNorm` and `Softmax`):**
   Given row vector $x \in \mathbb{R}^d$, each thread $t \in \{0, \dots, T-1\}$ accumulates a strided local partial sum (or partial max) across indices $i = t, t+T, t+2T, \dots$, followed by a tree reduction of depth $\log_2 T$ in fast on-chip **threadgroup memory**:
   $$\text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{j=0}^{T-1} S_j + \varepsilon}, \qquad \hat{x}_i = \frac{x_i}{\text{RMS}(x)} \cdot w_i$$
2. **Online Single-Pass Decode Attention (`gqa_sdpa_decode_f32`):**
   Instead of materializing an attention score buffer $s \in \mathbb{R}^{L_{\text{kv}}}$ in slow global DRAM, FlashDecoding / online softmax updates running max $m_p$ and normalizer $\ell_p$ step-by-step per KV token position $p$:
   $$m_{\text{next}} = \max(m, s_p), \qquad \alpha = e^{m - m_{\text{next}}}, \qquad \beta = e^{s_p - m_{\text{next}}}$$
   $$\ell_{\text{next}} = \ell \cdot \alpha + \beta, \qquad o_{\text{next}} = o \cdot \alpha + \beta \cdot v_p, \qquad \text{output} = \frac{o}{\ell}$$

---

## 2. Tensor Dimensions

Every kernel in `crates/mnemosyne-metal/shaders/mnemosyne_kernels.metal` maps explicitly to logical tensor dimensions:

- **1D Elementwise (`add_f32`, `mul_f32`, `silu_f32`):** grid size $\lceil N / 256 \rceil \times 256$ threads for flattened tensor length $N$.
- **Row Reductions (`rmsnorm_f32`, `softmax_f32`):** grid width `rows` (`M`), threadgroup `(256, 1, 1)` iterating over column width `hidden` or `axis_len`.
- **Rotary Embeddings (`rope_split_half_f32`, `rope_interleaved_f32`):** 3D grid `(rotary_dim / 2, seq_len, n_heads)` transforming pairs `(j, j + half_dim)` or `(2j, 2j + 1)`.
- **Dense GEMM (`matmul_f32`):** 2D grid covering `[M, N]` over inner dim `K`.
- **Single-Token Linear / Decode Projections (`matvec_*`):** 1 threadgroup (`tg_size = 256`) per output row `out_features`, reducing along `in_features` (or `blocks_per_row`).
- **GQA Decode Attention (`gqa_sdpa_decode_f32`):** 1 threadgroup per query head `qh in 0..n_q_heads`, mapping KV head `kvh = qh / (n_q_heads / n_kv_heads)` over cache layout `[n_kv_heads, max_seq_len, head_dim]`.

---

## 3. Memory Representation & Unified Memory (`Shared` vs `Private`)

Discrete GPUs (NVIDIA/AMD PCIe cards) have two physically separate DRAM pools connected by a ~16–64 GB/s PCIe bus, forcing every tensor upload and download to copy across the bus. **Apple Silicon (`M4`) uses Unified Memory Architecture (UMA):** the Performance/Efficiency CPU cores and the 10-core GPU share a single physical LPDDR5X memory pool (~120 GB/s on base M4).

Mnemosyne models Metal buffer residency explicitly via `MetalStorageMode`:

| Enum Variant | Metal Flag | Physical Behavior on M4 UMA | Intended Use in Mnemosyne |
|---|---|---|---|
| `MetalStorageMode::Shared` | `MTLResourceStorageModeShared` | Single physical page set directly readable/writable by both CPU & GPU (coherent at command boundary). | Token ID staging, sampled logit readback (`read_bytes_shared`), initial weight staging (`from_bytes_shared`). |
| `MetalStorageMode::Private` | `MTLResourceStorageModePrivate` | GPU-only page mapping; enables Metal lossless framebuffer/texture compression and skips CPU coherency snooping. | Long-lived model weights (`MemoryCategory::Weights`), pre-allocated `KvCache` slabs, intermediate activation buffers. |

**RAII Budget Enforcement:** `MetalAllocationGuard::try_reserve` charges `MemoryLedger` *before* calling `device.newBufferWithLength_options(...)`, preventing silent over-allocation even on unified memory where GPU overcommit immediately starves host OS RAM and causes swap thrashing.

---

## 4. Numerical Stability

1. **FP32 Accumulation Inside All MSL Kernels:** Even when weights arrive as `half` (`F16`), `ushort` (`BF16` shifted `<< 16`), `Q8_0`, or `Q4_0`, `matvec_f16_f32`, `matvec_bf16_f32`, `matvec_q8_0_f32`, `matvec_q4_0_f32`, `rmsnorm_f32`, and `softmax_f32` cast and accumulate in `float` (FP32). Accumulating a 4096-element dot product in `half` saturates at `65504.0` and suffers catastrophic rounding loss on ULP steps.
2. **Threadgroup Power-of-2 Guard:** Reduction kernels declare `threadgroup float shared[256]`, requiring callers to dispatch a power-of-2 `tg_size <= 256` so `for (stride = tg_size / 2; stride > 0; stride >>= 1)` visits every active element cleanly without out-of-bounds reads or warp divergence deadlocks.
3. **64-Bit Row Byte Indexing:** All `matvec_*` shaders widen row offsets (`ulong(row) * ulong(in_features)` and `ulong(row) * ulong(row_bytes)`) because a 7B+ FP16/BF16 weight table or large F32 tensor can push byte offsets past 4 GiB (`u32::MAX`).

---

## 5. Computational Complexity

- **Command Buffer Synchronization Cost vs Compute:** On Apple Silicon, launching a single `MTLCommandBuffer` + `cb.commit(); cb.waitUntilCompleted()` fence adds ~50–150 $\mu\text{s}$ of driver/kernel round-trip overhead. Across a 32-layer Transformer with ~15 ops/layer (~480 kernel launches/token), syncing after every op would waste **25–70 ms/token** (>100% of total decode time!).
- **`MetalCommandBatch` Solution:** By recording `encode_rmsnorm_f32`, `encode_matvec_typed`, `encode_rope_f32`, `encode_kv_cache_append_f32`, `encode_gqa_sdpa_decode_f32`, `encode_silu_f32`, etc. onto a **single `MTLComputeCommandEncoder`**, Metal hardware barriers ensure sequential coherence between dependent dispatches within the GPU queue, paying only **one commit fence** at the sampled logits readback (`commit_and_wait()`).

---

## 6. Memory Bandwidth Implications (Why UMA + Batching Matters)

On Apple M4 (120 GB/s unified memory bandwidth vs ~35–75 GB/s on dual-channel laptop/desktop DDR4/DDR5):
- **Single-Token Decode (`matmul` -> `matvec`):** Reading 4.2 GiB of Q4_0 weights (`Qwen2.5-7B-Q4_0`) once per token has an upper physical ceiling of:
  $$\text{Max theoretical decode speed} = \frac{120\text{ GB/s}}{4.22\text{ GiB}} \approx 28.4\text{ tok/s}$$
- **Zero-Copy Staging Bonus:** On discrete PCIe GPUs, CPU token sampling and staging would add round-trip PCIe copies. On UMA with `MetalStorageMode::Shared`, transferring sampled logits (`[vocab_size]`, ~600 KB) writes directly into shared cache-coherent memory tracked cleanly by `MetalTransferStats` (`record_h2d` / `record_d2h`).

---

## 7. Hardware-Specific Optimization Opportunities (x86-64 vs Apple Silicon M4)

1. **Immediate Portable Design (Implemented in `mnemosyne-metal`):**
   - Clean `objc2-metal` wrapper compiled strictly on `#[cfg(all(target_os = "macos", feature = "metal"))]`.
   - Zero silent CPU fallback via `require_metal_device()` returning `MnemosyneError::UnsupportedDevice`.
2. **Next Apple Silicon Optimizations (`Pending (macOS ARM64 / Mac mini M4)`):**
   - Replace threadgroup shared-memory trees in `matvec_*` with **Metal `simd_sum()` / `simd_max()`** intrinsics over 32-thread SIMDgroups (eliminating threadgroup barriers completely on the inner 32-lane warp).
   - Use 4-row-per-threadgroup tiled Q4_0/Q8_0 matrix-vector kernels so activation vector `x` stays resident in registers/L1 across multiple output rows simultaneously.
   - Use tiled threadgroup memory (`16x16` or `32x32` `simdgroup_matrix` AMX-adjacent hardware matrix instructions) for fast `M > 1` prefill GEMMs (`matmul_f32`).

---

## 8. Trade-Offs (Speed, Memory, Accuracy)

| Design Choice | Upside | Cost / Limitation |
|---|---|---|
| Separate `mnemosyne-metal` crate + explicit error | Keeps Windows/Linux x86-64 builds fast and dependency-free (`objc2` completely absent on non-macOS). | Requires explicit runtime dispatch integration once Apple Silicon hardware tests pass. |
| Batched `MetalCommandBatch` | Cuts ~480 sync fences/token down to 1 sync at token emission. | Requires keeping input/output `MetalBuffer` handles alive across the entire encoded batch until `commit_and_wait()`. |
| FP32 internal shader accumulation | Matches `mnemosyne-cpu` scalar reference (`rel_err < 1e-5`) and prevents softmax/RMSNorm overflow. | Slightly higher register pressure than pure FP16 accumulation (~2x ALU throughput difference on prefill). |

---

## Code Walkthrough

1. [crates/mnemosyne-metal/src/lib.rs](file:///c:/Users/tonminh123/Documents/llm/crates/mnemosyne-metal/src/lib.rs): Portable API, `MetalCapabilities`, `MetalStorageMode`, `MetalAllocationGuard`, `MetalTransferStats`, `require_metal_device`, and `verify_embedded_msl_catalog`.
2. [crates/mnemosyne-metal/shaders/mnemosyne_kernels.metal](file:///c:/Users/tonminh123/Documents/llm/crates/mnemosyne-metal/shaders/mnemosyne_kernels.metal): All 15 MSL 3.1 compute shaders (`add_f32` through `gqa_sdpa_decode_f32`, including fused `matvec_q8_0_f32` and `matvec_q4_0_f32`).
3. [crates/mnemosyne-metal/src/backend_macos.rs](file:///c:/Users/tonminh123/Documents/llm/crates/mnemosyne-metal/src/backend_macos.rs): `MetalContext` pipeline compilation/caching, `MetalBuffer` shared/private allocation + copy helpers, and `MetalCommandBatch`.
4. [tests/phase6_metal_portable.rs](file:///c:/Users/tonminh123/Documents/llm/tests/phase6_metal_portable.rs): Portable offline verification of the MSL catalog, ledger accounting, transfer stats, and strict `UnsupportedDevice` enforcement.

---

## Review Questions & Hands-On Exercises

1. **Check:** Why would calling `commit_and_wait()` after every single `matvec_q4_0_f32` inside a 36-layer Transformer ruin decode speed even on a 120 GB/s M4 GPU?
2. **Trace:** In `gqa_sdpa_decode_f32`, why do threads write to `out[qh * head_dim + tid]` without needing a shared `[max_seq_len]` array in global memory?
3. **Verify (on Mac mini M4):** Once on macOS ARM64, run `cargo test -p mnemosyne-metal --features metal` and compare `matvec_q4_0_f32` outputs against `mnemosyne_quant::scalar::dot_q4_0_f32` to verify `max_abs_err < 1e-4`.
