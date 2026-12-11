# ADR-0014: Quantized GEMM with 64-Byte `Q8ActBlock` Activations and AVX2/NEON `Q6_K` Kernels

- **Status:** Accepted and Verified on Windows x86-64 (`Pending (macOS ARM64 / Mac mini M4)` for physical NEON execution)
- **Date:** 2026-12-11
- **Phase:** Milestone 3 — P0 Quantized Performance Optimization

## Context

End-to-end profiling (`ForwardProfile` / `--profile`) of `Qwen2.5-7B-Instruct-Q4_0` in Milestone 2 revealed two dominant bottlenecks in `mnemosyne-quant`:
1. The `Q6_K` LM-head (`151,936 x 3584`) ran on a scalar floating-point dot loop, consuming **30.7% of total autoregressive decode time** (`1,035.99 ms` out of `3,371.19 ms` over 15 tokens).
2. Multi-token prefill (`m_rows > 1`) executed row-by-row GEMV (`matmul_quantized`), reading quantized weights `m_rows` redundant times from DRAM instead of tiling across L2 slabs and reusing weight blocks across up to `MR = 4` quantized activation rows.

## Decision

1. **Pre-summed 64-byte cache-line activation blocks (`Q8ActBlock`):**
   Define `#[repr(C, align(32))] pub struct Q8ActBlock` (`qs: [i8; 32]`, `d: f32`, `sum_lo: i32`, `sum_hi: i32`, `_pad: [u32; 5]`) in `mnemosyne-quant/src/scalar.rs`. Precomputing `sum_lo` (elements `0..16`) and `sum_hi` (elements `16..32`) once per token turns the `-8 * x` `Q4_0` zero-point term into two scalar additions outside the inner nibble loop and aligns activation blocks cleanly on 64-byte L1 cache lines.
2. **2-row / 4-row quantized GEMV and `MR = 4` L2-slab tiled GEMM:**
   - Implement clean scalar references `dot_q8_0_q8_act`, `dot_q4_0_q8_act`, and `dot_q6_k_q8_act` first.
   - Implement isolated `AVX2 + FMA + F16C` (`simd_x86.rs`) kernels for single-row / 2-row (`Q6_K`) / 4-row (`Q4_0`, `Q8_0`) GEMV using `_mm256_maddubs_epi16`, `_mm256_madd_epi16`, and `_mm256_cvtph_ps`, plus `MR <= 4` weight-reusing tiled GEMM (`try_gemm_q4_0_q8_act_mr4`, `try_gemm_q8_0_q8_act_mr4`, `try_gemm_q6_k_q8_act_mr4`).
   - Add `aarch64` NEON `Q8ActBlock` integer dot kernels in `simd_arm.rs` (`Pending (macOS ARM64)`).
3. **Budget-guarded scratch quantization & hybrid P/E-core slab sizing:**
   Reserve scratch space for `Q8ActBlock` row tiles under `MemoryCategory::Scratch` in `MemoryLedger` with automatic fallback to zero-scratch scalar execution when strict budgets forbid temporary scratch. Keep `SLAB = 32` rows across Rayon work-stealing tasks to prevent E-core tail stragglers on Intel Core i5-14600K hybrid cores.

## Consequences

- Kernel-only throughput on `[1536, 1536]` jumped up to **42.4x** (`Q4_0 M=64`: `227.64 GFLOP/s`), **45.8x** (`Q8_0 M=64`: `220.93 GFLOP/s`), and **99.5x** (`Q6_K M=64`: `177.09 GFLOP/s`).
- Real `Qwen2.5-7B-Q4_0` decode improved from `~4.4 tok/s` to **`6.94 tok/s` median** (`t=14`, `144 ms/tok`), while LM-head share fell from `1,036 ms` to `193 ms`, with zero full-weight FP32 expansion.
- Remaining gap vs `llama.cpp` prefill (`18.54 tok/s` vs `57.95 tok/s`) comes primarily from packed weight layouts (`Q4_0x8` / `Q8_Kx8` interleaved superblocks); deferring re-packed cache layouts keeps GGML storage 1:1 with on-disk GGUF files in Milestone 3.
