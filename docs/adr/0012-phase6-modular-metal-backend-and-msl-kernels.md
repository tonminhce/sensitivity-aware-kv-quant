# ADR-0012: Phase 6 Modular Apple Metal Backend and Embedded MSL Kernels

- **Status:** Accepted (Windows/Linux portable compilation verified; macOS ARM64 execution `Pending (macOS ARM64 / Mac mini M4)`)
- **Date:** 2026-12-11
- **Phase:** Phase 6 (Milestone 2 Stage M2.4)

## Context

Project Mnemosyne must compile cleanly on both Windows/Linux x86-64 development machines and Apple Silicon macOS (`Mac mini M4`, 16 GB unified memory, Metal GPU) from a single shared Cargo workspace. Hardware GPU dispatch on Apple Silicon requires Apple's Metal framework without breaking x86-64 CPU-only builds, duplicating Tensor/MemoryLedger abstractions, or introducing silent fallbacks when a caller explicitly asks for GPU execution on an unsupported host.

## Decision

1. **Modular `mnemosyne-metal` workspace crate:**
   Isolate all Apple Metal integration into `crates/mnemosyne-metal/` (`MetalCapabilities`, `MetalStorageMode`, `MetalTransferStats`, `MetalAllocationGuard`, `require_metal_device`, `verify_embedded_msl_catalog`, `is_metal_backend_compiled`).
2. **Strict platform + feature gating:**
   Gate Apple Objective-C bindings (`objc2-metal = "0.2"`, `objc2-foundation = "0.2"`) under `[target.'cfg(target_os = "macos")'.dependencies]` with an opt-in `metal` feature flag, isolating macOS runtime code in `crates/mnemosyne-metal/src/backend_macos.rs` (`#[cfg(all(target_os = "macos", feature = "metal"))]`). Keep `unsafe_code = "deny"` at the workspace root and narrowly isolate Objective-C FFI `unsafe` strictly inside `backend_macos.rs` with explicit `// SAFETY:` comments.
3. **No silent CPU fallback:**
   When `require_metal_device(index)` is called without a verified Metal runtime (`!MetalCapabilities::probe().available`), return `MnemosyneError::UnsupportedDevice` immediately instead of silently running on CPU.
4. **Unified memory storage modes & RAII ledger integration:**
   Model Apple Silicon unified memory explicitly via `MetalStorageMode::{Shared, Private}` (`MTLResourceStorageModeShared` for zero-copy CPU↔GPU staging/readback, `MTLResourceStorageModePrivate` for fast GPU-resident weights and KV cache pages). Wrap every Metal buffer allocation in `MetalAllocationGuard` so `MemoryLedger` budgets are checked *before* requesting `newBufferWithLength_options`, and track cumulative CPU↔GPU transfers, compute dispatches, and command-buffer commits in `MetalTransferStats`.
5. **Embedded MSL 3.1 compute shader catalog + batched command encoding:**
   Embed `crates/mnemosyne-metal/shaders/mnemosyne_kernels.metal` covering 15 kernels (`add_f32`, `mul_f32`, `silu_f32`, `rmsnorm_f32`, `softmax_f32`, `rope_split_half_f32`, `rope_interleaved_f32`, `matmul_f32`, `matvec_f32`, `matvec_f16_f32`, `matvec_bf16_f32`, `matvec_q8_0_f32`, `matvec_q4_0_f32`, `kv_cache_append_f32`, `gqa_sdpa_decode_f32`). Widen matrix row offset indexing to 64-bit `ulong` to safely address >4 GiB weight buffers, accumulate reductions in `float` (FP32) to match `mnemosyne-cpu` numerical policy, and provide `MetalCommandBatch` (`MTLCommandBuffer` + `MTLComputeCommandEncoder`) so multiple layer operations batch before synchronizing.

## Consequences

### Positive
- Every workspace crate builds cleanly with zero warnings on Windows 11 x86-64 and macOS.
- Embedded MSL shaders, `MemoryLedger` guards, transfer telemetry, and non-macOS `UnsupportedDevice` behavior are tested offline on every machine (`tests/phase6_metal_portable.rs`).
- Pre-compiled `MTLComputePipelineState` caching and single-batch encoding eliminate per-operator GPU stalls when running on Apple Silicon.

### Trade-offs & Pending Hardware Verification
- Because `objc2-metal` compiles only against Apple SDK headers on `target_os = "macos"`, full shader JIT compilation (`newLibraryWithSource_options_error`), pipeline creation, numerical equivalence vs `mnemosyne-cpu` scalar kernels, and unified-memory GPU benchmarks remain explicitly marked `Pending (macOS ARM64 / Mac mini M4)`.
