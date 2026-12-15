# Project Mnemosyne — Architecture

This document defines the layered system architecture, cross-platform portability
contracts, tensor metadata invariants, and memory-aware design of Project
Mnemosyne.

## 1. Layered System Architecture

```text
+-----------------------------------------------------------------------+
|  Frontends & Observability                                            |
|  - mnemosyne-cli (`info`, `self-check`, `verify-tiny`, `inspect-model`, `run`) |
|  - OpenAI-compatible HTTP/SSE server (Phase 16)                       |
|  - Inference Research & Profiling Studio (Phase 17)                   |
+-----------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|  Scheduler, Engine & Adaptive Memory Controller                       |
|  - Continuous batching & token sampling (Phase 15 — planned)          |
|  - Speculative decoding (Phase 14 — planned)                          |
|  - Adaptive Memory Controller (Phase 12, `mnemosyne-engine`):         |
|    plans + monitors pressure, shrinks chunks, switches attention,     |
|    layer-wise transcodes KV, reclaims pages, tightens SnapKV          |
+-----------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|  Transformer Execution & KV Subsystem                                 |
|  - Decoder blocks (RMSNorm, RoPE, GQA, SwiGLU) (Phase 4)              |
|  - Tokenizer & Safetensors loaders + generation (Phase 5; GGUF Ph.7)   |
|  - Paged KV Cache (Phase 9), KIVI 2/4-bit (Phase 10), SnapKV (Phase 11)|
|  - Compute graph fusion & workspace planning (Phase 13)               |
+-----------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|  Tensor Runtime & Memory Ledger (`mnemosyne-core`)                    |
|  - Explicit `DType`, `Shape`, `Strides`, `Layout`, `Device`           |
|  - `MemoryLedger` & `MemoryBudget` (hard ceiling + RAII `MemoryReservation`) |
|  - Safe `CpuStorage`, `Storage`, `Tensor`, & zero-copy views (Phase 1)  |
+-----------------------------------------------------------------------+
                                    |
          +-------------------------+-------------------------+
          |                                                   |
          v                                                   v
+-------------------------------------------------------------------+   +-------------------------------+
|  CPU Backend (`mnemosyne-cpu`)    |   |  Apple Metal Backend          |
|  - Phase 0: ISA feature probing   |   |  (`mnemosyne-metal`, Phase 6) |
|  - Phase 2A: Scalar FP32 ref ops  |   |  - Compiled only on macOS     |
|  - Phase 2B: AVX2+FMA / NEON SIMD |   |  - Unified memory zero-copy   |
|  - Phase 7: Quantized dot kernels |   |  - MSL compute shaders        |
+-----------------------------------+   +-------------------------------+
          |                                                   |
          v                                                   v
  Windows/Linux x86-64 CPU                              Apple M4 Unified SoC
```

## 2. Dual-Platform Portability Contract

The repository must compile and pass all CPU tests identically on both:
1. **Work Machine:** Windows 11 x86-64 (Intel Core i5-14600K, 16 GB RAM, CPU-only).
2. **Home Machine:** macOS ARM64 (Apple Mac mini M4, 16 GB unified memory, Metal GPU).

To guarantee zero platform breakage:
- **Device descriptors are platform-agnostic:** `Device::Cpu` and `Device::Metal { index }` exist unconditionally in `mnemosyne-core` without linking Apple frameworks.
- **Metal backend is strictly feature- and OS-gated:** Future `mnemosyne-metal` will be gated behind `#[cfg(all(target_os = "macos", feature = "metal"))]`. On Windows and Linux, Cargo builds never depend on `objc2-metal` or Xcode SDKs.
- **Runtime ISA dispatch:** CPU SIMD kernels are selected at runtime via `mnemosyne_cpu::detect_cpu_features()`, falling back transparently to portable scalar reference kernels whenever an extension is absent.
- **`unsafe` isolation:** The workspace sets `unsafe_code = "deny"` globally. When Phase 2 introduces SIMD intrinsics or Phase 6 introduces Metal FFI, `unsafe` will be confined strictly to small, audited leaf modules with `#[allow(unsafe_code)]` and mandatory scalar-equivalence tests.

## 3. Explicit Tensor Metadata Model (`mnemosyne-core`)

Every tensor view is described explicitly by:
- **`DType`**: `F32`, `F16`, `BF16`, `I8`, `U8`, `I32`. Each type defines exact byte width and alignment (`I32` added to `CpuStorage`/`Tensor` in Phase 2A for token indices and RoPE position IDs). Sub-byte block-quantized formats (e.g., `Q4_0`, KIVI 2-bit KV blocks) will use dedicated block-storage descriptors in Phases 7 and 10 rather than misrepresenting fractional element strides.
- **`Shape` & Broadcasting**: Ordered `Vec<usize>`. Empty `[]` represents a rank-0 scalar (1 element); any `0` dimension represents an empty tensor (0 elements). Element count calculations use `checked_mul` and return `MnemosyneError::SizeOverflow` on overflow. Right-aligned broadcasting (`broadcast_shapes`, `Layout::broadcast_strides_for`, stack-backed `LayoutOdometer`) enforces `(0, 1) -> 0` and avoids physical buffer expansion.
- **`Strides`**: Element strides (not byte strides), decoupled from `DType` width. Row-major C-order is computed by `Strides::row_major(&shape)`.
- **`Layout`**: `(dtype, shape, strides, offset_elements)`. Supports zero-copy views such as `transpose(dim0, dim1)`. `Layout::required_storage_bytes()` computes the exact backing span (`offset_elements + max_reachable_index + 1`) so sliced or transposed views can never index past buffer bounds.
- **`Tensor::from_f32_writer` & 4-Layer Operator Split (ADR 0006)**: `mnemosyne-cpu` separates input validation, ledger-first output allocation (`Tensor::from_f32_writer`, which reserves `MemoryLedger` capacity before materializing output storage and rolls back on kernel error), and pure slice-writing `kernels::scalar::*_into` kernels.
- **`MnemosyneError`**: No silent casting, no silent overflow wrapping, explicit `InvalidParameter` validation errors, and PyTorch parity checks including non-finite separation (`NaN` / `+/-inf`).

## 4. Memory-Aware Runtime Foundation (`MemoryLedger`)

Both target machines have **16 GB total system memory** shared with the OS and tools.
Running a 7B/8B parameter model or long-context 3B model leaves narrow headroom (~10–12 GB).
Therefore, memory accounting is built into `mnemosyne-core` from Phase 0:

- **`MemoryCategory`**: `Weights`, `KvCache`, `Activations`, `Scratch`, `Other`.
- **`MemoryBudget`**: A strict `hard_limit_bytes` ceiling plus optional advisory soft targets per category.
- **`MemoryLedger`**: Thread-safe atomic accounting (`try_allocate`, `try_reserve`, `deallocate`, `snapshot`) with RAII `MemoryReservation` guards. Any allocation exceeding `hard_limit_bytes` fails immediately with `MnemosyneError::MemoryBudgetExceeded` without mutating ledger totals. Peak high-water mark (`peak_bytes`) is tracked continuously.
- **Tracked vs Untracked Scope (ADR 0005):** `MemoryLedger` tracks managed backing buffer capacity (`Vec::capacity() * element_size_bytes`) across the 5 categories; it does **not** track OS process RSS, allocator slab metadata, stack frames, `Arc` control blocks, or tiny shape/stride metadata vectors.
- **Safe Storage & Alignment (ADR 0005):** Phase 1 `CpuStorage` uses 100% safe typed `Vec<T>` buffers (`unsafe_code = "deny"`), honestly reporting natural alignment (`align_of::<T>()`, e.g., 4 bytes for `F32`). Custom 64-byte aligned allocation and buffer-pool arenas are deferred to a dedicated safety-reviewed phase.

##### Closed-Loop Adaptive Memory Controller (`mnemosyne-engine`, Phase 12)
`AdaptiveMemoryController` implements `mnemosyne_nn::MemoryPolicyAdvisor` and reads live `MemorySnapshot` pressure plus projected activation/KV deltas before each prefill chunk and periodically during decode. `AdaptiveSession` executes chunked prefill + autoregressive decode under that controller and records an auditable `AdaptationEvent` trail.

- **Pressure bands & hysteresis:** `Normal < 0.70`, `Elevated < 0.82`, `High < 0.90`, `Critical` (bypassed cooldown) relative to the hard `MemoryBudget`; non-critical KV transitions respect a `cooldown_tokens = 32` positional hysteresis window.
- **Zero-loss first:** switch to `TiledOnlineSoftmax`, halve the prefill chunk down to `min_prefill_chunk = 32`, reclaim pooled paged blocks.
- **Opt-in compression ladder:** `F32 -> F16 -> Int8 -> Int8KInt4V (Pyramid) -> Int4 -> Kivi2Bit`, applied layer-by-layer via `transcode_to` with only `O(1/L)` transient headroom. `allow_extreme_quant = false` avoids `Int4`/`Kivi2Bit` unless explicitly enabled or under unrecoverable critical pressure.
- **Strict guardrails:** `QualityConstraints { allow_lossy_kv, allow_eviction, max_relative_ppl_delta }` — the controller never enables lossy KV or SnapKV eviction without explicit authorization; infeasible budgets return `MnemosyneError::MemoryBudgetExceeded` rather than silently degrading.
- **Scope:** `MemoryLedger` enforces managed tracked bytes (`Weights`, `KvCache`, `Activations`, `Scratch`, `Other`), not total OS RSS; budget survival measurements therefore report both managed peak bytes and OS `PeakWorkingSetSize`. CPU x86-64 is verified; ARM64 NEON and Metal GPU residency remain pending physical Mac mini M4 hardware.

## 5. Crate Map (Current vs Planned)

| Crate | Status | Responsibility |
| :--- | :--- | :--- |
| `mnemosyne-core` | **Active (Phase 9)** | `DType` (`F32`, `F16`, `BF16`, `I32` storage), `Shape`, `Strides`, `broadcast_shapes`, `LayoutOdometer`, `Device`, `MnemosyneError`, `MemoryLedger`, `MemoryReservation` (`try_grow`/`try_shrink_to`), `CpuStorage`, `Tensor` |
| `mnemosyne-cpu` | **Active (Phase 12)** | Runtime ISA dispatch (`KernelTier`, `ExecutionConfig`), FP32 scalar/blocked/AVX2+FMA/NEON kernels, `ScratchWorkspace`, SplitHalf & Interleaved RoPE, Phase 8 IO-aware `TiledAttentionConfig` & `tiled_scaled_dot_product_attention`, and scalar/AVX2+FMA+F16C/NEON quantized KV dot+axpy kernels (`F16`/`BF16`/`Int8`/packed `Int4`) |
| `mnemosyne-cli` | **Active (Phase 12)** | CLI (`mnemosyne info`, `self-check`, `verify-tiny`, `inspect-model`, `run` w/ `--kv-mode`, `--kv-dtype`, `--kv-profile`, `--attention`, `--prefill-chunk`, `--snapkv-budget`, `--adaptive`, `--allow-lossy-kv`, `--allow-eviction`, `--allow-extreme-quant`, `--eval-ppl`, `--eval-prefix-len`, `--dump-logits`) & `mnemosyne-bench` (same adaptive/profile flags with JSON telemetry) |
| `mnemosyne-nn` | **Active (Phase 12)** | Explicit decoder layers (`WeightMatrix`), `KvCache` (`StandardSdpa` / `TiledOnlineSoftmax`), `kv::*` (`BlockPool`, `SequenceBlockTable`, `PrefixCache`, `QuantizedLayerKvCache` incl. `Int8KInt4V` + `Kivi2Bit`, `SnapKvLayerKvCache`, `ManagedKvCache` w/ `KvPrecisionSchedule::Pyramid` and live `transcode_to`/`tighten_budget`), `prefill_chunked`, & `policy.rs` (`MemoryPolicyAdvisor`) |
| `mnemosyne-models` | **Active (Phase 9)** | Zero-`unsafe` streaming Safetensors & GGUF v2/v3 loaders, HF `Llama`/`Qwen2` config + `minijinja` chat templates, `tokenizers` BPE/GGUF tokenizer, `generate_tokens` & `generate_tokens_with_cache` |
| `mnemosyne-metal` | **Active (Phase 8 Portable; M4 Pending)** | Portable Metal capability probing, `MemoryLedger` guards, CPU↔GPU transfer telemetry, 16 MSL 3.1 shaders (incl. `gqa_tiled_attention_f32`), and macOS `objc2-metal` runtime |
| `mnemosyne-quant` | **Active (Milestone 3 P0; NEON Pending M4)** | Packed `Q8_0`/`Q4_0`/`Q6_K` storage, `F16`/`BF16` native dot kernels, 64B `Q8ActBlock` cache-line blocks, AVX2+F16C/`maddubs_epi16` 2/4-row GEMV & `MR=4` L2-slab GEMM, `cfg`-gated NEON |
| `mnemosyne-engine` | **Active (Phase 12)** | Closed-loop `AdaptiveMemoryController` (initial planning + live pressure evaluation), `AdaptiveSession` (chunked prefill + autoregressive decode with adaptation events), `AdaptiveRunReport` telemetry. Continuous batching (Phase 15) and speculative decoding (Phase 14) remain planned |
| `mnemosyne-server` | Planned (Phases 16–17) | OpenAI-compatible SSE server & profiling/observability endpoints |

## 6. External Dependency Policy

Phase 0 uses **zero external Rust crates** to keep the core metadata cleanly auditable and fast to build offline. External crates are introduced only when their phase begins, behind justified ADRs:
- **Phase 1–2:** `half` (`f16`/`bf16` conversions), `rayon` (optional CPU thread pool), `criterion` (benchmarks).
- **Phase 4–5:** `tokenizers` (`fancy-regex`, pure Rust), `minijinja` (`builtins`, HF chat templates), `serde`/`serde_json`; safe chunked `File` streaming per ADR 0011 instead of `unsafe memmap2`.
- **Phase 6:** `objc2-metal` / `objc2-foundation` (Apple Metal bindings, macOS-only).
- **Phase 16:** `axum` / `tokio` (async HTTP + SSE streaming server).
