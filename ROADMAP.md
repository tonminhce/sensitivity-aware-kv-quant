# Project Mnemosyne — Long-Term Roadmap

Every phase ends with a concrete verification gate and a corresponding learning
document in `docs/learning/`. **Advanced optimizations must not begin until the
core tensor runtime and transformer forward pass pass PyTorch parity tests.**

| Release | Phases | Milestone Theme | Key Verification Gate |
| :--- | :--- | :--- | :--- |
| **`v0.0.1`** | **Phase 0** *(Done)* | Foundation, landscape review, core metadata, CI | `cargo test --workspace`, `clippy -D warnings`, CLI `self-check`, Python oracle check |
| **`v0.1.0`** | **Phases 1–4** *(Complete on Windows x86-64)* | Tensor storage, CPU scalar/attention/SIMD kernels, & verified Transformer forward pass | All ops & tiny Llama/Qwen2 forward logits match PyTorch within documented tolerances |
| **`v0.2.0`** | **Phases 4–5** *(Complete on Windows x86-64)* | Tokenizer integration, Safetensors loader, HF chat templates, CLI generation | HF `SmolLM2-135M` & `Qwen2.5-0.5B` parity (`rel_l2 <= 3.49e-6`, 100% greedy) & `phase5_model_loading` |
| **`v0.3.0`** | **Phase 6** *(Portable Done; GPU Pending macOS ARM64)* | Modular Apple Metal backend (`mnemosyne-metal`, 15 MSL kernels, `MemoryLedger` guards) | Windows/Linux strict `UnsupportedDevice` passes; Metal vs CPU parity pending Mac mini M4 |
| **`v0.4.0`** | **Phase 7–8** *(Complete on Windows x86-64; ARM64/Metal Pending M4)* | Native `F16`/`BF16`, `Q8_0`/`Q4_0`/`Q6_K` GEMM, zero-`unsafe` GGUF, `mnemosyne-bench`, FlashAttention tiling | Up to `99.5x` quant GEMM speedup; `Qwen2.5-7B-Q4_0` `6.94 tok/s` decode; `99.3 GFLOP/s` tiled attention (`8 KiB` scratch) |
| **`v0.5.0`** | **Phases 9A–9D** *(Complete on Windows x86-64)* | Paged KV (`BlockPool`/COW), collision-safe PrefixCache, `Int8`/`Int4`/`Kivi2Bit`, SnapKV + Policy interfaces | Zero-leak COW & forced-collision rejection; `3.8x–9.1x` KV compression; exact `RoPE` tracking & long-context evals |
| **`v0.6.0`** | **Phase 12** | Adaptive memory budgeting controller (primary research core) | Runtime stays inside fixed RAM ceiling (e.g., 4 GB / 8 GB / 12 GB) across stress workloads |
| **`v0.7.0`** | **Phases 13–15** | Compute graph optimization, speculative decoding, continuous batching | Verified throughput/latency gains with identical greedy/seeded output distributions |
| **`v1.0.0`** | **Phases 16–17** | OpenAI-compatible streaming API & inference profiling studio | Streaming SSE compliance + live memory/roofline telemetry dashboard |

---

## Detailed Phase Breakdown (Phases 0–17)

- **Phase 0 — Architecture & Workspace Foundation:** Landscape review, hardware inspection, `mnemosyne-core` (`DType`, `Shape`, `Strides`, `Layout`, `Device`, `MemoryLedger`), `mnemosyne-cpu` ISA probing, `mnemosyne-cli`, `reference-python/` oracle scaffold, `benchmarks/` schema, CI, ADRs, `DEVLOG.md`.
- **Phase 1 — Tensor Runtime & Memory Runtime *(Complete)*:** Safe `CpuStorage` & `Storage`, immutable-storage `Tensor` (`Arc<Storage>` + `Layout`), RAII `MemoryReservation` wired to `MemoryLedger`, zero-copy `transpose`/`permute`/`narrow`/`slice`/`view`, `reshape` & `contiguous()`, PyTorch parity + property tests, and release baselines. (Custom 64B aligned allocators & buffer arenas deferred to a dedicated safety-reviewed phase per ADR 0005.)
- **Phase 2 — CPU Scalar & Attention Kernels *(Complete on Windows x86-64)*:**
  - *Phase 2A:* Safe FP32 scalar reference ops (`add`, `mul`, `silu`, `rmsnorm`, `softmax`, `embedding_lookup`, `rope` SplitHalf, rank-2 `matmul`, `matvec`), `(0, 1) -> 0` broadcasting & `LayoutOdometer`.
  - *Phase 2B:* Core `unsqueeze`/`squeeze`/`cat`, `sub`/`div`/`scale`, rank >= 2 broadcast batched `matmul`, `linear`, `causal_mask`, `repeat_kv`, and $O(K)$-scratch GQA `scaled_dot_product_attention`.
- **Phase 3 — Profiling, Cache-Blocked Kernels, & SIMD Dispatch *(Complete on Windows x86-64; ARM64 runtime verification pending Mac mini M4)*:**
  - *Phase 3A (Done):* Safe cache-blocked `i,p,j` `matmul` (`24.9 GFLOP/s`), 4x4 transposed micro-kernel (`26.0 GFLOP/s`), 4-row unrolled `matvec` (`9.8 GFLOP/s`), fast contiguous norms/softmax, and `ScratchWorkspace`.
  - *Phase 3B (Done on Windows x86-64):* Isolated `simd_x86.rs` (AVX2+FMA up to `289.6 GFLOP/s` prefill / `45.1 GB/s` DRAM decode) + `simd_arm.rs` (NEON pending Mac mini M4), runtime `KernelTier` / `ExecutionConfig` dispatch, and `rayon` row parallelism.
- **Phase 4 — Transformer Forward Pass (`mnemosyne-nn`) *(Complete on Windows x86-64)*:**
  - Explicit `TransformerConfig` (`Llama` / `Qwen2`), `Embedding`, `RmsNorm`, `Linear`, `SwiGluMlp`, `GroupedQueryAttention`, `DecoderLayer`, `TransformerModel`, `ForwardTrace`, and pre-allocated `[n_kv_heads, max_seq_len, head_dim]` `KvCache` tracked under `MemoryCategory::KvCache`. Verified layer-by-layer against PyTorch (`max_abs <= 1.48e-6`, bit-identical KV-cache vs full recompute) and `mnemosyne verify-tiny`.
- **Phase 5 — Real Pretrained Model Loading, Tokenization, & CLI Inference *(Complete on Windows x86-64; macOS ARM64 verification pending Home Mac mini M4)*:**
  - Zero-`unsafe` chunked streaming Safetensors reader (`F32`/`BF16`/`F16`, single & multi-shard index), HF `config.json` mapper (`Llama` & `Qwen2`), pure-Rust `tokenizers` BPE + `minijinja` chat templates (`--chat`), autoregressive greedy & seeded top-k/top-p generator, CLI `inspect-model` & `run`, verified 100% greedy parity against `SmolLM2-135M-Instruct` and `Qwen2.5-0.5B-Instruct` (`rel_l2 <= 3.49e-6`).
- **Phase 6 — Apple Metal Compute Backend *(Portable Infrastructure Complete; Apple Silicon Verification Pending Mac mini M4)*:**
  - `mnemosyne-metal`: platform-safe interface (`MetalCapabilities`, `MetalStorageMode::{Shared,Private}`, `MetalAllocationGuard`, `MetalTransferStats`, strict `require_metal_device()` returning `UnsupportedDevice` with zero silent CPU fallback), 15 MSL 3.1 compute shaders (`shaders/mnemosyne_kernels.metal`), and `#[cfg(all(target_os = "macos", feature = "metal"))]` `objc2-metal` runtime (`MetalContext`, `MetalBuffer`, `MetalCommandBatch`).
- **Phase 7 — Native Low-Precision Storage, Weight Quantization, & GGUF *(Complete on Windows x86-64; ARM64 NEON Pending Mac mini M4)*:**
  - `mnemosyne-core` native packed `F16`/`BF16` storage; `mnemosyne-quant` (`Q8_0`, `Q4_0`, `Q6_K`, scalar + AVX2+FMA/F16C/`maddubs_epi16` + `cfg`-gated NEON); zero-`unsafe` single & split-shard GGUF v2/v3 parser (`gguf.rs`) with embedded tokenizer/chat-template reconstruction; interleaved Llama RoPE; `--dtype`, `--eval-ppl`, `--prefill-threads`/`--decode-threads`; verified up to `Qwen2.5-7B-Q4_0` (`4,220.43 MiB` weights) inside `--budget-mb 6144` on 16 GB RAM, plus `llama.cpp` `b13171` & HF CPU comparisons.
- **Phase 8 — FlashAttention-Style Tiled Online-Softmax Attention *(Complete on Windows x86-64; Metal runtime Pending M4)*:** Online-softmax `(B_r, B_c)` tiled attention (`O(B_r * B_c) = 8,192 B` scratch independent of `seq_len`), causal/GQA/mask/`past_len` parity vs PyTorch (`max_abs <= 1e-5`), Rayon + resolved-tier SIMD (`99.30 GFLOP/s`, `28.6x` speedup at `seq=2048`), `AttentionMode::TiledOnlineSoftmax` in `KvCache`, and `gqa_tiled_attention_f32` MSL kernel.
- **Phase 9A–9D — Advanced KV Cache & Policy Interfaces *(Complete on Windows x86-64)*:**
  - *9A Paged KV:* `BlockPool` + `SequenceBlockTable` (`MemoryLedger`-tracked physical blocks, `free_list` reuse, ref-counting, COW forks, direct paged online-softmax attention).
  - *9B Prefix Caching:* `PrefixCache` (128-bit cumulative hash + exact `Vec<i32>` token verification for 100% collision safety, block retention, invalidation).
  - *9C Quantized & KIVI 2-Bit KV:* `KvPrecision::{F32, F16, Bf16, Int8, Int4, Kivi2Bit}` (`per-channel K` over flushed 32-token groups + `per-token V` + FP32 residual tail, dynamic `try_grow`/`try_shrink_to` accounting, fused dequant online-softmax attention).
  - *9D SnapKV Context Compression:* `SnapKvLayerKvCache` with explicit `original_positions`, strictly monotonic `next_rope_position`, `layer_rope_position(layer_idx)` invariant, 1D max-pooled observation attention scoring, sink/window protection, opt-in & reversible policies.
  - *Milestone 4 Prep:* `MemoryPolicyAdvisor`, `StaticPolicyAdvisor`, `QualityConstraints` (opt-in guardrails preventing silent lossy activation), and `prefill_chunked`.
- **Phase 12 — Adaptive Memory Budgeting (Research Core):** Closed-loop budget controller reading `MemoryLedger` pressure and dynamically selecting KV precision, SnapKV budget, FlashAttention tile sizes, buffer reuse, and CPU vs Metal placement under fixed RAM ceilings.
- **Phase 13 — Compute Graph Optimization:** Static operator graph capture, dead-buffer liveness analysis, in-place elementwise & RMSNorm+Linear epilogue fusion.
- **Phase 14 — Speculative Decoding:** Draft-target verification loop, exact rejection sampling preserving target distribution, tree/linear acceptance rate telemetry.
- **Phase 15 — Continuous Batching & Scheduling:** Iteration-level scheduler, chunked prefill to cap peak memory spikes, preemption/swap policy under tight memory budgets.
- **Phase 16 — OpenAI-Compatible Streaming API:** `/v1/chat/completions` & `/v1/models` with SSE token streaming, cancellation, and per-request memory accounting.
- **Phase 17 — Inference Research & Profiling Studio:** Real-time roofline visualizer, per-layer memory breakdown (`Weights` vs `KvCache` vs `Activations`), KV eviction/precision heatmaps, and reproducible experiment runner.
