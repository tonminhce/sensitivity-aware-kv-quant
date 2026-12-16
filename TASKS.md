# Project Mnemosyne — Persistent Engineering Backlog (`TASKS.md`)

> Cross-machine continuity backlog enabling autonomous or interactive resumption on either **Work (Windows 11 x86-64, Intel Core i5-14600K)** or **Home (macOS ARM64, Apple Mac mini M4)**.
> Status values: `Pending` | `In Progress` | `Done`
> Verification values: `Pending` | `Verified (Windows x86-64)` | `Verified (macOS ARM64)` | `Verified (Both)`

---

## Phase 0 — Architecture & Workspace Foundation

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-001` | Workspace setup, lints (`unsafe_code = "deny"`), CI, & architecture docs | — | `Cargo.toml`, `rustfmt.toml`, `ARCHITECTURE.md`, `ROADMAP.md`, `AGENTS.md`, `GEMINI.md`, ADRs `0001–0004` pass fmt/clippy | `Done` | `Verified (Windows x86-64)` |
| `T-002` | Core metadata (`DType`, `Shape`, `Strides`, `Layout`, `Device`, `MnemosyneError`, `MemoryLedger`) | `T-001` | Checked shape/stride/overflow math, 16 GB budget tests (`phase0_invariants.rs`), & Phase 0 PyTorch oracle pass | `Done` | `Verified (Windows x86-64)` |
| `T-003` | CPU ISA probing (`mnemosyne-cpu`) & CLI (`info`, `self-check`) | `T-002` | Accurate runtime AVX2/FMA/NEON feature detection & passing CLI diagnostics | `Done` | `Verified (Windows x86-64)` |

## Phase 1 — Tensor Storage & Memory Runtime

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-101` | Safe RAII `CpuStorage` & `MemoryReservation` (`ADR 0005`) | `T-002` | `try_reserve_exact`, rollback on alloc fail, capacity tracking, automatic drop release | `Done` | `Verified (Windows x86-64)` |
| `T-102` | Immutable-storage `Tensor` & zero-copy views | `T-101` | `transpose`, `permute`, `narrow`, `slice`, `view`, `reshape`, `contiguous`, bounds checks | `Done` | `Verified (Windows x86-64)` |
| `T-103` | Phase 1 invariants, PyTorch parity, benchmarks, & `01-tensor-storage-and-arenas.md` | `T-102` | 12 memory invariants, 19 parity + 8 error cases, `proptest`, & `phase1_windows_x86_64.json` pass | `Done` | `Verified (Windows x86-64)` |

## Phase 2A — Scalar Tensor Operators

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-201` | Right-aligned `(0, 1) -> 0` `broadcast_shapes`, `LayoutOdometer`, `from_f32_writer`, & `I32` storage | `T-102` | Broadcast strides without expansion, zero-element safety, & mid-kernel reservation rollback pass | `Done` | `Verified (Windows x86-64)` |
| `T-202` | FP32 scalar kernels (`add`, `mul`, `silu`, `rmsnorm`, `softmax`, `embedding_lookup`, `rope`, `matmul`, `matvec`) | `T-201` | Safe `*_into` & `ops::*` match PyTorch `2.14.1` (39 parity + 18 error cases, non-finite & `proptest` suites) | `Done` | `Verified (Windows x86-64)` |
| `T-203` | Phase 2A benchmarks (`phase2a_scalar`), `ADR 0006`, `02-scalar-tensor-operators.md`, & toolchain pins | `T-202` | 66 release baseline rows recorded; `rustc 1.100.1` & `requirements.lock.txt` pinned; fmt/clippy/tests green | `Done` | `Verified (Windows x86-64)` |

## Phase 2B — Batched Matmul, Masking, Attention, & Composition

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-211` | Core `unsqueeze`, `squeeze`, & `cat` tensor ops | `T-201` | Zero-copy `unsqueeze`/`squeeze`, checked axis `cat` accounted in `MemoryLedger`, unit tests pass | `Done` | `Verified (Windows x86-64)` |
| `T-212` | Auxiliary scalar ops (`sub`, `div`, `scale`) & generalized rank >= 2 batched `matmul` | `T-202` | Broadcast batched `[..., M, K] x [..., K, N]` without copying transposed/broadcast weights; zero-size safe | `Done` | `Verified (Windows x86-64)` |
| `T-213` | Composition ops: `linear`, `causal_mask`, `repeat_kv`, & GQA `scaled_dot_product_attention` | `T-211`, `T-212` | Contiguous GQA `kv_head = q_head / n_rep`, no full `H_q`-expanded KV copy, causal masking & prefill/decode support | `Done` | `Verified (Windows x86-64)` |
| `T-214` | Phase 2B PyTorch oracle (`phase2b_oracle.py`), parity/property tests, & attention benchmarks | `T-213` | PyTorch parity (`F.scaled_dot_product_attention`, MHA/GQA, prefill/decode), causal invariance proptest, `phase2b_attention_windows_x86_64.json` | `Done` | `Verified (Windows x86-64)` |
| `T-215` | `ADR 0007` & `docs/learning/02b-batched-matmul-masking-and-attention.md` | `T-214` | Complete mathematical, memory, attention KV layout, GQA bandwidth, & trade-off curriculum guide | `Done` | `Verified (Windows x86-64)` |

## Phase 3A — Profiling, Cache-Blocked Matmul, Locality, & Workspaces

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-301` | Cache-blocked `matmul_blocked_into` (`MC/KC/NC` + `i,p,j` + transposed `4x4` micro-kernel) & 4-row `matvec_blocked_into` | `T-212` | 100% safe Rust; matches scalar `matmul`/`matvec` within `atol=1e-4, rtol=1e-4` across prime/odd/boundary sizes | `Done` | `Verified (Windows x86-64)` |
| `T-302` | Contiguous fast `rmsnorm`/`softmax` paths & `MemoryLedger`-tracked `ScratchWorkspace` | `T-213` | Eliminates per-step heap re-allocations in iterative scratch usage while tracking `MemoryCategory::Scratch` | `Done` | `Verified (Windows x86-64)` |
| `T-303` | Equivalence tests, `phase3a_blocked` benchmarks, `ADR 0008`, & `03a-profiling-cache-blocking-and-locality.md` | `T-301`, `T-302` | Measurable `matmul`/`matvec` speedup over scalar recorded in `phase3a_blocked_windows_x86_64.json` | `Done` | `Verified (Windows x86-64)` |

## Phase 3B — AVX2+FMA, ARM64 NEON, & Runtime Dispatch

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-311` | Isolated `x86_64` AVX2+FMA kernels (`simd_x86.rs`: `dot`, `matvec`, `matmul`, `rmsnorm`, `add`, `mul`) + `rayon` row parallelism | `T-301` | Narrow `#[allow(unsafe_code)]` with `// SAFETY:` comments; matches scalar within `docs/methodology.md` tolerances | `Done` | `Verified (Windows x86-64)` |
| `T-312` | Isolated `aarch64` NEON kernels (`simd_arm.rs`) compiled behind `target_arch = "aarch64"` | `T-301` | Clean code structure & `// SAFETY:` proofs; runtime verification flagged pending Home Mac mini M4 | `Done` | `Pending (macOS ARM64)` |
| `T-313` | Hardware-aware `KernelTier` / `ExecutionConfig` runtime dispatch & CLI tier/thread controls | `T-311`, `T-312` | Auto-selects `Avx2Fma` on x86-64 with safe fallback; `mnemosyne info` reports active dispatched tier | `Done` | `Verified (Windows x86-64)` |
| `T-314` | SIMD equivalence suite, multi-thread benchmarks (`phase3b_simd`), `ADR 0009`, & `03b-simd-avx2-neon-and-dispatch.md` | `T-313` | Zero parity regressions across Phase 0–2B + edge lengths; measured speedup recorded in `phase3b_simd_windows_x86_64.json` | `Done` | `Verified (Windows x86-64)` |

## Phase 4 — Explicit Transformer Architecture in Rust (`mnemosyne-nn`)

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-401` | `mnemosyne-nn` crate setup (`TransformerConfig` for `Llama` & `Qwen2`) & `KvCache` (`MemoryCategory::KvCache`) | `T-313` | Pre-allocated KV cache avoids per-token reallocation & tracks KV capacity cleanly in `MemoryLedger` | `Done` | `Verified (Windows x86-64)` |
| `T-402` | Explicit `Embedding`, `RmsNorm`, `Linear`, `SwiGluMlp`, `GroupedQueryAttention`, `DecoderLayer`, `TransformerModel`, & `ForwardTrace` | `T-213`, `T-401` | Tied embeddings share `Arc` storage (`0` duplicate bytes); prefill & single-token decode paths implemented | `Done` | `Verified (Windows x86-64)` |
| `T-403` | PyTorch tiny-model parity (`Llama` + `Qwen2`), KV-cache vs full-recompute check, tight-budget test, & CLI `verify-tiny` | `T-402` | Prefill & decode logits match PyTorch (`atol=5e-4, rtol=5e-4`, KL `< 1e-6`, 100% greedy token match) | `Done` | `Verified (Windows x86-64)` |
| `T-404` | `ADR 0010` & `docs/learning/04-transformer-architecture-and-kv-cache.md` | `T-403` | Complete architecture & KV-cache math/memory guide | `Done` | `Verified (Windows x86-64)` |

## Phase 5 — Real Model Loading, Tokenization, Generation, & CLI Inference

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-501` | `mnemosyne-models` crate: streaming `Safetensors` reader (`F32`/`BF16`/`F16`, single & sharded) | `T-402` | Zero-`unsafe` streaming reader charges weights directly to `MemoryLedger` (`MemoryCategory::Weights`) | `Done` | `Verified (Windows x86-64)` |
| `T-502` | Hugging Face `config.json` / weight mapper (`Llama` & `Qwen2`), & pure-Rust BPE `Tokenizer` integration | `T-501` | Loads HF directories cleanly, validates tensor shapes/missing keys, encodes/decodes UTF-8 tokens | `Done` | `Verified (Windows x86-64)` |
| `T-503` | Autoregressive generation loop (greedy + seeded top-k/top-p sampling, streaming callback, metrics) & CLI `run` / `inspect-model` | `T-502` | Live token streaming, TTFT/prefill/decode tok/s telemetry, `MemoryLedger` & tight-budget handling | `Done` | `Verified (Windows x86-64)` |
| `T-504` | CI-safe synthetic Phase 5 loading/tokenization/generation integration test (`tests/phase5_model_loading.rs`) | `T-503` | Exercises `BF16`/`F16`/`F32` `.safetensors` + `config.json` + minimal WordLevel/BPE tokenizer offline | `Done` | `Verified (Windows x86-64)` |
| `T-505` | Real pretrained model verification & benchmarks (`HuggingFaceTB/SmolLM2-135M-Instruct` vs pinned HF `transformers`) | `T-503` | Tokenizer, intermediate layer activations, logits, & 16-token greedy generation match HF; RSS & throughput recorded | `Done` | `Verified (Windows x86-64)` |
| `T-506` | `ADR 0011`, `05-model-loading-tokenization-and-generation.md`, final docs, & Phase 5 milestone verification | `T-504`, `T-505` | Full workspace fmt/clippy/tests/oracles pass; zero weights committed; ready for macOS ARM64 & Phase 6 | `Done` | `Verified (Windows x86-64)` |
| `T-601` | Audit Milestone 1, `minijinja` HF chat templates (`--chat`/`--system`), UTF-8 boundary flush, persistent `ScratchWorkspace`, `models.manifest.json`, & `Qwen2.5-0.5B` parity | `T-506` | `verify_models_manifest.py --check` passes; `SmolLM2-135M` & `Qwen2.5-0.5B` (`rel_l2 <= 3.49e-6`) match HF token-for-token | `Done` | `Verified (Windows x86-64)` |
| `T-602` | Modular `mnemosyne-metal` crate (`MetalCapabilities`, `MetalStorageMode`, `MetalAllocationGuard`, `MetalTransferStats`, 15 MSL 3.1 kernels, batched `MetalCommandBatch`) & CLI `info` status | `T-601` | Zero silent CPU fallback (`UnsupportedDevice` on Windows/Linux); macOS compile (`cargo check -p mnemosyne-metal --features metal`) & GPU parity on Apple Silicon | `Implemented` | `Portable Verified (Windows x86-64); GPU Runtime Pending (macOS ARM64)` |
| `T-701` | Native `F16`/`BF16` storage (`mnemosyne-core`) + `mnemosyne-quant` (`Q8_0`, `Q4_0`, `Q6_K`, scalar + AVX2+FMA/F16C + `cfg`-gated NEON) & `--dtype` CLI | `T-601` | No permanent full-weight FP32 expansion; `phase7_quantization` + `phase7_quant_oracle.py` pass across all weights & linear layers | `Done (x86-64)` | `Verified (Windows x86-64); NEON Pending (macOS ARM64)` |
| `T-702` | Zero-`unsafe` GGUF v2/v3 parser (`GgufArchive` single & split-shard), interleaved RoPE (`Llama`), embedded BPE/WordLevel tokenizer, & progressive multi-model validation | `T-701` | Loads `SmolLM2-360M`, `Qwen2.5-0.5B/1.5B/3B`, and split-shard `Qwen2.5-7B-Q4_0` (`4,220 MiB`) inside `--budget-mb 6144` on 16 GB RAM; PPL sweep passes | `Done` | `Verified (Windows x86-64)` |
| `T-703` | Per-phase `--prefill-threads` / `--decode-threads` tuning, hybrid-core sweep (`i5-14600K`), reproducible `llama.cpp` `b13171` & HF CPU comparisons | `T-702` | Baselines `m2_quant_quality`, `m2_adaptive_threads`, and `m2_engine_comparison` recorded cleanly with OS Peak RSS | `Done (Windows)` | `Verified (Windows x86-64); M4 Metal/MLX Pending (macOS ARM64)` |
| `T-704` | `ADR 0012`, `ADR 0013`, Learning Guides `06` & `07`, CI macOS Metal check, & Milestone 2 docs/DEVLOG | `T-602`, `T-703` | Full workspace `fmt`, `clippy -D warnings`, debug/release tests, and all Python oracles pass cleanly | `Done (Windows)` | `Verified (Windows x86-64)` |

## Milestone 3 — Quantized Performance, Benchmarks, Phase 8 Tiled Attention, & Phase 9 Advanced KV

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-710` | `ForwardProfile` stage breakdown, 64B `Q8ActBlock`, AVX2+F16C `Q6_K` / 4-row GEMV / `MR=4` L2 GEMM, `SLAB=32`, & `cfg` NEON `Q8ActBlock` kernels | `T-703` | Up to `99.5x` GEMM kernel speedup (`Q6_K M=64`); `7B-Q4_0` decode `6.94 tok/s`, prefill `18.54 tok/s`; zero regression on HF/quant/PPL oracles | `Done (x86-64)` | `Verified (Windows x86-64); NEON Pending (macOS ARM64)` |
| `T-711` | Dedicated `mnemosyne-bench` executable & fair `llama-bench` (`b13171`) comparison suite across `0.5B..7B` GGUFs | `T-710` | Matched `load -> pp -> tg` boundaries (`m3_engine_bench_windows_x86_64.json`) with OS Peak RSS & distributions | `Done (Windows)` | `Verified (Windows x86-64)` |
| `T-801` | IO-aware `(B_r, B_c)` tiled online-softmax attention (`tiled_attention.rs`), `AttentionMode::TiledOnlineSoftmax`, & Metal `gqa_tiled_attention_f32` shader | `T-313`, `T-401` | Sub-`1e-6` parity vs PyTorch (`phase8_tiled_attn_oracle.py`) & standard SDPA; strict constant `8 KiB` scratch; `28.6x` speedup at `seq=2048` | `Done (CPU)` | `Verified (Windows x86-64); Metal Pending (macOS ARM64)` |
| `T-901` | Phase 9A Paged KV (`BlockPool`, `SequenceBlockTable`, COW, reuse, budget rollback) & 9B Collision-Safe `PrefixCache` (128-bit hash + exact tokens) | `T-401` | `phase9_advanced_kv` passes exact parity, COW isolation, forced hash-collision rejection, & ledger cleanup | `Done` | `Verified (Windows x86-64)` |
| `T-902` | Phase 9C Quantized & `Kivi2Bit` KV (`F16`, `Bf16`, `Int8`, `Int4`, per-channel K + per-token V + residual tail, fused dequant attention) | `T-901` | Dynamic `try_grow`/`try_shrink_to` metadata/payload accounting, residual flush parity across `1..95`, zero `[S, D]` expansion | `Done` | `Verified (Windows x86-64)` |
| `T-903` | Phase 9D `SnapKvLayerKvCache` (explicit `original_positions`, monotonic `next_rope_position`, per-layer `layer_rope_position`, 1D max pool, reversible toggle) & `prefill_chunked` | `T-902` | Preserves true `RoPE` positions across eviction & chunked prefill; retains synthetic needle; opt-in & reversible | `Done` | `Verified (Windows x86-64)` |
| `T-904` | Milestone 4 Policy Interfaces (`MemoryPolicyAdvisor`, `StaticPolicyAdvisor`, `QualityConstraints`) & CLI/bench `--kv-mode`/`--kv-dtype`/`--attention`/`--prefill-chunk` | `T-903` | Strictly preserves lossless `F32` defaults when `allow_lossy_kv == false`; all Phase 9 integration tests pass in debug/release | `Done` | `Verified (Windows x86-64)` |
| `T-905` | Long-context scaling (`512..16384+`), 3-passage PPL & logit divergence (`--eval-prefix-len` / `--dump-logits`), & needle retrieval evaluation | `T-904` | Reproducible `m3_long_context_eval_windows_x86_64.json` recorded within 16 GB RAM budget | `Done` | `Verified (Windows x86-64)` |
| `T-906` | Milestone 3 ADRs (`0014–0016`), 8-dim Learning Guides (`07b`, `08`, `09`), docs, DEVLOG Session 9, & Mac mini M4 hardware closure | `T-905` | Final fmt/clippy/debug+release/oracle gates pass; Apple Silicon NEON & Metal execution pending physical Mac mini M4 | `Done (Windows)` | `Verified (Windows x86-64); ARM64/Metal Pending M4` |

## Milestone 4 — Phase 12 Closed-Loop Adaptive Memory Budgeting, Mixed-Precision KV, & SIMD KV Attention

| ID | Task | Deps | Acceptance Criteria | Impl Status | Verification Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `T-1201` | New `mnemosyne-engine` crate: `AdaptiveMemoryController` (`classify_pressure`, `plan_initial`, `evaluate_live`), `AdaptationAction`/`AdaptationEvent`, `AdaptiveSession` (`run_generation`/`run_token_loop`), & `AdaptiveRunReport` | `T-904` | Closed-loop planning + prefill/decode monitoring, cooldown hysteresis, strict `allow_lossy_kv`/`allow_eviction` guardrails, and chunk shrinking | `Done` | `Verified (Windows x86-64)` |
| `T-1202` | `KvPrecision::Int8KInt4V` (Int8 Keys + packed Int4 Values), `KvPrecisionSchedule::Pyramid` edge protection, `QuantizedLayerKvCache::transcode_to`, & `SnapKvLayerKvCache::tighten_budget` | `T-902`, `T-903` | Exact Int8-K/Int4-V representation parity, `O(head_dim)` live transcoding with reconciled `MemoryLedger`, RoPE preservation, & requirement that KIVI overhead is accounted honestly for short sequences | `Done` | `Verified (Windows x86-64)` |
| `T-1203` | SIMD quantized KV kernels: `dot_f32_{i8,f16,bf16,i4_packed,bf16}` & `axpy_f32_*` scalar references plus isolated AVX2+FMA/F16C and `cfg`-gated NEON dispatch | `T-311` | Edge lengths `0..128` match scalar references within tolerance (`phase12_adaptive_memory`); AVX2+FMA active on Windows | `Done (x86-64)` | `Verified (Windows x86-64); NEON Pending (macOS ARM64)` |
| `T-1204` | CLI/bench integration: `--adaptive`, `--allow-lossy-kv`, `--allow-eviction`, `--allow-extreme-quant`, `--kv-profile`, `--adaptive-soft-pct`/`--adaptive-high-pct`, & JSON `adaptive` telemetry | `T-1201`, `T-1202` | `mnemosyne`/`mnemosyne-bench` invoke adaptive sessions and report events, final precision, peak tracked bytes, and compliance | `Done` | `Verified (Windows x86-64)` |
| `T-1205` | Integration tests `tests/phase12_adaptive_memory.rs` + unit invariants for mixed KV, pyramid, transcoding, SIMD KV parity, and tight-budget survival | `T-1204` | 6 Phase 12 integration tests pass debug and release; workspace `fmt`/`clippy -D warnings`/tests green | `Done` | `Verified (Windows x86-64)` |
| `T-1206` | Real-model Milestone 4 evaluation: SIMD KV throughput, mixed/pyramid PPL+KL, needle retrieval, and fixed-budget survival (`0.5B`, `1.5B`, `7B`) recorded in `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json` | `T-1205` | Reproducible JSON baseline; static `F32` and lossless-only adaptive reject cleanly over budget while `--adaptive --allow-lossy-kv` survives inside the ceiling | `In Progress` | `Pending` |
| `T-1207` | ADR-0017, Learning Guide 10 (8 dimensions + measured Pareto tables), `ARCHITECTURE.md`/`ROADMAP.md`/`README.md`/DEVLOG Session 10, & Apple Silicon closure | `T-1206` | Final fmt/clippy/debug+release/oracle gates pass; ARM64 NEON/Metal hardware verification marked pending Mac mini M4 | `In Progress` | `Pending` |
| `T-1208` | **Research round 2026-12-16**: added the runtime-derived per-layer KV schedule (`--kv-profile auto`) and the `kv-stats` diagnostic; the predictor robustness study (§3.6.23); the task-level needle payoff experiment (§3.6.26); a **full-text** prior-art review that **withdrew** the project's own 7B novelty claim (§3.8); the mechanism-separation experiment (§3.6.25); and **three defect fixes** (a defective `percentile` helper, four defects plus a wrong break-even definition in the isolated-kernel benchmark, twelve missing commas in `references.bib`) each of which had reached a published conclusion | `T-1207` | All gates green (fmt, clippy pedantic, `cargo test --workspace`, 20/20 phase12, 12/12 mnemosyne-nn, `verify_results_consistency.py`, `check_references_bib.py`); every affected conclusion withdrawn or narrowed in place; the superseded kernel artifact retained under a `SUPERSEDED_` name |
