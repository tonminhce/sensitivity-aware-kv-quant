# ADR-0017: Closed-Loop Adaptive Memory Budgeting, Mixed-Precision `Int8KInt4V` + Pyramid KV, and SIMD KV Attention

- **Status:** Accepted (Windows x86-64 Verification in Progress; Apple Silicon ARM64/Metal Pending Mac mini M4)
- **Date:** 2026-12-14
- **Phase:** Phase 12 — Adaptive Memory Budgeting (Milestone 4 Research Core)

## Context

Empirical evaluation in Milestone 3 (`benchmarks/baselines/m3_long_context_eval_windows_x86_64.json`) established three structural facts on consumer 16 GB hardware:

1. **Quantized KV Speed Bottleneck:** On `Qwen2.5-1.5B-Q4_0` at `ctx=4096`, `F16` KV (`26.07 pp / 8.08 tg tok/s`) and `Int4` (`43.41 pp / 13.69 tg tok/s`) were slower than `F32` (`67.97 pp / 17.41 tg tok/s`) despite moving 2x–8x fewer DRAM bytes because `QuantizedLayerKvCache::sdpa` dequantized and accumulated elements one scalar at a time while `F32` used `dot_f32_with_tier` / `axpy_f32_with_tier` (`AVX2+FMA`).
2. **Key vs. Value Asymmetry (`Int8` vs. `Int4` / `Kivi2Bit`):** On small GQA models (`Qwen2.5-0.5B-Q4_0` and `1.5B-Q4_0` with `H_kv = 2`), `Int8` stayed near-lossless across multi-passage perplexity and achieved `100%` (`4/4`) passkey needle retrieval, whereas uniform `Int4` and uncalibrated `Kivi2Bit` suffered sharp perplexity jumps and `0/3` passkey failures at `ctx~512`. Key vectors drive exponential softmax logits $q \cdot k / \sqrt{d}$ (magnifying outlier errors nonlinearly), whereas Value vectors undergo a convex probability-weighted average $\sum_t P_t v_t$ (suppressing zero-mean quantization noise).
3. **Static vs. Closed-Loop Fixed-Budget Execution:** Milestone 3's `StaticPolicyAdvisor` only selected an initial configuration and could neither live-downgrade KV precision mid-generation nor dynamically shrink `prefill_chunk` or tighten `SnapKV` retention as context grew toward a hard `MemoryBudget` ceiling.

## Decision

We introduce Milestone 4 (Phase 12) across three coordinated layers:

1. **New Crate `mnemosyne-engine` (`controller.rs`, `session.rs`):**
   - Owns `AdaptiveMemoryController` (implementing `mnemosyne_nn::MemoryPolicyAdvisor` plus live closed-loop `evaluate_live`), `AdaptiveControllerConfig`, `PressureLevel::{Normal, Elevated, High, Critical}`, `AdaptationAction`, `AdaptationEvent`, `AdaptiveSession`, and `AdaptiveRunReport`.
   - Monitors `MemoryBudgetSnapshot` (`MemoryLedger` live occupancy + projected chunk/KV delta) before every prefill chunk and every `check_interval_tokens` (default `16`) during decode, applying cooldown hysteresis (`cooldown_tokens = 32`, bypassed on `Critical`).
   - Enforces **strict opt-in quality guardrails**:
     - `constraints.allow_lossy_kv == false` -> NEVER selects or transcodes to `F16`/`Bf16`/`Int8`/`Int8KInt4V`/`Int4`/`Kivi2Bit` (only shrinks prefill chunk, switches to tiled online-softmax attention, or reclaims free paged blocks; hits explicit `MemoryBudgetExceeded` if lossless KV genuinely overflows).
     - `constraints.allow_eviction == false` -> NEVER activates or tightens `SnapKV` eviction.
     - `cfg.allow_extreme_quant == false` -> avoids uncalibrated `Int4` / `Kivi2Bit` unless explicitly opted in or under unrecoverable critical pressure (`None` relative PPL limit).

2. **Mixed-Precision `Int8KInt4V`, `Pyramid` Schedule, & Live Layer-by-Layer Transcoding (`mnemosyne-nn/src/kv/`):**
   - `KvPrecision::Int8KInt4V` stores symmetric per-token per-head `Int8` Keys and packed symmetric per-token per-head `Int4` Values (`~4.9x` smaller than `F32` on `H_kv=2, D=64`), preserving accurate softmax scores while saving Value bandwidth and capacity.
   - `KvPrecisionSchedule::Pyramid { edge, interior }` protects sensitive Layer `0` and Layer `L - 1` at higher precision (e.g., `Int8`) while compressing interior layers (`Int8KInt4V`, `Int4`, or `Kivi2Bit`).
   - `QuantizedLayerKvCache::transcode_to` performs live layer-by-layer in-place compression using only `O(head_dim)` stack/head scratch (never materializing a full `[seq_len, head_dim]` FP32 matrix), bounding transient swap headroom to `O(1/L)` of the KV pool and keeping `MemoryReservation` strictly reconciled with `MemoryLedger`.
   - `SnapKvLayerKvCache::tighten_budget` lowers `max_cache_tokens` mid-run while strictly preserving `sink_tokens`, `window_size`, exact `original_positions`, and monotonic `next_rope_position`.

3. **SIMD Quantized KV Dot & Axpy Kernels (`mnemosyne-cpu`):**
   - Portable scalar references (`dot_f32_{i8,f16,bf16,i4_packed}_scalar`, `axpy_f32_{...}_scalar`) verified identically against isolated `x86_64` AVX2+FMA (+ runtime-checked F16C `_mm256_cvtph_ps` for `F16` and `_mm_unpacklo_epi8` sequential nibble unpack for `Int4`) and `aarch64` NEON (`cfg`-gated, pending physical Apple Silicon execution).
4. **Selectable Pressure Metric (`mnemosyne-engine::PressureMetric`):**
   - `TotalBudgetFraction` (default, original behaviour): `(live + projected) / hard_limit`.
   - `HeadroomRelative`: `((live - weights) + projected) / (hard_limit - weights)`, i.e. pressure against the bytes that KV cache, activations, and scratch can still compete for, with the fixed weight footprint excluded from both numerator and denominator.
   - **Rationale (measured):** on commodity hardware with `Q4_0` weights, fixed weights occupy 93-98% of a tight ceiling. The total-fraction metric is then pinned above the critical watermark from token 0, and every survival run descended to the most aggressive rung (`kivi2`) even where a uniform `Int8` KV cache fitted the headroom. Switching only the metric moved the final rung to `int8k4v` / `int4` / `int8`, cut the adaptation count from 6/5/6 to 3/4/1, raised decode throughput by 44%/27%/1%, and kept every run budget-compliant (reproduced twice; see `research/RESULTS.md` Section 2.4).
5. **Selectable Ladder Ordering (`mnemosyne-engine::LadderOrdering`):**
   - `CompressionRank` (default, original behaviour): rungs ordered by `KvPrecision::compression_rank`.
   - `QualityPerByte`: rungs ordered by measured quality per byte — `F32 -> F16 -> Int8 -> Int8KInt4V(Pyramid) -> Int8KInt4V(Uniform) -> Kivi2Bit(Uniform) -> Int4(Pyramid) -> Int4(Uniform)`.
   - **Rationale (measured):** quality is **not monotone in compression ratio**. On `Qwen2.5-0.5B-Q4_0` the mean KL ordering is `int8` 0.0158 < `int8k4v` 0.0281 < `kivi2` 0.4779 < `int4` 1.0984, while uniform `int4` occupies *more* bytes than `kivi2` (3,456 vs 2,688 B/token). A byte-ordered ladder therefore selects `int4` where `kivi2` would fit; the quality-ordered ladder selects `kivi2` instead, at an identical tracked peak and event count but ~20% lower prefill/decode throughput (the KIVI per-channel key path is more expensive per byte in the current CPU implementation).
   - **Measured limit of this ordering:** it is derived from logit divergence and perplexity only. On `Qwen2.5-1.5B-Q4_0` **both** 2-bit rungs fail exact needle retrieval (`kivi2` 0/4, `int4` 0/3), so reordering the ladder improves logit fidelity but does **not** restore retrieval at 2 bits on this small GQA model. `kivi2` additionally fails *fluently* (well-formed but wrong passkeys) whereas `int4` fails degenerately. The runtime therefore still lacks any mechanism to detect and refuse a configuration that is memory-compliant but retrieval-unsafe.
   - `evaluate_live` additionally refuses any ladder step whose estimated bytes-per-token exceed the current rung, so a quality-ordered ladder can never grow the KV footprint.
6. **Offline Quality Calibration and Explicit Refusal (`QualityCalibration`, `QualityConstraints::require_retrieval_safe`)**:
   - `QualityConstraints::max_relative_ppl_delta` was previously an **unused interface field**. It is now enforced, but only against **offline-measured, per-model** numbers supplied through `AdaptiveControllerConfig::quality_calibration`. With no calibration the constraint is documented as inactive rather than silently ignored.
   - `QualityCalibration` records, per KV precision: the mean relative PPL delta, the **worst-passage** relative PPL delta, and the exact needle-retrieval verdict. The guardrail compares against the **worst** passage, because the per-passage spread is large (measured: uniform `int4` is +2.17 on one passage and +11.49 on another).
   - `QualityConstraints::require_retrieval_safe` restricts selection to precisions that passed the exact needle probe. **Rationale (measured):** a perplexity-only guardrail is insufficient — on `Qwen2.5-1.5B-Q4_0` the `Kivi2Bit` rung scores mean KL 0.4779 (2.3x better than uniform `Int4`) yet fails every needle probe (0/4), exactly like `int4` (0/3). A perplexity-only check would accept a model that cannot retrieve.
   - **Explicit refusal instead of silent degradation:** `ExecutionPlanRecommendation::quality_refusal` and `AdaptationAction::RefuseQualityDegradation` signal that the budget cannot be met without violating the guardrails. The controller then stops compressing rather than selecting a rung it was told not to use. A precision absent from the calibration is rejected (an unmeasured rung cannot be shown to satisfy a constraint).
   - **Known limits:** the calibration is offline and model-specific; the runtime cannot cheaply measure the retrieval quality of its own KV cache. The guardrail makes an unsatisfiable budget **visible and refusable**, but it does not make it satisfiable.

## Literature Grounding

This architecture adapts established findings from public ML systems literature without claiming unverified novelty:
- **KIVI** (Liu et al., 2024) & **KVQuant** (Hooper et al., 2024) for Key/Value outlier asymmetry and channel-wise sensitivity motivating `Int8KInt4V`.
- **PyramidKV** (Cai et al., 2024) & **AdaKV** (Feng et al., 2024) for edge-vs-interior Transformer layer sensitivity motivating `KvPrecisionSchedule::Pyramid`.
- **SnapKV** (Li et al., 2024) & **StreamingLLM** (Xiao et al., 2023) for sink + observation-window protection during live budget tightening.
- **FlexLLMGen** (Sheng et al., 2023) & **vLLM** (Kwon et al., 2023) for memory-budgeted scheduling under hardware ceilings.

## Consequences & Known Scope Limitations

- Enables real GGUF models (`0.5B`, `1.5B`, `7B`) to complete execution inside tight `--budget-mb` ceilings where static `F32` KV triggers `MemoryBudgetExceeded`.
- **`MemoryLedger` vs. OS RSS:** `AdaptiveMemoryController` enforces managed `MemoryLedger` byte ceilings (`Weights`, `KvCache`, `Activations`, `Scratch`, `Other`), not total OS process Resident Set Size (`PeakWorkingSetSize`); OS RSS is measured externally in benchmark harnesses (`psapi`).
- **Platform Status:** Windows 11 x86-64 (`i5-14600K`) CPU kernels and closed-loop execution are verified cleanly; `aarch64` NEON paths and Metal GPU residency remain `Pending (macOS ARM64 / Mac mini M4)`.
- **A refusal is reported once per episode.** When the quality guardrail blocks every remaining rung, the controller emits `AdaptationAction::RefuseQualityDegradation` **once** and then reports "no action" at subsequent evaluation boundaries, rather than emitting an identical event at every boundary. A latch (`quality_refusal_reported`) is cleared whenever a transcode succeeds, so a later recurrence is reported again. Rationale: an operator wants one attributable event per episode, not hundreds; the guardrail itself stays in force throughout.
- **Throughput claims require a measurement protocol, not a single run.** The Milestone 4 protocol was upgraded after four executions of the same protocol produced ctx-2048 decode spreads of 47%, 24%, 15% and 3.6%. The current protocol uses **5 repetitions per variant** (warm-up 1), **64 generated tokens per repetition**, the raw per-repetition samples in the artifact, and a **system-wide host-load control** (`benchmarks/host_load.py`) sampled over every measurement window. The host-load value is a *control*, never a correction: no measured throughput is ever adjusted by it.
