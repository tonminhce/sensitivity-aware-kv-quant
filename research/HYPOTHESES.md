# Hypotheses — Budget-Constrained Adaptive LLM Inference

> **Status:** Working hypotheses for prospective testing. First written 2026-12-15 while the initial Milestone 4 evaluation was running, before complete results were inspected. Pilot observations and previously published results are explicitly labeled. Confirmatory runs must follow [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md); any threshold or metric changed after inspecting results is a post-hoc amendment and must be recorded as such.
> **Companions:** [`RESEARCH_QUESTIONS.md`](RESEARCH_QUESTIONS.md), [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md), [`RESULTS.md`](RESULTS.md).

## Conventions

- A **hypothesis** is a falsifiable statement about measurable behavior. Each hypothesis lists: motivation, operationalization, prediction, falsification criterion, controls/confounds, and current status.
- “Budget” refers to the `MemoryLedger` hard limit unless OS RSS is explicitly named. “Compliance” means the tracked peak never exceeds the ledger ceiling. OS peak working set is reported alongside as a separate measurement.
- “Lossy” means precision below F16/BF16 (i.e., Int8, Int8KInt4V, Int4, Kivi2Bit) or eviction; F16/BF16 are treated as *lossless* in the controller’s guardrail terminology because `QualityConstraints::allow_lossy_kv` gates `KvPrecision::is_lossy()` values, which excludes F16/BF16/F32. This naming is an engineering convention, not a claim that F16 is information-theoretically lossless; BFloat16/F16 can perturb logits relative to F32.
- Status tags: `Planned`, `Measured (exploratory)`, `Measured (confirmatory)`, `Supported`, `Not supported`, `Inconclusive`, `Blocked (hardware)`.

## H1 — Closed-Loop Controller Completes Tight-Budget Workloads Without Violations

**Statement.** For the three tested Q4_0 GGUF models (`Qwen2.5-0.5B-Instruct`, `Qwen2.5-1.5B-Instruct`, `Qwen2.5-7B-Instruct`) and the protocol budget scenarios in `EXPERIMENT_PROTOCOL.md` (432 MiB at ctx 4096; 1056 MiB at ctx 4096; 4288 MiB at ctx 1024), the adaptive lossy configuration (`--adaptive --allow-lossy-kv`) completes generation with `peak_tracked_bytes <= hard_limit_bytes` on every repetition, while the static F32 configuration and lossless-only adaptive configuration fail explicitly with `MemoryBudgetExceeded` rather than silently degrading.

- **Motivation:** The M4 controller is designed to trade off zero-loss mitigations (tiled attention, chunk shrinking, paged reclamation) and explicitly authorized lossy steps under a hard ledger ceiling. Prior KV-compression work generally optimizes a compression ratio rather than reporting hard-ceiling survival (see LITERATURE_REVIEW gaps).
- **Operationalization:** Run `mnemosyne-bench` with the exact protocol flags and budgets; record exit code, stdout/stderr, JSON metrics, adaptation events, peak tracked bytes, final KV precision, and OS peak RSS. Use ≥3 repetitions per configuration after a warm-up where feasible; process isolation and cold start should be documented.
- **Prediction:** Adaptive lossy completes 100% of protocol runs with zero tracked-budget violations and `budget_compliant == true`. Static F32 and lossless-only adaptive reject with explicit budget errors (or, if they unexpectedly succeed, their peak/quality must be recorded and the budget changed — a successful unnecessary rejection is not evidence of failure unless the controller should have fit).
- **Falsification:** Any adaptive lossy run that fails to complete, exceeds the hard limit, or requires a silent lossy downgrade when lossy authorization is false. Any lossless-only/static run that silently enables lossy KV/eviction instead of returning an explicit error.
- **Confounds:** background CPU load; model file mismatch; OS memory pressure from other processes; using `--budget-mb` where rounding of MiB vs MB matters (script states ceilings in MiB; document conversion); load-time allocation outside ledger; thread count.
- **Current evidence:** Single exploratory runs passed for all three models at the corrected budgets (see RESULTS.md). The original 1024 MiB / 4420 MiB budgets were rejected by pilot runs because actual Q4_0 payloads are 1011.16 MiB / 4220.43 MiB; budgets were amended to 1056 MiB / 4288 MiB with comments in the benchmark script. This budget amendment happened after observing pilot failures and must be reported as a protocol amendment, not hidden. Full repeated trials are pending.
- **Status:** Planned; exploratory runs measured, confirmatory repetitions pending.

## H2 — Asymmetric Mixed Precision and Pyramid Scheduling Improve Quality at Matched KV Bytes

**Statement.** At equal managed KV bytes (within ±2% after accounting for metadata), at least one heterogeneous schedule among `Int8KInt4V` / `Pyramid(Int8, Int8KInt4V)` / `Pyramid(Int8, Int4)` achieves lower perplexity or logit divergence than the best uniform precision on the majority of the tested model/passage pairs, without a material task-accuracy regression.

- **Motivation:** KIVI establishes key/value asymmetry; KVTuner and PyramidKV suggest layer-wise sensitivity; MiKV suggests importance-aware mixed precision [liu2024kivi, li2025kvtuner, cai2024pyramidkv, yang2024mikv]. Mnemosyne implements `Int8KInt4V` and a fixed edge-interior `Pyramid` schedule.
- **Operationalization:** Build an iso-byte grid with measured managed bytes per token; evaluate 3 passages for PPL/logit divergence and needle retrieval at 512/1024 tokens; compute paired differences per passage. Pre-specify primary metric (e.g., PPL delta) and ties.
- **Prediction:** Heterogeneous formats sit on or improve the iso-byte quality–memory frontier relative to uniform Int8/Int4, especially when Int4 value quantization is the dominant error.
- **Falsification:** If no heterogeneous schedule beats uniform baselines at matched bytes on the primary metric across the majority of pairs, or if the effect is consistently worse, H2 is not supported. A null/negative result is acceptable and should be reported.
- **Confounds:** comparing nominal bit-widths instead of actual bytes; activation quantization in weight pipelines interacts with KV error; different attention tiles can change quantized activation boundary steps; passages differ in difficulty; tiny model capacity.
- **Current evidence (the iso-byte grid was executed 2026-12-15, on two model sizes).** Artifact `benchmarks/baselines/m4_adaptive_memory_exp2a_exp2b_windows_x86_64.json` (commit `20928b8`, timestamp `2026-12-15T11:44:51.041267+00:00`), raw log `benchmarks/baselines/m4_isobyte_grid_2models_run.log`. The equal-byte partner was built with the new `KvPrecisionSchedule::Interleaved { even, odd }`: on an even-layer model, full Int8 on half the layers plus full Int4 on the other half costs **exactly** the same as uniform `Int8KInt4V`, and the measured `kv_bytes_per_logical_token` confirms **4,992 B/token (0.5B)** and **14,400 B/token (3B)** for both members of each pair (a unit test asserts the identity for the 0.5B and 1.5B shapes). Results (mean KL / worst relative PPL vs F32, over 3 passages):

| Variant | 0.5B B/tok | 0.5B mean KL | 0.5B worst rel. PPL | 3B B/tok | 3B mean KL | 3B worst rel. PPL | needle (1.5B) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `int4` | 3,456 | 1.098353 | 11.48620 | 9,792 | 7.558301 | 38,215.71 | 0/3 |
| `pyramid_int8_4` | 3,712 | 0.587703 | 1.28192 | 10,304 | 0.094676 | 0.25046 | not measured |
| `kivi2` | 4,659-5,210 | 0.477898 | 1.65440 | 13,453-15,119 | 0.278157 | 1.22708 | 0/4 |
| **`int8k4v`** | **4,992** | **0.028132** | **0.10149** | **14,400** | **0.006933** | **0.01613** | 4/4 |
| **`interleaved_int8_int4`** | **4,992** | **0.170702** | **0.12439** | **14,400** | **0.028491** | **0.18759** | 4/4 |
| `pyramid_int8_4v` | 5,120 | 0.024776 | 0.07174 | 14,656 | 0.005285 | 0.02581 | 4/4 |
| `int8` | 6,528 | 0.015800 | 0.05356 | 19,008 | 0.000937 | 0.01028 | 4/4 |
| `f16` | 12,288 | 0.001064 | 0.00603 | 36,864 | 0.000575 | 0.01891 | not measured |

  - **H2 is supported, but the axis of heterogeneity is the finding, and it replicates on two model sizes.** Heterogeneity *across layers* beats uniform 4-bit at near-matched bytes (0.5B: `pyramid_int8_4` +7.4% bytes, **1.87x** better mean KL; 3B: +5.2% bytes, **79.8x** better mean KL, because uniform `int4` is catastrophic on the 3B). But heterogeneity *across layers* **loses to intra-layer asymmetry** at *identical* bytes: `int8k4v` is **6.07x** better on mean KL on the 0.5B and **4.11x** better on the 3B (worst-passage relative PPL: 1.23x and **11.63x** better). **Spend the bytes on protecting the keys and compressing the values, not on making some layers cheap and others expensive.**
  - A second, smaller effect, also replicated: `pyramid_int8_4v` is **1.14x** (0.5B) and **1.31x** (3B) better in mean KL than `int8k4v` for only 2.6% and 1.8% more bytes, so *edge protection* is a better use of bytes than the uniform asymmetric rung.
  - **Retrieval does not discriminate** between the two equal-byte rungs (both 4/4), while `kivi2` fails 4/4 and `int4` fails 0/3. A retrieval-only constraint therefore cannot detect the difference between them; a fidelity floor is needed as well.
  - **Caveats:** the retrieval axis was measured only on the 1.5B; 3 passages; 4 needle probes; no repetitions; exactly one byte-identical pair per model; the two quality metrics disagree in places (on the 3B, `f16` has the best mean KL but a worse worst-passage relative PPL than `int8`). See `research/RESULTS.md` §3.5.
- **Status:** **Supported (exploratory) with a refinement** — the iso-byte grid now exists and the result refines the hypothesis to *intra-layer* asymmetry rather than layer heterogeneity.

## H3 — Layer-by-Layer Live Transcoding Has Bounded Transient Memory

**Statement.** For any transcode action from a populated quantized cache of $B_{\text{old}}$ tracked bytes to a new layer precision/state whose new per-layer bytes are $b_{\ell}^{\text{new}}$, the incremental tracked peak during transcoding is at most $\max_\ell b_\ell^{\text{new}}$ plus documented fixed overheads; the ledger-level peak of a run that includes transcoding does not exceed the ceiling when H1 holds.

- **Motivation:** A naive full-cache rebuild doubles KV memory transiently; `ManagedKvCache::downgrade_precision_schedule` transcodes layer by layer. Literature reviewed rarely reports transient peaks of live retuning.
- **Operationalization:** Instrument/inspect `MemoryLedger` peak, byte breakdowns, and adaptation events around each transcode; compare observed peak to the analytical bound from per-layer `byte_breakdown`/`projected_storage_bytes`. Use both unit tests and real-model runs.
- **Prediction:** Observed transient incremental peak is bounded by one layer’s new allocation (plus scratch and a documented constant), and the controller can transcode inside tight ceilings.
- **Falsification:** Any observed transient peak above the bound, or a successful transcode that leaves the ledger inconsistent (peak > limit, bytes not reconciled after drop), or repeated budget failures caused by the transient copy.
- **Confounds:** allocator capacity vs length (`Vec::reserve` may over-allocate); temporary scratch vectors; KIVI residual tail fixed overhead; underestimation by `projected_storage_bytes` for short sequences.
- **Current evidence:** Unit test `live_layer_by_layer_transcoding_preserves_rope_and_shrinks_ledger` verifies RoPE preservation and byte reduction for a realistic sequence; `transcode_propagates_budget_exceeded_under_tight_limit` verifies explicit error when the transient copy cannot be reserved. Real-model event logs record KV bytes before/after each transcode. A short-sequence KIVI unit test initially assumed Kivi2Bit would always shrink relative to Int8 at 6 tokens; it failed because the fixed KIVI residual/metadata overhead is 896 B vs Int8 480 B. The test was corrected to use 64 tokens with 32-token groups (KIVI 2560 B < Int8 4608 B), and the learning guide documents this caveat.
- **Status:** Unit-level support; real-model transient-bound analysis pending.

## H4 — SIMD Quantized KV Kernels Improve Long-Context Decode Throughput

**Statement.** On the tested Windows x86-64 AVX2+FMA+F16C host, at long context (≥2048 tokens) and matched generation settings, quantized KV caches using SIMD dot/axpy kernels achieve higher end-to-end decode throughput than the F32 KV baseline, while matching scalar reference outputs within documented tolerances.

- **Motivation:** Scalar dequantization made quantized KV slower than F32 in Milestone 3 despite fewer bytes; M4 adds vectorized kernels [see ADR-0017].
- **Operationalization:** Compare E1 throughput rows at ctx=2048/4096 with t=14 and fixed prefill chunk 256; separately verify parity of SIMD vs scalar kernels across lengths 0..128 and tiers; report median/p95 with repetitions; compare kernel effective bandwidth where measurement exists.
- **Prediction:** At least one compressed precision (e.g., Int8 or Int8KInt4V) exceeds F32 decode tok/s at long context; the advantage may be smaller or reversed for aggressive formats with heavier unpacking (e.g., Int4/Kivi2Bit) or short contexts.
- **Falsification:** On the tested host and context lengths, no compressed precision improves decode throughput over F32 after accounting for run variance; or SIMD parity tests fail.
- **Confounds:** CPU core migration/hybrid P/E cores, memory bandwidth contention, background processes, `Q8ActBlock` activation quantization interactions, generation length, OS page cache, thermal state.
- **Current evidence:** Measured with the protocol-compliant design (5 repetitions, 64 generated tokens per repetition, host-load control) on `Qwen2.5-1.5B-Q4_0`, t=14, Windows x86-64 AVX2+FMA+F16C. **Decode:** at ctx 4096 the throughput rises monotonically as the KV cache shrinks — Spearman rho = **-0.955**, 95% CI [-0.955, -0.342] over 7 variants — with `f32` 15.84 tok/s and `int4` 18.35 tok/s (+15.9%). At ctx 2048 there is **no** relationship (rho = -0.036, CI [-0.523, +0.595]). **Prefill** moves the other way at both contexts (rho = +0.739 at ctx 2048, +0.505 at ctx 4096). The hypothesis is therefore **supported at ctx 4096 and not supported at ctx 2048**, and the prediction's clause about "aggressive formats with heavier unpacking" was **not** borne out: `int4` (heaviest unpacking) was the *fastest*, while `int8` and `int8k4v` gave up roughly half the gain. See `research/RESULTS.md` §4.3.
- **Status:** **Supported at ctx 4096; not supported at ctx 2048** (exploratory, n=5 per variant, one host and one model). **The proposed mechanism was measured and then withdrawn**: the isolated kernel benchmark (`research/RESULTS.md` §4.5) shows compressed KV is never more than **1.70x** faster per element than F32, far short of the 4x/8x break-even, so the decode gain is **not** the attention kernel getting faster. The phenomenon stands; the mechanism is unresolved between allocator/page-fault pressure and KV-vs-weight cache interference. The earlier single-repetition protocol produced rankings that flipped across four executions, which is what forced the protocol upgrade; that history is retained in `RESULTS.md` §4.1-4.2. **The mechanism is now measured, not assumed** (`research/RESULTS.md` §4.4): a phase-separated stage profile shows the decode attention stage getting 15.3-30.7% cheaper per generated token at ctx 4096 (and only 1.7% cheaper at ctx 2048, where the dequantization overhead cancels the traffic saving), while the prefill attention stage gets 64.9-84.4% *more* expensive per prompt token at every context. The stage timings **predict the end-to-end decode throughput change to within 1.4 percentage points** for four of five variants at ctx 4096, from a separate execution from the throughput measurement.

## H5 — Value Quantization Dominates Int8KInt4V Error on Small Models

**Statement.** In `Int8KInt4V`, replacing Int4 values with higher precision (or comparing to uniform Int4) changes logit/PPL error more than changing key precision from Int8 to Int4; the error of `Int8KInt4V` is closer to uniform Int4 than to uniform Int8 on the tested small models and horizons.

- **Motivation:** KVTuner and KIVI report key sensitivity; value errors enter convexly. However, our synthetic test showed Int4 Value quantization drove the error magnitude, and earlier M3 evaluations showed severe degradation for Int4/Kivi2Bit on small GQA models. This hypothesis tests whether that pattern holds on real models/tasks.
- **Operationalization:** Analyze PPL/KL/NIAH metrics for Int8, Int4, Int8KInt4V, Pyramid schedules from M4 Exp 2; if needed, add a controlled swap of K precision while holding V fixed and vice versa.
- **Prediction:** `Int8KInt4V` error is bounded near the Int4-V error envelope and significantly below uniform Int4 where key error matters; per-channel K sensitivity varies by model/layer.
- **Falsification:** If Int4 Keys are not the dominant error for uniform Int4, or if `Int8KInt4V` has error much higher than Int4 at the same V precision, the simple “keys matter more” model is incomplete for these models. This would motivate outlier-aware/non-uniform approaches (KVQuant/Kitty style).
- **Confounds:** activation quantization error mixing, GQA head count/head_dim, short-context evaluation, passage difficulty, small model capacity.
- **Current evidence:** Synthetic tiny-model unit test measured Int8=0.0040, Int8KInt4V=0.0905, Pyramid(Int8,Int8KInt4V)=0.0148, Int4=0.0884 max logit error vs F32, supporting V-dominance in that setting. Exact representation tests verify mixed K dequantizes exactly like Int8 and mixed V exactly like Int4. Real-model M4 Exp 2 confirms the pattern on the **logit** metric (mean KL: int8 0.0158 < int8k4v 0.0281 << kivi2 0.4779 < int4 1.0984), **but the retrieval metric does not follow it**: on `Qwen2.5-1.5B-Q4_0` both `kivi2` (0/4) and `int4` (0/3) fail exact needle retrieval, so at 2 bits the asymmetric scheme buys logit fidelity without buying retrieval.
- **Status:** **Supported for the logit/perplexity metric; extended with a negative retrieval result** (`research/RESULTS.md` Section 2.7).

## H6 — Fixed Edge-Protected Pyramid Is Not Universally Optimal

**Statement.** Quantization sensitivity rankings across layers/heads/channels are not stable enough across models/tasks to make a fixed “first and last layers at higher precision” schedule universally near-optimal; a sensitivity-aware schedule (or a different fixed schedule) will offer better quality at matched bytes for at least some tested models.

- **Motivation:** KVTuner explicitly searches sensitivity-aware layer-wise pairs offline; PyramidKV allocates layer budgets based on pyramidal attention patterns. Mnemosyne’s Pyramid currently protects first/last layers only.
- **Operationalization:** Instrument per-layer precision perturbations (or use existing per-layer caches) to estimate sensitivity; compare fixed vs sensitivity-aware schedules at matched average bytes; test rank stability across 3 passages and 2 model sizes.
- **Prediction:** Fixed edge protection helps on some tasks but is not consistently optimal; sensitivity rankings vary by model size at least.
- **Falsification:** If fixed edge-interior schedules beat or tie sensitivity-aware schedules at matched bytes across models/tasks, the calibration burden of sensitivity-aware allocation is not justified for our setting.
- **Confounds:** noisy PPL estimates on short passages; calibration cost; only Qwen2.5 small models tested; precision ladder granularity.
- **Current evidence (the sweep was executed 2026-12-16).** Two new experiments, both on `Qwen2.5-0.5B-Q4_0` (24 layers), 3 passages. **(1) Per-layer sensitivity sweep** (`benchmarks/run_m4_layer_sensitivity.py`, artifact `benchmarks/baselines/m4_layer_sensitivity_windows_x86_64.json`): degrade exactly one layer at a time, using the new `KvPrecisionSchedule::Single { layer, precision }`. Layer 0 degraded to Int4 gives mean KL **0.207951** against an all-`int8` baseline of **0.019842** (**+10.5x**); the **last layer gives 0.018884, i.e. *below* the baseline**. A variance decomposition shows the between-layer variance (0.001637) is no larger than the within-layer passage-to-passage variance (0.001918), so **only layer 0 sits outside the 2-SD noise band (0.087594)**. **(2) Byte-matched protection test** (`benchmarks/run_m4_layer_confirm.py`, artifact `benchmarks/baselines/m4_layer_confirm_windows_x86_64.json`): at an identical **3584 B/token**, protecting layer 0 gives mean KL **0.551522** / PPL **8.3859**, while protecting layer 23 gives **1.159221** / **22.6139** — **2.10x better in KL, 2.70x better in PPL**, winning in all three passages. At an identical 3712 B/token, protecting layers 0 and 2 (**0.213756**, PPL 4.6866) beats the Pyramid choice of layers 0 and 23 (**0.517717**, PPL 8.4390) by **2.42x** in KL and **1.80x** in PPL. **(3) The ranking is not usable directly:** building schedules from the measured ranking at an identical 4992 B/token gives `measured_top12` 0.063833 vs the inverted control `measured_bottom12` 0.969471 (**15.2x**, so the ranking carries real information), but re-deriving them from the second, at-chance-level sweep *reverses* the result (0.818308 vs 0.178632), and the best measured ranking still loses to the uniform `int8k4v` intra-layer asymmetry (0.044605).
- **Status:** **Supported, with a precise negative scope, and replicated on two model sizes.** The fixed edge-protection schedule is **not** optimal: it protects the wrong layer. Layer sensitivity across depth is real but concentrated in layer 0, and the last layer is not measurably sensitive. However, the full per-layer ranking is not measurable with three passages, and even a correctly-measured ranking does not beat intra-layer key/value asymmetry at equal bytes. See `research/RESULTS.md` §3.6.
- **Replication (2026-12-16, second model size).** The confirmation experiment was re-run on `Qwen2.5-1.5B-Q4_0` (28 layers), artifact `benchmarks/baselines/m4_layer_confirm_1.5b_windows_x86_64.json`. **The effect replicates and grows.** At an identical **7872 B/token**, protecting layer 0 gives mean KL **0.169771** / PPL **2.9683**, while protecting the last layer gives **4.315770** / **217.1798** - **25.4x better in KL and 73.2x better in PPL**. On the 1.5B, protecting any layer other than layer 0 is **no better than uniform Int4** (4.315770 vs 4.279462); only the layer-0 arm recovers anything. Degrading only layer 0 to Int4 costs **+1130x** the baseline on the 1.5B (4.476647 vs 0.003961), against **-4.8%** for the last layer on the 0.5B. The 0.5B confirmation run reproduced every number exactly on a second execution.

## H7 — Weight-Dominated Budgets Need Headroom-Relative Pressure Signals

**Statement.** When fixed weights already consume a large fraction of the hard budget, pressure computed as `(live + projected) / total_budget` against fixed watermarks (0.70/0.82/0.90) causes earlier/more aggressive lossy compression than necessary relative to a headroom-relative or growth-rate-based signal, without improving budget compliance, and increases quality loss.

> **Refinement after measurement (2026-12-15).** The headroom-relative signal fixes the over-compression, but the *quality* half of this hypothesis does not follow automatically: because the ladder is byte-ordered and quality is not monotone in bytes, the headroom signal can select a Pareto-dominated rung (`int4`) where a better one (`kivi2`) also fits. A second, separable mechanism — a **quality-ordered ladder** — is therefore required. See `research/RESULTS.md` Sections 2.4-2.6.

- **Motivation:** Pilot observation: 0.5B Q4_0 weights alone were 403.2 MiB of a 432 MiB ceiling; the controller entered Critical at the first boundary even when only a small fraction of headroom was projected to be used. Similar early pressure appears for 1.5B/7B tight budgets. Fraction-of-total watermarks are also tied to the intuition of large GPU memory pools where weights are a smaller fraction.
- **Operationalization:** Implement alternative pressure metrics (free-headroom relative to forecast remaining-context growth; marginal utilization of available headroom; rate of budget consumption), compare over the same survival scenarios and context lengths at matched ceilings; measure final precision, PPL/KL/needle, adaptation events, completion, and peak bytes.
- **Prediction:** Headroom-relative signals retain higher precision (less over-compression) for longer and produce equal quality or better with the same 100% compliance rate in weight-dominated regimes; they may be indifferent when weights are a small fraction of budget.
- **Falsification:** If headroom-relative signals do not reduce over-compression or cause more violations/failures, the current watermarks are acceptable for the tested regimes.
- **Confounds:** forecast errors for remaining-context KV bytes; activation estimate inaccuracies; quality metrics on tight budgets; arbitrary thresholds.
- **Current evidence:** Pilot runs for 0.5B (ctx p=256, 432 MiB), 1.5B (1056 MiB) and 7B (4288 MiB) all ended in `Kivi2Bit` although a uniform `Int8` KV cache would have fitted the headroom in two of the three. **Ablation A8 then implemented the headroom-relative metric and re-ran the survival experiment with everything else fixed:** the final rung moved to `int8k4v` (0.5B), `int4` (1.5B) and `int8` (7B), the adaptation count fell from 6/5/6 to 3/4/1, decode throughput rose 44%/27%/1%, and every run stayed budget-compliant. The result reproduced across two independent executions of the ablation. The *quality* half of H7 (does the retained higher precision actually preserve output quality under the ceiling?) is still unmeasured because the survival runs report throughput, not PPL/KL. See `research/RESULTS.md` Section 2.4.
- **Status:** **Supported (exploratory)** for the pressure/compliance/throughput half; quality half pending.

## H8 — Static Oracle Configuration Can Match Adaptive Control in Known Workloads

**Statement.** When context length and budget are known in advance, a static configuration chosen by offline grid search can match the adaptive controller’s peak managed memory and quality with lower latency (no transcoding/shrink events) in at least some tested regimes; the adaptive controller’s advantage appears when workloads deviate from the static assumptions or hard ceilings force dynamic trade-offs.

- **Motivation:** KVTuner uses offline-searched configurations; RDKV performs post-prefill allocation once. Online control adds events, transcode cost, and potential over-compression. A rigorous evaluation must include a strong static baseline, not just static F32.
- **Operationalization:** For each model/context/budget, enumerate static precision/schedule/chunk configurations that complete under the ceiling; pick the best-quality configuration and the lowest-peak configuration; compare with adaptive lossy on quality, peak bytes, TTFT, decode tok/s, and total run time with repetitions.
- **Prediction:** Static oracle wins on latency; adaptive wins or ties on unknown/mid-run-changing workloads; in some known-workload regimes, adaptive’s conservative heuristics over-compress and lose on quality.
- **Falsification:** If adaptive matches static oracle quality, peak, and latency across all tested known workloads without over-compression, the distinction is negligible for those regimes; if static oracle is never feasible or always worse even with known workloads, the hypothesis is falsified in the other direction.
- **Confounds:** grid coverage and cost; adaptive watermarks; hardware variance; definition of “static oracle” using knowledge of future tokens/context (unfair advantage) must be clearly scoped.
- **Measurement design fixed before the runs (2026-12-15):** the static grid is `f32`, `f16`, `int8`, `int8k4v` (uniform and pyramid), `int4`, `kivi2`, each run **without** adaptive control at the scenario's hard ceiling. Two oracles are defined: the **quality oracle** (lowest measured mean KL among survivors, using the Exp 2A measurement) and the **memory oracle** (smallest tracked peak among survivors). The **quality axis and the retrieval axis are reported separately**, because the Exp 2B measurement shows they do not agree (both 2-bit rungs fail retrieval while differing 2.3x in KL). **Throughput is not used to pick or judge the oracle**, because Section 4.1 of `RESULTS.md` shows the throughput ordering is not resolvable at this sample size; the comparison is restricted to *which rung is selected* and *whether the run completes*.
- **Current evidence (measured 2026-12-15).** Two measurements. **(a) The static grid** (`benchmarks/run_m4_static_oracle.py`): at 0.5B/432 MiB the quality oracle is `int8` (mean KL 0.0158, needle 4/4) and the memory oracle is `int4`; at 1.5B/1056 MiB the only static survivors are `int4` and `kivi2`. **(b) The minimum-viable-budget probe** (`benchmarks/run_m4_budget_probe.py`): the adaptive controller's floor equals the best static floor in **both** scenarios (432 MiB and 1056 MiB). On quality the static oracle is **better** at 0.5B (static `int8` mean KL 0.0158 vs the adaptive controller's best 0.0281 on `int8k4v`) and **equal** at 1.5B (both end on `kivi2`, mean KL 0.4779). The mechanism is measured, not guessed: the adaptive run's *initial* plan (`int8k4v:pyramid-int8-4v`) cannot survive at 1056 MiB at all; the run survives by transcoding to `kivi2` mid-prompt, releasing ~13 MB of KV bytes, ending 0.27% under the ceiling. The static `kivi2` plan reaches the same state in advance. See `research/RESULTS.md` §2.11.
- **Status:** **Supported.** The prediction's *over-compression* clause is confirmed (0.5B: the adaptive controller ends on a strictly worse rung at the same budget, with the same retrieval result and worse KL). The prediction's *survival* clause is **not** confirmed — the closed loop bought no survival that the static oracle could not buy. Note the scope limit: the baseline here is an **oracle** static plan given the model, context, budget and workload up front, with a full prefill-chunk sweep; against a realistic static baseline on *varying* workloads the closed loop may still win, and that comparison has not been run.

## H9 — Joint Precision–Eviction Allocation Beats Separate Policies (Future)

**Statement.** A policy that jointly chooses per-layer/per-head precision and token retention under one memory budget can achieve a better quality–memory frontier than using only quantization or only eviction.

- **Motivation:** MiKV and RDKV motivate joint allocation [yang2024mikv, zhang2026rdkv]; Mnemosyne currently implements them as separate modes.
- **Falsification:** Joint policy fails to improve over the better single-mode policy at matched bytes on the primary quality metric.
- **Current evidence:** Not implemented/tested.
- **Status:** Planned (future work; not claimed as a contribution).

## H10 — Reporting Both Managed Ledger and OS RSS Changes Conclusions

**Statement.** Rank order or relative memory conclusions can differ when reports use managed ledger bytes versus OS peak working set, and when using single runs versus repeated-trial statistics.

- **Motivation:** `MemoryLedger` tracks managed buffers, not allocator metadata/stack/OS overhead; prior sessions observed RSS differences due to load-time behavior and allocator effects. Many papers report only one metric.
- **Operationalization:** For existing runs and additional repeats, record both metrics; compare method rankings and variance; report coefficient of variation and worst-case values.
- **Falsification:** If rankings and conclusions are invariant across metrics and repetition statistics, a simpler reporting convention suffices for this benchmark.
- **Current evidence:** Partial: existing bench JSONs include both managed peak and OS peak RSS; formal cross-metric rank analysis pending.
- **Status:** Planned (meta-analysis).

## What Would Make a Hypothesis Uninteresting or Invalid

- Testing only on a single prompt/trial and reporting significance without variance.
- Comparing quantized KV to F32 at different activation quantization or thread settings without disclosure.
- Changing budgets/thresholds after seeing results without recording an amendment (as happened with the initial 1024/4420 MiB survival budgets; documented above).
- Treating an implementation feature (e.g., Rust, SIMD) as a scientific finding without controlled measurements.
- Selecting only the prompts/models where the method wins.

## Hypothesis–Experiment Matrix

| Hypothesis | Primary experiment IDs | Required repetitions | Current status |
| :--- | :--- | :--- | :--- |
| H1 | E3, E5 | ≥3 per config | Exploratory single runs passed; confirmatory pending |
| H2 | E2, E4 | ≥3 per variant/passage where feasible | Partial metrics; matched-byte grid pending |
| H3 | E6 + unit tests | ≥3 per model run; deterministic unit tests | Unit-level support; real-model analysis pending |
| H4 | E1, E2, E7 | ≥3 per ctx/config | Provisional M4 Exp 1 rows; pending completion |
| H5 | E4 | ≥3 passages; model-size sweep | Synthetic exploratory support |
| H6 | E4 | Sensitivity calibration + repeated passages | **Measured — supported with a negative scope** (see below) |
| H7 | E8 | ≥3 per config | Supported (exploratory) via ablation A8; quality half pending |
| H8 | E6 | ≥3 per config | Planned |
| H9 | E9 | ≥3 per config | Not implemented |
| H10 | E10 | Meta-analysis of existing/new data | Planned |

