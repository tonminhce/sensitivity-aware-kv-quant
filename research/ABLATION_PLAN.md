# Ablation Plan — Project Mnemosyne

> **Status:** Planned ablation program, version 0.1 (2026-12-15). Some ablations are covered by the initial M4 evaluation; most require additional implementation (flags/instrumentation) and confirmatory runs.
> **Companions:** [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md), [`HYPOTHESES.md`](HYPOTHESES.md), [`RESULTS.md`](RESULTS.md).

## 1. Purpose and Rules

An ablation removes or changes one component/choice at a time to test whether it is responsible for an observed effect. Each ablation must specify: (a) the factor and levels, (b) variables held fixed, (c) metric(s), (d) repetitions, (e) expected outcomes under each hypothesis, and (f) what result would refute the design rationale. If a component fails its ablation, the component is removed or downgraded in the architecture; negative ablations are reported.

All ablations use the controls and artifact rules in EXPERIMENT_PROTOCOL.md. Where an ablation requires a runtime flag or instrumentation that does not yet exist, the table marks the implementation gap rather than pretending the run happened.

## 2. Ablation Matrix

| ID | Factor / component | Levels | What is held fixed | Primary metrics | Related hypothesis/experiment | Implementation status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A1 | Uniform KV precision | F32, F16, BF16, Int8, Int4, Kivi2Bit | Model, context, threads, attention, chunk, budget (unlimited for quality; matched ceilings for survival) | PPL/KL/NIAH, prefill/decode tok/s, KV B/tok, RSS | H2/H4; E2, E3 | Exists in CLI/bench |
| A2 | Asymmetric mixed precision | Int8 / Int4 / Int8KInt4V / Pyramid variants | Same as A1; matched nominal and matched byte budgets where possible | PPL/KL/NIAH, logit error decomposition | H2/H5; E4 | Exists for uniform forms; matched-byte grid needs setup |
| A3 | Layer allocation schedule | Uniform; edge protection (first/last); sensitivity-ranked schedules; edge-count sweep (1..k); interior precision sweep | Same average KV budget (iso-byte) or same nominal precision | PPL/KL/NIAH vs layer; rank stability across passages/models | H6; E4 | Fixed Pyramid exists; arbitrary sensitivity schedules require implementation |
| A4 | KV dequantization kernel | Scalar reference vs BlockedSafe vs AVX2+FMA+F16C vs NEON (on ARM) | Same cache config/data, context, threads | Exact parity, kernel time, end-to-end decode tok/s, effective bandwidth | H4; E1, E2 | Parity tests exist; kernel timing harness and force-kernel controls need work |
| A5 | Zero-loss adaptive actions | Toggle tiled-attention switch ON/OFF; chunk shrink ON/OFF; free-block reclaim ON/OFF; SnapKV tighten ON/OFF | Same budget/model/workload; other actions fixed | Completion, peak bytes, final precision, quality, latency | H1/H7; E5/E8 | Some actions exist; toggle flags not all exposed — planned |
| A6 | Opt-in lossy/eviction guardrails | allow_lossy_kv ON/OFF; allow_eviction ON/OFF; allow_extreme_quant ON/OFF; max_relative_ppl_delta OFF/unused vs future ON | Same scenario, other flags off | Explicit rejection vs silent lossy, completion, peak, final precision/quality | H1; E5 | Flags exist; `max_relative_ppl_delta` is an interface field not yet enforced — must implement before claiming |
| A7 | Controller thresholds/hysteresis | soft/high/critical watermarks; cooldown_tokens; check_interval_tokens; min/max chunk | Same model/scenario | Event count/types, final precision, quality at completed workload, latency, peak | H7; E8 | Config exists (`AdaptiveControllerConfig`); CLI exposes soft/high percent only; planned systematic sweep |
| A8 | Pressure metric | Total-budget fraction vs headroom-relative (**implemented**) vs forecast growth rate vs hybrid | Same budgets/models | Over-compression, completion, quality, event counts | H7; E8 | `PressureMetric::HeadroomRelative` implemented + unit-tested; measured in `research/RESULTS.md` §2.4. Growth-rate and hybrid variants still to implement |
| A9 | Activation/projection estimator calibration | Conservative heuristic vs measured-from-ledger forecast vs calibrated constants | Same scenarios | Over-compression, false alarms, budget violations, final precision | H7; E8 | Current estimator is a heuristic in controller; calibration planned |
| A10 | Context/model/GQA stress | Context 512/1024/2048/4096 (where feasible); model 0.5B/1.5B/7B; GQA ratios/head dims present | Same precision/schedule variants within each model; same threads | Throughput, memory, quality failure modes, overhead share | H2/H4/H5/H7; E2/E3/E4 | M4 covers a subset; 3B/0.5B/7B throughput and 3B quality not yet in M4 script |
| A11 | Trial/warm-up/repetition protocol | 1 repeat vs 3 vs 5; warm-up 0 vs 1; cold vs warm OS page cache | Same binary/model | Variance, median/p95, ranking changes | H10; E10 | Existing data has limited repeats; controlled study planned |
| A12 | Online adaptation vs static/oracle | Adaptive closed-loop vs static F32 vs static best-fit (oracle) vs static conservative | Same budget and workload | Quality vs peak vs latency, over-compression, event overhead | H8; E6 | Needs static oracle grid + event timing/transient instrumentation |
| A13 | Hardware path | x86-64 AVX2 vs ARM64 NEON vs Metal GPU (if implemented) | Same model/prompts/context, comparable thread settings | Kernel parity, throughput, peak memory, quality | H4; E7 | ARM64/Metal pending physical hardware and GPU runtime |
| A14 | Unified precision+eviction (future) | Quantization-only, eviction-only, SnapKV+quantization, joint allocation | Same total managed budget | Quality at matched bytes, latency, memory | H9; E9 | Not implemented — future work only |
| A15 | Quality constraint enforcement | No quality guard vs enforced `max_relative_ppl_delta` + `require_retrieval_safe` against an **offline per-model calibration** | Same budget/scenario | Explicit rejection vs silent lossy, completion, peak, final precision | H1/H7; E8 | **Implemented and measured** (`QualityCalibration`, `quality_refusal`, `RefuseQualityDegradation`; CLI `--quality-calibration` / `--require-retrieval-safe` / `--max-relative-ppl-delta`). See `research/RESULTS.md` §2.8-2.9. **Protocol amendment:** the plan specified an *online/low-cost proxy*; an **offline calibration** was implemented instead, because the measurements showed logit-fidelity proxies do not predict retrieval success (both 2-bit rungs fail retrieval while differing 2.3x in KL) |
| A16 | KV ladder ordering | Byte-ordered (`compression_rank`) vs quality-ordered (measured quality per byte) | Same budgets/models/pressure metric | Over-compression, final rung, quality of the selected rung, throughput | H7; E8 | **Implemented and measured** (`mnemosyne_engine::LadderOrdering`, CLI `--ladder-ordering`). See `research/RESULTS.md` §2.5-2.6 |
| A17 | **Which per-layer statistic identifies the sensitive layer** | Raw Key dynamic range (`k_scale_mean`); purest maximum (`k_scale_max`); 90th percentile of the per-channel maxima; **trimmed median** of the per-channel maxima; **RMS** of the Keys (no maximum); **outlier factor** (`max_abs / RMS`) | Model, passages, degraded precision, ground-truth definition (the paired per-passage KL ratio of degrading one layer) | Spearman rho against the measured per-layer sensitivity; **identification of the single most sensitive layer** | H11; E6 | **Implemented and measured** (`kv_channel_profile()` in `crates/mnemosyne-nn/src/kv/quantized.rs`, `percentile()` in `crates/mnemosyne-nn/src/kv/range.rs`; `benchmarks/run_m4_mechanism_test.py`; `research/analyze_mechanism_test.py`). See `research/RESULTS.md` §3.6.25. The separation is what makes the **magnitude** mechanism claim testable rather than correlational |
| A18 | **Task-level payoff of the predictor-derived schedule** | `predicted_topk`; **`predicted_bottomk` (inverted control)**; byte-matched `pyramid_edgesk`; `uniform_int8k4v`; `uniform_int8`; `uniform_int4` | Model, context length, needle depths, prompt construction, **measured** bytes per logical token | Needle retrieval pass rate; paired discordant counts; exact sign test | H11/H6; E3 | **Implemented and measured** (`benchmarks/run_m4_needle_payoff.py`, reusing the imported needle protocol; `research/analyze_needle_payoff.py`). See `research/RESULTS.md` §3.6.26. **The probe is saturated for the good arms**, so it separates good from bad but cannot rank them; powering it is next action 11 |
| A19 | **Robustness of the free statistic** | Prompt (8 heterogeneous texts); sequence length (227-2207 tokens); quantizer (`int8`, `int4`, `int8k4v`) | Model, statistic definition | Top-1 unanimity across prompts; minimum pairwise rank correlation; spread of the top layer statistic; quantizer invariance of the ordering | H11; E6 | **Implemented and measured** (`benchmarks/run_m4_predictor_robustness.py`; `research/analyze_predictor_robustness.py`). See `research/RESULTS.md` §3.6.23 |

## 3. Detailed Ablation Designs

### A1/A2 — KV precision and asymmetry (foundational)
**Question:** Which bytes are worth keeping, and does asymmetry beat uniform compression at equal bytes?
- Build pairs of configurations with actual managed bytes matched within ±2% (compute per-token bytes from `estimated_bytes_per_token_per_layer` plus metadata, then verify from the run’s JSON `kv_bytes_per_logical_token`). Do not compare by nominal bit-width alone.
- For quality, use at least three passages with per-passage PPL/logit divergence and one needle test; report per-passage effect sizes. For performance, use the E2 sweep at ctx=2048/4096 with repetitions.
- **What would refute the design:** if `Int8KInt4V`/Pyramid fail to improve quality over uniform at matched bytes, or if compressed formats fail to improve decode throughput at long context despite SIMD (H2/H4).
- **Iso-byte grid implemented (2026-12-15).** A new `KvPrecisionSchedule::Interleaved { even, odd }` assigns one precision to even-indexed layers and another to odd-indexed layers. On an **even-layer** model this makes the interleaved schedule cost exactly the mean of the two per-layer costs, which for `Int8` + `Int4` is **byte-identical** to uniform `Int8KInt4V`:

| Model | layers | uniform `int8` | uniform `int4` | uniform `int8k4v` | interleaved `int8`/`int4` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 24 | 6,528 B/token | 3,456 B/token | **4,992 B/token** | **4,992 B/token** |
| Qwen2.5-1.5B | 28 | 14,784 B/token | 7,616 B/token | **11,200 B/token** | **11,200 B/token** |

  The comparison this enables is the one H2 has been waiting for: **uniform `Int8KInt4V` (Int8 keys + Int4 values in every layer) versus interleaved `Int8`/`Int4` (full Int8 in half the layers, full Int4 in the other half) at identical managed bytes.** The two spread the same error budget in completely different ways — per-tensor within a layer versus per-layer within a model — so the result speaks directly to whether asymmetric *intra-layer* quantization is the right axis on small GQA models. A unit test asserts the byte identity for both model shapes.
- **Status: MEASURED (2026-12-15), on two model sizes.** See `research/RESULTS.md` §3.5. Artifact `benchmarks/baselines/m4_adaptive_memory_exp2a_exp2b_windows_x86_64.json` (commit `20928b8`, timestamp `2026-12-15T11:44:51.041267+00:00`), raw log `benchmarks/baselines/m4_isobyte_grid_2models_run.log`. The measured `kv_bytes_per_logical_token` confirms the pair is byte-identical at **4,992 B/token** on Qwen2.5-0.5B and **14,400 B/token** on Qwen2.5-3B.

  | Equal-byte pair | bytes | mean KL | worst rel. PPL | needle (1.5B) |
  | :--- | ---: | ---: | ---: | :--- |
  | 0.5B `int8k4v` (intra-layer asymmetry) | 4,992 | **0.028132** | **0.10149** | 4/4 |
  | 0.5B `interleaved_int8_int4` (inter-layer heterogeneity) | 4,992 | 0.170702 | 0.12439 | 4/4 |
  | 3B `int8k4v` | 14,400 | **0.006933** | **0.01613** | 4/4 |
  | 3B `interleaved_int8_int4` | 14,400 | 0.028491 | 0.18759 | 4/4 |

  **Outcome: the iso-byte comparison is now decisive, it refines H2, and it replicates.** Intra-layer asymmetry beats inter-layer heterogeneity by **6.07x** in mean KL at identical bytes on the 0.5B and by **4.11x** on the 3B (worst-passage relative perplexity: 1.23x and **11.63x**). Separately, inter-layer heterogeneity *does* beat uniform 4-bit at near-matched bytes (`pyramid_int8_4` 3,712 B/token, +7.4%, **1.87x** better mean KL than `int4` on the 0.5B; 10,304 B/token, +5.2%, **79.8x** better on the 3B, where uniform `int4` is catastrophic). **The axis of heterogeneity matters more than heterogeneity itself.** Retrieval does not separate the equal-byte pair (both 4/4), so a retrieval-only guardrail cannot detect the difference.

  The throughput side of H4 is **resolved** (`research/RESULTS.md` §4.3): decode throughput rises monotonically as the KV cache shrinks at ctx 4096 and not at all at ctx 2048, while prefill regresses at both.

### A3 — Layer/head/channel allocation
**Question:** Is the fixed edge-interior Pyramid schedule doing useful work, or would a different allocation be better?
- Levels: (i) uniform; (ii) fixed first/last edge with interior variant; (iii) edge count sweep; (iv) sensitivity-ranked schedule from a calibration set; (v) head-wise budget allocation (Ada-KV-like) if implemented.
- **Sensitivity estimation:** perturb one layer at a time to a lower precision and measure PPL/KL/needle change; report Spearman rank correlation of layer rankings across passages/models. This separates “sensitivity is real” from “our fixed schedule matches it”.
- **Byte matching:** compare at equal total managed KV bytes, not equal bit-width labels, since edge layers have different byte costs.
- **Status: MEASURED (2026-12-16), with a negative result for the fixed Pyramid and a negative result for the sensitivity-ranked alternative.** The sensitivity sweep and the byte-matched protection test were executed on `Qwen2.5-0.5B-Q4_0` (24 layers), 3 passages; full results in `research/RESULTS.md` §3.6. New code: `KvPrecisionSchedule::Single { layer, precision }` and `KvPrecisionSchedule::LayerList { list, len }` (`crates/mnemosyne-nn/src/kv/mod.rs`), with 2 new unit tests (17 total in `tests/phase12_adaptive_memory.rs`, all passing). Artifacts: `benchmarks/baselines/m4_layer_sensitivity_windows_x86_64.json`, `benchmarks/baselines/m4_layer_confirm_windows_x86_64.json`.

  | Byte-matched comparison | bytes | mean KL | mean PPL | verdict |
  | :--- | ---: | ---: | ---: | :--- |
  | `protect_L0` (Int8 on layer 0, Int4 elsewhere) | 3,584 | **0.551522** | **8.3859** | best |
  | `protect_L23` (Int8 on layer 23, Int4 elsewhere) | 3,584 | 1.159221 | 22.6139 | 2.10x worse KL |
  | `protect_L1` | 3,584 | 0.813234 | 14.1916 | |
  | `protect_L12` | 3,584 | 1.094324 | 18.8145 | |
  | `protect_L0_L2` | 3,712 | **0.213756** | **4.6866** | best two-layer |
  | `protect_L0_L23` (the Pyramid choice) | 3,712 | 0.517717 | 8.4390 | 2.42x worse KL |

  **Outcome: the fixed Pyramid schedule protects the wrong layer.** Layer 0 degraded to Int4 costs **10.5x** the all-`int8` baseline in mean KL (0.207951 vs 0.019842), while the **last layer costs below the baseline** (0.018884, i.e. nothing). Protecting layer 0 beats protecting layer 23 by **2.10x** in mean KL and **2.70x** in mean perplexity at an identical byte budget, winning in all three passages; protecting layers 0 and 2 beats the Pyramid choice of 0 and 23 by **2.42x** in KL and **1.80x** in perplexity at an identical budget, also winning in all three passages.

  **The sensitivity-ranked alternative was also tested and is a negative result.** At an identical 4992 B/token, a schedule built from the measured ranking gives mean KL 0.063833 against its inverted control's 0.969471 (**15.2x** - the ranking carries real information) but **reverses** when built from the second, at-chance-level sweep (0.818308 vs 0.178632), and never beats the uniform `int8k4v` intra-layer asymmetry (0.044605). The between-layer variance is no larger than the within-layer passage-to-passage variance, so the full ranking is not measurable at this sample size. **Head-wise allocation (level v) remains unimplemented.**

### A4 — Kernel/SIMD attribution
**Question:** Are any end-to-end throughput gains attributable to SIMD kernels rather than other changes?
- Run parity checks and isolated kernel timing for scalar/blocked/SIMD at representative lengths; if feasible, add a force-kernel flag to end-to-end runs and compare scalar vs SIMD with everything else fixed. Without this, end-to-end differences between M3 and M4 cannot be attributed solely to SIMD implementations.
- **Status:** parity tests exist; force-kernel/end-to-end ablation and standalone KV kernel benchmark pending.

### A5/A6 — Controller components and guardrails
**Question:** Which adaptive mechanisms are actually used, and do they help or over-trigger?
- Instrument events to count each action type; run with individual actions disabled (future flags) to measure their contribution. At minimum, compare adaptive lossless-only (no lossy actions) against adaptive lossy to isolate lossy compression, and examine event logs for the order/necessity of actions.
- Guardrail test: verify `allow_lossy_kv=false` never causes a lossy precision even when the workload cannot fit; verify explicit error is reported; test `allow_eviction=false` similarly. Verify the interface field `max_relative_ppl_delta` is not silently advertised as enforced—currently it is not used by the controller; implement or document as unimplemented.
- **Status:** guardrail tests exist in `tests/phase12_adaptive_memory.rs` and pass; component toggles/quality constraint enforcement pending.

### A7/A8/A9 — Pressure signal and watermarks
**Question:** When weights dominate the budget (e.g., 403.2 MiB weights in a 432 MiB ceiling), does total-budget fraction produce prematurely aggressive compression compared with headroom-relative control?
- Factor 1: pressure definition; factor 2: thresholds/cooldown/check interval; factor 3: activation forecast method. Fix workload and budget; record controlled comparisons.
- Define **over-compression** operationally: the controller’s final precision is lower than the highest-precision configuration that would have completed inside the same ceiling for the realized sequence (as determined by a post-hoc static grid). Report exact definition and grid.
- **Expected if H7 holds:** headroom-relative metrics retain higher precision and similar/equal quality with no increase in budget violations. **If H7 fails:** current thresholds may be fine for these regimes; report that.
- **Status:** **headroom-relative variant implemented and measured** (`mnemosyne_engine::PressureMetric::HeadroomRelative`, CLI `--pressure-metric headroom`, bench `--pressure-metric headroom`). Result: final rung `kivi2` -> `int8k4v`/`int4`/`int8`, events 6/5/6 -> 3/4/1, decode +44%/+27%/+1%, all runs compliant, reproduced twice. See `research/RESULTS.md` Section 2.4. Still to do: growth-rate and hybrid metrics, watermark/cooldown sweep under the new metric, and the quality half (evaluate the surviving precisions with the Exp 2 suite).

### A10 — Workload stress
**Question:** Do conclusions transfer across model size, context length, and GQA/head-dim configuration?
- Extend E2/E3 across Qwen2.5-0.5B/1.5B/3B/7B where feasible and across context lengths 512–4096; prioritize points where weights leave narrow headroom. Record runtime; do not run all combinations unplanned if they exceed available time.
- **Status:** M4 covers 0.5B/1.5B for quality and 1.5B for throughput, plus 0.5B/1.5B/7B survival; 3B and more context points are additional.

### A13 — Hardware
**Question:** Do memory savings translate into speed on ARM64/Metal, and is the controller behavior identical?
- Run the same protocol on Mac mini M4 after hardware access; report NEON kernel parity and Metal GPU runtime status. Do not include unmeasured ARM/Metal performance columns.
- **Status:** blocked/pending hardware.

### A14 — Joint precision–eviction (future)
**Question:** Does a unified precision/retention policy beat separate quantization vs eviction policies?
- Implement optional low-precision retention of evicted tokens (MiKV-like) or prefill-time bit allocation (RDKV-like) only after comparing against simpler baselines; start with a minimal factor: SnapKV eviction rate × KV precision, measuring quality at fixed total budget.
- **Status:** not implemented; not claimed.

### A15 — Quality constraint enforcement (implemented)
**Question:** Can the controller refuse to degrade quality rather than silently returning a model that cannot perform the task?
- Levels: (i) no quality guard (baseline); (ii) `max_relative_ppl_delta` only; (iii) `require_retrieval_safe` only; (iv) both.
- **Primary metric:** explicit rejection vs silent lossy degradation — does the run *fail loudly* instead of returning a retrieval-unsafe model?
- **Protocol amendment (2026-12-15):** the original design specified an *online/low-cost quality proxy* evaluated at runtime. It was replaced by an **offline per-model calibration** (`research/kv_quality_calibration.json`) because the measurements showed that logit-fidelity proxies do not predict retrieval success: `kivi2` and `int4` differ 2.3x in mean KL yet **both** fail every needle probe, so a perplexity proxy would have accepted both. The offline calibration also makes the guardrail compare against the **worst** measured passage rather than the mean, because the per-passage spread is large (uniform `int4`: +2.17 best, +11.49 worst).
- **Status:** implemented, unit-tested, and measured on real models (`research/RESULTS.md` §2.8-2.9). The 0.5B scenario completes with a retrieval-safe rung and **zero** transcodes; the 1.5B scenario now **fails explicitly** instead of silently returning a retrieval-unsafe `kivi2` cache; the 7B scenario is unchanged.

### A16 — KV ladder ordering (implemented)
**Question:** Does the order in which the controller walks its precision rungs determine whether it lands on a rung that is worse on every measured axis?
- Levels: byte-ordered (`compression_rank`, the historical order) vs quality-ordered (measured quality per byte).
- **Motivation (measured):** quality is **not monotone in compression ratio** — uniform `int4` (3,456 B/token) is 2.3x worse in mean KL than `kivi2` (2,688 B/token) while occupying *more* memory, so a byte-ordered ladder walks through the worst rung on its way to a better one.
- **Status:** implemented (`mnemosyne_engine::LadderOrdering`, CLI `--ladder-ordering compression|quality`) and measured (`research/RESULTS.md` §2.5-2.6). A byte-monotonic guard prevents the quality ordering from ever growing the KV footprint.

### A17/A18/A19 - The predictor: what identifies the sensitive layer, whether it matters, and whether it is stable

These three ablations exist because the predictor (H11) is the project's central scientific claim, and each of the three obvious questions about it needed a controlled answer of its own.

**A17 - which statistic identifies the sensitive layer.** The naive reading of the predictor is that the raw Key dynamic range works. It does, but the raw dynamic range *contains* the outlier channel, so "the maximum works and the maximum-over-RMS does not" does not by itself exclude the outlier explanation. A17 measures statistics **designed to separate the two**: the trimmed median of the per-channel maxima (magnitude with the outliers discarded) and the RMS of the Keys (magnitude with **no maximum in it at all**), against the pure maximum and the outlier factor. **Result: the outlier factor identifies the most sensitive layer in 0 of 4 models, while the RMS - which cannot see an outlier - still reaches +0.490 to +0.547.** The mechanism claim is therefore supported by a *separating* test. See `research/RESULTS.md` §3.6.25.

**A18 - whether the derived schedule matters on a task.** A lower logit divergence is a proxy, and the published negative-result preprint says explicitly that an offline probe *"did not identify the bit-width, so we would not set it without an end-to-end run"*. A18 runs the imported needle protocol over the same arms at **measured** byte budgets. **Result: at an identical byte budget the predicted schedule passes 3 of 3 on both models while the inverted control passes 1 of 6 pooled** (5 discordant depths, all favouring the predicted schedule; one-sided sign test p = 0.031, two-sided p = 0.062). The probe is **saturated for the good arms**, so it separates good from bad but cannot rank them. See `research/RESULTS.md` §3.6.26.

**A19 - whether the statistic is stable.** A statistic that moved with the prompt would make the predictor useless, because it would have to be re-measured per workload. A19 measures it over eight heterogeneous prompts, a tenfold sequence-length range and three quantizers. **Result: minimum pairwise rank correlation +0.872 across all four models, a top-layer spread of 0.25% of its own magnitude, invariance to the quantizer, and one negative finding - the exact top-1 layer is prompt-dependent on `SmolLM2`, whose sensitive layers form a near-tied cluster.** See `research/RESULTS.md` §3.6.23.

## 4. Statistical and Practical Design Notes

- **Sample size:** with 3 passages or 3 repeats, inferential tests have low power; report descriptive statistics and per-unit values. Treat confirmatory claims as requiring larger, prespecified samples where feasible (e.g., more passages, models, tasks).
- **Multiple comparisons:** if testing many configurations against one baseline, pre-designate primary contrasts; otherwise mark as exploratory and avoid claiming significance from selective comparisons.
- **Interaction effects:** precision × context length and model size × precision interactions are plausible. Use factorial designs where resources allow, or clearly state that only main effects were tested.
- **Rank stability:** for H6/H10, report rank correlations (e.g., Spearman) with confidence intervals where sample size permits; small sample sizes yield weak conclusions.
- **Workload selection:** do not choose only tasks where compression wins. Include retrieval/needle, technical prose PPL, and at least one task where aggressive compression is expected to fail.
- **Negative controls:** include a known-lossy configuration (e.g., Kivi2Bit or Int4) that should degrade on some task; if it does not, the evaluation may not be sensitive enough to detect effects.
- **Record every run**, including failures and timeouts; never overwrite previous baselines.

## 5. Prioritized Ablation Backlog

1. **A6 guardrail test + explicit rejection** (supports H1; already partially covered; extend repetitions).
2. **A1/A2 matched-byte quality grid** (supports H2/H5; high value, moderate cost).
3. **A7/A8 pressure-metric experiment + activation estimator calibration** (motivated by pilot; likely strongest novelty lead per NOVELTY_ANALYSIS).
4. **A12 static oracle comparison** (tests whether adaptive complexity pays off; can produce a negative result).
5. **A4 force-kernel/end-to-end SIMD attribution** (needed to interpret M4 throughput results causally).
6. **A3 sensitivity ranking** (tests fixed Pyramid rationale).
7. **A11 repetition/reporting analysis** (necessary for credible stats).
8. **A10 broader model/context sweep** (external validity).
9. **A13 ARM64/Metal** (blocked hardware; high value for portability claim).
10. **A14 joint precision+eviction** (future research direction; do not claim yet).
11. **A15 guardrail interaction matrix** — measure levels (ii)/(iii) separately to attribute the refusal behaviour, and produce a dedicated quality-refusal error type instead of surfacing it as an activation budget error.
12. **A16 per-model ladder calibration** — the current quality ordering is derived from two models on one host; re-derive it for additional models before treating it as a general rule.

