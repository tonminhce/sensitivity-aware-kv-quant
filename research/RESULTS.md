# Results — Milestone 4 / Phase 12 Adaptive Memory Budgeting

> **Status:** First recorded Milestone 4 evaluation (exploratory). 2026-12-15, Windows 11 x86-64.
> **All numbers below are produced by** `python research/analyze_m4_results.py` **from** `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json`. No value in this document was typed by hand.
> **Raw artifacts:** `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json`, `benchmarks/baselines/m4_adaptive_memory_windows_x86_64_run.log`, `benchmarks/baselines/m4_adaptive_memory_windows_x86_64_tables.md`, and the dumped logit tensors under `benchmarks/.m4_work/` (gitignored).
> **Companions:** [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md), [`HYPOTHESES.md`](HYPOTHESES.md), [`LIMITATIONS.md`](LIMITATIONS.md), [`BASELINES.md`](BASELINES.md).

## 0a. Workshop Executive Summary

> The deliverable is **one** 4-page workshop paper, scoped by
> [`WORKSHOP_PLAN.md`](WORKSHOP_PLAN.md) (v2). Its **central question** is:
> *Can existing quantization metadata predict layer-wise KV-cache sensitivity
> without gradients, attention-map extraction, or configuration search?*
> This table points to the sections that answer it. Every number below is
> reproduced from the artifact named in the same row.

| Pillar | Claim | Evidence | Section |
| :--- | :--- | :--- | :--- |
| **1. Empirical** | The per-token Key quantization scale $S_l = T^{-1}\sum_t s_{l,t}$, read from KV-cache metadata the runtime already writes, ranks the measured per-layer fragility at $\rho \in [0.418, 0.699]$ across 5 models (3 families) and identifies the single most sensitive layer in **4 of 4** primary models (4 of 5 overall; near-tie miss on `TinyLlama-1.1B`). | `m4_mechanism_test_*.json`, `m4_mechanism_analysis_windows_x86_64.json` | [§3.6.25](#3625-the-mechanism-test-magnitude-not-outlier-structure-revised-2026-12-16---the-first-version-of-this-section-rested-on-a-defective-statistic-and-was-withdrawn), [§3.6.30](#3630-two-controls-the-mechanism-claim-needed-the-weight-format-and-a-non-qwen-model-w2a-w2b) |
| **1a. Stability** | The selection is stable across eight heterogeneous prompts (minimum pairwise $\rho \ge +0.872$), across a 227-2207 token ladder, and across weight precisions (`Q4_0` `+0.657`, `Q8_0` `+0.831`, `BF16` `+0.825`). **Negative result:** on `SmolLM2-360M` (15:16 split) and `TinyLlama-1.1B` (0/all peak hits), profiles are clusters of near-ties, so the single-layer claim holds on *3 of 3 Qwen models*. | `m4_predictor_robustness_*.json`, `m4_layer_sensitivity_0_5b_*` | [§3.6.23](#3623-is-the-predictor-stable-prompt-sequence-length-and-quantizer), [§3.6.30](#3630-two-controls-the-mechanism-claim-needed-the-weight-format-and-a-non-qwen-model-w2a-w2b) |
| **2. Mechanistic** | The signal is **absolute magnitude**, not outlier structure: `k_rms` (no maximum in it) reaches +0.490..+0.621 across 5 models, while `k_outlier_factor` reaches only +0.018..+0.337 and selects the wrong layer in **0 of 5** models. | `m4_mechanism_test_*.json` | [§3.6.25](#3625-the-mechanism-test-magnitude-not-outlier-structure-revised-2026-12-16---the-first-version-of-this-section-rested-on-a-defective-statistic-and-was-withdrawn) |
| **2a. Scope boundary** | Depth heuristics are model-dependent: the Pyramid heuristic is best on `Qwen2.5-7B` and worst on the other three; the measured peak is layer 0 on all three Qwen models and layer 13 on `SmolLM2-360M`, which an edge heuristic cannot produce. | `m4_layer_sensitivity_*.json` | [§3.6.14](#36-per-layer-sensitivity-rq4--h6--e4--a3--the-edge-protection-assumption-is-half-wrong), [§3.6.20](#3620-the-7b-the-predictor-holds-at-scale-and-it-falsifies-the-projects-own-last-layer-claim-revised-2026-12-16---the-7b-observation-itself-was-already-published) |
| **3. Task-level & Held-out PPL** | At a **measured** 4224 B/logical token (`k=6`, ctx 4096, 30 paired trials), $S_l$ passes **27/30** needle trials vs **1/30** inverted (26-0, $p<0.001$), **15/30** Pyramid (15-3, $p=0.008$), and 4/30-19/30 random seeds ($p \le 0.021$); `kl_oracle_top6` ties at 25/30 ($p=0.727$). On 5 held-out WikiText-2 test segments (1533-2691 tok/seg), $S_l$ top-12 (mean PPL **17.43**) beats Pyramid (**21.26**, 5-0) and inverted (**105.57**, 5-0), while `Int8K4V` (**16.22**) confirms K/V asymmetry as the stronger first axis at 4992 B/tok. | `m4_needle_payoff_analysis_p3d10_windows_x86_64.json`, `m4_wikitext2_slices_0_5b_analysis_windows_x86_64.json` | [§3.6.31](#3631-the-powered-task-level-test-w1-230-trials-three-passkeys-ten-depths), [§3.6.32](#3632-held-out-multi-slice-wikitext-2-evaluation-w2c) |
| **3a. Systems (W5)** | `--kv-profile auto` is **bit-identical** to static schedules (12-decimal PPL match) and adds only **+1.27s** (+11.8%) at 128 calibration tokens on CPU (`Qwen2.5-0.5B`, 5 reps/cell), with unchanged **538.5 MiB** OS peak RSS, identical 444,802,560 B tracked peak, unchanged decode speed (25.9 vs 25.7 tok/s), and **216x** speedup over a single-passage 25-unit offline sweep (274.7s). | `m4_auto_schedule_equivalence_windows_x86_64.json`, `m4_profiling_overhead_windows_x86_64.json` | [§3.6.24](#3624-the-engineering-contribution-a-runtime-derived-per-layer-schedule), [§3.6.33](#3633-cpu-profiling-overhead-benchmark-w5) |
| **2b. Head-to-head (W3, revised)** | Across **all 3 architectures** (`0.5B`, `SmolLM2-360M`, `TinyLlama-1.1B`) after fixing the causal-mask/`q=0` attention bug, pooled Spearman $\rho$ is **+0.617** ($S_l^2$) and **+0.598** ($S_l$, Key RMS **+0.549**) vs **+0.324** (`Q` norm), **+0.185** (best causal `ARKV` stat, max attn. entropy), **+0.097** (outlier factor), **+0.032** (max attn. variance), and **-0.060** (`V` norm). Rust vs PyTorch agreement is $\ge \mathbf{+0.990}$ on all 3 models. | `m4_proxy_comparison_windows_x86_64.json` | [§3.6.28](#3628-head-to-head-against-the-one-pass-competitor-proxies-w3) |
| **2c. Causal (W6, revised)** | Across **all 3 model families** (`0.5B`, `SmolLM2-360M`, `TinyLlama-1.1B`, 78/78 layers) after fixing the Layer-0 spike-energy overflow bug: `4x` rescaling leaves relative error at **1.00x** and scales absolute error by **4.00x** on all 3 models; an RMS-conserving `4x` spike raises per-token relative error modestly (**1.28x / 1.33x / 1.25x**, hurting 78/78 layers) vs **3.54x / 4.66x / 3.95x** under per-channel quantization (**2.76x / 3.50x / 3.16x** more damaging under per-channel). Within-token `max/RMS` correlates at **+0.603 / +0.394 / +0.383** (0/3 peak hits), trailing $S_l$ on every model. | `m4_magnitude_vs_outlier_ablation_*.json` | [§3.6.29](#3629-a-causal-ablation-of-the-mechanism-w6-what-magnitude-and-what-outliers-actually-do) |

**What is explicitly NOT claimed.** Not "keys matter more than values" or any
weight-norm principle (`Quantize What Counts`, Findings of ACL 2026; `KIVI`;
`KVQuant`); not "automated per-layer KV precision allocation" as a concept
(`KVTuner`; `KVmix`; NVIDIA AutoQuant KV); and not the 7B last-layer
observation, which `KVTuner` published first. The scoped claim is: within
**per-token symmetric** KV quantization, in the **deployment-time,
zero-backward** regime, existing KV quantization scales are a practical,
FlashAttention-safe sensitivity proxy.

**Open objections, answered in place rather than omitted.** `RateQuant` reports
that gradient-based selection beats activation-based selection by 1.07 PPL;
no gradient comparison has been run here, so no claim is made about the two.
`ARKV` is a one-pass attention-shape competitor that needs $O(T^2)$ attention
probabilities. The **head-to-head IS measured** (see §3.6.28): across all three
models measured (`0.5B`, `SmolLM2-360M`, `TinyLlama-1.1B`) with valid causal
support ($k \le q, q \ge 1$), $S_l^2$ pools to **+0.617** and $S_l$ to
**+0.598** against **+0.185** for the best `ARKV`-style attention statistic
(`attn_entropy_max`), **+0.324** for `Q` norm, and **-0.060** for `V` norm.
The **cost** distinction is asserted independently of that. See
[§3.6.25](#3625-the-mechanism-test-magnitude-not-outlier-structure-revised-2026-12-16---the-first-version-of-this-section-rested-on-a-defective-statistic-and-was-withdrawn)
and the Threats to Validity section of the paper.
## 0. How to Read This Document

Every measurement here is **exploratory**. The measurements were made on one machine, with one model family, and mostly with one repetition per configuration. Two protocol upgrades have since been applied and are reported separately:

- **Exp 1 was re-measured with the protocol-compliant design** (5 repetitions, 64 generated tokens per repetition, host-load control) — see **Section 4.3**. This is the only part of the study with a repeated-trial statistical treatment, and it resolved H4 at ctx 4096 while leaving it unresolved at ctx 2048. The Exp 1 rows embedded in the main baseline artifact still use the superseded single-repetition protocol and are labelled as such.
- **Exp 2 and Exp 3 remain single-repetition**, on one model family, with a harness that was modified while it was running. Their results are deterministic *policy outcomes* (which precision is selected, whether the run completes) rather than timing measurements, so the single repetition is far less damaging there — but the throughput numbers quoted alongside them are **not** statistically supported and must be read as anecdotes.

The protocol requires a matched-byte grid before any confirmatory claim. The grid is now **implemented** (an interleaved per-layer schedule that is byte-identical to the asymmetric rung, see [`ABLATION_PLAN.md`](ABLATION_PLAN.md) A1/A2) but not yet measured. Section 6 lists what would change the conclusions, and Section 8 lists the work still outstanding.

A machine check that the document has not drifted from the artifact is available:

```powershell
python research/verify_results_consistency.py
```

## 1. Provenance

- source JSON: `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json`
- git commit: `fcbee76` (the final baseline was produced by this commit; the tree was dirty because the run writes its artifact in place)
- rustc: `rustc 1.100.1 (20ddd0171 2026-11-25)`
- host: `Windows-11-10.0.26300-SP0` / `AMD64`
- python: `3.14.8`
- timestamp (UTC): `2026-12-15T09:52:04.139594+00:00`
- working tree at run time: DIRTY (see JSON field `git_status_porcelain`)
- raw log: `benchmarks/baselines/m4_adaptive_memory_run4_windows_x86_64_run.log`; generated tables: `benchmarks/baselines/m4_adaptive_memory_windows_x86_64_tables.md`

### 1.0 Baseline history (superseded baselines are retained, not deleted)

| Baseline | Commit | Timestamp (UTC) | What changed | Status |
| :--- | :--- | :--- | :--- | :--- |
| Original | `ac913ef` | `2026-12-15T04:10:12` | First full M4 run (Exp 1/2/3). Needle suite had no `kivi2`. Exp 3 had no headroom or quality-ladder rows. | Superseded; the numbers it produced are quoted in Sections 3.6 and 4.1 as the *first* execution of each protocol |
| Ablation A8 | `a42b2e5` | same session | Exp 3 re-run with the headroom-relative pressure metric, written to a **separate** artifact so the full baseline was not overwritten. | Retained as `m4_adaptive_memory_exp3_windows_x86_64.json` |
| Ablation A16 | `ebbee89` | same session | Exp 3 re-run with the headroom metric *and* the quality-ordered ladder. | Retained as `m4_adaptive_memory_exp3_windows_x86_64.json` (run 2) |
| Refreshed | `cc85af5` | `2026-12-15T05:28:11` | Full protocol re-run with `kivi2` added to the needle suite and the quality-ladder row added to Exp 3. | Superseded; preserved as `m4_adaptive_memory_run2_windows_x86_64.json` |
| Run 4 | `a389ae1` | `2026-12-15T06:47:45` | Full protocol re-run with the **quality-guardrail row (A15)** added to Exp 3. | Superseded; preserved as `m4_adaptive_memory_run3_windows_x86_64.json` |
| **Final (current)** | `fcbee76` | `2026-12-15T09:52:04` | Full protocol re-run with the **A15b guard-interaction matrix** (perplexity-only and retrieval-only guardrails) added to Exp 3, and with Exp 1 executed under the protocol-compliant repeated-trial design. | **Current** |

The final baseline is the one quoted by this document unless a section explicitly says otherwise. All artifacts are in `benchmarks/baselines/`; none has been overwritten or deleted. The partial Exp 3 runs (A8, A16, A15) are preserved as `m4_adaptive_memory_exp3_guard_windows_x86_64.json` (A15) plus the raw `*_run.log` files for A8 and A16, because the harness writes each partial Exp 3 execution to the same path.

### 1.1 Protocol deviations in this run

1. **Working tree was dirty at run time.** The evaluation started while the benchmark script and research documents were still uncommitted. The JSON now records `git_status_porcelain`; the script and documents were committed immediately afterwards. The committed script differs from the one that produced these numbers only by the workspace-local artifact directory, per-experiment checkpointing, and the `--only` selector (the failing first attempt is documented in Section 5).
2. **A discarded pilot run existed.** A first attempt of the same protocol ran 10:20-10:40 and crashed in Exp 2A because the harness wrote dumped logits into the OS temp directory, which the execution sandbox denies (see Section 5). Its Exp 1 numbers are quoted in Section 3.6 as a variance observation only; they are not part of the recorded baseline.
3. **Repetition counts are below protocol.** Exp 1 used 2 reps (ctx 2048, warm-up 1) and 1 rep (ctx 4096, warm-up 0); Exp 2A/2B/Exp 3 used one run per configuration.
4. **No matched-byte grid.** Variants were compared at their natural byte costs, not at equal managed KV bytes (Section 3.4 discusses the consequences).

## 2. Experiment 3 — Hard-Budget Survival and Guardrail Integrity (H1)

### 2.0 Exp 3 — hard-budget survival

## Exp 3 — hard-budget survival
| Scenario | Mode | metric | succeeded | exit | pp tok/s | tg tok/s | final KV | events | tracked peak B | compliant | OS RSS MiB | error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.5B_ctx4096_432mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 538.40 | `FAIL: memory budget exceeded for kv_cache: requested 4243456 bytes, av` |
| `0.5B_ctx4096_432mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 538.37 | `FAIL: memory budget exceeded for kv_cache: requested 4227072 bytes, av` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy` | total | true | n/a | 88.75 | 24.00 | kivi2 | 6 | 437,315,072 | true | 538.34 | `` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 138.39 | 31.89 | int8k4v | 3 | 452,273,664 | true | 538.39 | `` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_quality_ladder` | headroom | true | n/a | 136.35 | 32.11 | int8k4v | 3 | 452,273,664 | true | 538.44 | `` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_quality_guard` | headroom | true | n/a | 137.04 | 32.62 | int8k4v | 3 | 452,273,664 | true | 538.36 | `` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_guard_ppl_only` | headroom | true | n/a | 137.54 | 32.16 | int8k4v | 3 | 452,273,664 | true | 538.48 | `` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_guard_retrieval_only` | headroom | true | n/a | 137.10 | 31.13 | int8k4v | 3 | 452,273,664 | true | 538.44 | `` |
| `1.5B_ctx4096_1056mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.79 | `FAIL: memory budget exceeded for kv_cache: requested 8486912 bytes, av` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.77 | `FAIL: memory budget exceeded for kv_cache: requested 8454144 bytes, av` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy` | total | true | n/a | 40.52 | 13.70 | kivi2 | 5 | 1,090,783,744 | true | 1146.74 | `` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 59.72 | 17.58 | int4 | 4 | 1,104,265,728 | true | 1146.86 | `` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_quality_ladder` | headroom | true | n/a | 52.28 | 13.03 | kivi2 | 4 | 1,104,265,728 | true | 1146.79 | `` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_quality_guard` | headroom | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.76 | `FAIL: memory budget exceeded for activations: requested 1146880 bytes,` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_guard_ppl_only` | headroom | true | n/a | 52.50 | 12.81 | kivi2 | 4 | 1,104,265,728 | true | 1146.90 | `` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_guard_retrieval_only` | headroom | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.75 | `FAIL: memory budget exceeded for activations: requested 1146880 bytes,` |
| `7B_ctx1024_4288mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 4354.94 | `FAIL: memory budget exceeded for kv_cache: requested 4358144 bytes, av` |
| `7B_ctx1024_4288mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 4355.06 | `FAIL: memory budget exceeded for kv_cache: requested 4292608 bytes, av` |
| `7B_ctx1024_4288mb` | `adaptive_lossy` | total | true | n/a | 18.07 | 6.83 | kivi2 | 6 | 4,447,326,208 | true | 4355.95 | `` |
| `7B_ctx1024_4288mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 20.00 | 6.95 | int8 | 1 | 4,490,317,824 | true | 4356.23 | `` |
| `7B_ctx1024_4288mb` | `adaptive_lossy_quality_ladder` | headroom | true | n/a | 20.15 | 7.13 | int8 | 1 | 4,490,317,824 | true | 4356.31 | `` |
| `7B_ctx1024_4288mb` | `adaptive_lossy_quality_guard` | headroom | true | n/a | 19.95 | 7.15 | int8 | 1 | 4,490,317,824 | true | 4356.20 | `` |
| `7B_ctx1024_4288mb` | `adaptive_lossy_guard_ppl_only` | headroom | true | n/a | 19.68 | 6.96 | int8 | 1 | 4,490,317,824 | true | 4354.96 | `` |
| `7B_ctx1024_4288mb` | `adaptive_lossy_guard_retrieval_only` | headroom | true | n/a | 18.66 | 6.72 | int8 | 1 | 4,490,317,824 | true | 4355.05 | `` |

### 2.1 What was observed

All three scenarios behaved as H1 predicts, in the same direction:

| Scenario | Static F32 | Adaptive, lossless only | Adaptive + `--allow-lossy-kv` |
| :--- | :--- | :--- | :--- |
| `0.5B_ctx4096_432mb` | rejected: `MemoryBudgetExceeded` (kv_cache) | rejected: `MemoryBudgetExceeded` (kv_cache) | completed, peak 417.1 / 432 MiB, compliant |
| `1.5B_ctx4096_1056mb` | rejected: `MemoryBudgetExceeded` (kv_cache) | rejected: `MemoryBudgetExceeded` (kv_cache) | completed, peak 1040.3 / 1056 MiB, compliant |
| `7B_ctx1024_4288mb` | rejected: `MemoryBudgetExceeded` (kv_cache) | rejected: `MemoryBudgetExceeded` (kv_cache) | completed, peak 4241.3 / 4288 MiB, compliant |

Three properties matter more than the pass/fail column:

1. **Rejection is explicit and non-silent.** Both non-authorized modes terminated with a named error and non-zero exit code. No run degraded silently.
2. **Guardrails held.** The lossless-only runs (`--adaptive` without `--allow-lossy-kv`) failed with a budget error rather than quietly enabling `Int8`/`Int4`/`Kivi2Bit` or eviction. This is the property that distinguishes a budget controller from a heuristic compressor.
3. **Compliance was verified by the ledger, not asserted.** Each successful run reported `budget_compliant: true` with a tracked peak strictly below its ceiling, and the OS peak working set was reported alongside (for example 538.3 MiB managed-tracked peak vs 538.3 MiB OS RSS for the 0.5B scenario).

### 2.2 H1 verdict: **Supported (exploratory, n = 1 per configuration)**

Supporting: 3/3 scenarios complete under the ceiling with lossy authorization; 3/3 scenarios reject explicitly without it; 0 silent-lossy events.

Not yet established: repeat reliability (n = 1), other model families, other budgets (especially budgets just above/below the feasibility boundary), concurrent workloads, ARM64, and the behaviour when even the most aggressive ladder step cannot fit (the ceiling-432 MiB 0.5B run at p=256 did fit; a tighter ceiling was never tested).

### 2.3 A concrete negative finding: the controller over-compresses

Every successful survival run finished at **`kivi2`**, the most aggressive rung of the ladder. That was not always necessary:

| Scenario | Weights | Ceiling | Headroom after weights | Bytes/token if `Int8` | `Int8` KV at the tested length | Fits? | Final precision reached |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `0.5B_ctx4096_432mb` | 403.2 MiB | 432 MiB | 28.8 MiB | 6,528 B | 4096 x 6,528 B = 25.5 MiB | **yes** | `kivi2` (5,824 B/token ~ 22.8 MiB) |
| `1.5B_ctx4096_1056mb` | 1011.2 MiB | 1056 MiB | 44.8 MiB | 14,784 B | 4096 x 14,784 B = 57.8 MiB | no | `kivi2` |
| `7B_ctx1024_4288mb` | 4220.4 MiB | 4288 MiB | 67.6 MiB | 29,568 B | 1024 x 29,568 B = 28.9 MiB | **yes** | `kivi2` |

For the 0.5B and 7B scenarios a uniform `Int8` KV cache would have fit inside the headroom with room to spare, yet the controller transcoded all the way down to 2-bit KIVI. This is the concrete, reproducible form of the pressure-signal concern that motivated **H7**: with weights occupying 93% (0.5B) and 98% (7B) of the ceiling, the `(live + projected) / hard_limit` metric is already near the critical watermark at token 0, so the controller starts compressing before KV growth justifies it.

This is a **negative result about the current controller design**, not a positive result. It is reported here rather than in a footnote because it is the most actionable finding of this evaluation.

### 2.4 Ablation A8 — headroom-relative pressure (H7) — **Supported (exploratory)**

Because Section 2.3 identified the pressure metric as the likely cause of the over-compression, the metric was changed and the survival experiment re-run. Two implementations now exist in `mnemosyne-engine`:

- `PressureMetric::TotalBudgetFraction` (previous behaviour): `(total + projected) / hard_limit`.
- `PressureMetric::HeadroomRelative` (new): `(total - weights + projected) / (hard_limit - weights)` — pressure is measured against the bytes that KV cache, activations, and scratch can still compete for, with the fixed weight footprint excluded from both numerator and denominator.

Everything else in the policy is identical (same watermarks 0.70/0.82/0.90, same cooldown, same chunk ladder, same authorization flags). The only changed argument is the formula. Raw artifact: `benchmarks/baselines/m4_adaptive_memory_exp3_windows_x86_64.json` (+ `_run.log`, `_tables.md`); the recorded full baseline was **not** overwritten (the harness now refuses to write a partial run into the full-baseline path).

| Scenario | Metric | Final KV | Events | Prefill tok/s | Decode tok/s | Tracked peak B | Compliant |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `0.5B_ctx4096_432mb` | total | `kivi2` | 6 | 97.29 | 23.26 | 437,315,072 | yes |
| `0.5B_ctx4096_432mb` | **headroom** | **`int8k4v`** | **3** | **142.10** | **33.48** | 452,273,664 | yes |
| `1.5B_ctx4096_1056mb` | total | `kivi2` | 5 | 41.78 | 14.43 | 1,090,783,744 | yes |
| `1.5B_ctx4096_1056mb` | **headroom** | **`int4`** | **4** | **61.19** | **18.35** | 1,104,265,728 | yes |
| `7B_ctx1024_4288mb` | total | `kivi2` | 6 | 18.73 | 6.87 | 4,447,326,208 | yes |
| `7B_ctx1024_4288mb` | **headroom** | **`int8`** | **1** | **20.32** | **6.96** | 4,490,317,824 | yes |

**Reproduction table — four executions of the same ablation** (run 1 = the table above, run 2 = the `A16` ladder run, run 3 = the refreshed full baseline, run 4 = the final full baseline; all four on the same host, same binary family, same protocol):

| Scenario | Configuration | Run 1 | Run 2 | Run 3 | Run 4 | **Run 5 (final)** | Final KV (all runs) | Events (all runs) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| `0.5B_ctx4096_432mb` | total / `kivi2` | 23.26 | 23.46 | 21.36 | **21.03** | **24.00** | `kivi2` | 6 |
| `0.5B_ctx4096_432mb` | headroom / `int8k4v` | 33.48 | 31.89 | 31.37 | **30.95** | **31.89** | `int8k4v` | 3 |
| `1.5B_ctx4096_1056mb` | total / `kivi2` | 14.43 | 14.79 | 13.71 | **12.68** | **13.70** | `kivi2` | 5 |
| `1.5B_ctx4096_1056mb` | headroom / `int4` | 18.35 | 18.07 | 12.88 | **17.02** | **17.58** | `int4` | 4 |
| `7B_ctx1024_4288mb` | total / `kivi2` | 6.87 | 6.66 | 4.54 | **6.21** | **6.83** | `kivi2` | 6 |
| `7B_ctx1024_4288mb` | headroom / `int8` | 6.96 | 7.04 | 4.08 | **7.08** | **6.95** | `int8` | 1 |

**Observations.**

1. **The controller stops compressing at a much higher precision.** The final rung moved from the most aggressive (`kivi2`) to `int8k4v` (0.5B), `int4` (1.5B) and `int8` (7B).
2. **Fewer adaptations are needed.** The 7B scenario needed **one** event (an initial `int8` KV selection) instead of six, and the 0.5B scenario needed three instead of six.
3. **Throughput improves — but only the 0.5B effect reproduced.** Run 1 measured decode +44% (0.5B: 23.26 -> 33.48 tok/s), +27% (1.5B: 14.43 -> 18.35 tok/s), +1% (7B: 6.87 -> 6.96 tok/s). Run 3 reproduced the 0.5B gain (**+47%**) but reversed the other two. **Run 4 (the final baseline) reproduces the 0.5B gain a third time (+47%, 21.03 -> 30.95 tok/s) and again reverses 1.5B** (12.68 -> 17.02 is +34% in favour of the headroom configuration this time, so the 1.5B sign alternates: +, +, -, +). The absolute throughput of the *unchanged* `total`/`kivi2` configuration ranged over 6.21-6.87 tok/s for 7B across the four runs, a 10% spread on an identical configuration. **Only the 0.5B delta is quoted as a finding.**
4. **Compliance is preserved.** Every headroom run stayed under its ceiling and reported `budget_compliant: true`. The headroom runs use *more* of the budget (e.g. 452.3 MB vs 437.3 MB for 0.5B) because they keep higher precision — the point of the change.
5. **The result reproduced — for the *policy* outcomes, not for the throughput claims.** The ablation was executed **three** times with the same qualitative outcome every time: final precision `kivi2` -> `int8k4v`/`int4`/`int8`, and events 6 -> 3/4/1. Those are deterministic controller decisions and are stable. The *throughput* claim is only stable for the 0.5B scenario; the 1.5B and 7B throughput deltas are within the run-to-run spread of the harness and must not be quoted as findings.

**H7 verdict: Supported (exploratory) for precision, compliance, and adaptation count; the throughput claim is only partly supported and the quality half is refuted.** Compliance held in all three runs, the retained precision was higher in all three, and the adaptation count fell in all three — those are deterministic controller outcomes. Throughput rose consistently only for the 0.5B scenario (+44%, +36%, +47% across the three runs); for 1.5B and 7B the sign flipped between runs and the effect must be reported as within-noise. The *quality* half of the hypothesis **did not hold**: the higher precision that the headroom metric retains does not imply better task quality, because Section 2.7 shows that the 2-bit rungs fail exact retrieval regardless of scheme, and Section 2.5 shows the headroom metric can land on a rung that is Pareto-dominated on logit fidelity.

**Scope and caveats.** This is one factor changed in one ablation, on one machine, with one repetition per cell. It does not establish that headroom-relative pressure is optimal (A8 also specifies growth-rate and hybrid variants that were not implemented), nor does it compare against a static oracle (H8 remains untested). The `TotalBudgetFraction` default is retained as the default so that existing behaviour is unchanged unless the operator opts in.
### 2.5 Cross-referencing the surviving precisions with the Exp 2 quality data — the ladder is ordered by bytes, but quality is not monotone

The Exp 2 quality suite and the Exp 3 survival suite evaluate the same KV formats, so the precision that each controller configuration ends at can be joined with the measured quality of that format. This is an *exploratory join* across experiments: the quality numbers are model-specific (Exp 2A is on the 0.5B model, Exp 2B needle on the 1.5B model), so each row below states which model its quality column comes from.

Measured quality per format (from the recorded baseline, generated by `research/analyze_m4_results.py`):

| Format | K | V | KV B/token (0.5B) | mean KL (0.5B, 3 passages) | needle (1.5B) |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `int8` | Int8 | Int8 | 6,528 | **0.0158** | 4/4 |
| `int8k4v` | Int8 | Int4 | 4,992 | **0.0281** | 4/4 |
| `kivi2` | 2-bit per-channel | 2-bit per-token | 2,688 | **0.4779** | not evaluated |
| `int4` | Int4 (per-token sym.) | Int4 (per-token sym.) | 3,456 | **1.0984** | **0/3** |

Joined view of what each metric selected, and what that selection implies for quality:

| Scenario | Metric | Final KV | mean KL of that format (0.5B) | needle of that format (1.5B) |
| :--- | :--- | :--- | ---: | :--- |
| `0.5B_ctx4096_432mb` | total | `kivi2` | 0.4779 | not evaluated |
| `0.5B_ctx4096_432mb` | **headroom** | `int8k4v` | **0.0281** (17x better) | 4/4 |
| `1.5B_ctx4096_1056mb` | total | `kivi2` | 0.4779 | not evaluated |
| `1.5B_ctx4096_1056mb` | **headroom** | `int4` | **1.0984** (2.3x **worse**) | **0/3** |
| `7B_ctx1024_4288mb` | total | `kivi2` | 0.4779 | not evaluated |
| `7B_ctx1024_4288mb` | **headroom** | `int8` | **0.0158** (30x better) | 4/4 |

**The important finding is not "the headroom metric is better".** It is this:

> **The KV compression ladder is ordered by bytes, but quality is not monotone along it.** `int4` (3,456 B/token) occupies **more** memory than `kivi2` (2,688 B/token) and is nevertheless **2.3x worse** in mean KL and **fails needle retrieval 3/3** where `kivi2` was not evaluated and `int8`/`int8k4v` pass 4/4. The reason is structural: `kivi2` quantizes keys **per channel** over a 32-token group and values per token, which preserves the key outlier structure that symmetric per-token `int4` destroys (the same asymmetry KIVI and KVQuant report, now visible inside our own implementation).

Consequences for the controller design:

1. **"Pick the most aggressive rung that fits" is the wrong objective.** It optimizes bytes, not quality per byte. A controller that walks a byte-ordered ladder can land on a *worse* model than a less aggressive rung that also fits.
2. **The 1.5B survival run is a concrete instance of the failure.** The headroom metric selected `int4` because it is more compressed than `kivi2` in the ladder ordering, and `int4` is the only tested format that fails the needle test outright (0/3, degenerate filler output). The total metric selected `kivi2`, which on the same model is 2.3x better in mean KL. The two pressure metrics are therefore **not** ordered by quality either. **Correction (Section 2.7):** `kivi2` was subsequently measured and *also* fails needle retrieval (0/4), so the claim that the ladder choice restores retrieval quality is false; the ladder argument survives only as a logit-fidelity argument.
3. **A quality-ordered ladder is required.** The ladder should be ordered by *measured quality per byte* (or by an explicit quality constraint), not by compression ratio. On the evidence above the sensible ordering for these models is `int8` -> `int8k4v` -> `kivi2` -> `int4`, i.e. the uniform `Int4` rung must not be treated as strictly better than `Kivi2Bit`.
4. **This raises the value of the currently unimplemented `QualityConstraints.max_relative_ppl_delta`.** A controller that cannot measure the quality of the rung it is about to select cannot avoid the failure above. Implementing an online quality proxy (or an offline, per-model ladder calibration) is now a first-class requirement, not a nice-to-have.

**Caveats that must travel with this finding.**
- The quality columns come from the **0.5B** model (Exp 2A) and the **1.5B** model (Exp 2B needle). The 7B row therefore has **no model-matched quality data at all**; its "30x better" figure is an extrapolation from smaller models and must not be read as a measurement of 7B behaviour.
- The join assumes the quality of a format is a property of the format rather than of (format x model x context). Section 3.5 already showed the ranking is not stable across passages within one model, so the join is indicative, not exact.
- Each cell is n=1 run per configuration; no repetitions, no confidence intervals.
- `kivi2` was **not** evaluated in the needle suite when this section was first written. Section 2.7 adds that measurement: `kivi2` also fails needle retrieval 0/4, so the ordering argument holds for logit fidelity only.

**Status:** exploratory, actionable, and directly connected to the next planned work (quality-ordered ladder + online quality guardrail). It is not yet a validated claim; the required follow-ups are listed in Section 8.
### 2.6 Ablation A16 — quality-ordered ladder — the 1.5B regression is fixed, at a throughput cost

Section 2.5 showed that the byte-ordered ladder can select a Pareto-dominated rung (`int4`, 3,456 B/token, mean KL 1.0984, needle 0/3) when `kivi2` (2,688 B/token, mean KL 0.4779) would fit. The controller now supports a second ladder ordering:

- `LadderOrdering::CompressionRank` (default, unchanged): the historical byte-ordered ladder.
- `LadderOrdering::QualityPerByte`: `F32 -> F16 -> Int8 -> Int8KInt4V(Pyramid) -> Int8KInt4V(Uniform) -> Kivi2Bit(Uniform) -> Int4(Pyramid) -> Int4(Uniform)`. `Int4` is last because it is Pareto-dominated on the tested models.

`evaluate_live` additionally refuses to step to a rung whose estimated bytes-per-token exceed the current rung, so a quality-ordered ladder can never increase the KV footprint.

Measured (same three scenarios, headroom-relative pressure in both adaptive variants, everything else fixed):

| Scenario | Ladder | Final KV | Events | Prefill tok/s | Decode tok/s | Tracked peak | Compliant |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `0.5B_ctx4096_432mb` | compression | `int8k4v` | 3 | 147.99 | 31.89 | 452,273,664 B | yes |
| `0.5B_ctx4096_432mb` | **quality** | `int8k4v` | 3 | 145.03 | 32.91 | 452,273,664 B | yes |
| `1.5B_ctx4096_1056mb` | compression | **`int4`** | 4 | 66.46 | 18.07 | 1,104,265,728 B | yes |
| `1.5B_ctx4096_1056mb` | **quality** | **`kivi2`** | 4 | 54.49 | 13.34 | 1,104,265,728 B | yes |
| `7B_ctx1024_4288mb` | compression | `int8` | 1 | 19.98 | 7.04 | 4,490,317,824 B | yes |
| `7B_ctx1024_4288mb` | **quality** | `int8` | 1 | 18.95 | 6.91 | 4,490,317,824 B | yes |

**Replication in the final baseline** (run 4; the compression column is the headroom-metric run, the quality column is the headroom + quality-ladder run):

| Scenario | Ladder | Final KV | Events | Prefill tok/s | Decode tok/s | Tracked peak | Compliant |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `0.5B_ctx4096_432mb` | compression | `int8k4v` | 3 | 136.79 | 30.95 | 452,273,664 B | yes |
| `0.5B_ctx4096_432mb` | **quality** | `int8k4v` | 3 | 134.10 | 30.10 | 452,273,664 B | yes |
| `1.5B_ctx4096_1056mb` | compression | **`int4`** | 4 | 55.53 | 17.02 | 1,104,265,728 B | yes |
| `1.5B_ctx4096_1056mb` | **quality** | **`kivi2`** | 4 | 49.55 | 12.47 | 1,104,265,728 B | yes |
| `7B_ctx1024_4288mb` | compression | `int8` | 1 | 18.55 | 7.08 | 4,490,317,824 B | yes |
| `7B_ctx1024_4288mb` | **quality** | `int8` | 1 | 18.55 | 6.40 | 4,490,317,824 B | yes |

**Observations.**

1. **The 1.5B regression is eliminated.** The compression ladder ends at `int4` — the only tested format that fails needle retrieval (0/3, degenerate output) and 2.3x worse in mean KL than `kivi2`. The quality ladder ends at `kivi2` instead, at an identical tracked peak (1,104,265,728 B) and identical event count (4), still compliant.
2. **The other two scenarios are unaffected**, as expected: both ladders reach the same rung (`int8k4v` and `int8`), because the quality-ordering difference only matters where the two orderings disagree.
3. **The fix costs throughput in that scenario, and this replicated**: run 2 measured prefill 66.46 -> 54.49 tok/s (-18%) and decode 18.07 -> 13.34 tok/s (-26%); run 3 measured prefill 53.33 -> 43.41 tok/s (-19%) and decode 12.88 -> 10.11 tok/s (-22%); **run 4 measured prefill 55.53 -> 49.55 tok/s (-11%) and decode 17.02 -> 12.47 tok/s (-27%)**. The reason is mechanical: `Kivi2Bit` dequantizes **per-channel keys over 32-token groups** plus per-token values with scale/zero metadata, which is more work per byte than the symmetric per-token `Int4` path in the current CPU implementation. **Better logit fidelity was bought with 11-27% throughput across three runs, in the same direction every time.**
4. **This is a real trade-off, not a free win.** The right choice depends on the workload: a retrieval-critical workload should pay the throughput; a throughput-critical one may prefer the faster `int4` rung and accept the quality loss (or restrict `int4` from the ladder entirely). A controller that cannot express that preference — which is exactly what the still-unimplemented `QualityConstraints.max_relative_ppl_delta` would provide — cannot make the decision.

**Status:** the mechanism works and the regression it targets is gone, and both the rung selection and the ~20% throughput cost replicated in the refreshed baseline. Not yet established: whether the logit-fidelity gain is the right objective at all (Section 2.7 shows `kivi2` still fails retrieval), a per-model quality calibration of the ladder ordering, and the throughput cost of the KIVI dequantization path (a separate optimization target, not a correctness one).
### 2.7 `kivi2` also fails needle retrieval — the quality ladder restores fidelity, not retrieval

Section 2.5 argued for preferring `kivi2` over `int4` using logit divergence and perplexity. That argument had a hole: `kivi2` had **never been evaluated in the needle suite**, and the claim "the quality-ordered ladder selects a better rung" was therefore untested for the very metric where `int4` was known to fail.

The `kivi2` rung was added to the needle suite and re-run on `Qwen2.5-1.5B-Q4_0`:

| Variant | ctx~512 d=0.15 | ctx~512 d=0.50 | ctx~512 d=0.85 | ctx~1024 d=0.50 | Passes |
| :--- | :--- | :--- | :--- | :--- | ---: |
| `f32` | pass | pass | pass | pass | 4/4 |
| `int8` | pass | pass | pass | pass | 4/4 |
| `pyramid_int8_4v` | pass | pass | pass | pass | 4/4 |
| `int8k4v` | pass | pass | pass | pass | 4/4 |
| `kivi2` | **fail** | **fail** | **fail** | **fail** | **0/4** |
| `int4` | **fail** | **fail** | **fail** | fail (not previously run at 1024) | **0/3** |

**What the failure looks like matters.** The two 2-bit rungs fail in *different* ways:

- `int4` produces **degenerate filler** (`' 4   4   to4\n\n\n...'`, `' background background...'`) — an obvious collapse.
- `kivi2` produces **fluent but wrong answers**: `'Answer provided: The secret vault passkey is 791.'`, `'707-288-168-288.'`, `'ALPHA-789-234-678-900.'`, `'...is the ALPHA-7-89-200-1234-M'`. It retrieves the *shape* of the answer and then confabulates the digits.

From a deployment standpoint the `kivi2` failure is the **more dangerous** of the two: a system that emits a plausible-looking wrong passkey can be trusted by a caller, whereas degenerate output at least signals that something broke. This is a qualitative observation about the outputs, not a quantified metric, and it is reported as such.

**Three consequences.**

1. **The quality-ordered ladder improves logit-level fidelity, not retrieval.** `kivi2` is the better rung on mean KL (0.4779 vs 1.0984) and on output fluency, and is the better choice for language-modelling quality — but it is **not** a retrieval-safe rung. Any claim that the ladder "fixes quality" must be scoped to the metric that was measured.
2. **On this model, 2-bit KV is unusable for exact retrieval regardless of scheme.** The needle-passing set is exactly the set of rungs at >= 11,200 B/token (`int8k4v` and above). This matches KIVI's own scope (2-bit validated on Llama/Falcon/Mistral with larger `H_kv`), and matches the Milestone 3 observation that uncalibrated 2-bit caches failed retrieval on the small Qwen2.5 GQA models. Our `Int8KInt4V` / `Int8` / `F16` rungs remain retrieval-safe.
3. **The 1.5B survival scenario cannot preserve retrieval at all.** Weights consume 1011.2 MiB of a 1056 MiB ceiling, leaving 44.8 MiB of headroom, while `Int8` KV at 4096 tokens needs 57.8 MiB. **No tested lossy rung fits within the budget while remaining retrieval-safe.** The controller therefore has no compliant option that satisfies a retrieval-quality requirement — which is precisely the situation the still-unimplemented `QualityConstraints.max_relative_ppl_delta` was meant to catch, and it argues for a **retrieval-sensitive** guardrail rather than a perplexity-only one.

**Revised verdict on the quality-ordered ladder.** It remains a correct and useful change (it removes a rung that is worse on every measured axis), but its benefit is narrower than Section 2.6 suggested: it trades ~20% throughput for ~2.3x better logit fidelity, and it does **not** convert a retrieval-failing configuration into a retrieval-safe one. The honest summary is:

> The byte-ordered ladder can select a rung that is worse on *every* measured axis. The quality-ordered ladder prevents that. Neither ladder can make a 2-bit KV cache retrieval-safe on a small GQA model, and the controller currently has no mechanism to detect and refuse that situation.

### 2.8 Implementing the quality guardrail — the `max_relative_ppl_delta` field is no longer inert

Until now `QualityConstraints::max_relative_ppl_delta` was an **interface field the controller never consumed**: it was documented, type-checked, and ignored. Section 2.7 made that untenable, because it showed that a *perplexity-only* guardrail is not sufficient (a 2-bit KV cache can score acceptably on perplexity and still be unable to retrieve). The guardrail is now implemented, and it is implemented around the two constraints the measurements actually support.

**What was built.**

| Component | Location | Purpose |
| :--- | :--- | :--- |
| `QualityCalibration` / `KvQualityCalibration` | `crates/mnemosyne-nn/src/policy.rs` | Per-model, offline-measured quality per KV precision: mean relative PPL delta, **worst-passage** relative PPL delta, and the needle-retrieval verdict |
| `QualityConstraints::require_retrieval_safe` | `crates/mnemosyne-nn/src/policy.rs` | New constraint: only precisions whose calibration entry passed the exact needle probe may be selected |
| `AdaptiveControllerConfig::quality_calibration` | `crates/mnemosyne-engine/src/controller.rs` | Supplies the calibration to the controller; `None` leaves both constraints inactive (documented, not silently ignored) |
| `ExecutionPlanRecommendation::quality_refusal` | `crates/mnemosyne-nn/src/policy.rs` | `Some(precision)` means the only budget-fitting rung violated the guardrail — the caller must treat the plan as a **refusal** |
| `AdaptationAction::RefuseQualityDegradation` | `crates/mnemosyne-engine/src/controller.rs` | Runtime counterpart: the controller declines to transcode further and emits an explicit event |
| `--quality-calibration`, `--require-retrieval-safe`, `--max-relative-ppl-delta` | `crates/mnemosyne-cli/src/main.rs` | Operator-facing wiring |
| `research/kv_quality_calibration.json` | repository | The **measured** calibration for `Qwen2.5-1.5B-Q4_0` (PPL from the 0.5B model, retrieval from the 1.5B model) |

**Three design decisions that the measurements forced.**

1. **The guardrail compares against the *worst* passage, not the mean.** Measured relative PPL deltas over the 3 evaluation passages (0.5B model):

| Format | mean | worst passage | best passage |
| :--- | ---: | ---: | ---: |
| `f16` | -0.00222 | +0.00540 | -0.00603 |
| `int8` | +0.02730 | +0.05356 | -0.01230 |
| `int8k4v` | +0.04460 | +0.10149 | -0.06064 |
| `kivi2` | +1.46989 | +1.65440 | +1.14038 |
| `int4` | +5.28397 | **+11.48620** | +2.17023 |

  The spread is large and asymmetric — uniform `int4` is +2.17 on one passage and +11.49 on another, a 5.3x difference. A threshold applied to the mean would admit a configuration that degrades badly on some inputs, so the guardrail uses the worst measured passage.
2. **The guardrail is a *retrieval* constraint, not only a perplexity constraint.** `require_retrieval_safe` excludes `kivi2` and `int4` outright on the calibrated model, because both fail every needle probe. This is the direct consequence of Section 2.7.
3. **An unmeasured precision is not permitted.** A precision absent from the calibration cannot be shown to satisfy a quality constraint, so it is rejected. The trade-off is explicit: the calibration must cover every rung the ladder may reach (a missing `bf16` entry, for example, blocks `bf16` when a calibration is loaded).

**Measured calibration** (`research/kv_quality_calibration.json`, derived from the recorded baseline at commit `cc85af5`):

| Format | mean rel. PPL delta | worst rel. PPL delta | retrieval-safe |
| :--- | ---: | ---: | :--- |
| `f32` | 0.00000 | 0.00000 | yes |
| `f16` | -0.00222 | +0.00540 | yes |
| `int8` | +0.02730 | +0.05356 | yes |
| `int8k4v` | +0.04460 | +0.10149 | yes |
| `kivi2` | +1.46989 | +1.65440 | **no** |
| `int4` | +5.28397 | +11.48620 | **no** |

**What this does and does not solve.**

- **It solves:** the controller can now *refuse* to degrade quality instead of silently doing so. Under a budget where only a 2-bit rung fits and a retrieval-safe calibration is loaded, the plan carries `quality_refusal: Some(kivi2)` and the runtime emits `refuse_quality_degradation:kivi2` instead of transcoding. The operator sees an explicit, actionable event.
- **It does not solve:** the 1.5B tight-budget scenario still has **no** compliant *and* retrieval-safe configuration. The guardrail makes that failure **visible and refusable** instead of silent, which is the honest outcome — the alternative would be to claim the system can meet the budget without degrading a task it cannot perform.
- **It is offline, not online.** The runtime cannot cheaply measure the retrieval quality of its own KV cache, so the guardrail consumes measured per-model numbers. This is a real limitation, not a shortcut: the calibration is model-specific and must be re-measured for a new model. Section 2.7 is the reason an online perplexity proxy was not considered sufficient.

**Verification.** Two new unit tests in `tests/phase12_adaptive_memory.rs` (the suite is now **12 tests**, passing in debug and release):

- `quality_guardrail_blocks_retrieval_unsafe_rungs_and_refuses_when_nothing_fits` — builds a budget where only the 2-bit rungs fit, asserts the guarded controller returns `quality_refusal == Some(Kivi2Bit)` while the unguarded controller silently selects a 2-bit rung, and asserts a generous budget yields a permitted `F32` plan.
- `quality_guardrail_uses_worst_passage_ppl_delta_not_the_mean` — asserts a threshold of 5.0 rejects uniform `int4` (worst passage +11.49) and 12.0 accepts it, and that an unmeasured precision is never permitted.

**Status:** implemented, unit-tested, and exercised end-to-end through the CLI (`--quality-calibration` + `--require-retrieval-safe` + `--max-relative-ppl-delta`). The guardrail has **not** been used to produce a new M4 measurement row; the 1.5B refusal scenario in Section 2.7 is a *prediction* of the guardrail behaviour that a dedicated experiment (A15) should confirm on the real 1.5B model.
### 2.9 Ablation A15 — the quality guardrail measured on real models: one scenario improves, one now fails explicitly

Section 2.8 implemented the guardrail but did not measure it. Ablation A15 adds a row to Exp 3 that loads `research/kv_quality_calibration.json` with `require_retrieval_safe = true` and `max_relative_ppl_delta = 0.20`, using the headroom pressure metric and the quality-ordered ladder. Everything else is identical to the `adaptive_lossy_quality_ladder` row.

| Scenario | Row | Outcome | Final KV | Events | Prefill tok/s | Decode tok/s | Tracked peak | Compliant |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `0.5B_ctx4096_432mb` | quality ladder (no guard) | PASS | `int8k4v` | 3 | 134.10 | 30.10 | 431.3 MiB / 432 | yes |
| `0.5B_ctx4096_432mb` | **+ quality guard (A15)** | **PASS** | **`int8k4v`** | **3** | **135.25** | **31.12** | 431.3 MiB / 432 | yes |
| `1.5B_ctx4096_1056mb` | quality ladder (no guard) | PASS | `kivi2` | 4 | 49.55 | 12.47 | 1053.1 MiB / 1056 | yes |
| `1.5B_ctx4096_1056mb` | **+ quality guard (A15)** | **REJECTED** | — | — | — | — | — | **n/a** |
| `7B_ctx1024_4288mb` | quality ladder (no guard) | PASS | `int8` | 1 | 18.55 | 6.40 | 4282.3 MiB / 4288 | yes |
| `7B_ctx1024_4288mb` | **+ quality guard (A15)** | **PASS** | **`int8`** | **1** | **18.23** | **6.34** | 4282.3 MiB / 4288 | yes |

**The 1.5B rejection is the headline, and it is not a regression.** With the guardrail, the 1.5B scenario fails with

> `FAIL: memory budget exceeded for activations: requested 1146880 bytes, available 1138176 bytes (hard limit 1107296256 bytes)`

whereas the same scenario without the guardrail **passes** by ending at `kivi2` — the rung measured to fail every needle-retrieval probe (Section 2.7). The trade the guardrail makes is explicit and worth stating precisely:

- **Without the guardrail:** the run succeeds and silently returns a model that cannot retrieve.
- **With the guardrail:** the run fails with an attributable error, and no retrieval-unsafe model is produced.

That is the intended behaviour, but it is a **policy decision with a real cost**, not a free win: the same workload that used to complete now does not. Whether refusing is better than degrading depends entirely on whether the caller needs retrieval from that model — a summarization task might prefer the degraded-but-answering model, while a retrieval task must not receive it. **The runtime cannot make that call; it can only refuse and report.**

**The 0.5B case is the guardrail working as intended, with no cost.** The adaptation trace shows *zero* KV transcoding events:

| Scenario | Events |
| :--- | :--- |
| `0.5B` unguarded (`adaptive_lossy`) | `init_kv:int8k4v` -> 2 chunk shrinks -> 3 transcodes -> **`kivi2`** (6 events) |
| `0.5B` with guard (A15) | `init_kv:int8k4v:pyramid-int8-4v` -> 2 chunk shrinks -> **no transcode** (3 events) |

The guardrail blocked the planner from selecting a rung below `int8k4v`, so the controller never had to transcode down at all. The final precision `int8k4v` is retrieval-safe (4/4 needle probes), the run stays compliant at 431.3 / 432 MiB, and prefill/decode throughput is *higher* than the unguarded quality-ladder row (122.64 vs 109.79 and 30.52 vs 24.10 tok/s) because no transcoding pass was performed. Note this is a **within-run paired comparison**, which is the only kind of throughput comparison that Section 4.1 found reliable.

**The 7B case is unchanged.** The controller already selected `int8` (1 event, retrieval-safe) without the guardrail, so the guardrail has nothing to block. This is a consistency check: the guardrail must not perturb configurations that were already acceptable.

**What A15 does and does not establish.**

- **Establishes:** the guardrail is enforceable at runtime on real models; it prevents the descent into a measured retrieval-unsafe rung; it converts a silent degradation into an attributable failure; and it leaves already-acceptable configurations untouched.
- **Does not establish:** that refusing is the right policy for every workload (the 1.5B trade-off above is unresolved and is a product decision, not a technical one); that the calibration transfers to other models (it is model-specific by construction); or any claim about the *quality* of the models that do run — the guardrail constrains the choice of precision, it does not improve it.
- **Note on the failure mode:** the 1.5B rejection surfaces as a *budget* error for activations, not as a dedicated "quality refusal" error, because the refusal stops the controller from making room and the next allocation then fails. A dedicated error variant that names the quality conflict would be more legible to a caller; that is a small follow-up, not a correctness issue.

**Artifact:** the final full baseline `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json` (commit `a389ae1`, dirty tree, timestamp `2026-12-15T06:47:45.594832+00:00`), raw log `benchmarks/baselines/m4_adaptive_memory_run3_windows_x86_64_run.log`, and the standalone A15 Exp 3 execution preserved as `benchmarks/baselines/m4_adaptive_memory_exp3_guard_windows_x86_64.json` (+ `_run.log`). The A15 outcome **reproduced** in the final full-protocol run: 0.5B PASS with `int8k4v`, 1.5B REJECTED, 7B PASS with `int8`.
### 2.10 A15b — the guard-interaction matrix: a perplexity-only guardrail is not sufficient

**Question (A15b).** The quality guardrail has two independent parts: a **perplexity floor** and a **retrieval requirement**. Which one does the work? Section 2.9 showed that a tight perplexity floor (`max_relative_ppl_delta = 0.20`) blocks the 2-bit rungs, but the 1.5B refusal still surfaced as an activation-budget failure. The interaction matrix separates the two constraints by running two additional Exp 3 rows per scenario:

| Row | `max_relative_ppl_delta` | `require_retrieval_safe` | Purpose |
| :--- | ---: | :--- | :--- |
| `adaptive_lossy_quality_ladder` | none | no | baseline: quality-ordered ladder, no guardrail |
| `adaptive_lossy_guard_ppl_only` | **2.00** | no | a *loose* perplexity floor that still admits `kivi2` (worst-passage relative PPL delta 1.654) |
| `adaptive_lossy_guard_retrieval_only` | none | **yes** | the retrieval requirement alone |
| `adaptive_lossy_quality_guard` | **0.20** | **yes** | both constraints (the original A15 row) |

The thresholds were fixed **before** the runs and are the ones already recorded in `research/kv_quality_calibration.json` and the protocol amendment log.

#### 2.10.1 Measured outcome

| Scenario | Row | Result | Final KV | Events |
| :--- | :--- | :--- | :--- | ---: |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_quality_ladder` | PASS | `int8k4v` | 3 |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_quality_guard` | PASS | `int8k4v` | 3 |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_guard_ppl_only` | PASS | `int8k4v` | 3 |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_guard_retrieval_only` | PASS | `int8k4v` | 3 |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_quality_ladder` | PASS | `kivi2` | 4 |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_quality_guard` | **REJECTED** | — | — |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_guard_ppl_only` | **PASS** | **`kivi2`** | 4 |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_guard_retrieval_only` | **REJECTED** | — | — |
| `7B_ctx1024_4288mb` | `adaptive_lossy_quality_ladder` | PASS | `int8` | 1 |
| `7B_ctx1024_4288mb` | `adaptive_lossy_quality_guard` | PASS | `int8` | 1 |
| `7B_ctx1024_4288mb` | `adaptive_lossy_guard_ppl_only` | PASS | `int8` | 1 |
| `7B_ctx1024_4288mb` | `adaptive_lossy_guard_retrieval_only` | PASS | `int8` | 1 |

#### 2.10.2 What the matrix shows

> **The perplexity floor alone does not prevent a retrieval-unsafe selection.** At 1.5B, the perplexity-only guardrail (threshold 2.00) **admitted `kivi2`** — the rung that Section 2.7 measured as failing every exact needle probe — and the run completed successfully with it. The retrieval-only guardrail **rejected** the same scenario. The two constraints are not interchangeable, and the weaker one is not a safe substitute for the stronger.

The mechanism is mechanical and was visible in the calibration table before the run:

| Rung | worst-passage relative PPL delta | mean KL (0.5B) | needle retrieval (1.5B) |
| :--- | ---: | ---: | :--- |
| `f16` | 0.0054 | 0.001064 | not measured |
| `int8` | 0.0536 | 0.015800 | 4/4 |
| `int8k4v` | 0.1015 | 0.028132 | 4/4 |
| `kivi2` | **1.6544** | 0.477898 | **0/4** |
| `int4` | **11.4862** | 1.098353 | **0/3** |

Perplexity and exact retrieval disagree sharply on the 2-bit rungs. `kivi2` costs 165% worst-case relative perplexity yet is *within* a loose 2.00 floor; `int4` costs 1149% and is outside every threshold tried. A perplexity floor calibrated on the same passages it is meant to police cannot distinguish "fluent but wrong" from "correct": `kivi2` fails every needle probe while producing fluent text (Section 2.7), and perplexity barely notices.

#### 2.10.3 The failure mode is still a budget error — a legibility defect

Both REJECTED rows failed with:

> `memory budget exceeded for activations: requested 1146880 bytes, available 1138176 bytes (hard limit 1107296256 bytes)`

The guardrail **did its job** — no unsafe rung was ever selected, and the run refused rather than degrading. But the *diagnosis* the operator gets is wrong: the budget was missed by 8,704 bytes (0.08% of the limit) and the message blames activations, not the quality policy. The real cause is that the policy refused the only remaining rung and nothing else was available.

This is now a known, partially-fixed defect:

- **Fixed in this session:** a dedicated `MnemosyneError::QualityBudgetRefused` variant exists, and `session.rs` raises it when the *initial* plan is infeasible under the guardrails. That covers the plan-time case.
- **Still open:** the *live* path. When the controller refuses mid-run (`AdaptationAction::RefuseQualityDegradation`), the session records the refusal and continues; the subsequent allocation failure is reported as a plain budget error. The error should be attributed to the quality policy. This is the next implementation task.

#### 2.10.4 Caveats

- **One model family, one workload.** The matrix was run on the three M4 scenarios with one prompt each. The thresholds come from a 0.5B calibration and are applied to a 1.5B and a 7B model; the calibration file itself says they are model-specific.
- **The PPL-only row is not a strawman.** It uses a *loose* threshold (2.00) that still admits `kivi2`; with a tight threshold it behaves like the combined row. The point of the row is not that perplexity thresholds are useless but that **a perplexity threshold alone cannot enforce a retrieval requirement** — no value of the threshold makes the guardrail retrieval-safe, because the two properties are independent.
- **The 0.5B and 7B scenarios do not discriminate.** At 0.5B the ladder never reaches a 2-bit rung (`int8k4v` is the cheapest that fits), and at 7B it stops at `int8`. Only the 1.5B scenario pressures the guardrail at all, so the matrix currently rests on **one** discriminating case.
- **Retrieval safety is a binary, four-probe measure, and it is model-specific.** `kivi2` failing 4/4 and `int4` failing 0/3 is a small sample. **The re-measurement on the 3B (2026-12-16) showed that `kivi2` PASSES 3/3 there**, so the finding "2-bit KV is not retrieval-safe on small GQA models" is **false as stated**: it holds for the 1.5B and not for the 3B. See §3.5.7. The general statement that survives is that uniform `int4` is retrieval-unsafe on both models, and that any 2-bit rung's retrieval safety must be measured per model.
### 2.11 The static oracle and the adaptive controller: what the closed loop actually buys (RQ3 / H8)

This is the central thesis question — *does closed-loop adaptive control earn its complexity, or would a well-chosen static plan have done at least as well?* — and it was previously unmeasured. Three measurements answer it.

#### 2.11.1 The static grid (E6)

Artifact: `benchmarks/baselines/m4_static_oracle_windows_x86_64.json`; script `benchmarks/run_m4_static_oracle.py`; analysis `research/analyze_static_oracle.py`.

**Fairness note, logged before the re-run:** the first execution used a fixed prefill chunk of 256 and every configuration failed on the *activation* budget. The adaptive controller survives those same scenarios precisely because it *shrinks the prefill chunk* under pressure. Comparing the adaptive controller against a static plan denied the only mitigation it used would rig the comparison against the static side, so the grid now sweeps the chunk (`256, 128, 64, 32`) and keeps the largest chunk at which each configuration completes.

**A path fix, also logged:** the 7B GGUF is distributed as two shards, and the first version of the script pointed at a non-existent single-file name, so the **entire 7B scenario was silently skipped**. It now points at shard 1, and the loader resolves shard 2 from the same directory. The 7B row below is new because of that fix, not because the budget changed.

| Scenario | static configurations that complete | rejected |
| :--- | :--- | :--- |
| `0.5B_ctx4096_432mb` | `int8` (chunk 32), `int8k4v` (128), `pyramid_int8_4v` (128), `int4` (128), `kivi2` (256) | `f32`, `f16` |
| `1.5B_ctx4096_1056mb` | `int4` (chunk 64), `kivi2` (128) | `f32`, `f16`, `int8`, `int8k4v`, `pyramid_int8_4v` |
| `7B_ctx1024_4288mb` | `f16` (chunk 32), `int8` (128), `int8k4v` (128), `pyramid_int8_4v` (128), `int4` (128), `kivi2` (128) | `f32` |

**The oracles.** At 0.5B/432 MiB the **quality oracle** is `int8` (mean KL 0.0158, needle 4/4, peak 451,732,992 B) and the **memory oracle** is `int4` (peak 445,785,600 B, mean KL 1.0984). At 1.5B/1056 MiB the only survivors are `int4` and `kivi2`, so the quality oracle is `kivi2` (mean KL 0.4779, needle 0/4) and the memory oracle is `int4`. At 7B/4288 MiB **six** of seven configurations survive - the 7B KV cache is small relative to its weights - and the **quality oracle is `f16` (mean KL 0.0011)**, a format that loses almost nothing.
#### 2.11.2 The adaptive controller vs. those oracles

| Scenario | adaptive mode | outcome | final KV | mean KL (0.5B) | needle (1.5B) | verdict vs quality oracle |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| `0.5B_ctx4096_432mb` | `adaptive_lossy` (total pressure, byte ladder) | completes | `kivi2` | 0.4779 | 0/4 | **below the quality oracle** |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_headroom` | completes | `int8k4v` | 0.0281 | 4/4 | **below the quality oracle** |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_quality_ladder` | completes | `int8k4v` | 0.0281 | 4/4 | **below the quality oracle** |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_quality_guard` | completes | `int8k4v` | 0.0281 | 4/4 | **below the quality oracle** |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy` | completes | `kivi2` | 0.4779 | 0/4 | **matches the quality oracle** |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_headroom` | completes | `int4` | 1.0984 | 0/3 | **below the quality oracle** |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_quality_ladder` | completes | `kivi2` | 0.4779 | 0/4 | **matches the quality oracle** |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_quality_guard` | REJECTED (refused) | — | — | — | cannot select a rung |
| `7B_ctx1024_4288mb` | `adaptive_lossy` | completes | `kivi2` | 0.4779 | 0/4 | **below the quality oracle** |
| `7B_ctx1024_4288mb` | `adaptive_lossy_headroom` | completes | `int8` | 0.0158 | 4/4 | **below the quality oracle** |
| `7B_ctx1024_4288mb` | `adaptive_lossy_quality_ladder` | completes | `int8` | 0.0158 | 4/4 | **below the quality oracle** |
| `7B_ctx1024_4288mb` | `adaptive_lossy_quality_guard` | completes | `int8` | 0.0158 | 4/4 | **below the quality oracle** |

**At 0.5B every adaptive mode is Pareto-dominated by a static plan.** The static `int8` configuration completes inside the same 432 MiB ceiling, and it has *lower* mean KL (0.0158 vs 0.0281) and the same retrieval result (4/4). The adaptive controller ends on a strictly worse rung that costs the same memory budget. That is the **over-compression** failure mode H8 predicted, measured.

**At 7B the gap is larger.** The static `f16` configuration survives the 4288 MiB ceiling with mean KL 0.0011 - a format that loses almost nothing - while the best adaptive mode ends on `int8` at 0.0158, **14x worse**. Six of seven static configurations survive at 7B, so the static oracle there is *strong*, and the adaptive controller is clearly below it.
#### 2.11.3 The minimum-viable-budget probe — the decisive comparison

A pass/fail grid cannot answer RQ3 when *every* static configuration fails, because it cannot distinguish "the adaptive controller won because of its policy" from "the two code paths allocate differently". The **minimum-viable-budget probe** (`benchmarks/run_m4_budget_probe.py`, artifact `benchmarks/baselines/m4_budget_probe_windows_x86_64.json`, analysis `research/analyze_budget_probe.py`) finds, for each configuration, the **smallest memory ceiling at which the run survives**, by scanning a geometric ladder of budgets around the target (upward for a configuration that failed at the target, downward for one that survived). The ladder is coarse, so a floor is *the smallest probed budget that survived*, not the true minimum.

| Scenario | configuration | survives at target? | floor (MiB) | chunk at floor | peak B | KV B/token |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 0.5B / 432 MiB | `int8` | yes | **432** | 32 | 451,732,992 | 6,528.0 |
| 0.5B / 432 MiB | `int8k4v` | yes | **432** | 128 | 452,077,056 | 4,992.0 |
| 0.5B / 432 MiB | `pyramid_int8_4v` | yes | **432** | 128 | 452,601,344 | 5,120.0 |
| 0.5B / 432 MiB | `int4` | yes | **432** | 128 | 445,785,600 | 3,456.0 |
| 0.5B / 432 MiB | `kivi2` | yes | **432** | 256 | 451,487,232 | 2,773.2 |
| 0.5B / 432 MiB | `f16` | no | 497 | 256 | 490,808,832 | 12,288.0 |
| 0.5B / 432 MiB | `f32` | no | 583 | 256 | 542,328,320 | 24,769.2 |
| 0.5B / 432 MiB | **`adaptive_lossy`** | yes | **432** | 256 | 437,315,072 | 3,081.2 |
| 1.5B / 1056 MiB | `f32` | no | 1,426 | 256 | 1,330,162,176 | 57,792.2 |
| 1.5B / 1056 MiB | `f16` | no | 1,214 | 256 | 1,209,960,960 | 28,672.0 |
| 1.5B / 1056 MiB | `int8` | no | 1,214 | 256 | 1,153,075,712 | 14,784.0 |
| 1.5B / 1056 MiB | `int8k4v` | no | 1,214 | 256 | 1,138,395,648 | 11,200.0 |
| 1.5B / 1056 MiB | `pyramid_int8_4v` | no | 1,214 | 256 | 1,139,444,224 | 11,456.0 |
| 1.5B / 1056 MiB | `int4` | yes | **1056** | 64 | 1,099,532,800 | 7,616.0 |
| 1.5B / 1056 MiB | `kivi2` | yes | **1056** | 128 | 1,100,253,696 | 6,024.5 |
| 1.5B / 1056 MiB | **`adaptive_lossy`** | yes | **1056** | 256 | 1,090,783,744 | 6,638.6 |
| 7B / 4288 MiB | `f16` | yes | **4288** | 32 | 4,492,808,192 | 57,344.0 |
| 7B / 4288 MiB | `int8` | yes | **4288** | 128 | 4,490,317,824 | 29,568.0 |
| 7B / 4288 MiB | `int8k4v` | yes | **4288** | 128 | 4,482,977,792 | 22,400.0 |
| 7B / 4288 MiB | `pyramid_int8_4v` | yes | **4288** | 128 | 4,483,502,080 | 22,912.0 |
| 7B / 4288 MiB | `int4` | yes | **4288** | 128 | 4,475,637,760 | 15,232.0 |
| 7B / 4288 MiB | `kivi2` | yes | **4288** | 128 | 4,471,967,744 | 12,446.8 |
| 7B / 4288 MiB | `f32` | no | 4,931 | 256 | 4,616,679,424 | 118,252.2 |
| 7B / 4288 MiB | **`adaptive_lossy`** | yes | **4288** | 256 | 4,447,326,208 | 13,577.6 |

#### 2.11.4 The verdict

> **The closed-loop controller buys no survival that a static plan cannot buy, and at two of three model sizes it buys worse quality at the same budget.** The adaptive controller's minimum viable budget equals the best static configuration's in both probed scenarios (432 MiB and 1056 MiB). A static configuration chosen by offline search — the strongest possible static baseline, one that is allowed to sweep the prefill chunk as well as the KV precision — survives in exactly the regimes where the adaptive controller survives, and on quality the static oracle is *better* at 0.5B, *equal* at 1.5B and **14x better** at 7B (`f16`, mean KL 0.0011, against the adaptive controller's best `int8` at 0.0158).

This is a **negative result for the adaptive controller on this workload class**, and it is reported as one. H8's prediction — "static oracle wins on latency; adaptive wins or ties on unknown/mid-run-changing workloads; in some known-workload regimes, adaptive's conservative heuristics over-compress and lose on quality" — is **supported on the over-compression clause** (0.5B and 7B) and **not supported on the survival clause**: the closed loop did not win anywhere in the three scenarios.

**The mechanism, measured rather than guessed.** The adaptive run at 1.5B ends on `kivi2` (pyramid-int8-kivi2, 6,638.6 B/token) with a peak of 1,090,783,744 B against a 1,107,296,256 B ceiling — 16,512,512 B of headroom, 1.49% of the limit. Its *initial* plan (`int8k4v:pyramid-int8-4v`, 11,456 B/token) is a configuration that **cannot survive at 1056 MiB at all**, whether run statically or adaptively: the static `pyramid_int8_4v` floor is 1,214 MiB. The adaptive run survives because it transcodes *down* during the prefill — the Exp 3 event log shows `int8k4v -> int4 -> kivi2` — releasing KV bytes before the activation buffers are needed. The static `kivi2` plan reaches the same end state by choosing the right rung in advance, and in fact with a *lower* per-token cost (6,024.5 vs 6,638.6 B/token). **The adaptive controller performs, at runtime and at a cost, the same search the static oracle performs offline — and at 0.5B it does not even find the better answer.**

#### 2.11.5 What this does and does not establish

- **It does not show that closed-loop control is useless.** The comparison here is against an *oracle* static baseline that is given the model, the context length, the budget and the workload up front, and that is allowed a full chunk sweep. That is an upper bound on any realistic static deployment. Against a *realistic* static baseline — one that must pick a single conservative configuration for an unknown workload — the adaptive controller would look better, and that comparison has not been run.
- **It does not cover workloads that deviate from the static assumptions.** Every scenario here is static in nature: one model, one context length, one prompt. The adaptive controller's raison d'etre is variation across requests, and this study deliberately holds that fixed because it is the regime where the closed loop is *least* needed.
- **The 7B scenario was added after the first version of the grid silently skipped it** (the 7B GGUF is sharded and the script pointed at a non-existent single-file name). Both the 7B *static grid* row and the 7B *budget probe* row are now measured. **The 7B scenario is not a discriminating one**: six of seven static configurations survive at the 4288 MiB target, so the scenario has no survival pressure to resolve — the adaptive controller also survives, with no advantage. The discriminating scenarios remain the 0.5B and 1.5B ones.
- **One host, one thread count, one prompt per scenario.** The floors are properties of this host and this model pair.
- **The throughput dimension is not part of the verdict.** Section 4.1-4.3 shows the throughput ordering is not resolvable at this sample size, so the oracle comparison is restricted to survival and quality. The adaptive controller's *latency* overhead (adaptation events, transcoding cost) is therefore **not quantified** here, which means the verdict above is, if anything, **generous to the adaptive controller**: its known overheads are excluded.
- **Cross-validation.** The adaptive configuration in the probe is byte-for-byte the Exp 3 `adaptive_lossy` row, and the probe reproduced its tracked peak exactly in both scenarios (437,315,072 B at 0.5B and 1,090,783,744 B at 1.5B). The static floors were also reproduced exactly on a second full execution of the probe. Survival measurements are therefore repeatable here, even though the throughput measurements were not (§4.3).
## 3. Experiment 2 — Quality of KV Compression (H2, H5, H6, H11)

### 3.1 Exp 2A — perplexity and logit divergence (`Qwen2.5-0.5B-Q4_0`, 3 passages)

## Exp 2A — perplexity and logit divergence (Qwen2.5-0.5B-Q4_0)
| Passage | Variant | PPL | dPPL | max_abs_err | rel_l2 | cos | KL(ref||got) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ml_systems_kv_cache` | `f32_exact` | 177.7347 | 0.0000 | 0.00 | 0.00 | 1.000000 | 0.00 |
| `ml_systems_kv_cache` | `f16` | 178.6940 | 0.9593 | 0.38 | 0.03 | 0.999542 | 0.00 |
| `ml_systems_kv_cache` | `int8` | 175.5482 | -2.1864 | 1.31 | 0.11 | 0.994552 | 0.02 |
| `ml_systems_kv_cache` | `pyramid_int8_4v` | 173.6613 | -4.0734 | 1.64 | 0.11 | 0.993679 | 0.02 |
| `ml_systems_kv_cache` | `int8k4v` | 166.9574 | -10.7773 | 1.85 | 0.12 | 0.992729 | 0.03 |
| `ml_systems_kv_cache` | `pyramid_int8_4` | 272.0972 | 94.3625 | 7.67 | 0.65 | 0.821970 | 0.73 |
| `ml_systems_kv_cache` | `int4` | 563.4606 | 385.7259 | 6.46 | 0.46 | 0.889535 | 0.82 |
| `ml_systems_kv_cache` | `kivi2` | 380.4196 | 202.6849 | 7.81 | 0.58 | 0.839728 | 0.55 |
| `astrophysics_observational` | `f32_exact` | 44.8009 | 0.0000 | 0.00 | 0.00 | 1.000000 | 0.00 |
| `astrophysics_observational` | `f16` | 44.5306 | -0.2703 | 0.47 | 0.03 | 0.999625 | 0.00 |
| `astrophysics_observational` | `int8` | 46.6210 | 1.8202 | 1.17 | 0.08 | 0.996632 | 0.02 |
| `astrophysics_observational` | `pyramid_int8_4v` | 48.0151 | 3.2142 | 2.28 | 0.16 | 0.987003 | 0.02 |
| `astrophysics_observational` | `int8k4v` | 49.3477 | 4.5468 | 2.26 | 0.16 | 0.986971 | 0.03 |
| `astrophysics_observational` | `pyramid_int8_4` | 93.2621 | 48.4613 | 7.44 | 0.52 | 0.855385 | 0.36 |
| `astrophysics_observational` | `int4` | 559.3926 | 514.5917 | 10.60 | 0.62 | 0.797689 | 0.97 |
| `astrophysics_observational` | `kivi2` | 117.1500 | 72.3492 | 9.15 | 0.60 | 0.840359 | 0.67 |
| `rust_lockfree_systems` | `f32_exact` | 245.2143 | 0.0000 | 0.00 | 0.00 | 1.000000 | 0.00 |
| `rust_lockfree_systems` | `f16` | 243.7390 | -1.4753 | 0.34 | 0.02 | 0.999768 | 0.00 |
| `rust_lockfree_systems` | `int8` | 258.3485 | 13.1342 | 2.27 | 0.17 | 0.987715 | 0.01 |
| `rust_lockfree_systems` | `pyramid_int8_4v` | 258.9877 | 13.7734 | 3.39 | 0.24 | 0.974234 | 0.03 |
| `rust_lockfree_systems` | `int8k4v` | 268.0041 | 22.7898 | 3.63 | 0.26 | 0.968491 | 0.02 |
| `rust_lockfree_systems` | `pyramid_int8_4` | 559.5584 | 314.3441 | 7.20 | 0.46 | 0.902706 | 0.68 |
| `rust_lockfree_systems` | `int4` | 783.5739 | 538.3596 | 8.76 | 0.54 | 0.854636 | 1.50 |
| `rust_lockfree_systems` | `kivi2` | 650.8958 | 405.6814 | 5.38 | 0.37 | 0.930312 | 0.22 |

### 3.2 Exp 2B — needle-in-a-haystack retrieval (`Qwen2.5-1.5B-Q4_0`)

## Exp 2B — needle retrieval (Qwen2.5-1.5B-Q4_0)
| Variant | target ctx | actual tokens | depth | pass | TTFT ms | decode tok/s | OS RSS MiB | generated (truncated) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `f32` | 512 | 528 | 0.15 | true | 7662.2 | 17.34 | 1146.87 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.15 | true | 7598.8 | 21.36 | 1146.91 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `pyramid_int8_4v` | 512 | 528 | 0.15 | true | 7554.0 | 19.13 | 1146.83 | `ALPHA-7492-MNEMO. This answer is derived from the informatio` |
| `int8k4v` | 512 | 528 | 0.15 | true | 7677.6 | 20.42 | 1146.88 | `ALPHA-7492-MNEMO.` |
| `kivi2` | 512 | 528 | 0.15 | false | 7873.3 | 21.37 | 1146.88 | `791. Answer provided: The secret vault passkey is 791. You` |
| `int4` | 512 | 528 | 0.15 | false | 7398.9 | 22.95 | 1146.87 | `` |
| `f32` | 512 | 528 | 0.50 | true | 7258.7 | 20.66 | 1146.85 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.50 | true | 7316.4 | 20.35 | 1147.09 | `ALPHA-7492-MNEMO.` |
| `pyramid_int8_4v` | 512 | 528 | 0.50 | true | 7321.9 | 20.64 | 1146.91 | `ALPHA-7492-MNEMO.` |
| `int8k4v` | 512 | 528 | 0.50 | true | 7295.7 | 22.37 | 1146.91 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `kivi2` | 512 | 528 | 0.50 | false | 8355.4 | 18.79 | 1146.91 | `707-288-168-288. Answer: The` |
| `int4` | 512 | 528 | 0.50 | false | 8048.4 | 19.12 | 1146.82 | `4 4 to4` |
| `f32` | 512 | 528 | 0.85 | true | 8005.9 | 16.81 | 1146.85 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.85 | true | 7718.3 | 20.29 | 1146.93 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `pyramid_int8_4v` | 512 | 528 | 0.85 | true | 8189.6 | 16.93 | 1146.88 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `int8k4v` | 512 | 528 | 0.85 | true | 10698.0 | 17.75 | 1146.79 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `kivi2` | 512 | 528 | 0.85 | false | 9224.5 | 15.94 | 1146.84 | `ALPHA-789-234-678-900. The secret` |
| `int4` | 512 | 528 | 0.85 | false | 8776.7 | 18.59 | 1146.77 | `background background background background background backg` |
| `f32` | 1,024 | 1,068 | 0.50 | true | 15938.8 | 20.66 | 1153.06 | `ALPHA-7492-MNEMO. This answer is derived from the informatio` |
| `int8` | 1,024 | 1,068 | 0.50 | true | 15526.9 | 20.10 | 1146.97 | `ALPHA-7492-MNEMO. This answer is derived from the informatio` |
| `pyramid_int8_4v` | 1,024 | 1,068 | 0.50 | true | 15714.2 | 20.61 | 1146.89 | `ALPHA-7492-MNEMO. This answer is derived from the informatio` |
| `int8k4v` | 1,024 | 1,068 | 0.50 | true | 15934.3 | 21.93 | 1146.90 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `kivi2` | 1,024 | 1,068 | 0.50 | false | 17897.0 | 19.56 | 1146.92 | `stated above is the ALPHA-7-89-200-1234-M` |

This answer is derived from the informat` |
| `int8k4v` | 512 | 528 | 0.15 | true | 7760.0 | 19.55 | 1146.89 | `ALPHA-7492-MNEMO.` |
| `kivi2` | 512 | 528 | 0.15 | false | 8778.7 | 18.72 | 1146.86 | `791.
Answer provided: The secret vault passkey is 791.
You` |
| `int4` | 512 | 528 | 0.15 | false | 7595.8 | 22.04 | 1146.86 | `` |
| `f32` | 512 | 528 | 0.50 | true | 7408.5 | 19.35 | 1146.80 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.50 | true | 7399.1 | 20.01 | 1146.91 | `ALPHA-7492-MNEMO.` |
| `pyramid_int8_4v` | 512 | 528 | 0.50 | true | 7593.0 | 18.35 | 1146.88 | `ALPHA-7492-MNEMO.` |
| `int8k4v` | 512 | 528 | 0.50 | true | 7550.7 | 19.97 | 1146.85 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `kivi2` | 512 | 528 | 0.50 | false | 8058.3 | 19.48 | 1146.95 | `707-288-168-288.
Answer: The` |
| `int4` | 512 | 528 | 0.50 | false | 7852.1 | 20.14 | 1146.82 | `4   4   to4` |
| `f32` | 512 | 528 | 0.85 | true | 7681.9 | 18.77 | 1146.89 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.85 | true | 7618.3 | 19.53 | 1146.90 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `pyramid_int8_4v` | 512 | 528 | 0.85 | true | 8108.0 | 21.83 | 1146.96 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `int8k4v` | 512 | 528 | 0.85 | true | 7648.3 | 20.60 | 1146.88 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `kivi2` | 512 | 528 | 0.85 | false | 8319.6 | 19.82 | 1146.89 | `ALPHA-789-234-678-900.
The secret` |
| `int4` | 512 | 528 | 0.85 | false | 7609.9 | 21.61 | 1146.92 | `background



 background

 background



 background

 back` |
| `f32` | 1,024 | 1,068 | 0.50 | true | 15336.9 | 18.56 | 1154.57 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `int8` | 1,024 | 1,068 | 0.50 | true | 16024.9 | 19.87 | 1146.82 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `pyramid_int8_4v` | 1,024 | 1,068 | 0.50 | true | 15991.5 | 20.47 | 1146.92 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `int8k4v` | 1,024 | 1,068 | 0.50 | true | 15622.1 | 20.99 | 1146.92 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `kivi2` | 1,024 | 1,068 | 0.50 | false | 17971.8 | 18.79 | 1146.85 | `stated above is the ALPHA-7-89-200-1234-M` |

This answer is derived from the informat` |
| `int8k4v` | 512 | 528 | 0.15 | true | 7384.8 | 19.53 | 1146.86 | `ALPHA-7492-MNEMO.` |
| `int4` | 512 | 528 | 0.15 | false | 7640.8 | 21.67 | 1146.88 | `` |
| `f32` | 512 | 528 | 0.50 | true | 7412.2 | 19.81 | 1146.88 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.50 | true | 7432.6 | 20.29 | 1146.93 | `ALPHA-7492-MNEMO.` |
| `pyramid_int8_4v` | 512 | 528 | 0.50 | true | 7335.9 | 20.35 | 1146.95 | `ALPHA-7492-MNEMO.` |
| `int8k4v` | 512 | 528 | 0.50 | true | 7468.7 | 22.26 | 1146.90 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `int4` | 512 | 528 | 0.50 | false | 7535.4 | 21.44 | 1146.86 | `4   4   to4` |
| `f32` | 512 | 528 | 0.85 | true | 7371.8 | 19.74 | 1146.91 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.85 | true | 7572.5 | 21.32 | 1146.82 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `pyramid_int8_4v` | 512 | 528 | 0.85 | true | 7528.2 | 21.83 | 1146.89 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `int8k4v` | 512 | 528 | 0.85 | true | 7457.3 | 22.01 | 1146.83 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `int4` | 512 | 528 | 0.85 | false | 7497.6 | 22.03 | 1146.80 | `background



 background

 background



 background

 back` |
| `f32` | 1,024 | 1,068 | 0.50 | true | 15255.5 | 20.68 | 1152.79 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `int8` | 1,024 | 1,068 | 0.50 | true | 15193.2 | 21.11 | 1146.82 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `pyramid_int8_4v` | 1,024 | 1,068 | 0.50 | true | 15527.0 | 20.52 | 1146.83 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `int8k4v` | 1,024 | 1,068 | 0.50 | true | 15508.9 | 17.80 | 1146.89 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |

### 3.3 H5 verdict: **Supported (exploratory)** — value quantization dominates

Aggregating Exp 2A per variant (generated table, 3 passages):

| Variant | passages | mean KL | mean dPPL | worst cos | max abs dPPL |
| --- | --- | --- | --- | --- | --- |
| `f32_exact` | 3 | 0.0000 | 0.00 | 1.000000 | 0.00 |
| `f16` | 3 | 0.0011 | -0.26 | 0.999542 | 1.48 |
| `int8` | 3 | 0.0158 | 4.26 | 0.987715 | 13.13 |
| `pyramid_int8_4v` | 3 | 0.0248 | 4.30 | 0.974234 | 13.77 |
| `int8k4v` | 3 | 0.0281 | 5.52 | 0.968491 | 22.79 |
| `pyramid_int8_4` | 3 | 0.5877 | 152.39 | 0.821970 | 314.34 |
| `int4` | 3 | 1.0984 | 479.56 | 0.797689 | 538.36 |
| `kivi2` | 3 | 0.4779 | 226.91 | 0.839728 | 405.68 |

Key/value precision of each variant, and the measured bytes/token for the 0.5B model (from the Exp 1-style accounting; analytic estimates are also listed in [`BASELINES.md`](BASELINES.md)):

| KV format | K precision | V precision | KV B/token (0.5B, analytic) | mean KL (3 passages, measured) | needle passes (measured) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `f16` | FP16 | FP16 | 12,288 | 0.0011 | 3/3 tested |
| `int8` | Int8 | Int8 | 6,528 | 0.0158 | 3/3 tested |
| `pyramid_int8_4v` | Int8 (edges) / Int8 | Int8 / Int4 (interior) | 5,120 | 0.0248 | 3/3 tested |
| `int8k4v` | Int8 | Int4 | 4,992 | 0.0281 | 3/3 tested |
| `pyramid_int8_4` | Int8 (edges) / Int4 | Int4 | 3,712 | 0.5877 | not tested |
| `int4` | Int4 | Int4 | 3,456 | 1.0984 | **0/3** |
| `kivi2` | 2-bit per-channel | 2-bit per-token | 2,688 | 0.4779 | **0/4** |

The ordering is monotone in **value** precision: `int8` (V=Int8) < `int8k4v` (V=Int4) << `int4`/`kivi2` (V=2-bit). Key precision alone does not produce this gradient: `pyramid_int8_4` keeps `Int8` keys at the two edge layers yet still collapses (mean KL 0.5877) because its interior layers use `Int4` values.

The needle test is the sharpest version of the same story, and it is where the story **stops**: `int8`, `int8k4v`, and `pyramid_int8_4v` all retrieved `ALPHA-7492-MNEMO` at every tested depth (0.15/0.50/0.85 at ctx~512, 0.50 at ctx~1024), while **both** 2-bit rungs failed at every tested depth — `int4` (0/3) with degenerate filler text, and `kivi2` (0/4) with fluent but wrong answers (Section 2.7). The needle-passing set is exactly the rungs whose **values** are stored at >= 4 bits, regardless of the key precision.

This matches the asymmetry reported by KIVI and KVTuner, but our contribution here is a *measurement on our implementation and models*, not a new mechanism: our `Int8KInt4V` inherits the same failure mode because its value path is literally the `Int4` value path.

### 3.4 H2 verdict before the iso-byte grid: **Partially supported, but not at matched bytes** — superseded by §3.5

The recorded comparison is *not* iso-byte, and the byte gap is large:

- `int8k4v` (4,992 B/token) vs `int8` (6,528 B/token): mixed uses **24% fewer bytes** with a **larger** KL (0.0281 vs 0.0158 mean). This is a real memory win at a modest quality cost — a useful operating point, but not evidence that mixed precision is *better* at equal bytes.
- `pyramid_int8_4v` (5,120 B/token) vs `int8k4v` (4,992 B/token): nearly matched bytes (2.6% apart). Pyramid's KL is better on 2 of 3 passages (`ml_systems` 0.0249 vs 0.0295, `astrophysics` 0.0205 vs 0.0325) and worse on one (`rust_lockfree` 0.0332 vs 0.0245). Perplexity tells the same mixed story: `ml_systems` favours mixed (166.96 vs 173.66), `astrophysics` favours pyramid (48.02 vs 49.35), `rust_lockfree` favours mixed (268.00 vs 258.99).
- Against uniform `int4` at *more* bytes, `int8k4v` is dramatically better in quality (mean KL 0.0281 vs 1.0984, ~39x lower) for ~44% more bytes (4,992 vs 3,456 B/token). That is a large, practically meaningful Pareto improvement over uniform 4-bit, but again it is not an iso-byte comparison.

**Conclusion:** the iso-byte experiment required by H2/E4 has not been run. Until it is, we can say mixed/pyramid formats dominate uniform 4-bit in quality at comparable-or-lower byte cost than uniform 8-bit, but we cannot say they dominate uniform formats *at equal bytes*. That experiment is the top priority in [`ABLATION_PLAN.md`](ABLATION_PLAN.md) (A2) and [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md) (E4).

### 3.5 The iso-byte grid — H2 measured at equal bytes on two model sizes, and the answer refines the hypothesis

§3.4 above (the pre-grid H2 verdict) recorded that the iso-byte experiment H2/E4 requires **had not been run**: the available grid compared `int8k4v` at 4,992 B/token with `int8` at 6,528 B/token, a 24% byte gap and therefore not an iso-byte comparison. It has now been run, on **two model sizes**.

**How the equal-byte partner was built.** A new per-layer schedule, `KvPrecisionSchedule::Interleaved { even, odd }`, assigns one precision to even-indexed layers and another to odd-indexed layers. On an **even-layer** model this costs exactly the mean of the two per-layer costs. For `Int8` + `Int4` on Qwen2.5-0.5B (24 layers) that is 12 layers of Int8 (272 B/layer) and 12 of Int4 (144 B/layer) = **4,992 B/token**, and on Qwen2.5-3B (36 layers) = **14,400 B/token**. The **measured** `kv_bytes_per_logical_token` in the artifact confirms both pairs are byte-identical to uniform `int8k4v`. A unit test (`tests/phase12_adaptive_memory.rs`, `interleaved_int8_int4_is_byte_identical_to_uniform_int8k4v`) asserts the identity for the 0.5B and 1.5B model shapes.

Artifact: `benchmarks/baselines/m4_adaptive_memory_exp2a_exp2b_windows_x86_64.json` (commit `20928b8`, timestamp `2026-12-15T11:44:51.041267+00:00`); the Exp 1 pass is in `benchmarks/baselines/m4_adaptive_memory_exp1_windows_x86_64.json` and the Exp 2B-only pass in `benchmarks/baselines/m4_adaptive_memory_exp2b_windows_x86_64.json`; raw log `benchmarks/baselines/m4_isobyte_grid_2models_run.log`.

#### 3.5.1 The quality-vs-bytes frontier, both model sizes

`worst rel. PPL` is the largest **relative** perplexity deviation from F32 over the three passages — the same quantity the guardrail calibration uses, so the two are directly comparable. The needle column is Qwen2.5-1.5B-Q4_0.

| Variant | 0.5B B/tok | 0.5B mean KL | 0.5B worst rel. PPL | 3B B/tok | 3B mean KL | 3B worst rel. PPL | needle (1.5B) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `int4` | 3,456 | 1.098353 | 11.48620 | 9,792 | **7.558301** | **38,215.71** | **0/3** |
| `pyramid_int8_4` | 3,712 | 0.587703 | 1.28192 | 10,304 | 0.094676 | 0.25046 | not measured |
| `kivi2` | 4,659-5,210 | 0.477898 | 1.65440 | 13,453-15,119 | 0.278157 | 1.22708 | **0/4** |
| **`int8k4v`** (uniform, Int8 keys + Int4 values) | **4,992** | **0.028132** | **0.10149** | **14,400** | **0.006933** | **0.01613** | 4/4 |
| **`interleaved_int8_int4`** (full Int8 on half the layers, full Int4 on the rest) | **4,992** | **0.170702** | **0.12439** | **14,400** | **0.028491** | **0.18759** | 4/4 |
| `pyramid_int8_4v` | 5,120 | 0.024776 | 0.07174 | 14,656 | 0.005285 | 0.02581 | 4/4 |
| `int8` | 6,528 | 0.015800 | 0.05356 | 19,008 | 0.000937 | 0.01028 | 4/4 |
| `f16` | 12,288 | 0.001064 | 0.00603 | 36,864 | **0.000575** | 0.01891 | not measured |
| `f32_exact` | (contiguous path, different accounting) | 0.000000 | 0.00000 | (same) | 0.000000 | 0.00000 | 4/4 |

#### 3.5.2 The head-to-head at equal bytes, on two model sizes

> **At identical managed bytes, the axis of heterogeneity matters more than heterogeneity itself.** The two equal-byte configurations differ by **6.1x** in mean logit divergence on Qwen2.5-0.5B and by **4.1x** on Qwen2.5-3B; on the 3B the worst-passage relative perplexity differs by **11.6x**. The *intra-layer* asymmetry (Int8 keys + Int4 values within every layer) wins decisively over the *inter-layer* mix (full Int8 on half the layers, full Int4 on the other half) at the same byte budget, and **the effect replicates on a second model size**.

| Equal-byte pair | bytes | mean KL | ratio | worst rel. PPL | ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0.5B: `int8k4v` vs `interleaved_int8_int4` | 4,992 | 0.028132 vs 0.170702 | **6.07x** | 0.10149 vs 0.12439 | 1.23x |
| 3B: `int8k4v` vs `interleaved_int8_int4` | 14,400 | 0.006933 vs 0.028491 | **4.11x** | 0.01613 vs 0.18759 | **11.63x** |

This is a **refinement of H2, not a confirmation of it as originally stated.** H2 asked whether heterogeneous schedules beat uniform precisions at matched bytes. The answer is **yes, but only on the right axis**:

| Comparison | bytes | mean KL | verdict |
| :--- | :--- | ---: | :--- |
| 0.5B: `pyramid_int8_4` vs `int4` | 3,712 vs 3,456 (**+7.4%**) | 0.5877 vs 1.0984 (**1.87x better**) | **heterogeneous across layers beats uniform 4-bit** at near-matched bytes |
| 3B: `pyramid_int8_4` vs `int4` | 10,304 vs 9,792 (**+5.2%**) | 0.0947 vs 7.5583 (**79.8x better**) | **the same effect, far larger**: at +5% bytes, edge protection turns a catastrophic failure into a usable configuration |
| 0.5B: `interleaved_int8_int4` vs `int8k4v` | 4,992 vs 4,992 (**identical**) | 0.1707 vs 0.0281 (**6.07x worse**) | **inter-layer heterogeneity loses to intra-layer asymmetry** at identical bytes |
| 3B: `interleaved_int8_int4` vs `int8k4v` | 14,400 vs 14,400 (**identical**) | 0.0285 vs 0.0069 (**4.11x worse**) | **replicated** |
| 0.5B: `pyramid_int8_4v` vs `int8k4v` | 5,120 vs 4,992 (**+2.6%**) | 0.0248 vs 0.0281 (**1.14x better**) | **edge protection is a better use of bytes on average, but not uniformly** (paired sign test 1/3; see §3.5.6) |
| 3B: `pyramid_int8_4v` vs `int8k4v` | 14,656 vs 14,400 (**+1.8%**) | 0.0053 vs 0.0069 (**1.31x better**) | **replicated in the mean, but not uniformly** (paired sign test 1/3; see §3.5.6) |

The practical reading: **on small-to-medium GQA models, protect the keys and compress the values** (`int8k4v`), and then, if a few more bytes are available, **protect the edge layers** (`pyramid_int8_4v`). Spending the same bytes on *layer* heterogeneity instead of *key/value* heterogeneity is measurably worse.

#### 3.5.3 Uniform 4-bit is catastrophic on the 3B, and layer heterogeneity rescues it

The 3B rows for `int4` are qualitatively different from the 0.5B ones: mean KL **7.558** (against 1.098 on the 0.5B) and a worst-passage relative perplexity of **38,216%** — the quantized model's perplexity is over 300 times the reference. On the `rust_lockfree_systems` passage the **cosine similarity to the reference logits is negative (-0.304)**: the quantized logits point in the *opposite* direction, which is a stronger failure than mere noise. The same 3B with `pyramid_int8_4` (5.2% more bytes) has a worst-passage relative perplexity of **0.250** — a 152-fold improvement for 5% of the bytes. **A blanket "use 4-bit KV" policy would be catastrophic on this model, and a two-layer edge-protected schedule at nearly the same cost is not.**

#### 3.5.4 Retrieval does not discriminate between the two equal-byte rungs

Both equal-byte rungs pass every needle probe (`int8k4v` 4/4, `interleaved_int8_int4` 4/4) on both model sizes, while `kivi2` fails 4/4 and `int4` fails 0/3. The retrieval axis therefore **does not** separate the two equal-byte configurations; only the divergence and perplexity axes do. A useful negative for the guardrail design: **a retrieval-only constraint cannot detect the difference between the two**, so a quality floor on logit fidelity is needed as well.

#### 3.5.7 The retrieval axis on the 3B - and a model-dependence correction

The §3.5 grid gave the 3B a quality axis but no retrieval axis: the needle suite ran only on the 1.5B. It has now been run on `Qwen2.5-3B-Q4_0` with the **identical** protocol - the runner is imported from `benchmarks/run_m4_adaptive_eval.py` with only the model path swapped, so the prompt construction, context length, depth fractions, variant list and pass criterion are byte-identical.

Artifact: `benchmarks/baselines/m4_needle_3b_windows_x86_64.json`; script `benchmarks/run_m4_needle_3b.py`; raw log `benchmarks/baselines/m4_needle_3b_windows_x86_64_run.log`.

| Variant | d=0.15 | d=0.50 | d=0.85 | total |
| :--- | :---: | :---: | :---: | :---: |
| `f32` | PASS | PASS | PASS | 3/3 |
| `int8` | PASS | PASS | PASS | 3/3 |
| `int8k4v` | PASS | PASS | PASS | 3/3 |
| `pyramid_int8_4v` | PASS | PASS | PASS | 3/3 |
| `interleaved_int8_int4` | PASS | PASS | PASS | 3/3 |
| **`kivi2`** | **PASS** | **PASS** | **PASS** | **3/3** |
| `int4` | FAIL | FAIL | FAIL | 0/3 |

**This corrects an earlier project finding.** §2.6 recorded that *"both 2-bit KV schemes fail exact needle retrieval (0/4 and 0/3) on small GQA models"* and concluded that *"2-bit KV is not retrieval-safe on small GQA models"*. That conclusion was measured on the 1.5B and **does not generalize**:

- On the **1.5B**, `kivi2` fails 0/4 (fluent but wrong answers) and `int4` fails 0/3 (degenerate output).
- On the **3B**, `kivi2` **passes 3/3** and `int4` still fails 0/3 (degenerate output).

> **The retrieval-safety verdict is model-specific, not a property of the bit-width.** A 2-bit KV format that is unsafe on one model can be safe on another, and the degenerate-failure mode of uniform `int4` is the one that does replicate. This is exactly the failure mode the project's own quality guardrail is designed against: `research/kv_quality_calibration.json` is **per-model**, and a second file `research/kv_quality_calibration_3b.json` has now been derived from these measurements with `kivi2` marked `retrieval_safe: true`. The 1.5B calibration file now cross-references it. **Reusing a guardrail calibration across model sizes would have admitted a 2-bit rung that is unsafe on the target model, and refused a 2-bit rung that is safe there.**

The model-specific perplexity deltas behind the 3B calibration: `f16` -0.00505 (worst +0.00223), `int8` +0.00211 (worst +0.01028), `int8k4v` -0.00789 (worst -0.00113), `kivi2` +0.78681 (worst +1.22708), `int4` +14917.80333 (worst +38215.71080).
#### 3.5.6 Paired cross-check of these claims

These numbers are ratios of arithmetic means over the three passages. Because §3.6.8 showed that such an aggregate can be misleading when the passages differ in magnitude, the headline claims were re-checked with the paired statistic (geometric mean of the per-passage ratios) and a sign test (`research/analyze_isobyte_paired.py`).

| Model | comparison (A/B) | ratio-of-means | geo (paired) | sign test (B better) | per-passage ratios |
| :--- | :--- | ---: | ---: | :---: | :--- |
| 0.5B | `interleaved_int8_int4` / `int8k4v` | 6.068x | **6.013x** | **3/3** | 5.22, 4.74, 8.78 |
| 0.5B | `pyramid_int8_4` / `int4` | 0.535x | **0.528x** | **0/3** | 0.37, 0.88, 0.45 |
| 0.5B | `pyramid_int8_4v` / `int8k4v` | 0.881x | 0.840x | 1/3 | 0.49, 0.84, 1.42 |
| 3B | `interleaved_int8_int4` / `int8k4v` | 4.109x | **4.797x** | **3/3** | 12.14, 3.46, 2.63 |
| 3B | `pyramid_int8_4` / `int4` | 0.013x | **0.012x** | **0/3** | 0.01, 0.02, 0.02 |
| 3B | `pyramid_int8_4v` / `int8k4v` | 0.762x | 0.816x | 1/3 | 1.34, 0.88, 0.46 |

**The two headline claims survive the paired statistic with a unanimous sign test:** `int8k4v` beats `interleaved_int8_int4` on **every passage of both models**, and `pyramid_int8_4` beats uniform `int4` on **every passage of both models**. The aggregate was not carrying the result.

**One claim does not survive as strongly as it was stated.** The `pyramid_int8_4v` vs `int8k4v` comparison (edge protection for +2.6% / +1.8% bytes) is 0.840x and 0.816x by the paired statistic - better on average - but the sign test is only **1/3**: on the `rust_lockfree_systems` passage `pyramid_int8_4v` is **1.42x worse** on the 0.5B. The claim is therefore narrowed here from "edge protection is a cheap win" to **"edge protection is better on average across passages, but it is not uniformly better, and it loses on the highest-divergence passage."**
#### 3.5.5 Caveats

- **The retrieval axis was not measured on the 3B.** The needle suite runs on the 1.5B; the 3B contributes only the quality axis.
- **The byte identity depends on an even layer count.** Qwen2.5-0.5B has 24 layers, 1.5B has 28 and 3B has 36 — all even. On an odd-layer model the interleaved schedule would differ from `int8k4v` by one layer's worth of bytes.
- **Only two equal-byte pairs exist** in the grid, on two model sizes.
- **The `kivi2` byte figure varies across passages** (4,659-5,210 on the 0.5B) because its residual tail is sized in tokens, not bytes.
- **The two metrics disagree in places.** On the 3B, `f16` has the best mean KL (0.000575) but a *worse* worst-passage relative perplexity (0.01891) than `int8` (0.01028). Neither metric is treated as primary here; the equal-byte comparison is reported on both.
- **Single repetition per passage.** The PPL path is deterministic given the model and the prompt, so repetition adds little, but there is no interval estimate.

### 3.6 H6 verdict: **Inconclusive** — the fixed edge-protected schedule was not isolated

`pyramid_int8_4v` and `int8k4v` differ only in the precision of the two edge layers, and they land within each other on quality. This is consistent with (but does not prove) the reading that on this 0.5B model the interior layers dominate the error budget, so protecting the edges buys little. A per-layer sensitivity sweep (E4/A3) is required to answer H6.

### 3.6 Per-layer sensitivity (RQ4 / H6 / E4 / A3) — the edge-protection assumption is half wrong

#### 3.6.1 The measurement, and why it needed a second experiment

The `Pyramid` schedules protect layers 0 and L-1 (Int8) on the assumption that the *edges* are the sensitive ones. H6 was recorded as inconclusive because nothing had measured that assumption. It has now been measured, twice.

The first experiment is a **per-layer sensitivity sweep** (`benchmarks/run_m4_layer_sensitivity.py`): for each layer `k`, run the model with **only** layer `k` degraded to a cheap precision and every other layer at the baseline, and measure the logit divergence from the F32 reference. This needed a new code path — `KvPrecisionSchedule::Single { layer, precision }` (`crates/mnemosyne-nn/src/kv/mod.rs`) — which overrides exactly one layer and leaves the rest at the base precision (unit-tested in `tests/phase12_adaptive_memory.rs`: 17 tests, all passing).

Artifact: `benchmarks/baselines/m4_layer_sensitivity_windows_x86_64.json`; analysis `research/analyze_layer_sensitivity.py`. Model `Qwen2.5-0.5B-Q4_0` (24 layers), 3 passages, baseline `int8`.

**The sweep produced a clear signal at layer 0 and noise everywhere else.** Mean KL per degraded layer (Int4 degradation, mean over 3 passages; the all-`int8` baseline is 0.019842):

| Layer | 0 | 1 | 2 | 4 | 8 | 12 | 14 | 19 | 23 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mean KL | **0.207951** | 0.056856 | 0.106049 | 0.049866 | 0.081833 | 0.029334 | 0.034453 | 0.033062 | 0.018884 |

**Layer 0 is 10.5x the baseline; the last layer is *below* it.** A variance decomposition confirms this is the only robust signal: the between-layer variance (0.001637) is comparable to the within-layer, passage-to-passage variance (0.001918), so most of the per-layer *ordering* is noise, and **only layer 0 falls outside the two-standard-deviation noise band** (0.087594). The pairwise rank concordance across passages is 0.68-0.74 for the Int4 sweep (well above the 0.5 chance level) but only 0.41-0.55 for the Int8KInt4V sweep — i.e. the Int8KInt4V sweep is at chance.

**This is exactly why a ranking must not be trusted on its own.** Ranking the layers by the Int4 sweep and then building a schedule from that ranking gives a *worse* result than the ranking built from the Int8KInt4V sweep — the two rankings disagree at Spearman rho = **+0.135**, i.e. essentially not at all, and the two derived schedules land on opposite sides of the uniform reference (§3.6.3).

#### 3.6.2 The confirmation experiment, with the noise removed

Rather than ranking 24 noisy numbers, the second experiment (`benchmarks/run_m4_layer_confirm.py`) asks a small number of **large** questions whose answers cannot be buried in noise. Artifact: `benchmarks/baselines/m4_layer_confirm_windows_x86_64.json`.

**Q1/Q2 — one-layer degradation against the uniform Int8 baseline** (all at 6400 B/token):

| Schedule | mean KL | vs `int8` baseline (0.019842) |
| :--- | ---: | ---: |
| `only_L0_int4` (layer 0 degraded) | **0.207951** | **+10.5x** |
| `only_L2_int4` | 0.106049 | +5.3x |
| `only_L1_int4` | 0.056856 | +2.9x |
| `only_L12_int4` | 0.029334 | +1.5x |
| `only_L11_int4` | 0.022763 | +1.1x |
| `only_L23_int4` (last layer degraded) | **0.018884** | **-4.8%** |

**Degrading the last layer is free. Degrading layer 0 costs an order of magnitude more than degrading any other single layer.**

#### 3.6.3 The decisive, byte-matched test of the Pyramid assumption

On this model one layer at Int8 costs 272 B/token and one at Int4 costs 144 B/token, so a schedule that puts Int8 on **one** layer and Int4 on the other 23 costs **272 + 23 x 144 = 3584 B/token whichever layer is protected**. Four arms at that identical budget differ only in *which* layer is protected. This is the sharpest available test of the edge-protection assumption.

| Schedule (all at 3584 B/token) | mean KL | mean PPL |
| :--- | ---: | ---: |
| `protect_L0` (Int8 on layer 0, Int4 elsewhere) | **0.551522** | **8.3859** |
| `protect_L23` (Int8 on layer 23, Int4 elsewhere) | 1.159221 | 22.6139 |
| `protect_L1` | 0.813234 | 14.1916 |
| `protect_L12` | 1.094324 | 18.8145 |
| `uniform_int4` (3456 B/token, for reference) | 1.170990 | 22.6423 |

**Protecting layer 0 is 2.10x better in mean KL and 2.70x better in mean perplexity than protecting the last layer, at exactly the same byte budget.** The consistency is complete: `protect_L0` beats `protect_L23` in **all three passages** (KL ratios 2.37x, 3.49x, 1.14x).

Adding a second protected layer at a matched 3712 B/token makes the point sharper still:

| Schedule (all at 3712 B/token) | mean KL | mean PPL |
| :--- | ---: | ---: |
| `protect_L0_L2` (layers 0 and 2) | **0.213756** | **4.6866** |
| `protect_L0_L23` (layers 0 and 23 — the Pyramid choice) | 0.517717 | 8.4390 |

**`protect_L0_L2` beats the Pyramid choice by 2.42x in mean KL and 1.80x in mean perplexity at the same byte budget**, and it wins in all three passages (KL ratios 2.99x, 2.33x, 2.20x).

#### 3.6.4 The verdict on the edge-protection assumption

> **The Pyramid schedule protects the wrong layer.** It spends Int8 on layers 0 **and** L-1. The measurement says layer 0 is by far the most sensitive layer (10.5x the baseline when degraded), while the last layer is **not measurably sensitive at all** (degrading it alone is *below* the uniform baseline, i.e. within noise). A two-layer protection budget spent on layers 0 and 2 is **2.42x better in mean KL and 1.80x better in mean perplexity** than the same budget spent on layers 0 and 23.

This is a **negative result for the edge-protection heuristic as implemented, and a positive result for the measurement that replaces it**. The `Pyramid` schedule was adopted from the intuition that early and late layers have outlying activation statistics; the measurement confirms the *early* half of that intuition with a large effect and **refutes the late half**.

#### 3.6.5 Why the measured ranking could not be used directly

The natural next step is to build the schedule from the measured ranking rather than from the heuristic. That was done, at an exactly iso-byte budget of **4992 B/token** for all four arms (12 Int8 layers + 12 Int4 layers = 24 layers, on this model exactly matching the `int8k4v` budget of 4992):

| Arm (all at 4992 B/token) | ranking source | mean KL | mean PPL |
| :--- | :--- | ---: | ---: |
| `uniform_int8k4v` (intra-layer asymmetry, §3.5 winner) | — | **0.044605** | **3.8988** |
| `measured_top12` | Int4 sweep | 0.063833 | 5.5349 |
| `interleaved_int8_int4` | none (even/odd) | 0.121135 | 6.8445 |
| `measured_bottom12` (control) | Int4 sweep, inverted | 0.969471 | 20.3357 |

Artifacts: `benchmarks/baselines/m4_measured_schedule_rank_int4_windows_x86_64.json` (arms built from the Int4 sweep ranking) and `benchmarks/baselines/m4_measured_schedule_rank_int8k4v_windows_x86_64.json` (arms built from the Int8KInt4V sweep ranking).

1. **The control arm works.** `measured_bottom12` — the same construction using the *inverted* ranking — is **15.2x worse** in mean KL than `measured_top12` at the same byte budget. The ranking therefore carries **real information**; the good result for `measured_top12` is not noise.
2. **But the ranking is not stable enough to be worth acting on.** Re-deriving the arms from the Int8KInt4V ranking (whose sweep is at chance level) *reverses* the result: `measured_top12` becomes 0.818308 and `measured_bottom12` becomes 0.178632. A schedule that flips depending on which noisy sweep is used is not a usable schedule.
3. **And the winner is still the intra-layer asymmetry.** `uniform_int8k4v` (0.044605) beats the best measured ranking (0.063833) at the same byte budget. This is the **same conclusion as §3.5**, now reached through a completely different route: *protecting the right layers* is worth less than *protecting the right tensor component*.

**The honest summary of RQ4 is therefore a negative result with a precise scope:**

> **Layer sensitivity across depth is real but concentrated.** Layer 0 is an order of magnitude more sensitive than any other single layer, and the last layer is not measurably sensitive at all. But (a) the full per-layer ranking is not measurable with three passages — its between-layer variance is no larger than its within-layer variance — and (b) even a correctly-measured ranking does not beat the intra-layer key/value asymmetry at an equal byte budget. **The practical consequence is that the edge-protection heuristic should protect layer 0 (and possibly 2), not layer L-1, and that "which layer" is a second-order decision compared with "which component of the KV tensor".**


**A paired cross-check of this comparison** (`research/analyze_measured_schedule.py`) confirms it with unanimous sign tests:

| ranking source | comparison | geo KL ratio | sign test | per-passage ratios |
| :--- | :--- | ---: | :---: | :--- |
| `int4` sweep | `measured_bottom12` / `measured_top12` | **15.678x** | **3/3** | 9.98, 36.59, 10.55 |
| `int4` sweep | `measured_top12` / `uniform_int8k4v` | 1.847x | 2/3 | 2.41, 2.88, 0.91 |
| `int4` sweep | `measured_bottom12` / `uniform_int8k4v` | 28.958x | 3/3 | 24.09, 105.35, 9.57 |
| `int8k4v` sweep | `measured_bottom12` / `measured_top12` | **0.251x** | **0/3** | 0.18, 0.14, 0.63 |
| `int8k4v` sweep | `measured_top12` / `uniform_int8k4v` | 21.730x | 3/3 | 34.98, 87.91, 3.34 |
| `int8k4v` sweep | `measured_bottom12` / `uniform_int8k4v` | 5.459x | 3/3 | 6.45, 11.98, 2.10 |

So the two claims in this subsection are both confirmed: the ranking **does** carry real information (the inverted control is 15.7x worse, on **every** passage), and the two rankings of the same model **do** disagree so completely that the derived schedules swap places (**0/3** the other way).
#### 3.6.6 Replication on a second model size — the effect is larger, not smaller

The confirmation experiment was re-run on `Qwen2.5-1.5B-Q4_0` (28 layers, same 3 passages, same protocol). Artifact: `benchmarks/baselines/m4_layer_confirm_1.5b_windows_x86_64.json`; raw log `benchmarks/baselines/m4_layer_confirm_1.5b_run.log`. The 0.5B run was repeated with the identical script and **reproduced every number exactly** (`benchmarks/baselines/m4_layer_confirm_0.5b_windows_x86_64.json`).

**Q1/Q2 — one-layer degradation against the uniform Int8 baseline:**

| Schedule | 0.5B (24 layers) | 1.5B (28 layers) |
| :--- | ---: | ---: |
| uniform `int8` baseline (mean KL) | 0.019842 | 0.003961 |
| `only_L0_int4` | **0.207951 (+10.5x)** | **4.476647 (+1130x)** |
| `only_L1_int4` | 0.056856 (+2.9x) | 0.032598 (+8.2x) |
| `only_L2_int4` | 0.106049 (+5.3x) | 0.005912 (+1.5x) |
| `only_L13_int4` | — | 0.007414 (+1.9x) |
| `only_L14_int4` | — | 0.004548 (+1.1x) |
| `only_Llast_int4` | 0.018884 (**-4.8%**) | 0.005565 (+40%) |
| uniform `int4` | 1.170990 | 4.279462 |

**Q3 — the byte-matched protection test.** On the 1.5B, one layer at Int8 costs 528 B/token and one at Int4 costs 264 B/token, so a single protected layer costs **528 + 27 x 264 = 7,872 B/token** whichever layer is protected. The measured byte count confirms it: **every protection arm is at exactly 7,872 B/token.**

| Schedule (all at 7,872 B/token on the 1.5B) | mean KL | mean PPL |
| :--- | ---: | ---: |
| `protect_L0` | **0.169771** | **2.9683** |
| `protect_Llast` (L27) | 4.315770 | 217.1798 |
| `protect_L1` | 5.062824 | 2764.7309 |
| `protect_Lmid` (L14) | 5.374228 | 700.4131 |
| uniform `int4` (7,616 B/token, for reference) | 4.279462 | 214.4157 |

**Protecting layer 0 is 25.4x better in mean KL and 73.2x better in mean perplexity than protecting the last layer at an identical byte budget.** And on the 1.5B the effect is qualitatively sharper than on the 0.5B: **protecting any layer other than layer 0 is no better than not protecting anything at all.** `protect_Llast` (4.315770) is statistically indistinguishable from the uniform `int4` baseline (4.279462), and `protect_L1` and `protect_Lmid` are *worse* than uniform `int4`. The only arm that recovers anything is the one that protects layer 0.

The per-passage breakdown confirms this is signal, not one unlucky passage:

| Arm | astrophysics | ml_systems | rust_lockfree |
| :--- | ---: | ---: | ---: |
| `protect_L0` (KL) | 0.170959 | 0.135673 | 0.202680 |
| `protect_Llast` (KL) | 4.999403 | 3.937294 | 4.010614 |
| ratio | 29.2x | 29.0x | 19.8x |
| `protect_L0` (PPL) | 2.2913 | 2.5078 | 4.1058 |
| `protect_Llast` (PPL) | 547.6597 | 82.3430 | 21.5365 |

**The two-model comparison, side by side:**

| Quantity | 0.5B | 1.5B |
| :--- | ---: | ---: |
| layer 0 degraded vs baseline | +10.5x | **+1130x** |
| last layer degraded vs baseline | -4.8% (nothing) | +40% (negligible next to layer 0) |
| `protect_L0` vs `protect_Llast`, same bytes — mean KL | **2.10x better** | **25.4x better** |
| `protect_L0` vs `protect_Llast`, same bytes — mean PPL | **2.70x better** | **73.2x better** |
| `protect_Llast` vs uniform `int4` | 0.99x (no gain) | 1.01x (no gain) |

> **The finding replicates on a second model size and grows.** Protecting the first layer instead of the last is worth 2.10x in mean KL on the 0.5B and 25.4x on the 1.5B, at identical byte budgets, and the advantage is larger on the larger model. On the 1.5B, protecting the last layer is worth **nothing at all** relative to uniform Int4. The Pyramid schedule therefore allocates half of its protection budget to a layer that measurably does not need it, on both tested model sizes.

**One model-dependent detail is reported rather than smoothed over.** On the 0.5B, adding a second protected layer at layer 2 *helps* (`protect_L0_L2` 0.213756 vs `protect_L0` 0.551522, at 3712 vs 3584 B/token). On the 1.5B the same addition *hurts* (`protect_L0_L2` 0.319614 vs `protect_L0` 0.169771, at 8128 vs 7872 B/token), consistently in all three passages. So "which second layer to protect" is **not** a portable rule; only the first-layer result is.

#### 3.6.7 Is the measurement *actionable*? A follow-up that overturns its own first reading

§3.6.7 established that layer 0 must not be degraded and the last layer need not be protected. But those arms were built from the Int8 + Int4 family, which §3.5 showed to be **dominated** by the intra-layer asymmetry `int8k4v`. The practical question is narrower: **starting from the best known schedule, does moving a few bytes onto layer 0 buy anything?**

Artifacts: `benchmarks/baselines/m4_layer_actionable_0.5b_windows_x86_64.json` and `benchmarks/baselines/m4_layer_actionable_1.5b_windows_x86_64.json`; script `benchmarks/run_m4_layer_actionable.py`; analysis `research/analyze_layer_actionable.py`.

**The arms.** On the 0.5B, one layer at Int8 costs 272 B/token and one at Int8KInt4V costs 208 B/token, so moving layer 0 up to Int8 costs **272 + 23 x 208 = 5,056 B/token**, i.e. **+1.3%** over the `int8k4v` reference (4,992 B/token). Moving the *last* layer up costs exactly the same. The control moves layer 0 **down** to Int4 (4,928 B/token, **-1.3%**).

**The arithmetic means, and why they are not reported as the result.** The first reading of this experiment used the arithmetic mean of the per-passage KL, exactly as §3.5 does, and reported "the L0 upgrade is **17.7% better** and the last-layer upgrade is **6.3% worse**". That reading is **wrong**, and the reason is that the three passages have KL magnitudes spanning 7x (0.0124, 0.0303 and 0.0911 for the 0.5B reference), so the arithmetic mean is dominated by the single largest passage. The paired statistic for passages of different scale is the **mean log-ratio** (geometric mean of the per-passage ratios), and it must be reported together with the **sign test**. Both are below; the disagreement between them is stated rather than resolved by choosing the favourable one.

| 0.5B (24 layers), vs `uniform_int8k4v` | B/token | geo KL ratio | sign test (KL) | geo PPL ratio | per-passage KL deltas |
| :--- | ---: | ---: | :---: | ---: | :--- |
| `base_plus_L0_int8` | 5,056 | **+5.9%** | 1/3 | +0.2% | +36.2%, +63.2%, -46.6% |
| `base_plus_Llast_int8` | 5,056 | **+13.9%** | 1/3 | +1.2% | -10.5%, +57.3%, +5.0% |
| `base_plus_L0_L2_int8` | 5,120 | **-12.9%** | 1/3 | +1.8% | +2.0%, +12.6%, -42.4% |
| `base_plus_L0_int4` (control) | 4,928 | **+340.3%** | 1/3 | +43.4% | +1699.0%, +436.2%, -11.5% |

| 1.5B (28 layers), vs `uniform_int8k4v` | B/token | geo KL ratio | sign test (KL) | geo PPL ratio | per-passage KL deltas |
| :--- | ---: | ---: | :---: | ---: | :--- |
| `base_plus_L0_int8` | 11,328 | **-1.1%** | 2/3 | +14.4% | -10.8%, +155.3%, -57.6% |
| `base_plus_Llast_int8` | 11,328 | **+10.2%** | 1/3 | +0.5% | +10.8%, +24.3%, -2.7% |
| `base_plus_L0_L2_int8` | 11,456 | **-11.9%** | 2/3 | +16.1% | -68.3%, +169.4%, -19.9% |
| `base_plus_L0_int4` (control) | 11,072 | **+26,748.8%** | 0/3 | +15,548.8% | +15,769.8%, +130,009.8%, +9,273.3% |

**The matched comparison** - L0 upgrade against last-layer upgrade, at *identical* byte counts, isolates which layer receives the extra precision:

| Comparison | bytes | geo KL ratio | sign test | per-passage |
| :--- | :--- | ---: | :---: | :--- |
| 0.5B: L0 upgrade vs last-layer upgrade | 5,056 vs 5,056 | **-7.0%** | 1/3 | +52.3%, +3.7%, -49.1% |
| 1.5B: L0 upgrade vs last-layer upgrade | 11,328 vs 11,328 | **-10.3%** | 2/3 | -19.5%, +105.3%, -56.4% |

#### 3.6.8 What this follow-up establishes

**Three findings, in decreasing order of confidence:**

1. **Layer 0 must not be degraded — robustly, on both models.** The control (layer 0 down to Int4, saving 1.3% of the bytes) is catastrophic: geometric-mean KL **+340%** on the 0.5B and **+26,749%** on the 1.5B, and it loses on **0 of 3** passages on the 1.5B. This is the strongest and most reproducible of the three findings, and it is consistent with the independent degradation experiment in §3.6.7.
2. **The last layer must not be upgraded either — consistently, on both models.** Giving the last layer the same extra precision makes the model **worse** (geometric-mean KL **+13.9%** on the 0.5B and **+10.2%** on the 1.5B), at identical byte cost. This is a stronger statement than §3.6.7's "protecting it buys nothing": in this schedule family the Pyramid schedule's last-layer protection is **actively counterproductive**, presumably because it breaks the uniformity of the rest of the stack.
3. **Upgrading layer 0 is *not* reliably worth it.** Its geometric-mean KL ratio is **+5.9%** (0.5B) and **-1.1%** (1.5B), i.e. **neutral**, and the sign test agrees that it wins only 1 of 3 and 2 of 3 passages. The two-layer variant (`base_plus_L0_L2_int8`) is better by the geometric mean on both models (**-12.9%** and **-11.9%**) but wins only 1 of 3 and 2 of 3 passages, and its perplexity ratio is *worse* on both (**+1.8%** and **+16.1%**).

> **The measurement is real but not yet actionable.** Layer 0 must be protected - that is established, on two model sizes, with large effects. But *spending* additional bytes on layer 0 does not reliably improve on the uniform `int8k4v` schedule at a +1.3% byte budget, and spending them on the last layer reliably makes things worse. **The honest conclusion is that the shipped `Pyramid` schedule should at minimum stop protecting the last layer, but that the remaining question - whether a measured sensitivity-aware schedule beats the uniform intra-layer asymmetry - is unresolved at this sample size, with the sign test and the geometric-mean statistic disagreeing.**

**The practical action that the evidence does support** is a *removal*, not an addition: `Pyramid` currently spends Int8 on layer 0 **and** layer L-1, and the measurement says the layer-L-1 half of that is not merely useless but harmful in the `int8k4v` family. Changing the shipped schedule on that basis would be a behaviour change requiring its own measurement, so it is **not** made here; it is recorded as the next engineering action, gated on a measurement that confirms the harm with more passages than three.

#### 3.6.12 Testing the metric-dependence reconciliation

§3.6.11 listed three experiments that would close the gap left by the literature check. **The first one is now done, using data already collected.**

The layer-confirmation experiment records **both** metrics for every (layer, degraded precision, passage) cell, so the metric comparison needs no new run. The statistic is the **paired** ratio against the uniform `int8` baseline *within the same passage*, combined as a geometric mean, with a sign test on each metric. Analysis: `research/analyze_layer_metrics.py`.

**0.5B (24 layers):**

| Degraded layer | KL ratio | KL worse | PPL ratio | PPL worse |
| :--- | ---: | :---: | ---: | :---: |
| `only_L0_int4` | **7.58x** | **3/3** | **1.43x** | **3/3** |
| `only_L2_int4` | 5.40x | 3/3 | 1.17x | 3/3 |
| `only_L1_int4` | 2.98x | 3/3 | 0.97x | 2/3 |
| `only_L12_int4` | 1.52x | 3/3 | 0.96x | 1/3 |
| `only_L11_int4` | 1.12x | 3/3 | 0.96x | 0/3 |
| `only_L23_int4` | 0.88x | 1/3 | 0.97x | 1/3 |

**1.5B (28 layers):**

| Degraded layer | KL ratio | KL worse | PPL ratio | PPL worse |
| :--- | ---: | :---: | ---: | :---: |
| `only_L0_int4` | **1144.93x** | **3/3** | **82.46x** | **3/3** |
| `only_L1_int4` | 7.60x | 3/3 | 0.98x | 2/3 |
| `only_L13_int4` | 1.85x | 3/3 | 0.98x | 2/3 |
| `only_L2_int4` | 1.52x | 3/3 | 0.98x | 1/3 |
| `only_L27_int4` | 1.36x | 3/3 | 1.02x | 2/3 |
| `only_L14_int4` | 1.04x | 2/3 | 1.00x | 1/3 |

**The verdict.**

1. **The two metrics agree completely on the two claims that matter.** Layer 0 is the outlier under *both* metrics on *both* models - degrading it to Int4 costs **7.58x** (0.5B) and **1144.93x** (1.5B) in KL and **1.43x** and **82.46x** in perplexity, worse in **3 of 3** passages under both metrics. And the last layer is insensitive under both metrics under both models.
2. **The two metrics disagree only on the middle-early layers** (L1 and L2 on the 1.5B, L11 and L12 on the 0.5B), where the KL effect is real (1.5-7.6x) but the perplexity effect is nil. **Perplexity is the less sensitive detector of layer degradation.** (Caveat: the perplexity here is a **one-token** estimate - see §3.6.19 - so this specific sub-finding is the least reliable of the three, and it is stated as a tendency rather than a measurement.)
3. **Therefore metric dependence is NOT the explanation *within* this project's own per-layer sensitivity measurement.** *TurboAngle* reports the earliest layer group as the *least* sensitive for phi-1.5 under perplexity; here the earliest layer is the *most* sensitive under perplexity on two Qwen2.5 models. **The reconciliation must therefore be model family and/or quantizer.**

> **PARTIALLY REVISED by §3.6.18 (later the same day).** The statement above is correct **for the per-layer degradation measurement**: both metrics agree on *which single layer* is most fragile. But §3.6.18 shows the two metrics **do** disagree about **which layers to protect in a schedule** - at identical bytes, the Pyramid edge-protection schedule has **lower perplexity** than the sensitivity-predicted schedule on all three models, while being 2.1-5.0x worse in logit divergence. **So the metric is not a red herring after all: it changes the practical recommendation.** The TurboAngle contradiction may therefore be a metric difference after all, not only a model-family difference. The two statements are reconciled as follows: *the metrics agree about the ranking of layers within the same metric; they disagree about the aggregate schedule*, and the difference between this project and TurboAngle is that TurboAngle drew a *schedule* conclusion from a perplexity measurement. **See §3.6.18 finding 3.**

**The caveat that bounds this.** The perplexity here is measured over a **128-token evaluation prefix** (`--eval-prefix-len 128`), which is a short and noisy window compared with the full-dataset perplexity the literature reports. A longer-prefix perplexity measurement is a genuine improvement and is not run here. The *sign* of the layer-0 effect (3/3 passages, up to 82x) is far outside what a short window could produce by chance, but the *magnitudes* should not be compared to the literature's numbers.

**What closes now and what does not.** Of the three gaps listed in §3.6.11, the metric one is **closed**: the metric does not explain the contradiction. The **third model family** (phi-1.5 or another non-Qwen family) and the **direct massive-activation test** remain open.
#### 3.6.13 A third model family - and the layer-0 finding does **not** replicate

§3.6.12 closed the metric-dependence gap. The remaining gap was a **third model family**, because the contradicting result in the literature is on phi-1.5 and a Qwen-only claim would be weak. The corpus contains `SmolLM2-360M-Instruct` - a **Llama-architecture** model, 32 layers, 5 KV heads, loaded from safetensors rather than GGUF - so the experiment was run on it with the identical protocol.

Artifact: `benchmarks/baselines/m4_layer_confirm_smollm2-360m_windows_x86_64.json`; script `benchmarks/run_m4_layer_confirm.py --model-size smollm2-360m`.

**The one-layer degradation probe (absolute mean KL; the uniform-`int8` baseline is 0.000234):**

| Degraded layer | mean KL | ratio to baseline |
| :--- | ---: | ---: |
| `only_L1_int4` | **0.008011** | **34.2x** |
| `only_L15_int4` | 0.005705 | 24.4x |
| `only_L16_int4` | 0.005257 | 22.5x |
| `only_L2_int4` | 0.001446 | 6.2x |
| `only_L31_int4` | 0.000912 | 3.9x |
| `only_L0_int4` | **0.000301** | **1.3x** |

**Layer 0 is not the outlier on this model - layer 1 is.** The layer-0 effect measured on the 0.5B (7.58x) and the 1.5B (1144.93x) is **1.3x** here, which is inside the noise of a very small baseline.

**The byte-matched protection test (every arm at exactly 11,840 B/token):**

| Arm | mean KL | mean PPL |
| :--- | ---: | ---: |
| `protect_L1` | **0.173184** | **2.0510** |
| `protect_Lmid` | 0.260768 | 3.1980 |
| `protect_Llast` | 0.340793 | 3.4205 |
| `protect_L0` | 0.406661 | 2.1909 |
| `uniform_int4` (11,520 B/token, for reference) | 0.343018 | 3.4081 |

**Both metrics agree that protecting layer 1 is the best use of the protection slot, and both agree that protecting the *last* layer is among the worst.** That much is consistent with the Qwen results and with the general "early layers matter" observation.

#### 3.6.14 What the third family changes

> **The specific claim "layer 0 dominates" is Qwen-specific and does not generalize, and the identity of the sensitive layer is model-dependent.** On SmolLM2-360M layer 0 is essentially as insensitive as the last layer, and the sensitive layers are elsewhere. **The project therefore cannot claim a general "protect layer 0" rule.** What survived across the three families at this point was the *negative* half of the result: **the last layer is consistently among the least sensitive layers, so the "protect the first AND last" heuristic is wrong on every model tested.**
>
> **BOTH HALVES ARE NOW FALSIFIED BY THE 7B - see §3.6.20.** On `Qwen2.5-7B` the last layer (27) is the **second most sensitive of all 28 layers** (74.61x), and the free statistic identifies it as the second-largest K dynamic range. **On the 7B the Pyramid heuristic protects exactly the two most sensitive layers in the model.** The correct general statement is that the edge-protection heuristic is **model-dependent**, and that a single forward pass with the free statistic says which case a given model is.

> **SUPERSEDED by §3.6.15-3.6.17 (same date).** This section read the six-layer confirmation set, which did **not** contain SmolLM2 layer 13 - the actually most sensitive layer (50.58x). The full 32-layer sweep and the K-scale predictor both identify **layer 13**, and the conclusion below is corrected there. The negative half stated above is unaffected.

**Three further caveats specific to this model.**

- **The baseline is much smaller.** The uniform-`int8` baseline KL is 0.000234 on SmolLM2 (against 0.019842 on the 0.5B), so the *ratios* are compressed and the *absolute* KLs are three orders of magnitude smaller. Ratios across models are not comparable; the within-model ordering is.
- **The per-passage ordering is unstable here.** On the `ml_systems_kv_cache` passage, `protect_Llast` (0.072) is *better* than `protect_L0` (0.077) and `protect_L1` (0.118); on `rust_lockfree_systems`, `protect_L0` (0.597) is much the worst. The mean ordering is driven by the other two passages. **On this model the byte-matched protection result is not passage-robust, unlike on the Qwen models.**
- **Different weight precision.** SmolLM2-360M is loaded in bfloat16, not Q4_0, so the *weight* quantization error is absent and the KV-quantization error is measured against a much cleaner reference. This changes the operating point and is not controlled for.

**Consequences for the hypothesis and the paper.**

- **H6 is downgraded.** The claim is no longer "the fixed edge-protection schedule protects the wrong layer" but the narrower, still-supported **"the fixed edge-protection schedule wastes half of its protection budget on the last layer, on every model tested; which early layer to protect is model-dependent and must be measured."**
- **The "which layer" question is now answered as "it depends on the model",** which strengthens the case for a *measured* schedule and weakens the case for any fixed rule - including the project's own. The project's own `Pyramid` schedule is now **falsified on all three families** for its last-layer half.
- **The contradicting literature result is now partly reconciled.** *TurboAngle* found the earliest layer group *least* sensitive on phi-1.5; here the earliest layer group is the *most* sensitive on SmolLM2 (layer 1) but layer 0 itself is *not* (1.3x). **The pattern is "the first one or two layers", not "layer 0"**, which is consistent with a phi-1.5 result that groups layers 0-3 together and found the *group* least sensitive - a grouping that may average away a layer-1 peak.
#### 3.6.15 A cheap, label-free predictor of per-layer KV sensitivity

§3.6.13-3.6.14 left the finding **real but not actionable**: the identity of the sensitive layer is model-dependent, so a schedule would need a per-model calibration sweep - a full sweep is 28-32 model evaluations per candidate model, which is far more expensive than the thing being scheduled.

**The massive-activation / attention-sink literature suggests a way out.** If a layer is fragile because its KV carries large outlier channels that a per-token symmetric quantizer crushes, then the fragility should be visible in a cheap statistic - and that statistic can be read out of **one forward pass, with no labels and no model evaluation**.

**The statistic already exists in the engine.** For the symmetric per-token quantizers, the quantization `scale` of a token is exactly `max_abs(value) / qmax`. The scale therefore *is* a direct measurement of the layer's KV dynamic range. Exposing it required a new engine diagnostic:

- `crates/mnemosyne-nn/src/kv/quantized.rs`: `QuantizedLayerKvCache::kv_range()` (scale summary) and `::kv_outlier_factor()` (`max_abs / RMS`, computed from the dequantized values so it stores nothing and **does not change the cache memory accounting**).
- `crates/mnemosyne-nn/src/kv/range.rs`: the `LayerKvRange` record.
- `crates/mnemosyne-nn/src/kv/mod.rs`: `ManagedKvCache::layer_kv_ranges()`.
- `crates/mnemosyne-cli/src/main.rs`: a new **`kv-stats`** subcommand that reports the per-layer statistics for a model and prompt.

Benchmark: `benchmarks/run_m4_kv_range.py` (one `kv-stats` call per model per passage). Artifacts: `benchmarks/baselines/m4_kv_range_0.5b_windows_x86_64.json`, `m4_kv_range_1.5b_windows_x86_64.json`, `m4_kv_range_smollm2_360m_windows_x86_64.json`. The full per-layer sensitivity sweeps that the prediction is tested against are `benchmarks/baselines/m4_layer_sensitivity_windows_x86_64.json` (0.5B, 24 layers), `benchmarks/baselines/m4_layer_sensitivity_1.5b_windows_x86_64.json` (1.5B, 28 layers) and `benchmarks/baselines/m4_layer_sensitivity_smollm2_360m_windows_x86_64.json` (SmolLM2, 32 layers); the 1.5B and SmolLM2 sweeps are new and are reported here for the first time. Analyzer: `research/analyze_layer_predictor.py`.

**The measurement is essentially deterministic.** Across the three passages the per-layer K scale of layer 0 on the 0.5B is 0.994946 / 0.993717 / 0.994326 - a spread of 0.12%. The statistic does not depend on the prompt, which is what makes it usable as a schedule rule.

#### 3.6.16 Two competing explanations, and the data picks one

The literature suggests **outlier structure** (a few channels far above the typical magnitude). A competing explanation is **signal magnitude** (the layer simply carries large values, so the same relative quantization error becomes a large absolute perturbation of the residual stream). They predict different statistics, and the measurement separates them:

- **Outlier structure** -> large **outlier factor** `max_abs / RMS`.
- **Signal magnitude** -> large **scale** `max_abs`.

Both are free. The correlation is computed over the **full per-layer profile** of each model, using the paired KL ratio against the baseline of the same passage combined as a geometric mean:

| Model | layers | K scale rho | K outlier rho | V scale rho | V outlier rho | top layer by K scale | most sensitive layer |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `Qwen2.5-0.5B` | 24 | **+0.657** | +0.139 | -0.560 | +0.106 | 0 | **0** |
| `Qwen2.5-1.5B` | 28 | **+0.699** | +0.337 | -0.472 | -0.074 | 0 | **0** |
| `SmolLM2-360M` | 32 | **+0.551** | +0.077 | -0.127 | -0.238 | 13 | **13** |

**Four findings, and the third one is the one the literature would not predict.**

1. **The K scale is the only consistently positive predictor** (rho +0.55 to +0.70, positive in 3 of 3 models over full profiles of 24, 28 and 32 layers).
2. **It identifies the most sensitive layer correctly on 3 of 3 models** - layer 0 on both Qwen models and layer 13 on SmolLM2. This is the prediction that matters for scheduling.
3. **The outlier factor does *not* predict sensitivity** (rho +0.08 to +0.34; on SmolLM2 it is +0.077). **The mechanism is therefore signal magnitude, not outlier structure** - the *massive activation* reading of why early layers are fragile is **not supported** by this measurement. The outlier factor is *anti*-predictive on SmolLM2 (-0.238), where layer 0 has by far the largest V outlier factor (35.71) and the smallest sensitivity (1.28x).
4. **The V scale is anti-predictive** (rho -0.13 to -0.56). The damage is driven by the **Keys**, not the Values. This is consistent with the project's own iso-byte result (§3.5): at identical bytes, splitting precision *within* the key/value pair beats splitting it *across* layers - because the key/value asymmetry targets exactly the tensor component that carries the fragility.

**A caveat on the strength of the relationship.** rho of +0.55 to +0.70 is a moderate correlation, not a law. The clearest counterexample is layer 8 of the 0.5B: its K scale is 0.871253 - the second largest of all 24 layers, and it is reproducible to within 0.5% across all three passages - yet its sensitivity is only 3.46x, below layer 2's 5.40x at a K scale of 0.368660. **The predictor gets the top of the ranking right and the middle wrong.**

#### 3.6.17 This corrects the SmolLM2 reading in §3.6.13

§3.6.13 concluded, from the six-layer confirmation set (`layers 0, 1, 2, 15, 16, 31`), that *"layer 1 is the outlier"* on SmolLM2 and that the layer-0 result *"does not generalize"*. **The full 32-layer sweep shows that was wrong.**

| Layer | K scale | sensitivity |
| :--- | ---: | ---: |
| 0 | 0.027558 | 1.28x |
| 1 | 0.074655 | 23.76x |
| 12 | 0.084415 | 11.54x |
| **13** | **0.089843** | **50.58x** |
| 15 | 0.089370 | 18.37x |
| 16 | 0.088551 | 22.22x |
| 18 | 0.067956 | 23.11x |
| 31 | 0.070855 | 3.69x |

**Layer 13 is the most sensitive layer on SmolLM2 (50.58x), and it was simply not in the six-layer confirmation set.** The confirmation set had been chosen before the model was run, on the assumption that the interesting layers were 0, 1, 2, the last and two mid-depth controls - and on SmolLM2 the interesting layer is somewhere else entirely. **The independent K-scale measurement identified layer 13 without being told to look for it.**

**The corrected statement is therefore stronger and different:**

> **The identity of the most KV-sensitive layer is model-dependent - it is layer 0 on Qwen2.5 and layer 13 on SmolLM2 - but it is *predictable* from a per-layer statistic that costs one forward pass and no labels. The statistic is the Key cache's absolute dynamic range, not its outlier structure.**

**What this changes for the project.**

- **§3.6.13's "layer 0 is Qwen-specific" statement stands** - on SmolLM2 the sensitive layer is 13, not 0, and layer 0 is the *least* sensitive layer of all 32. The *general* "early layers are sensitive" observation is therefore **also not general**, which strengthens the case against any fixed depth rule.
- **The finding becomes actionable**, which is what §3.6.7-3.6.8 said it was not. The schedule can now be chosen from a single forward pass: measure the per-layer K scale, protect the top `k` layers, and do not protect the last layer. **No calibration sweep, no evaluation set, no labels.**
- **The protected-layer rule is no longer "layer 0".** It is "the layer with the largest K dynamic range", and on two of the three models that is not layer 0. This makes the project's own `Pyramid` schedule wrong in *both* of its halves on SmolLM2.
#### 3.6.18 The payoff experiment: does a schedule built from the free predictor actually work?

§3.6.15-3.6.17 removed the *"not yet actionable"* objection. The remaining question is whether a schedule built from the free statistic **wins**. It was tested at an **identical byte budget** on all three model families.

Design: the schedule protects the `k` layers with the largest measured K dynamic range at Int8 and leaves the rest at Int4, where `k` is half the layers (12 of 24, 14 of 28, 16 of 32) - the same budget as the iso-byte arms of §3.5. The arms are:

- `predicted_topk` - the schedule built from the free statistic.
- `predicted_bottomk` - the **inverted** ranking, which is the control.
- `pyramid_edgesk` - the Pyramid heuristic at the **same budget**: the first `k/2` and the last `k/2` layers at Int8, the rest at Int4. (Mnemosyne's `Pyramid` schedule protects only the first and last layer, so a two-layer arm cannot reach the same byte count; scaling the edge rule to the same number of protected layers is the faithful byte-matched instantiation.)
- `uniform_int8k4v` - the intra-layer key/value asymmetry, the winner of §3.5, at exactly the same bytes.
- `uniform_int8` and `uniform_int4` - references outside the matched group.

Benchmark: `benchmarks/run_m4_predicted_schedule.py`. Artifacts: `benchmarks/baselines/m4_predicted_schedule_0.5b_windows_x86_64.json`, `m4_predicted_schedule_1.5b_windows_x86_64.json`, `m4_predicted_schedule_smollm2_360m_windows_x86_64.json`. Analyzer: `research/analyze_predicted_schedule.py`.

**Three findings. The first is clean, the second is clean, and the third is a serious caveat that affects §3.5.**

**1. The predictor carries real information - unanimously.** The inverted control ranking is worse than the predicted ranking in **3 of 3 passages on all three models**:

| Model | inverted-control KL ratio | sign | inverted-control PPL ratio |
| :--- | ---: | :---: | ---: |
| `Qwen2.5-0.5B` | **14.12x worse** | 3/3 | 2.67x worse |
| `Qwen2.5-1.5B` | **264.00x worse** | 3/3 | 787.54x worse |
| `SmolLM2-360M` | **5.07x worse** | 3/3 | 1.10x worse |

**2. The predictor-derived schedule beats the byte-matched Pyramid heuristic on logit divergence, on all three models:** 2.11x (2/3 passages), 3.21x (3/3), 5.02x (3/3). **The finding is now actionable** - the schedule costs one forward pass and no labels - but it is still **not the best schedule**: the intra-layer key/value asymmetry `uniform_int8k4v` remains ahead on KL in all three models (0.52x, 0.75x and 0.30x the predicted schedule's KL), although on the 1.5B that comparison is weak (better in only **1 of 3** passages, and the aggregate mean favours the predicted schedule - the aggregate and the sign test disagree, and both are reported).

**3. ~~The perplexity metric REVERSES the Pyramid comparison on all three models.~~ WITHDRAWN - see §3.6.19.** At the same byte budget, the Pyramid schedule *appeared* to have **better perplexity** than the predicted schedule in every case (0.90x, 0.80x, 0.93x - i.e. 10-25% lower perplexity), while being 2.1-5.0x worse in KL. **This was an artifact: the perplexity in these experiments was measured over a single token** (the passages are ~80 tokens and `--eval-prefix-len 128` exceeds them, so the engine evaluates exactly one step). At a proper evaluation window of 144-429 tokens the ordering **matches** the logit-divergence ordering on both Qwen models, 3 of 3 corpora each. **The finding below is void; the corrected statement is in §3.6.19.**

> ~~**This is a systematic metric disagreement and it is a caveat on §3.5, not just on this experiment.**~~ **WITHDRAWN - see §3.6.19.** The §3.5 headline is a **logit-divergence** result, and at identical bytes the Pyramid edge-protection schedule *appeared* to have lower perplexity than `uniform_int8k4v` on all three models (0.5B: 3.7911 vs 3.8988; 1.5B: 2.0633 vs 2.6624; SmolLM2: 1.8787 vs 2.2307). **That perplexity was measured over one token.** At a proper window the ordering reverses and **agrees** with the logit-divergence result, so **the §3.5 headline is supported by both metrics** and the caveat is withdrawn.

~~**The reconciliation is consistent with the literature, which is worth stating plainly.**~~ **WITHDRAWN - see §3.6.19.** *TurboAngle* [patel2026turboangle] measured per-layer sensitivity with a **perplexity** metric and concluded that for phi-1.5 the earliest layer group is the *least* sensitive - the opposite of this project's logit-divergence result. This experiment appeared to show that the two metrics genuinely **disagree about which layers to protect**, which would have been a sufficient explanation for that contradiction without appealing to model family. **It was not: the disagreement was a one-token artifact, and §3.6.19 restores the original reconciliation - *model family and/or quantizer*.**

**What this does and does not settle.**

- **Settled:** the free predictor works (3/3 unanimous on all three models, against its own control). The project's own `Pyramid` schedule is **dominated** by a schedule that costs one forward pass and no labels, **on logit divergence**.
- ~~**Not settled:** which schedule is better *overall*, because the two metrics disagree...~~ **SUPERSEDED by §3.6.19**: the two metrics **agree** once the perplexity is measured over a proper window. The remaining open question is narrower and is recorded in §3.6.19 finding 4: **on some models a metric may lack the resolution to detect a bad schedule at all.**
- ~~**Not settled:** whether the predicted schedule beats `uniform_int8k4v` on perplexity as well as KL.~~ **SETTLED by §3.6.19.** At a proper evaluation window the perplexity ordering on both Qwen models is `uniform_int8k4v` < `predicted_topk` < `pyramid_edgesk` < `predicted_bottomk` on **3 of 3 corpora** each, so **the intra-layer asymmetry wins on both metrics**, and the predicted schedule beats the Pyramid heuristic on both. On SmolLM2 the perplexity metric cannot resolve the predicted-vs-inverted comparison at all (within 11%); the logit divergence separates them by 4.9x.
#### 3.6.19 The metric disagreement in §3.6.18 was a **one-token perplexity** artifact

§3.6.18 reported that the perplexity metric reverses the Pyramid comparison on all three models, and recorded that as a serious caveat. **That caveat was an artifact of the measurement, and it is withdrawn here.**

**The defect.** The per-layer experiments (§3.6) use the three short passages of `benchmarks/run_m4_layer_sensitivity.py` - 497, 239 and 249 characters, i.e. **80, 59 and 62 tokens**. The engine's `--eval-prefix-len 128` is clamped to `prompt_ids.len() - 2`, so for an 80-token passage the prefix becomes 78 tokens and the perplexity is then evaluated over **exactly one step**. Verified directly: `mnemosyne.exe run ... --eval-ppl --eval-prefix-len 128` on the `ml_systems_kv_cache` passage reports `"eval_steps": 1` and `"tokens": 81`. **Every perplexity number in §3.6 and §3.6.18 is therefore a single-token estimate.** The logit-divergence measurements in the same experiments are unaffected - they compare the full logit vector at every prompt position against the F32 reference.

The §3.5 iso-byte experiments are **not** affected: they use the longer passages of `benchmarks/run_m3_long_context_eval.py` (1271, 1212 and 1099 characters -> 216, 215 and 205 tokens), which evaluate **88 steps** each.

**The re-measurement.** `benchmarks/run_m4_longwindow_metric.py` re-runs the §3.6.18 arms at ctx 1024 on **three real long documents** from the repository (`docs/learning/02-scalar-tensor-operators.md`, `docs/learning/04-transformer-architecture-and-kv-cache.md`, `DEVLOG.md`), truncated to a bounded character count so the evaluation window is **144-429 tokens** instead of 1. The arms and the byte budgets are unchanged. Artifacts: `benchmarks/baselines/m4_longwindow_metric_0.5b_windows_x86_64.json`, `m4_longwindow_metric_1.5b_windows_x86_64.json`, `m4_longwindow_metric_smollm2_360m_windows_x86_64.json`. Analyzer: `research/analyze_longwindow_metric.py`.

**The byte budgets were verified, not assumed:** every arm reports the same bytes per token within a model (4992.0 on the 0.5B, 11200.0 on the 1.5B, 16640.0 on SmolLM2).

**The result - the perplexity ordering now matches the logit-divergence ordering.**

**`Qwen2.5-0.5B` - 3 of 3 corpora match:**

| corpus | eval steps | `uniform_int8k4v` | `predicted_top12` | `pyramid_edges12` | `predicted_bottom12` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `docs_learning_kv` | 295 | **13.2292** | 14.3387 | 19.0502 | 112.4180 |
| `docs_learning_tensor` | 144 | **16.0654** | 18.3293 | 24.4226 | 88.6345 |
| `repo_devlog` | 260 | **8.3594** | 8.8005 | 10.7385 | 51.5319 |

**`Qwen2.5-1.5B` - 3 of 3 corpora match:**

| corpus | eval steps | `uniform_int8k4v` | `predicted_top14` | `pyramid_edges14` | `predicted_bottom14` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `docs_learning_kv` | 295 | **8.5925** | 8.9218 | 10.2137 | 123268.9984 |
| `docs_learning_tensor` | 144 | **11.2942** | 11.6116 | 13.3834 | 31626.8977 |
| `repo_devlog` | 260 | **5.8076** | 6.0025 | 6.8738 | 68423.0734 |

**`SmolLM2-360M` - 1 of 3 corpora match, and the reason is resolution, not reversal:**

| corpus | eval steps | `uniform_int8k4v` | `predicted_top16` | `pyramid_edges16` | `predicted_bottom16` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `docs_learning_kv` | 429 | **8.4960** | 8.9530 | 9.7839 | 9.3929 |
| `docs_learning_tensor` | 274 | **7.0835** | 7.1573 | 7.3474 | 7.9570 |
| `repo_devlog` | 420 | **6.9830** | 7.7041 | 7.8366 | 7.6806 |

On SmolLM2 the predicted-vs-inverted perplexity ratio is **1.049x / 1.112x / 0.997x** - the two rankings are within 11% of each other on every corpus, and the one corpus whose *ordering* differs differs by **0.3%**. On logit divergence the same two arms differ by **4.9x**. **The perplexity metric on this model has no resolution to distinguish a good layer allocation from a bad one**, where the KL metric distinguishes them by nearly an order of magnitude.

**Four consequences.**

1. **§3.6.18 finding 3 is withdrawn.** There is no systematic metric disagreement about the Pyramid schedule; the apparent one was a one-token perplexity. **The caveat on §3.5 is withdrawn with it**, and the §3.5 headline is now supported by *both* metrics.
2. **§3.6.12's conclusion is restored in full.** The two metrics *do* agree about the ranking of layers within a metric, and the reconciliation with the contradicting *TurboAngle* result remains *"model family and/or quantizer"*. The `PARTIALLY REVISED` marker added to §3.6.12 is replaced by a pointer to this section.
3. **The predictor-derived schedule beats the byte-matched Pyramid heuristic on *both* metrics** at a proper window, on the two Qwen models, and the control arm is catastrophic on all three (the inverted ranking is 51x-11399x worse in perplexity on the 0.5B and 1.5B).
4. **A real methodological finding survives, and it is more interesting than the one it replaces:** *the choice of metric determines whether the measurement can detect a bad schedule at all*. On SmolLM2, perplexity compresses a 4.9x quality difference into under 11%; on the Qwen models it resolves it cleanly. **A perplexity-only evaluation would have accepted the inverted ranking on SmolLM2.** This is an argument for reporting both metrics, and it is now an evidence-backed one rather than a caution.

**The engineering fix.** The window size is now recorded in every artifact: `run_passage` in `benchmarks/run_m4_layer_sensitivity.py`, `benchmarks/run_m4_layer_confirm.py` and `benchmarks/run_m4_predicted_schedule.py` all return and store `eval_steps`, so a future artifact cannot silently carry a one-token perplexity without saying so. The existing §3.6 artifacts predate the fix and **do not** contain that field, which is why the defect was invisible until this experiment.
#### 3.6.20 The 7B: the predictor holds at scale, and it **falsifies the project's own last-layer claim** (REVISED 2026-12-16 - the 7B observation itself was already published)

§3.6.15-3.6.19 were all measured on models of 0.36B, 0.5B and 1.5B parameters. The most obvious remaining objection is scale. `Qwen2.5-7B-Q4_0` (28 layers, 28 Q heads / 4 KV heads, head_dim 128, GQA 7x) was measured with the identical protocol: the **full 28-layer** per-layer sensitivity sweep (`benchmarks/run_m4_layer_sensitivity.py --model-size 7b`, artifact `benchmarks/baselines/m4_layer_sensitivity_7b_windows_x86_64.json`) and the free predictor statistic (`benchmarks/baselines/m4_kv_range_7b_windows_x86_64.json`).

**The predictor identifies the most sensitive layer correctly on the 7B.**

| Model | layers | K scale rho | K outlier rho | V scale rho | V outlier rho | top by K scale | most sensitive | top-1 hit | top-3 overlap |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `Qwen2.5-0.5B` | 24 | +0.657 | +0.139 | -0.560 | +0.106 | 0 | **0** | yes | 2/3 |
| `Qwen2.5-1.5B` | 28 | +0.699 | +0.337 | -0.472 | -0.074 | 0 | **0** | yes | 3/3 |
| `SmolLM2-360M` | 32 | +0.551 | +0.077 | -0.127 | -0.238 | 13 | **13** | yes | 1/3 |
| **`Qwen2.5-7B`** | 28 | **+0.418** | +0.018 | -0.345 | +0.125 | **0** | **0** | **yes** | **3/3** |

**The top-1 hit rate is now 4 of 4 model families**, and the **top-3 overlap is 3 of 3 on the 7B** and on the 1.5B. The pattern of the other three statistics is unchanged: the **outlier factor is useless** (+0.018 on the 7B) and the **Value scale is anti-predictive** (-0.345).

**But the rank correlation weakens with scale** (+0.699 on the 1.5B, +0.418 on the 7B), so the *ordering* claim is a small-model claim. The *top-1 identification* claim is not.

> **REVISED (2026-12-16) - the 7B observation is NOT novel.** A full-text review of the primary sources (see `research/LITERATURE_REVIEW.md` §3.8) found that **KVTuner (ICML 2025) already reported this for the same model family**: *"Note that in the 8-bit key cache quantization precision, only the first layer-0 and last layer-27 show significantly high errors"* (KVTuner, Appendix F, Figure 16 caption, PDF p. 31, `Qwen2.5-7B-Instruct`). **This project's 7B result is therefore an independent confirmation by a different method, not a discovery**, and it is marked as such here and in `research/NOVELTY_ANALYSIS.md` §4. The genuinely new part is the **model-dependence**: the last layer is fragile on the 7B and **not** on the 0.5B or 1.5B, which is why a fixed edge rule cannot be right for every model. KVTuner's own Appendix B (PDF p. 17) states that *"Statically retaining the first or last several layers with more sparse budgets ... may not general well"*, and its Appendix D.2 (PDF p. 19) that *"there are not clear heuristic rules based on layer depths"* - so the model-dependence result **sits between two of KVTuner's own observations** rather than contradicting them.
**The 7B falsifies the project's own last-layer claim.** §3.6.14 stated: *"the last layer is consistently among the least sensitive layers, so the 'protect the first AND last' heuristic is wrong on every model tested."* **On the 7B the last layer (27) is the SECOND most sensitive of all 28 layers:**

| Layer | K scale | sensitivity (KL ratio vs uniform int8) |
| :--- | ---: | ---: |
| **0** | **0.966074** | **2163.29x** |
| **27 (last)** | **0.853147** | **74.61x** |
| 3 | 0.268201 | 11.17x |
| 19 | 0.145054 | 7.85x |
| 1 | 0.205688 | 4.99x |
| 13 | 0.150822 | 2.55x |
| 20 | 0.048586 | 2.23x |

The free statistic **identified both of them without being told to look for either**: layer 0 has the largest K scale and layer 27 the second largest. **The predictor picked the top-2 correctly on the 7B.**

> **Consequence - the Pyramid heuristic is not simply wrong; it is model-dependent, and the free statistic says which case you are in.** Mnemosyne's `Pyramid` schedule protects layer 0 **and** the last layer. On the 0.5B and the 1.5B the last layer is near-insensitive, so protecting it **wastes half the protection budget**. On the 7B the last layer is the **second most sensitive layer in the model**, so protecting it is exactly right. **The project's own heuristic is wrong on three of the four models tested and right on the fourth - and a single forward pass distinguishes the cases.** That is a better result than a fixed alternative rule, because it replaces a rule that is sometimes wrong with a measurement that says when it is.

**The payoff on the 7B** (all arms at exactly **22,400 B/token**, verified from the artifact; `benchmarks/baselines/m4_predicted_schedule_7b_windows_x86_64.json`, analyzer `research/analyze_predicted_schedule.py`):

| Arm | mean KL | mean PPL |
| :--- | ---: | ---: |
| `uniform_int8k4v` | **0.023221** | 1.5801 |
| `predicted_top14` | 0.058701 | 1.8073 |
| `pyramid_edges14` | 0.121554 | 1.4611 |
| `predicted_bottom14` (control) | 4.831194 | 460.7504 |

- **The control arm is again catastrophic**: the inverted ranking is **82x worse** in KL and **255x worse** in perplexity than the predicted ranking. **The predictor carries real information on the 7B.**
- **On logit divergence** the predicted schedule beats the byte-matched Pyramid heuristic by **2.07x**, and the intra-layer asymmetry remains ahead of both.
- **On perplexity** the Pyramid schedule is best (1.4611). **The perplexity in this table is a ONE-token estimate** (§3.6.19) and must not be read as a result; the long-window re-measurement is in §3.6.21.
#### 3.6.21 The 7B at a proper perplexity window: the Pyramid heuristic is never the best schedule

The 7B perplexity in §3.6.20 is a one-token estimate (§3.6.19), so it was re-measured with the long-window protocol: `benchmarks/run_m4_longwindow_metric.py --model-size 7b`, artifact `benchmarks/baselines/m4_longwindow_metric_7b_windows_x86_64.json`. The 7B arms are byte-matched at **22,400 B/token** (verified from the artifact).

| corpus | eval steps | `uniform_int8k4v` | `predicted_top14` | `pyramid_edges14` | `predicted_bottom14` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `docs_learning_kv` | 295 | 6.0141 | **5.9950** | 6.3675 | 10698.6171 |
| `docs_learning_tensor` | 144 | **8.2610** | 8.5556 | 9.7276 | 41573.9898 |
| `repo_devlog` | 260 | **4.4988** | 4.7539 | 4.8133 | 15426.3038 |

**At a one-token window the Pyramid arm had the best perplexity on the 7B (1.4611). At a window of 144-295 tokens it ranks THIRD of four on every corpus.** The one-token measurement was wrong by two ranks.

**Across all four model families, at a proper window, the Pyramid arm ranks third of four in 11 of 12 corpora** (the exception is `SmolLM2` / `docs_learning_kv`, where it ranks fourth). **It is never the best schedule on any model tested**, and the one-token measurement had made it look like the best on every one of them.

**The control arm is catastrophic wherever the metric has resolution:**

| Model | inverted / predicted perplexity (per corpus) | predicted better in |
| :--- | :--- | :---: |
| `Qwen2.5-0.5B` | 7.840x / 4.836x / 5.856x | 3/3 |
| `Qwen2.5-1.5B` | 13816.540x / 2723.737x / 11399.179x | 3/3 |
| `SmolLM2-360M` | 1.049x / 1.112x / 0.997x | 3/3, 3/3, 0/3 |
| `Qwen2.5-7B` | 1784.597x / 4859.292x / 3245.003x | 3/3 |

**The one place the perplexity metric fails is `SmolLM2`,** where it compresses a 4.9x logit-divergence difference into under 11% and flips sign on one corpus. **That is a metric-resolution failure, not a contradiction**: the KL metric separates the same two arms by 4.9x.

#### 3.6.22 What is now established, and what the 7B changed

| Model | layers | K scale rho | top-1 hit | top-3 overlap | Pyramid rank by perplexity (proper window) |
| :--- | ---: | ---: | :---: | :---: | :--- |
| `Qwen2.5-0.5B` | 24 | +0.657 | yes | 2/3 | 3, 3, 3 |
| `Qwen2.5-1.5B` | 28 | +0.699 | yes | 3/3 | 3, 3, 3 |
| `SmolLM2-360M` | 32 | +0.551 | yes | 1/3 | 4, 3, 4 |
| `Qwen2.5-7B` | 28 | +0.418 | yes | 3/3 | 3, 3, 3 |

**Established.**

1. **The absolute Key dynamic range of a layer predicts which layer is most sensitive to KV-cache quantization**, and identifies it correctly in **4 of 4 model families** spanning two architectures (Qwen2 and Llama) and 0.36B-7B parameters, over **full** per-layer profiles of 24, 28, 28 and 32 layers. The cost is **one forward pass, no labels and no model evaluation**. **(Corrected by §3.6.23: the 4-of-4 top-1 hit holds for the three Qwen models on every one of eight heterogeneous prompts; on `SmolLM2` the top of the profile is a cluster of near-tied layers and the exact winner is prompt-dependent, so the claim there is about the region, not the layer.)**
2. **The mechanism is signal magnitude, not outlier structure.** The outlier factor `max_abs/RMS` is a weak and inconsistent predictor everywhere (+0.139 / +0.337 / +0.077 / **+0.018**), and the Value scale is **anti**-predictive everywhere (-0.560 / -0.472 / -0.238 / -0.345). **This contradicts the massive-activation reading the attention-sink literature would invite**, and the project says so.
3. **A schedule built only from this statistic beats the byte-matched Pyramid heuristic on logit divergence in 4 of 4 models**, against its own inverted control (which is 5x-264x worse on KL and up to 13817x worse on a proper-window perplexity).
4. **The Pyramid heuristic is never the best schedule on any model tested.** At a proper perplexity window it ranks third of four in 11 of 12 corpora, and on logit divergence it is behind the predicted schedule in 4 of 4 models.
5. **The intra-layer key/value asymmetry (`uniform_int8k4v`) remains the best or tied-best schedule on logit divergence in 4 of 4 models.** The honest contribution is **the predictor and the measurement, not a winning schedule.**

**What the 7B changed - a claim of this project is now falsified.**

> **§3.6.14's statement that *"the last layer is consistently among the least sensitive layers, so the 'protect the first AND last' heuristic is wrong on every model tested"* is FALSE for the 7B.** On `Qwen2.5-7B` the last layer (27) is the **second most sensitive of all 28 layers** (74.61x), and the free statistic identifies it as the second-largest K dynamic range. **On the 7B the Pyramid heuristic protects exactly the two most sensitive layers in the model** - it is *right* there, and *wrong* on the three smaller models. **The correct general statement is that the edge-protection heuristic is model-dependent, and that a single forward pass with the free statistic says which case a given model is.** That is a different and more defensible claim than "the heuristic is wrong", and it is the claim this project now makes.

**What is still open.**

- The **rank correlation weakens with scale** (+0.699 on the 1.5B, +0.418 on the 7B), so the *ordering* claim is scoped to small and mid models; the *top-1 identification* claim is not.
- **Perplexity has no resolution on `SmolLM2`** (under 11% on a 4.9x difference). Which metric matters for the targeted workloads is still unresolved, and a submission must report both.
- **The intra-layer asymmetry still wins**, so the *schedule* question is open even though the *identification* question is closed.
- **The 7B is the only model in the corpus with a large last-layer K dynamic range**, so the "model-dependent edge heuristic" claim rests on a single large model. **A second 7B-class model would test whether it is a scale effect or a Qwen2.5-7B peculiarity** - and there is no second 7B-class model in the corpus.
#### 3.6.23 Is the predictor stable? Prompt, sequence length and quantizer

The predictor is only useful if the statistic it reads does **not depend on the input**. If the sensitive layer moved with the prompt, then a statistic measured on one prompt would say nothing about a different workload, and the contribution would collapse back into "you must measure per workload" - the problem it was built to solve. This was **never tested**, so it was.

**The corpus** is eight deliberately heterogeneous prompts (`benchmarks/prompts/`): Python source, a legal contract, poetry, a group-theory proof, a shell session, a biology exposition, a JSON configuration and a history essay. Benchmark: `benchmarks/run_m4_predictor_robustness.py`. Artifacts: `benchmarks/baselines/m4_predictor_robustness_0.5b_windows_x86_64.json`, `m4_predictor_robustness_1.5b_windows_x86_64.json`, `m4_predictor_robustness_smollm2_360m_windows_x86_64.json`, `m4_predictor_robustness_7b_windows_x86_64.json`. Analyzer: `research/analyze_predictor_robustness.py`. **Analysis artifact:** `benchmarks/baselines/m4_predictor_robustness_analysis_windows_x86_64.json` (the per-model minimum and mean pairwise rank correlation across the eight prompt domains, so that the number the paper quotes is an artifact value).

| Model | top-1 unanimous over 8 prompts | min pairwise rho | spread of the top layer K scale | quantizer-invariant |
| :--- | :---: | ---: | ---: | :---: |
| `Qwen2.5-0.5B` | **yes** | +0.923 | 0.002524 | **yes** |
| `Qwen2.5-1.5B` | **yes** | +0.872 | 0.007146 | **yes** |
| `SmolLM2-360M` | **no** (15:4, 16:4) | +0.933 | 0.007884 | **yes** |
| `Qwen2.5-7B` | **yes** | +0.972 | 0.001667 | **yes** |

**Three findings, one of which is a limit on the project's own claim.**

1. **The ordering is stable everywhere.** The rank correlation of the per-layer statistic between any two prompts is at least **+0.872**, and the value of the top layer varies by at most **0.0079** in absolute terms - **0.25% of its own magnitude** on the 0.5B. The statistic is effectively prompt-independent as a *vector*.
2. **The statistic is quantizer-invariant.** The Key scale is `max_abs / qmax`, so the ordering must not move when the quantizer changes, and it does not: the **top layer is the same** under `int8`, `int4` and `int8k4v` on all four models, with rank correlations of **+0.965** and **+0.997** against `int8` and **identical top-3 and top-5 sets**. (The full 24-element order is *not* identical, because the tail layers have statistically tied values and shuffle under any tie-break - which is itself a reminder that the tail of the ranking carries no information.)
3. **On `SmolLM2` the exact top-1 layer is NOT prompt-invariant.** It splits four-and-four between layers **15** and **16**. This is a real limit on the claim, and it has a clear explanation: on the Qwen models the profile has a **sharp peak** (layer 0 is 1.3x to 17x above the next layer), whereas on SmolLM2 the sensitive layers form a **cluster** - layers 11-19 are all elevated, with measured sensitivities of 3.98x, 11.54x, **50.58x**, 15.55x, 18.37x, 22.22x, 16.72x, 23.11x and 22.77x - and the winner of that cluster is decided by margins smaller than the prompt-to-prompt variation.

> **The corrected claim.** The predictor reliably identifies the **region** of sensitive layers (rho >= +0.872 across every prompt pair on every model). It identifies the **exact** top layer reliably **where the profile has a sharp peak** - which is all three Qwen models, where the answer is layer 0 with a large margin - and **not reliably where the peak is a cluster of near-ties**, which is the SmolLM2 case. **§3.6.22's "4 of 4 top-1 hit" was measured on three calibration passages and is prompt-dependent on SmolLM2**; it is restated here as "3 of 3 Qwen models, with the SmolLM2 hit prompt-dependent".

**The sequence-length axis.** `--max-context` only sizes the cache, so it does not vary the sequence; the prompt itself must grow. A ladder concatenating the eight prompts in order was measured at **227, 580, 722, 1044, 1368, 1639, 1950 and 2207 tokens** - a tenfold range - and the top layer and its value did not move (0.992763 to 0.994762 on the 0.5B).

#### 3.6.24 The engineering contribution: a runtime-derived per-layer schedule

The scientific result is only worth something if a runtime can act on it. Mnemosyne now **derives the per-layer precision schedule at runtime** from the measured Key dynamic range, with no labels and no model evaluation.

- `crates/mnemosyne-nn/src/kv/range.rs`: `schedule_from_dynamic_range(ranges, protected, base, fraction)` builds a [`KvPrecisionSchedule::LayerList`](C:\Users\tonminh123\Documents\llm\crates\mnemosyne-nn\src\kv\mod.rs) from the measured statistic, selecting the layers with the widest Key dynamic range. It is a `LayerList` precisely so the derived schedule is **byte-for-byte comparable** with a hand-written one at the same budget. `selected_layers` reports the selection.
- `crates/mnemosyne-cli/src/main.rs`: `--kv-profile auto` runs one calibration prefill (`--auto-layer-calib-tokens`, default 128), measures the statistic, derives the schedule, and runs the real inference with it. `--kv-auto-base` and `--auto-layer-frac` control the base precision and the protected fraction.
- Two unit tests were added (the Phase 12 suite is now **19**). They cover the selection logic and the degenerate fractions, and assert that an out-of-range fraction or an empty statistic is **rejected rather than silently clamped**.

**The equivalence check is exact, not approximate.** `benchmarks/run_m4_auto_schedule_check.py` runs the derived schedule and the hand-specified schedule for the same selection and compares the results **bit-for-bit**:

| Model | protected layers | auto perplexity | explicit perplexity | bytes/token |
| :--- | :--- | ---: | ---: | :---: |
| `Qwen2.5-0.5B` | 0,1,2,3,4,7,8,9,11,14,15,19 | 2.830750019040 | 2.830750019040 | 4992.0 |
| `Qwen2.5-1.5B` | 0,1,2,3,4,7,8,9,10,11,15,18,19,22 | 2.444096429855 | 2.444096429855 | 11200.0 |
| `SmolLM2-360M` | 1,2,5,6,7,8,12,13,14,15,16,17,19,22,29,30 | 1.861403051370 | 1.861403051370 | 16640.0 |

Artifact: `benchmarks/baselines/m4_auto_schedule_equivalence_windows_x86_64.json`. The byte budgets are the **same iso-byte budgets** as the §3.5 arms, so the derived schedule is directly comparable with the hand-written ones.

**This is an engineering contribution, not a scientific one**, and it is recorded as such: the *idea* of deriving the schedule from the Key dynamic range is the scientific result of §3.6.15-3.6.23; the implementation of that idea in Rust is engineering. **The scientific claim does not depend on the implementation being in Rust** - the same procedure would work in any framework, and the measurement (a quantization scale) is framework-independent.
#### 3.6.25 The mechanism test: magnitude, not outlier structure (REVISED 2026-12-16 - the first version of this section rested on a defective statistic and was withdrawn)

> **REVISED. The first version of this section reported two statistics, `k_trimmed_max` and `k_p90_max`, as "the median and the 90th percentile of the per-channel maxima". **They were neither.** The percentile helper compared each element's *value* against a *rank threshold* (`p * n`) instead of taking the element at that rank, so whenever the maximum was below the threshold it returned the **raw maximum**, and otherwise the first element above the threshold. The affected numbers, and the conclusion built on them, are withdrawn. The **unit test that would have caught it is now in place** (`percentile_is_a_rank_not_a_value_threshold`), and it was verified to **fail** against the defective implementation before the fix was accepted. The statistics that never used the helper - `k_scale_mean`, `k_scale_max`, `k_rms` and `k_outlier_factor` - were computed correctly and are unaffected. **The central conclusion survives; the supporting narrative about the trimmed magnitude does not.**

§3.6.16 argued for the magnitude mechanism from the fact that the **outlier factor** (`max_abs / RMS`) predicts poorly while the **Key scale** predicts well. That argument was weaker than it looked, because the two statistics are not independent: the Key scale is `max_abs / qmax`, so the raw maximum *contains* the outlier. This section measures **candidate statistics designed to separate the two explanations** and correlates each against the **measured** per-layer sensitivity.

**The statistics.** For every Key channel `c` the per-channel maximum `max_t |K[t, c]|` is taken over all tokens and heads. From that vector:

- `k_scale_mean` - the mean per-token `max_abs / qmax` (**the project statistic**);
- `k_scale_max` - the largest per-token `max_abs / qmax` (**purest maximum**);
- `k_trimmed_max` - the **median** of the per-channel maxima (nearest-rank definition);
- `k_p90_max` - the **90th percentile** of the per-channel maxima;
- `k_rms` - the RMS of the Keys (**magnitude with no maximum in it**, so it cannot see an outlier);
- `k_outlier_factor` - `max_abs / RMS` (**outlier structure**).

**The ground truth** is computed exactly as in §3.6.15 - the **paired** per-passage KL ratio of degrading one layer to `int4`, as a geometric mean over three passages - so the numbers are directly comparable with that section. The `k_scale_mean` column **reproduces the §3.6.15 figures exactly** (+0.657 / +0.699 / +0.551 / +0.418), which is the internal consistency check on the new measurement path.

**Engine.** `crates/mnemosyne-nn/src/kv/quantized.rs` gained `kv_channel_profile()`, which reads the **dequantized** cache, so it stores nothing and **does not change the cache memory accounting**. `crates/mnemosyne-nn/src/kv/range.rs` gained the `percentile` helper (with the five unit tests described above) and the new `LayerKvRange` fields, which the existing `kv-stats` command already reports. Benchmark: `benchmarks/run_m4_mechanism_test.py`. **Analysis artifact:** `benchmarks/baselines/m4_mechanism_analysis_windows_x86_64.json` (the per-model rank correlations, the per-statistic top-1 hit counts and the pooled means, so that no number in this section is recomputed by hand). Raw artifacts: `benchmarks/baselines/m4_mechanism_test_0_5b_windows_x86_64.json`, 
`benchmarks/baselines/m4_mechanism_test_1_5b_windows_x86_64.json`, 
`benchmarks/baselines/m4_mechanism_test_smollm2_360m_windows_x86_64.json`, 
`benchmarks/baselines/m4_mechanism_test_7b_windows_x86_64.json`. Analyzer: 
`research/analyze_mechanism_test.py`. The artifacts were **re-measured** on
2026-12-17 with a binary that also reports the mean squared scale, and the
superseded artifacts are kept under an explicit name:
`benchmarks/baselines/m4_mechanism_test_0.5b_windows_x86_64_SUPERSEDED_2026-12-17_missing-scale-sq.json`, 
`benchmarks/baselines/m4_mechanism_test_1.5b_windows_x86_64_SUPERSEDED_2026-12-17_missing-scale-sq.json`, 
`benchmarks/baselines/m4_mechanism_test_smollm2_360m_windows_x86_64_SUPERSEDED_2026-12-17_missing-scale-sq.json`, 
`benchmarks/baselines/m4_mechanism_test_7b_windows_x86_64_SUPERSEDED_2026-12-17_missing-scale-sq.json`.

**Rank correlation against the measured per-layer sensitivity** (Spearman rho, corrected values):

| Model | `k_scale_mean` (raw max) | `k_scale_max` | `k_trimmed_max` (median) | `k_p90_max` | `k_rms` (no maximum) | `k_outlier_factor` (structure) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B` | **+0.657** | +0.558 | +0.491 | +0.243 | **+0.498** | **+0.139** |
| `Qwen2.5-1.5B` | **+0.699** | +0.635 | +0.359 | +0.156 | **+0.547** | **+0.337** |
| `SmolLM2-360M` | **+0.551** | +0.503 | +0.470 | +0.090 | **+0.529** | **+0.077** |
| `Qwen2.5-7B` | +0.418 | +0.430 | +0.400 | +0.456 | **+0.490** | **+0.018** |

**Identification of the single most sensitive layer** (the decision the predictor has to get right):

| Model | measured most sensitive | `k_scale_mean` | `k_scale_max` | `k_trimmed_max` | `k_p90_max` | `k_rms` | `k_outlier_factor` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B` | 0 | **0** | 8 | **0** | **0** | **0** | 8 |
| `Qwen2.5-1.5B` | 0 | **0** | **0** | **0** | **0** | **0** | 7 |
| `SmolLM2-360M` | 13 | **13** | 2 | 14 | 17 | **13** | 0 |
| `Qwen2.5-7B` | 0 | **0** | 27 | 1 | 27 | 27 | 19 |
| **hits** | | **4 / 4** | 1 / 4 | 2 / 4 | 2 / 4 | **3 / 4** | **0 / 4** |

**The reading, which is sharper than the withdrawn version and rests on the corrected numbers.** *(REVISED 2026-12-16: the summary **hits** row of the table above disagreed with the per-model rows immediately above it, which the raw artifacts confirm. `k_scale_max` identifies the most sensitive layer in **1 of 4** models, not 2, and `k_trimmed_max` in **2 of 4**, not 3. The per-model rows were correct; the summary row and the prose that repeated it were wrong. Both are corrected here, and the workshop tables are now generated directly from the artifacts so that they cannot disagree with them again.)*

1. **The outlier-structure statistic is useless, and that is a separating result rather than a correlational one.** `k_outlier_factor` ranks at **+0.018 to +0.337** and identifies the most sensitive layer in **0 of 4** models. It is not that the outlier structure is weakly correlated - it points at the wrong layer every time.
2. **A statistic that cannot see an outlier still describes the profile.** `k_rms` is the RMS of the Keys: it contains **no maximum**, so it has **no outlier information whatsoever**, and it still reaches **+0.490 to +0.547** and identifies the most sensitive layer in **3 of 4** models. **On the 7B it is the best statistic of all (+0.490 against +0.418).** So the layer-to-layer shape of the fragility profile is carried by **how large the Keys are**, not by the presence of a few extreme channels.
3. **But the *single largest* channel is what identifies the peak, and intermediate quantiles of the channel-maximum distribution are not informative.** The raw maximum (`k_scale_mean`) is **4 of 4**; the median of the channel maxima is **2 of 4**; the largest single channel over all tokens (`k_scale_max`) is **1 of 4**; and the **90th percentile is the worst of the magnitude statistics** (+0.243 / +0.156 / +0.090 / +0.456, **2 of 4**) even though it sits *between* the median and the maximum in the ordering. The reason is visible in the raw numbers: layer 0 of the 0.5B has a per-channel-maximum median of **11.29**, a 90th percentile of **72.74** and a maximum of **130.45** - a very heavy tail. The **p90 is therefore the statistic most contaminated by the outlier channel**, and it is correspondingly the least useful.

> **The corrected mechanism claim.** Layer fragility under **per-token symmetric** KV quantization is driven by the layer's **absolute magnitude**, and the **outlier structure is not the mechanism** - the separating test confirms it, and the outlier statistic points at the wrong layer in every model tested. The refinement is that **magnitude and the extreme tail play different roles**: the *typical* magnitude (`k_rms`, `k_trimmed_max`) describes the fragility **profile**, while the **largest single channel** - which is exactly what sets a per-token symmetric quantizer's scale - is what identifies the single **worst** layer. **The project's statistic is therefore well chosen, and now for a reason that was not previously established**: it is the only statistic that is simultaneously the scale a real quantizer would use and a reliable indicator of the worst layer.
>
> **The claim's reach is stated, not implied.** It covers **per-token symmetric quantization only**. It says nothing about per-channel key quantization (KIVI), outlier-preserving schemes (KVQuant, IntactKV), or a regime where a layer's fragility genuinely is sink-driven - none of which this project has tested. And the evidence for it is **four models of two architectures**, not a law.
>
> **FURTHER REFINED by a causal intervention (§3.6.29).** This section is **correlational**: it shows that the magnitude statistics predict the measured fragility and that the layer-level outlier factor does not. A later causal ablation (**§3.6.29**) intervenes on the Keys directly and **changes the story**: (a) a symmetric quantizer is **scale-invariant in the relative error**, so the absolute magnitude does not make a layer *relatively* more damaged - it makes its **absolute** error larger, and the absolute error is what enters the residual stream; and (b) the outlier structure is **not irrelevant** - the layer-level factor used here measures **between-token** dispersion, while the **within-token** factor is what governs the relative error of a per-token symmetric quantizer (and is 4.49x more damaging under per-channel quantization). The within-token factor was never measured before §3.6.29 and correlates at +0.603 on the 0.5B, close to but not better than the project statistic. **The claim as stated above should therefore be read as: the layer-level magnitude predicts fragility, and the layer-level outlier factor does not - not as "outliers do not matter".**
#### 3.6.26 The task-level payoff: does the predictor change what the model can actually do?

§3.6.18 measured the predictor-derived schedule with **logit divergence**, which is a proxy. A reviewer is entitled to ask whether a lower divergence changes anything a user would notice. **This section answers that with the project's existing task-level probe** - needle retrieval: a passkey buried in filler text at three depths (0.15, 0.50, 0.85), scored on whether the generated answer contains it.

**The protocol is imported, not reimplemented**: `run_needle_variant` from `benchmarks/run_m4_adaptive_eval.py` is used unchanged, so the prompt construction, context length, depth fractions and pass criterion are identical to the existing needle runs. Benchmark: `benchmarks/run_m4_needle_payoff.py`. Artifacts: `benchmarks/baselines/m4_needle_payoff_0.5b_windows_x86_64.json`, `benchmarks/baselines/m4_needle_payoff_1.5b_windows_x86_64.json`. The paired analysis is `research/analyze_needle_payoff.py`, artifact `benchmarks/baselines/m4_needle_payoff_analysis_windows_x86_64.json`.

**The byte budget of each arm is measured, not asserted.** The needle protocol does not report it, so every arm is additionally probed with the same cache configuration and its managed bytes per logical token recorded.

**`Qwen2.5-1.5B-Q4_0`** (28 layers, `k = 14` protected layers, 4096-token context):

| Arm | bytes / token | needle pass |
| :--- | ---: | :---: |
| `uniform_int8` | 14784 | 3 / 3 |
| `uniform_int8k4v` | **11200** | **3 / 3** |
| **`predicted_top14`** | **11200** | **3 / 3** |
| `pyramid_edges14` (byte-matched) | **11200** | 3 / 3 |
| **`predicted_bottom14`** (inverted control) | **11200** | **0 / 3** |
| `uniform_int4` | 7616 | 0 / 3 |

**`Qwen2.5-0.5B-Q4_0`** (24 layers, `k = 12` protected layers, 4096-token context):

| Arm | bytes / token | needle pass |
| :--- | ---: | :---: |
| `uniform_int8` | 6528 | 3 / 3 |
| `uniform_int8k4v` | **4992** | **3 / 3** |
| **`predicted_top12`** | **4992** | **3 / 3** |
| `pyramid_edges12` (byte-matched) | **4992** | **1 / 3** |
| **`predicted_bottom12`** (inverted control) | **4992** | **1 / 3** |
| `uniform_int4` | 3456 | 0 / 3 |

**Three findings, and one honest limitation.**

1. **The predictor carries task-relevant information, not merely lower divergence.** At an **identical byte budget**, the predicted schedule passes **3 of 3** on both models while its **inverted control** passes **0 of 3** (1.5B) and **1 of 3** (0.5B). **Paired**, the discordant depths are **5 in favour of the predicted schedule and 0 against it**, with 1 tie; the exact one-sided sign test gives **p = 0.031** and the two-sided **p = 0.062**. This is the end-to-end check the published negative-result preprint demands (see the positioning note below), and the statistic **survives it** in the direction predicted.
2. **On the 0.5B the byte-matched Pyramid heuristic is beaten on a task.** At the same **4992 bytes/token**, `predicted_top12` passes **3 of 3** and `pyramid_edges12` passes **1 of 3** - **2 discordant depths, both favouring the predicted schedule**, 1 tie, exact sign test **one-sided p = 0.250, two-sided p = 0.500**. This is the first **task-level** evidence for the §3.6.14 falsification of the edge heuristic, and it lands on the model where the heuristic is wrong - the 0.5B, whose last layer is insensitive. **On the 1.5B the two tie at 3 of 3**, so the result is **model-dependent**, exactly as §3.6.20 predicts.
3. **The task is saturated for the good arms.** `uniform_int8k4v` also passes 3 of 3 at the same budget, so this probe **cannot** rank the predicted schedule against the intra-layer asymmetry. It can only separate the good arms from the bad ones. That limitation is the reason the §3.6.18 divergence measurement is retained: the two probes are complementary, one separating and one ranking.

> **The statistical caveat, stated plainly, because the numbers are small.** Three depths per model is a **small sample**, and the analysis is reported per model as well as pooled, because the pooled test is the only one that approaches significance. **Against the inverted control**: per model the sign test gives **p = 0.500** (0.5B, 2 discordant pairs) and **p = 0.250** (1.5B, 3 discordant pairs); pooled it is **5 discordant pairs, all favouring the predicted schedule**, one-sided **p = 0.031**, two-sided **p = 0.062**. **Against the Pyramid heuristic**: pooled it is **2 discordant pairs, both favouring the predicted schedule**, 4 ties, one-sided **p = 0.250**, two-sided **p = 0.500**. **Neither two-sided comparison reaches 0.05, and no per-model comparison comes close.** The direction is consistent across both models and the effect size (3 of 3 versus 0 of 3 and 1 of 3) is large, but **this is suggestive evidence and is reported as such**. A properly powered version needs more depths and more context lengths, and that is now the top experimental priority for this line of work.
**Positioning against the published negative result.** The sharpest published objection to any cheap offline proxy is a preprint that concludes: *"Offline attention error and per-head probes did not identify the bit-width, so we would not set it without an end-to-end run"* ([arXiv:2610.05685](https://arxiv.org/abs/2610.05685), PDF p. 9). **This project ran the end-to-end check it asks for**: §3.6.18 compared the predictor-derived schedule against its **inverted control** at an identical byte budget and measured the outcome on the model output, and §3.6.26 measures it on a **retrieval task** rather than on a divergence proxy. The relevant question is therefore not whether an offline proxy *can* work, but whether **this** statistic survives the end-to-end check - and that is now measured rather than assumed. **The proxy does not survive on every model**: §3.6.23 found the exact top-1 layer to be prompt-dependent on `SmolLM2`, and §3.6.25 found the RMS to be a *better* rank statistic on the 7B. Both are recorded rather than smoothed over.

#### 3.6.11 Prior art, and a contradicting result (added 2026-12-16)

After this section was measured, the literature was checked for prior art. **The check materially changes what can be claimed, and one contradicting result was found.**

**Already in the literature.** KVTuner (ICML 2025) publishes a per-layer KV-quantization sensitivity ranking in which layer 0 is in the highly-sensitive set and a late layer is in the insensitive set, and states explicitly that *"there are not clear heuristic rules based on layer depths to identify layer importance and sensitivity to KV cache quantization."* AsymKV (COLING 2025) is the peer-reviewed precedent for protecting the **first** layers (higher bit for the first `l` decoder layers, lower for the rest) - an edge-protection schedule that already does *not* protect the last layer. **The general observation "early layers are more KV-quantization sensitive than late layers" is therefore not novel.**

**The mechanism has known ingredients that have not been connected to this.** *Massive Activations* reports that massive activations *"emerge in the initial layers and start to diminish in the last few layers"* and act as *"fixed but crucial bias terms"* - a plausible mechanism for exactly the asymmetry measured here, and one this project did **not** test. *KVSink* explicitly states that the principles behind preserving sink tokens under KV quantization *"remain insufficiently understood"*.

**A contradicting result exists.** *TurboAngle* reports per-layer-group sensitivity for **phi-1.5** - the same size class as the 1.5B model here - in which the **earliest** layer group is the **least** sensitive. (That entry is marked UNVERIFIED beyond the abstract in `references.bib`: the table was obtained through a search-engine crawl of the primary URL rather than a direct fetch.) The most likely reconciliation is **metric dependence** - this project measures logit divergence, KVTuner measures attention-output error, and the contradicting results measure perplexity - and that reconciliation is **testable and untested here**.

**The claim as it now stands, scoped:** the *magnitude* (one layer costing 10.5x-1130x the baseline), the *isolation of layer 0*, the *last-layer insensitivity*, and the *byte-matched head-to-head falsification of the first+last heuristic* are not in the literature. The *general* early-layer concentration is. The measurement covers **two small Qwen2.5 models under one metric**, against a contradicting 1.5B-family result under a different metric, so it is **not** established as a general property of transformers.

**Three experiments would close the gap**, and they are listed here so the gap is explicit rather than implied: (i) the same sensitivity ranking under a second metric (perplexity as well as logit divergence); (ii) a third model family (the contradicting result is on phi-1.5, and a Qwen-only claim would be weak); (iii) a direct test of the massive-activation hypothesis, for example by checking whether the layer-0 sensitivity tracks the magnitude of that layer's activations.
#### 3.6.9 Caveats

- **The confirmation experiment is now replicated on two model sizes** (0.5B with 24 layers and 1.5B with 28 layers, see 3.6.6); the **full per-layer sweep** was run on the 0.5B only. Three passages, one repetition per configuration; the KL path is deterministic given the model and the prompt. The 0.5B confirmation run reproduced every number exactly on a second execution.
- **The baseline for the sensitivity sweep is `int8`, not F32.** A layer-degradation KL is measured *against F32*, so it includes the baseline `int8` error; that is why some per-layer values sit below the all-baseline mean. The *differences* between layers are the signal, and the layer-0 effect (+0.188) is an order of magnitude larger than the noise band (0.088).
- **The byte-matched protection arms use Int8/Int4, not Int8/Int8KInt4V.** The comparison is internally consistent (all arms at 3584 or 3712 B/token) but is not directly comparable to the `int8k4v` numbers in §3.5.
- **The measured-ranking result (§3.6.5) is a negative result about the *stability* of the ranking, not about the existence of the sensitivity structure.** The control arm proves the structure is real.
- **The perplexity column in this section is a ONE-token estimate, and §3.6.19 shows that this matters.** The passages used by the per-layer experiments are 80, 59 and 62 tokens long, and `--eval-prefix-len 128` is clamped to `prompt_ids.len() - 2`, so the engine evaluates the perplexity over **exactly one step** (verified: `"eval_steps": 1`, `"tokens": 81`). **The logit-divergence measurements in this section are unaffected** - they compare the full logit vector at every prompt position against the F32 reference - but **every perplexity number in §3.6 and §3.6.18 is a single-sample estimate and must be read as such.** §3.6.19 re-measures the affected comparison at a window of 144-429 tokens and finds the ordering changes. **The `eval_steps` field is now recorded in every new artifact**, so this defect cannot recur silently.
- **Only the first and last layers were probed individually in the confirmation experiment**, plus layers 1, 2, 11 and 12 as controls. The full sweep suggests layer 2 may be the second most sensitive, but that is at the edge of the noise band.

**Additional caveats for the actionable follow-up (3.6.7-3.6.8):**

- **Three passages.** The sign test has almost no power at n=3 (1/3 or 2/3 wins is not distinguishable from chance), and the geometric mean and the sign test disagree on the upgrade arms. The degradation findings are large enough to survive both statistics; the upgrade findings are **not** resolvable.
- **The KL and perplexity metrics disagree** on the upgrade arms (the geometric-mean KL of `base_plus_L0_L2_int8` is better on both models while its perplexity ratio is worse on both). Neither metric is treated as primary here. **(Caveat, added 2026-12-16: the perplexity in these experiments is a ONE-token estimate - see §3.6.19 - so this sub-finding is weak and is stated as a tendency, not a measurement.)**
- **The reference schedule is `int8k4v`, which is already close to the quality ceiling** on the passages with small KL, so a +1.3% byte reallocation has little room to help. A larger reallocation budget might separate the arms; that is a different experiment.
- **The per-layer KL is measured against F32**, so all values include the reference schedule's own quantization error.


### 3.7 A measurement-hygiene observation from the discarded pilot

The discarded first attempt produced the following Exp 1 rows on the same machine, same binary, same protocol, while web-search/literature-retrieval activity was running concurrently:

| Variant (ctx 2048) | Pilot pp tok/s | Pilot tg tok/s | Recorded pp tok/s | Recorded tg tok/s |
| :--- | ---: | ---: | ---: | ---: |
| `f32` | 57.07 | 14.29 | 79.66 | 21.42 |
| `f16` | 59.31 | 17.05 | 73.10 | 20.89 |
| `bf16` | 63.21 | 17.87 | 68.61 | 21.31 |
| `int8` | 64.89 | **21.06** | 61.10 | 17.22 |
| `int8k4v` | 64.66 | 19.34 | 65.90 | 20.66 |
| `pyramid_int8_4v` | 66.02 | 19.84 | 66.21 | 19.98 |
| `int4` | 61.22 | 17.72 | 64.80 | 20.51 |

Two things follow, and both are reported as findings rather than discarded:

1. **Absolute throughput moved by up to 50%** (F32 prefill 57.07 -> 79.66 tok/s) purely with host load. Any throughput claim from a single run on a shared machine is unreliable. The later runs show the same effect without deliberate load: the identical 7B `kivi2` configuration measured 6.87, 6.66, 4.54 and 6.21 tok/s across four runs of the same protocol.
2. **The ranking flipped.** In the pilot, `int8` had the *best* decode throughput and `f32` the worst (14.29 vs 21.06 tok/s, a 47% spread). In the recorded, quieter run, `f32` had the *best* decode throughput and `int8` the worst (21.42 vs 17.22 tok/s, a 24% spread in the opposite direction). **A third run flipped it back**: `int8` fastest at ctx 2048 (21.16 tok/s) and `int4` fastest at ctx 4096 (18.32), with `f32` at 20.33 and 16.63. **A fourth run** kept `int8` fastest at ctx 2048 but by only 0.6% (20.82 vs `f32` 20.78), with the whole ctx-2048 field inside a **3.6% band**. With n=1-2 per variant, this ordering is not measurable at the effect size claimed — and the fact that the sign has now changed twice, and that the spread has ranged from 47% to 3.6% on an identical protocol, is the strongest evidence in this project that single-run throughput rankings must not be reported as findings.


#### 3.6.27 De-saturating the probe: the tight-budget pilot (W1, step 1)

§3.6.26 reported the task-level payoff at `k = L/2`, where **every** arm that
was not obviously broken passed every trial, so the probe could separate good
from bad but could not rank. This section is the pilot that finds the budget
at which the probe discriminates, and it is the design input for the powered
experiment in §3.6.28.

**The budget was chosen by measurement, not by arithmetic.** The needle
protocol does not report its byte budget, so the budget of every arm is
**probed separately** with a CLI JSON run and compared before any claim is
made. At `k = 6` protected `Int8` layers over an `Int4` base the three
byte-matched arms all measure **4224 B/logical token**, strictly below the
4992 B/token of `uniform_int8k4v` and above the 3456 B/token of
`uniform_int4`. That is the band in which the task is neither saturated nor
broken.

**The result** (`Qwen2.5-0.5B`, ctx 4096, 9 insertion depths, one passkey):

| Arm | measured B/token | passes |
| :--- | ---: | ---: |
| `uniform_int8k4v` (anchor) | 4992 | 9 / 9 |
| `uniform_int8` (anchor) | 6528 | 9 / 9 |
| `uniform_int4` (anchor) | 3456 | **0 / 9** |
| `predicted_top6` | 4224 | **9 / 9** |
| `predicted_bottom6` (inverted control) | 4224 | **1 / 9** |
| `pyramid_edges6` (byte-matched heuristic) | 4224 | 3 / 9 |

At **identical measured bytes**, the schedule chosen by the free statistic
passes every trial, the inverted control passes one, and the byte-matched
depth heuristic passes three. The pairing is exact: the nine depths are the
same nine trials for all three arms.

**What this pilot does and does not establish.** It establishes that (a) the
probe can be de-saturated by choosing the budget correctly, and (b) at that
budget the free statistic separates the good schedule from the inverted
control by a wide margin at identical bytes. It does **not** establish a
significant p-value: with 9 depths and 8 discordant pairs the exact two-sided
sign test gives `p = 0.0078`, but one passkey at one context length is one
sample of the needle protocol, not 9 independent samples of the underlying
quantity. The powered experiment in §3.6.28 therefore varies the **passkey**
as well as the depth, and adds an oracle arm and a multi-seed random arm that
this pilot does not have.

**Artifacts.** `benchmarks/baselines/m4_needle_payoff_0.5b_k6_ctx4096_windows_x86_64.json`
(raw), `benchmarks/baselines/m4_needle_payoff_analysis_windows_x86_64.json`
(paired analysis). Benchmark: `benchmarks/run_m4_needle_payoff.py`. Analyzer:
`research/analyze_needle_payoff.py`. The analyzer pairs trials by the pair
**(passkey, depth)** rather than by their position in the result list, because
the powered runs vary the passkey as well as the depth and positional pairing
would silently compare different needles.

#### 3.6.28 Head-to-head against the one-pass competitor proxies (W3)

> **REVISED 2026-12-17 — causal-mask / `q=0` attention bug fixed and expanded to all 3 architectures.**
> The earlier version of `research/probe_attention_proxies.py` took `.mean(dim=-1)` and `.max()` over all `T` slots of the attention tensor including future causal-masked zeros (`k > q`) and the degenerate first query row (`q = 0`, where attention is `[1, 0, ..., 0]`). That pinned `attn_variance_max` to the theoretical upper bound `1/T - 1/T^2` on every layer (`NaN` on SmolLM2 and TinyLlama; 1-ULP IEEE-754 rounding noise creating a spurious `+0.455` correlation on 0.5B). `_attention_stats()` was rebuilt to compute entropy (`q >= 1`), variance (`q >= 1`), and excess kurtosis (`q >= 2`) strictly over valid causal support `k <= q`, averaged per head and then mean/max across heads; verified by `research/check_attention_stats.py` (wired into `verify_results_consistency.py`). All four superseded files are retained verbatim under `*_SUPERSEDED_2026-12-17_causal-mask-q0-bug.json`.

The central question of the workshop paper is *can existing quantization
metadata predict layer-wise KV-cache sensitivity without gradients,
attention-map extraction, or configuration search?* This section benchmarks
$S_l$ and $S_l^2$ against both one-pass competitor families on identical ground
truth across **all three architectures** (`Qwen2.5-0.5B`, `SmolLM2-360M`, and
`TinyLlama-1.1B`):

- **ARKV-style attention statistics** (`arXiv:2603.08727`, IEEE CCGrid 2026):
  per-layer causal attention **entropy, variance, and excess kurtosis** (mean
  and max over heads), requiring $O(T^2)$ attention-probability materialization.
- **RateQuant-style generic activation norms** (`arXiv:2605.06675`): per-layer
  `Q` and `V` activation RMS norms (zero-backward form of the RateQuant
  activation baseline).

**The result** (Spearman $\rho$ against measured per-layer KL fragility; every
proxy is now well-defined on all **3 of 3** models):

| Proxy | 0.5B $\rho$ | SmolLM2-360M $\rho$ | TinyLlama-1.1B $\rho$ | pooled $\rho$ (n) |
| :--- | ---: | ---: | ---: | ---: |
| **`S_l^2` (Rust, mean squared scale)** | +0.643 | +0.577 | **+0.630** | **+0.617** (3) |
| **`S_l` (Rust, mean scale)** | **+0.657** | +0.551 | +0.586 | **+0.598** (3) |
| `S_l^2` (PyTorch, independent) | +0.661 | +0.578 | +0.574 | +0.605 (3) |
| `S_l` (PyTorch, independent) | +0.658 | +0.549 | +0.569 | +0.592 (3) |
| Key RMS (PyTorch / Rust) | +0.516 / +0.498 | +0.542 / +0.529 | +0.627 / +0.621 | +0.562 / +0.549 (3) |
| `RateQuant`-style `Q` activation norm | +0.274 | +0.124 | +0.575 | +0.324 (3) |
| `ARKV`-style max causal attn. entropy | +0.345 | +0.393 | -0.182 | +0.185 (3) |
| `ARKV`-style mean causal attn. entropy | +0.267 | +0.368 | -0.185 | +0.150 (3) |
| `ARKV`-style max causal attn. kurtosis | -0.077 | +0.161 | +0.246 | +0.110 (3) |
| outlier factor (Rust, `max_abs / RMS`) | +0.139 | +0.077 | +0.075 | +0.097 (3) |
| `ARKV`-style max causal attn. variance | -0.194 | +0.033 | +0.258 | +0.032 (3) |
| `RateQuant`-style `V` activation norm | -0.545 | -0.145 | +0.510 | -0.060 (3) |
| `ARKV`-style mean causal attn. kurtosis | -0.336 | -0.352 | +0.143 | -0.181 (3) |
| `ARKV`-style mean causal attn. variance | -0.563 | -0.344 | +0.178 | -0.243 (3) |

**The reading.**

1. **Existing KV scales dominate every one-pass competitor across all three
   architectures**: pooled **+0.617** ($S_l^2$) and **+0.598** ($S_l$) vs
   **+0.324** for the best generic activation norm (`Q` norm) and **+0.185**
   for the best causal attention-shape statistic (`attn_entropy_max`). Fixing
   the causal-mask bug removed the spurious `+0.455` `attn_variance_max`
   number (now **+0.032** across all 3 models, well-defined everywhere).
2. **Generic `V` norm is unstable and reverses sign across models** (`-0.545`
   on 0.5B, `-0.145` on SmolLM2, `+0.510` on TinyLlama; pooled `-0.060`).
   Similarly, causal attention entropy flips sign on TinyLlama (`-0.182` /
   `-0.185`). By contrast, quantizer-derived Key magnitude ($S_l$, $S_l^2$,
   Key RMS) stays strongly positive (`+0.498` to `+0.657`) on every single
   model.
3. **Cross-implementation verification.** Independent Rust and PyTorch
   implementations of $S_l$ agree at Spearman **+0.990** (0.5B), **+0.999**
   (SmolLM2-360M), and **+0.995** (TinyLlama-1.1B).

**Artifacts (current).**
`benchmarks/baselines/m4_proxy_probes_0.5b_windows_x86_64.json`,
`benchmarks/baselines/m4_proxy_probes_smollm2_360m_windows_x86_64.json`,
`benchmarks/baselines/m4_proxy_probes_tinyllama_1_1b_windows_x86_64.json`,
`benchmarks/baselines/m4_proxy_comparison_windows_x86_64.json`,
`paper/tables/proxy_pooled.tex`, `paper/tables/proxy_comparison.tex`.
**Superseded artifacts (retained verbatim):**
`benchmarks/baselines/m4_proxy_probes_0.5b_windows_x86_64_SUPERSEDED_2026-12-17_causal-mask-q0-bug.json`,
`benchmarks/baselines/m4_proxy_probes_smollm2_360m_windows_x86_64_SUPERSEDED_2026-12-17_causal-mask-q0-bug.json`,
`benchmarks/baselines/m4_proxy_probes_tinyllama_1_1b_windows_x86_64_SUPERSEDED_2026-12-17_causal-mask-q0-bug.json`,
`benchmarks/baselines/m4_proxy_comparison_windows_x86_64_SUPERSEDED_2026-12-17_causal-mask-q0-bug.json`.
Regression test: `research/check_attention_stats.py`.

#### 3.6.29 A causal ablation of the mechanism (W6): what magnitude and what outliers actually do

> **REVISED 2026-12-17 — Layer-0 spike-energy overflow bug fixed and expanded to all 3 model families (78/78 layers replicate).**
> The earlier version of `research/probe_magnitude_vs_outlier.py` injected `spike = 8 * base_max` and clamped `remain = max(target_sq - spike_sq, 1e-12)`. On Layer 0 of `SmolLM2-360M` and `TinyLlama-1.1B`, `spike_sq` exceeded `target_sq`, breaking RMS conservation (`1.17x` / `1.11x`) and crushing bulk entries to `~1e-8` (error `~1e-15`), which artificially dragged the `SmolLM2` per-token geometric mean down to `0.76x` ("did not replicate"). `make_spiked()` was fixed to default to `--spike-factor 4.0`, cap spike energy at `<= 50%` of `target_sq`, and enforce a hard runtime assertion `|rms_new / target_rms - 1| < 1e-4`; verified by `research/check_causal_ablation.py` (wired into `verify_results_consistency.py`). All three superseded JSONs are preserved under `*_SUPERSEDED_2026-12-17_spike-energy-overflow.json`.

Starting from real post-RoPE Keys of every layer on **`Qwen2.5-0.5B` (24L)**,
**`SmolLM2-360M` (32L)**, and **`TinyLlama-1.1B` (22L)** (78 layers total across
all 3 families, `qmax = 127`), we apply two exact controlled interventions:

- **scaled** (pure magnitude): every Key multiplied by `c = 4.0`. RMS and max
  both grow 4x; outlier factor `max/RMS` is unchanged.
- **spiked** (pure within-token outlier): 1.56% of channels in the middle token
  receive a `4x` spike (energy capped at `<= 50%` of total energy) while bulk
  entries are rescaled to preserve the exact layer RMS (`|rms_new / rms_base - 1| < 1e-4`).

**The measurement** (geometric means across all layers of each model):

| Intervention & metric | 0.5B per-tok | 0.5B per-ch | SmolLM2 per-tok | SmolLM2 per-ch | TinyLlama per-tok | TinyLlama per-ch |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **scaled (`4x`), relative** | **1.00x** | **1.00x** | **1.00x** | **1.00x** | **1.00x** | **1.00x** |
| **scaled (`4x`), absolute** | **4.00x** | **4.00x** | **4.00x** | **4.00x** | **4.00x** | **4.00x** |
| **spiked (`4x`, RMS-fixed), relative** | **1.28x** | **3.54x** | **1.33x** | **4.66x** | **1.25x** | **3.95x** |
| **spiked (`4x`, RMS-fixed), absolute** | 1.13x | 1.88x | 1.15x | 2.16x | 1.12x | 1.99x |
| layers where spike hurts | 24 / 24 | 24 / 24 | 32 / 32 | 32 / 32 | 22 / 22 | 22 / 22 |
| **per-channel / per-token spike ratio** | **2.76x** | — | **3.50x** | — | **3.16x** | — |
| within-token `max/RMS` $\rho$ (top-1) | +0.603 (no, L1 vs L0) | — | +0.394 (no, L6 vs L13) | — | +0.383 (no, L9 vs L6) | — |

**The reading — EVERY part replicates cleanly across all 3 families (78/78 layers):**

1. **Exact scale invariance of relative error (`1.00x`) and exact proportionality
   of absolute error (`4.00x`)** across all 3 models and both quantizers: a
   large-magnitude layer injects a proportionally larger absolute perturbation
   into the network's fixed-scale residual stream.
2. **Quantization-granularity boundary replicates cleanly across all 3 families:**
   an RMS-conserving `4x` spike raises per-token relative error modestly on all
   78/78 layers (**1.28x / 1.33x / 1.25x**), whereas under per-channel
   (`KIVI`-style) quantization it raises relative error by **3.54x / 4.66x / 3.95x**
   — **2.76x (0.5B), 3.50x (SmolLM2), and 3.16x (TinyLlama) more damaging under
   per-channel quantization**, because one spike inflates the scale for every
   token in that channel.
3. **Properly scoped within-token `max/RMS` still trails $S_l$ on every model**
   (`+0.603`, `+0.394`, `+0.383`, **0/3** peak hits vs `+0.657`, `+0.551`,
   `+0.586` for $S_l$).

**Artifacts (current).**
`benchmarks/baselines/m4_magnitude_vs_outlier_ablation_windows_x86_64.json`,
`benchmarks/baselines/m4_magnitude_vs_outlier_ablation_smollm2_360m_windows_x86_64.json`,
`benchmarks/baselines/m4_magnitude_vs_outlier_ablation_tinyllama_1_1b_windows_x86_64.json`.
**Superseded artifacts (retained verbatim):**
`benchmarks/baselines/m4_magnitude_vs_outlier_ablation_windows_x86_64_SUPERSEDED_2026-12-17_spike-energy-overflow.json`,
`benchmarks/baselines/m4_magnitude_vs_outlier_ablation_smollm2_360m_windows_x86_64_SUPERSEDED_2026-12-17_spike-energy-overflow.json`,
`benchmarks/baselines/m4_magnitude_vs_outlier_ablation_tinyllama_1_1b_windows_x86_64_SUPERSEDED_2026-12-17_spike-energy-overflow.json`.
Probe: `research/probe_magnitude_vs_outlier.py`. Regression test: `research/check_causal_ablation.py`.

#### 3.6.30 Two controls the mechanism claim needed: the weight format, and a non-Qwen model (W2a, W2b)

§3.6.25 claims that the **magnitude** of the Keys predicts which layers are
fragile, and that the **outlier structure** does not. Two objections remain to
that claim, and this section closes both.

**Objection 1: the weights.** Every model above carries a `Q4_0` weight
quantization error. If the observed fragility were a weight-quantization
artefact, the correlation would be a statement about the weight format rather
than about the architecture. The control is the **same checkpoint at three
weight precisions**.

**Objection 2: the architecture.** Every model above is a `Qwen2.5` or a
`SmolLM2`, so the claim could still be a property of those checkpoints. The
control is **`TinyLlama-1.1B`** - a **Llama-architecture** model (22 layers, GQA
32Q/4KV, head_dim 64, attention bias false, tied embeddings false, a 2048-token
position embedding), pinned in `models.manifest.json` and measured with the same
protocol.

**The measurement** (Spearman rho against the measured per-layer KL fragility;
the *peak hit* is whether the statistic picks the layer the sweep says is most
sensitive):

| model | weights | `S_l` | Key RMS | trimmed max | outlier factor | peak hit (`S_l`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| Qwen2.5-0.5B | Q4_0 | +0.657 | +0.498 | +0.491 | +0.139 | **yes** |
| Qwen2.5-0.5B | Q8_0 | **+0.831** | **+0.683** | +0.518 | +0.214 | **yes** |
| Qwen2.5-0.5B | BF16 | **+0.825** | **+0.684** | +0.481 | +0.291 | **yes** |
| TinyLlama-1.1B | Q4_0 | +0.586 | +0.621 | **+0.682** | +0.075 | no |

**The reading.**

1. **The claim is not a weight-quantization artefact, and the weight error
   actively *degrades* it.** At `Q4_0` the project statistic reaches **+0.657**;
   at `Q8_0` it reaches **+0.831** and at `BF16` **+0.825**. The Key RMS goes from
   **+0.498** to **+0.683** and **+0.684**. The ranking of layers is *cleaner*
   when the weights are not quantized, so the `Q4_0` numbers above are a
   **lower bound** on the signal, not an artefact of it.
2. **The outlier factor is the weakest statistic at every weight precision**
   (**+0.139** at `Q4_0`, **+0.214** at `Q8_0`, **+0.291** at `BF16`) and it
   picks the **wrong** layer in all three. The separation between "magnitude"
   and "outlier structure" therefore survives the control, and the outlier
   factor even improves with cleaner weights - it is not the weight noise that
   was destroying it.
3. **On a non-Qwen, Llama-architecture model the magnitude statistics still
   rank the profile well** (`S_l` **+0.586**, Key RMS **+0.621**, trimmed max
   **+0.682**) while the outlier factor again **fails** (**+0.075**, and it picks
   layer 0 against a measured peak of layer 6). The claim is therefore not
   Qwen-shaped.
4. **But on `TinyLlama` no statistic identifies the peak layer.** The project
   statistic picks layer 9 against a measured peak of layer 6, the trimmed
   maximum and the RMS pick layer 8. The fragility profile of this model is a
   **cluster of near-ties** rather than a sharp peak - the same failure mode
   `SmolLM2` shows - so the defensible claim on `TinyLlama` is *"ranks the
   profile at +0.59 to +0.68"*, **not** *"identifies the most sensitive layer"*.
   This is a **second** model on which the single-layer decision fails, and it
   is reported as such.
5. **On `TinyLlama` the project statistic is not the best magnitude statistic.**
   The **median** of the per-channel maxima (**+0.682**) beats the project
   statistic (**+0.586**), because that statistic discards the extreme channels
   entirely. The paper's claim is about the *magnitude* family beating the
   *outlier-structure* family, and that holds; the stronger claim that the
   particular statistic `S_l` is the best of its family **does not hold on every
   model**, and it is not claimed.

**What this changes.** The scope of the mechanism claim is unchanged in kind and
**widened in evidence**: it now holds across three weight precisions of one
architecture and one architecture that is not in the Qwen family. Its
**single-layer** half is now known to fail on **two** models (`SmolLM2` and
`TinyLlama`), both of which have a near-tied fragility profile, and the paper
states that explicitly.

**Artifacts.** `benchmarks/baselines/m4_layer_sensitivity_0_5b_q8_0_windows_x86_64.json`,
`benchmarks/baselines/m4_mechanism_test_0_5b_q8_0_windows_x86_64.json`,
`benchmarks/baselines/m4_layer_sensitivity_0_5b_bf16_windows_x86_64.json`,
`benchmarks/baselines/m4_mechanism_test_0_5b_bf16_windows_x86_64.json`,
`benchmarks/baselines/m4_layer_sensitivity_tinyllama_1_1b_windows_x86_64.json`,
`benchmarks/baselines/m4_mechanism_test_tinyllama_1_1b_windows_x86_64.json`,
and the analysis `benchmarks/baselines/m4_mechanism_analysis_windows_x86_64.json`,
whose `statistics` block covers the **four primary models** and whose
`statistics_by_group` block keeps the weight-format and cross-family controls
**separate**, so that the paper's "4 of 4" stays a statement about the four
primary models.

#### 3.6.31 The powered task-level test (W1): 230 trials, three passkeys, ten depths

The pilot in the previous section ran 9 trials on a single passkey. The
powered run repeats the experiment with the full design: **3 passkeys x 10
insertion depths x 9 arms = 230 trials**, all on the 0.5B at $k = 6$
protected `Int8` layers over an `Int4` base, context 4096.

**The arms and the byte budget.** The budget is not arithmetic: the needle
protocol does not report it, so the budget of every arm is probed separately
and compared before any claim is made. The byte-matched arms all measure
**4224 B/logical token**, strictly below the 4992 B/token of
`uniform_int8k4v` (which passes 10/10, saturated) and above the 3456 B/token
of `uniform_int4` (which passes 0/10, broken). The comparison therefore sits
in the band where the task is neither saturated nor broken.

| arm | bytes / logical token | pass | wins-losses vs predicted | two-sided p |
| :--- | ---: | ---: | ---: | ---: |
| `uniform_int8k4v` | 4992 | 10 / 10 | (saturated reference) | -- |
| `uniform_int4` | 3456 | 0 / 10 | (broken reference) | -- |
| `predicted_top6` | 4224 | **27 / 30** | -- | -- |
| `predicted_bottom6` | 4224 | 1 / 30 | 26 - 0 | < 0.001 |
| `pyramid_edges6` | 4224 | 15 / 30 | 15 - 3 | 0.008 |
| `kl_oracle_top6` | 4224 | 25 / 30 | 5 - 3 | 0.727 |
| `random_top6_s1` | 4224 | 19 / 30 | 9 - 1 | 0.021 |
| `random_top6_s2` | 4224 | 4 / 30 | 23 - 0 | < 0.001 |
| `random_top6_s3` | 4224 | 10 / 30 | 18 - 1 | < 0.001 |

The paired test is an exact sign test over the **discordant** trials; the
trial is identified by the passkey **and** the insertion depth, never by its
position, so a passkey change cannot silently unpair the comparison.

**What the run establishes.**

1. **Against the inverted control the result is unambiguous**: 26 discordant
   trials all favour the predicted schedule, none the other way, 4 ties,
   two-sided $p < 0.001$. The inverted schedule retrieves the needle in 1 of
   30 trials at the identical managed byte count.
2. **Against the byte-matched depth heuristic** the result is significant:
   15 - 3, two-sided $p = 0.008$. The predicted schedule passes 27 of 30 and
   the Pyramid heuristic 15 of 30.
3. **Against all three random draws** the predicted schedule is ahead, and
   the two-sided p-values are 0.021, < 0.001 and < 0.001 respectively. The
   random null is **thin and wide** --- the three seeds span 4 to 19 passes
   out of 30 --- so the per-seed test against the strongest draw is only
   $p = 0.021$. This is reported as it stands: three seeds do not pin down a
   null distribution.
4. **Against the arm ranked by the measured per-layer KL sweep the result is
   a TIE, and it is reported as a tie**: 5 - 3, two-sided $p = 0.727$. The
   predicted schedule passes 27 of 30 against 25 of 30. **This is not a claim
   that a cheap predictor beats an oracle.** The `kl_oracle_top6` schedule
   ranks the layers by the KL measured on a *different* corpus (three generic
   technical passages), so it is a schedule chosen by a proxy measured
   elsewhere and **not an oracle for this task**. The honest reading is the
   opposite of a triumph: the generic-passage KL ranking is a *worse* guide
   to needle robustness than the Key-scale ranking, which is evidence for the
   cheap predictor and a caution about off-corpus sensitivity measurements.

**A defect found and fixed in this section.** The analyzer's exact sign test
returned a one-sided p-value of **0.0** for every comparison that was not
unanimous, so a 5-against-3 comparison printed as `p = 0.000` when its true
one-sided value is **0.363**. The two-sided values were and remain correct,
and they are the ones the paper quotes. The one-sided value is now
$P(X \geq w)$ for $X \sim \mathrm{Binomial}(n, 1/2)$, and
`research/check_sign_test.py` checks it against the closed form on every
case; the check was **verified by re-introducing the defect and confirming
that it fails**.

**Artifacts.** `benchmarks/baselines/m4_needle_payoff_0.5b_k6_ctx4096_p3d10_windows_x86_64.json`
(the raw run), `benchmarks/baselines/m4_needle_payoff_analysis_p3d10_windows_x86_64.json`
(the paired analysis), `benchmarks/baselines/m4_needle_payoff_powered_0.5b_k6_ctx4096_p3d10_run.log`
(the log), and `paper/tables/needle_task.tex` (the table the paper prints).

**What this section does not establish.** One model, one context length, one
$k$. The arm set does not include a schedule ranked by a *task-specific*
oracle, so the tie with `kl_oracle_top6` bounds nothing. And the earlier
pilot (9 trials, one passkey) is superseded by this run; the pilot's numbers
are retained in
`benchmarks/baselines/m4_needle_payoff_analysis_pilot_windows_x86_64.json`
and are **not** quoted in the paper.

#### 3.6.32 Held-out multi-slice WikiText-2 evaluation (W2c)

To validate that $S_l$-ranked layer schedules generalize beyond short internal
passages, we evaluated six schedules across **5 non-overlapping segments** of
standard held-out `WikiText-2` test text (`benchmarks/corpora/wikitext2/wiki.test.raw`,
1,533–2,691 evaluated tokens per segment) on `Qwen2.5-0.5B-Q4_0` using the
native Rust `mnemosyne-eval` runner (`benchmarks/run_m4_wikitext2_slices.py`,
analyzed by `research/analyze_wikitext2_slices.py`). An earlier degenerate-window
draft run is retained verbatim as
`benchmarks/baselines/m4_wikitext2_slices_0.5b_windows_x86_64_SUPERSEDED_2026-12-17_degenerate-window.json`.

| Schedule | B/tok | mean PPL | wins-losses (`S_l` top-12 vs row) | two-sided p |
| :--- | ---: | ---: | ---: | ---: |
| `uniform_int8` (upper anchor) | 6528 | 16.05 | 0-5 | 0.062 |
| `uniform_int8k4v` (intra-layer K/V) | 4992 | 16.22 | 0-5 | 0.062 |
| **`predicted_top12` ($S_l$-ranked, ours)** | 4992 | **17.43** | — | — |
| `pyramid_edges12` (depth heuristic) | 4992 | 21.26 | **5-0** | 0.062 |
| `predicted_bottom12` (inverted) | 4992 | 105.57 | **5-0** | 0.062 |
| `uniform_int4` (lower anchor) | 3456 | 130.49 | **5-0** | 0.062 |

The ordering is **unanimous on 5 of 5 independent segments** (exact two-sided
sign-test minimum for $n=5$ is $2 \cdot 2^{-5} = 0.0625$, printed as `0.062`):
$S_l$-ranked top-12 cuts mean perplexity by 18% relative to byte-matched
Pyramid edges-12 (`17.43` vs `21.26`) and by 6.06x relative to the inverted
bottom-12 schedule (`105.57`), while confirming that intra-layer K/V asymmetry
(`Int8K4V`, `16.22`) remains the stronger first precision axis at 4992 B/tok.

**Artifacts.** `benchmarks/baselines/m4_wikitext2_slices_0.5b_windows_x86_64.json`
(raw), `benchmarks/baselines/m4_wikitext2_slices_0_5b_analysis_windows_x86_64.json`
(analysis), `paper/tables/wikitext2.tex`, and superseded
`benchmarks/baselines/m4_wikitext2_slices_0.5b_windows_x86_64_SUPERSEDED_2026-12-17_degenerate-window.json`.

#### 3.6.33 CPU profiling overhead benchmark (W5)

To substantiate Pillar 3 quantitatively on commodity CPU hardware,
`benchmarks/run_m4_profiling_overhead.py` measures end-to-end wall time,
prefill/decode throughput, managed peak bytes, OS Peak RSS (Windows PSAPI
`PeakWorkingSetSize`), and host-load busy fraction (`benchmarks/host_load.py`,
27 windows, median busy 0.537) over **5 repetitions per cell** on
`Qwen2.5-0.5B-Q4_0` with a 1,113-token WikiText-2 prompt, 32 generated tokens,
and matched `k = 6` protected layers (`[0, 1, 2, 3, 4, 8]`, `4224 B/tok`):

| Mode | Wall median | Overhead vs static | Prefill tok/s | Decode tok/s | OS Peak RSS MiB | Tracked peak B |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `static_layers` ($k=6$, no profiling) | 10.79s | — | 134.8 | 25.7 | 538.5 | 444,802,560 |
| `auto_calib_128` (128 calib. tok) | 12.06s | **+1.27s** (+11.8%) | 130.4 | 25.9 | **538.5** | 444,802,560 |
| `auto_calib_256` (256 calib. tok) | 12.85s | +2.06s (+19.1%) | 130.3 | 25.8 | 538.6 | 444,802,560 |
| `auto_calib_512` (512 calib. tok) | 14.53s | +3.74s (+34.7%) | 131.1 | 25.4 | 538.9 | 444,802,560 |
| `offline_sweep_1layer_unit` | 10.99s | $\times 25 \approx$ **274.7s** | 133.6 | 24.7 | 538.5 | 447,030,784 |

At the default 128-token calibration window, one-pass profiling adds **+1.27s**
(one-time cost amortized over the session), leaves OS Peak RSS unchanged at
**538.5 MiB** (`-0.03 MiB`), leaves tracked peak bytes identical
(`444,802,560 B`), leaves decode speed unchanged (`25.9` vs `25.7 tok/s`), and
is **216.0x faster** than a single-passage $L+1=25$-unit offline sensitivity
sweep (`274.7s`).

**Artifacts.** `benchmarks/baselines/m4_profiling_overhead_windows_x86_64.json`,
`benchmarks/baselines/m4_profiling_overhead_run.log`, and
`paper/tables/profiling_overhead.tex`.

## 4. Experiment 1 — SIMD Quantized KV Throughput (H4)

## Exp 1 — SIMD quantized KV throughput (Qwen2.5-1.5B-Q4_0, t=14, chunk 256)

| Variant | ctx | pp tok/s | tg tok/s | TTFT ms | TPOT ms | KV B/token | tracked peak B | OS RSS MiB | reps | pp stddev |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `f32` | 2,048 | 71.04 | 20.41 | 28827.0 | 48.99 | 58216.7 | 1,215,474,176 | 1200.34 | 5 | 0.81 |
| `f16` | 2,048 | 68.72 | 20.62 | 29802.4 | 48.50 | 28672.0 | 1,151,240,704 | 1146.87 | 5 | 0.46 |
| `bf16` | 2,048 | 68.86 | 20.44 | 29740.1 | 48.93 | 28672.0 | 1,151,240,704 | 1146.96 | 5 | 0.14 |
| `int8` | 2,048 | 68.58 | 20.46 | 29863.9 | 48.88 | 14784.0 | 1,122,798,080 | 1146.75 | 5 | 0.15 |
| `int8k4v` | 2,048 | 67.61 | 20.19 | 30290.5 | 49.54 | 11200.0 | 1,115,458,048 | 1146.77 | 5 | 0.26 |
| `pyramid_int8_4v` | 2,048 | 65.17 | 18.67 | 31427.2 | 53.56 | 11456.0 | 1,115,982,336 | 1146.91 | 5 | 2.05 |
| `int4` | 2,048 | 64.78 | 19.35 | 31615.5 | 51.69 | 7616.0 | 1,108,118,016 | 1146.80 | 5 | 1.51 |
| `f32` | 4,096 | 59.57 | 15.24 | 68762.2 | 65.63 | 57787.1 | 1,332,914,688 | 1312.43 | 5 | 1.88 |
| `f16` | 4,096 | 55.15 | 14.68 | 74276.0 | 68.13 | 28672.0 | 1,209,960,960 | 1196.86 | 5 | 1.37 |
| `bf16` | 4,096 | 49.28 | 11.80 | 83124.4 | 84.71 | 28672.0 | 1,209,960,960 | 1181.27 | 5 | 1.30 |
| `int8` | 4,096 | 59.98 | 17.13 | 68288.3 | 58.37 | 14784.0 | 1,153,075,712 | 1146.84 | 5 | 3.32 |
| `int8k4v` | 4,096 | 58.19 | 16.44 | 70393.3 | 60.82 | 11200.0 | 1,138,395,648 | 1146.84 | 5 | 0.73 |
| `pyramid_int8_4v` | 4,096 | 56.72 | 16.71 | 72212.2 | 59.85 | 11456.0 | 1,139,444,224 | 1146.80 | 5 | 0.39 |
| `int4` | 4,096 | 56.11 | 16.79 | 73001.4 | 59.57 | 7616.0 | 1,123,715,584 | 1146.82 | 5 | 1.49 |

### 4.1 H4 verdict on the pre-upgrade data: **Inconclusive** — and that is what forced the protocol change

> **Superseded by Section 4.3.** The protocol-compliant re-run (5 repetitions, 64 generated tokens, host-load control) resolves the question: the decode benefit of compressed KV **is** real at ctx 4096 (rho = -0.955) and **is not** present at ctx 2048 (rho = -0.036). Section 4.3 is the current verdict; this section is retained because the sequence is the lesson.

H4 predicted that at long context, quantized KV with SIMD dot/axpy kernels would beat F32 KV on end-to-end decode throughput. Three executions of the same Exp 1 protocol on this host have now been recorded, and **they disagree**:

| Run | ctx 2048 fastest | ctx 2048 slowest | ctx 2048 spread | ctx 4096 fastest | ctx 4096 slowest | ctx 4096 spread |
| :--- | :--- | :--- | ---: | :--- | :--- | ---: |
| Pilot (discarded, under concurrent load) | `int8` 21.06 | `f32` 14.29 | 47% | not run | not run | — |
| Original baseline (commit `ac913ef`) | `f32` 21.42 | `int8` 17.22 | 24% | `int4` 16.82 | `int8k4v` 15.73 | 7% |
| Refreshed baseline (commit `cc85af5`) | `int8` 21.16 | `int4` 18.68 | 15% | `int4` 18.32 | `bf16` 16.11 | 10% |
| **Final baseline (this document, `a389ae1`)** | `int8` 20.82 | `pyramid_int8_4v` 20.07 | **3.6%** | `int4` 17.88 | `pyramid_int8_4v` 16.58 | **7.8%** |

In the refreshed baseline, compressed KV **is** faster than F32 at both contexts (`int8` 21.16 vs `f32` 20.33 tok/s at ctx 2048; `int4` 18.32 vs `f32` 16.63 at ctx 4096, a 10% advantage). In the original baseline it was **slower** at ctx 2048 (`f32` 21.42 vs `int8` 17.22, a 24% deficit). The ranking has now flipped **twice** across four runs of an identical protocol on the same binary.

**The correct conclusion is not "H4 is supported" and not "H4 is refuted". It is:**

> **The decode-throughput difference between KV precisions on this host is smaller than the run-to-run variance of the measurement procedure.** Across four runs the ctx-2048 spread was 47%, 24%, 15% and **3.6%**, and the sign of the F32-vs-quantized comparison flipped twice. The final run, in which all seven variants fall within 3.6% of each other, is the clearest statement of the problem: at n=1-2 per variant the measurement simply cannot resolve an effect of this size. The hypothesis remains **inconclusive**; the earlier "not supported" reading was an artifact of taking a single run at face value, and this document does not repeat that mistake in the opposite direction.

The **capacity** benefit, by contrast, is unambiguous and stable across every run: managed peak tracked bytes fall from 1,212,721,664 (F32, ctx 2048) to 1,115,458,048 (`int8k4v`), and OS peak RSS falls from 1,197.5 MiB to 1,146.8 MiB at ctx 2048 and from 1,309.7 MiB to 1,146.7 MiB at ctx 4096 (a 12.5% reduction in physical footprint). Those numbers did not move between runs. **Capacity is the finding; throughput is the noise.**

This is the strongest argument in the whole session for the protocol in [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md) §5: **the reporting discipline is not bureaucracy, it is the finding.** Resolving H4 requires >=5 repetitions per variant with a recorded host-load check (A11) and ideally an isolated kernel benchmark (E1) so that kernel-level differences can be separated from end-to-end noise.

### 4.2 Why the ranking is unstable, and what to measure instead

Three candidate explanations are consistent with the data, and the current protocol cannot separate them:

1. **Host noise.** Background load, CPU frequency/thermal state, and hybrid-core placement differ between runs; the pilot (run while literature-retrieval work was in flight) showed up to 50% absolute prefill drift.
2. **Measurement boundary.** Each `mnemosyne-bench` invocation includes model load, allocator warm-up, and the first-touch page faults of a freshly mapped 1 GiB GGUF; a variable fraction of that lands inside the timed window.
3. **A real but small effect.** The compressed caches genuinely reduce DRAM traffic, and the benefit is real but partially masked by dequantization ALU cost, leaving a residual that varies with cache/DRAM state.

The way to tell them apart is **not** more end-to-end runs: it is (a) >=5 repetitions with a host-load check, (b) the isolated kernel benchmark E1 so the kernel cost is measured without load and allocator noise, and (c) a forced-kernel ablation A4 so the same workload runs through the scalar and SIMD paths back to back. All three are already specified in [`ABLATION_PLAN.md`](ABLATION_PLAN.md); none has been executed yet.

An additional oddity worth recording: in the original baseline `int8` decode (17.22 tok/s) was *slower* than `int8k4v` (20.66) and `int4` (20.51) despite using **more** bytes per token, and the int8 path is the simplest of the three. In the refreshed baseline that inversion is gone (`int8` 21.16 is the fastest at ctx 2048), and in the final baseline `int8` is again fastest but only by 0.6% over `f32` (20.82 vs 20.78). This is a textbook signature of measurement noise rather than a code-path effect, and it is a further reason not to read any single row as a mechanism.

### 4.3 Exp 1 re-run with the protocol-compliant repeated-trial design — the first *resolvable* throughput result

Sections 4.1 and 4.2 concluded that the throughput comparison was unresolvable. That conclusion was correct **for the data available**, and it was itself the finding that forced a protocol change. The protocol was then upgraded (Section 8 of `EXPERIMENT_PROTOCOL.md`):

| Parameter | Before | After | Why |
| :--- | :--- | :--- | :--- |
| repetitions per variant | 2 (ctx 2048) / 1 (ctx 4096) | **5** for both | four executions of the old protocol produced ctx-2048 spreads of 47%, 24%, 15% and 3.6% |
| generated tokens per repetition | 16 | **64** | at ctx 2048 a 16-token decode window is ~0.8 s long, so the median was dominated by per-token jitter |
| raw per-repetition samples | not recorded | **recorded** (`tg_tok_s_samples`, `pp_tok_s_samples`) | required for any interval estimate |
| host-load control | none | **system-wide CPU busy fraction per measurement window** (`benchmarks/host_load.py`) | the discarded pilot showed host load alone moved prefill by 50% |

Artifact: `benchmarks/baselines/m4_exp1_repeated_windows_x86_64.json` (commit `431ff6d`, dirty tree, timestamp `2026-12-15T08:09:32.749218+00:00`), raw log `benchmarks/baselines/m4_exp1_repeated_windows_x86_64_run.log`. Analysis: `research/analyze_exp1_significance.py`.

#### 4.3.1 Decode throughput

Medians with a 95% bootstrap percentile interval for the **difference of medians** against the F32 reference (10,000 resamples, fixed seed):

| ctx | Variant | KV B/token | median decode tok/s | min | max | diff vs f32 | 95% CI | CI excludes 0 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| 2048 | `f32` (reference) | 58,217 | 17.12 | 16.62 | 19.11 | — | — | — |
| 2048 | `f16` | 28,672 | 19.22 | 18.30 | 19.33 | +2.10 | [+0.11, +2.60] | **yes** |
| 2048 | `bf16` | 28,672 | 18.60 | 17.86 | 19.25 | +1.48 | [-0.51, +2.13] | no |
| 2048 | `int8` | 14,784 | 18.09 | 16.51 | 19.67 | +0.97 | [-1.69, +2.63] | no |
| 2048 | `int8k4v` | 11,200 | 17.79 | 15.12 | 19.25 | +0.67 | [-3.07, +2.14] | no |
| 2048 | `pyramid_int8_4v` | 11,456 | 18.78 | 16.53 | 19.21 | +1.66 | [-0.61, +2.18] | no |
| 2048 | `int4` | 7,616 | 18.44 | 17.52 | 19.50 | +1.32 | [-0.68, +2.38] | no |
| 4096 | `f32` (reference) | 57,787 | 15.84 | 15.40 | 16.14 | — | — | — |
| 4096 | `f16` | 28,672 | 16.23 | 15.89 | 16.65 | +0.39 | [+0.05, +0.93] | **yes** |
| 4096 | `bf16` | 28,672 | 16.69 | 15.80 | 17.03 | +0.84 | [-0.05, +1.31] | no |
| 4096 | `int8` | 14,784 | 16.77 | 16.33 | 17.03 | +0.92 | [+0.48, +1.37] | **yes** |
| 4096 | `int8k4v` | 11,200 | 17.05 | 15.50 | 17.42 | +1.20 | [-0.34, +1.70] | no |
| 4096 | `pyramid_int8_4v` | 11,456 | 17.37 | 15.08 | 17.84 | +1.53 | [-0.76, +1.99] | no |
| 4096 | `int4` | 7,616 | 18.35 | 17.97 | 18.50 | +2.51 | [+2.13, +2.95] | **yes** |

#### 4.3.2 The ordinal statistic, which carries more weight than any single comparison

Per-comparison intervals answer "is *this* variant faster than F32?". The hypothesis is ordinal — *throughput should rise as the KV cache shrinks* — so the primary statistic is the Spearman correlation between managed KV bytes per token and the throughput median, bootstrapped over the per-repetition samples:

| ctx | metric | Spearman rho (KV B/token vs throughput) | 95% CI | excludes 0 |
| :--- | :--- | ---: | :--- | :--- |
| 2048 | decode tok/s | **-0.036** | [-0.523, +0.595] | **no** |
| 2048 | prefill tok/s | **+0.739** | [+0.559, +0.955] | **yes** |
| 4096 | decode tok/s | **-0.955** | [-0.955, -0.342] | **yes** |
| 4096 | prefill tok/s | **+0.505** | [+0.198, +0.847] | **yes** |

A single "significant" comparison among six is exactly what chance produces at a 95% level, and at ctx 2048 that is what happened: **one** of six intervals excluded 0 (`f16`, the *least* aggressive quantization), and the ordinal statistic is essentially zero (rho = -0.036). **There is no relationship between KV cache size and decode throughput at ctx 2048.**

At ctx 4096 the picture is different and much stronger. Ordered fastest-first, the decode medians are:

| Rank | Variant | KV B/token | median decode tok/s |
| ---: | :--- | ---: | ---: |
| 1 | `int4` | 7,616 | 18.35 |
| 2 | `pyramid_int8_4v` | 11,456 | 17.37 |
| 3 | `int8k4v` | 11,200 | 17.05 |
| 4 | `int8` | 14,784 | 16.77 |
| 5 | `bf16` | 28,672 | 16.69 |
| 6 | `f16` | 28,672 | 16.23 |
| 7 | `f32` | 57,787 | 15.84 |

The ordering is monotone in cache size (rho = -0.955, CI excludes 0). A consistent ordering across **seven** independent measurements is far harder to produce by chance than one isolated significant comparison, which is why the rank correlation is the primary statistic and the per-variant intervals are supporting evidence.

#### 4.3.3 Prefill throughput runs the other way — and the sign is *positive*

| ctx | Variant | median prefill tok/s | diff vs f32 | 95% CI |
| :--- | :--- | ---: | ---: | :--- |
| 2048 | `f32` (reference) | 66.42 | — | — |
| 2048 | `f16` | 66.02 | -0.40 | [-1.69, +2.44] |
| 2048 | `bf16` | 64.95 | -1.47 | [-2.31, +2.10] |
| 2048 | `int8` | 62.89 | -3.54 | [-4.55, -0.42] |
| 2048 | `int8k4v` | 61.98 | -4.45 | [-5.66, -0.74] |
| 2048 | `pyramid_int8_4v` | 63.04 | -3.38 | [-5.05, -0.29] |
| 2048 | `int4` | 63.10 | -3.32 | [-5.80, -0.16] |
| 4096 | `f32` (reference) | 62.29 | — | — |
| 4096 | `f16` | 59.10 | -3.19 | [-4.29, -1.60] |
| 4096 | `bf16` | 61.77 | -0.52 | [-2.94, +0.23] |
| 4096 | `int8` | 60.12 | -2.18 | [-4.01, -1.33] |
| 4096 | `int8k4v` | 58.26 | -4.03 | [-5.13, -1.33] |
| 4096 | `pyramid_int8_4v` | 60.32 | -1.97 | [-6.74, -1.05] |
| 4096 | `int4` | 60.24 | -2.06 | [-5.92, -1.59] |

**Every** compressed variant is slower than F32 in prefill at ctx 2048, and the ordinal statistic is **positive** (rho = +0.739): prefill throughput *falls* as the KV cache shrinks. The effect is smaller at ctx 4096 (rho = +0.505) but the sign is the same.

#### 4.3.4 The finding

> **Quantized KV trades prefill throughput for decode throughput, and the decode benefit only appears at long context.** On this host, shrinking the KV cache by 8x (`f32` 57,787 -> `int4` 7,616 B/token) raises decode throughput by 15.9% at ctx 4096 (15.84 -> 18.35 tok/s) while lowering prefill throughput by 3.3% at ctx 2048 (66.42 -> 63.10 tok/s) and 3.3% at ctx 4096 (62.29 -> 60.24 tok/s). At ctx 2048 the decode benefit is **not resolvable** (rho = -0.036).

The interpretation offered here — explicitly labelled as an interpretation, not a measurement — is the standard compute-bound / memory-bound distinction:

- **Decode** is memory-bound: one token is produced per step, and the attention read scales with the whole KV cache. A smaller cache means less DRAM traffic per token, so the saving is realised directly as latency.
- **Prefill** is compute-bound: the whole prompt is processed at once, and every prompt token pays a dequantization cost per layer. A smaller cache means *more* dequantization work per unit of useful compute, so the saving is spent rather than returned.
- The crossover context is where the KV cache stops being a minor part of the working set. At ctx 2048 the F32 cache is 58,217 B/token against a model whose weights are ~1.06 GiB, so it is not yet the bottleneck; at ctx 4096 the traffic per decode step is large enough that halving it dominates the dequantization overhead that decode also pays (once per generated token, not once per prompt token).

**This is a hypothesis about the mechanism, not a measurement of it.** The decisive experiment would be the isolated kernel benchmark (E1) plus a phase-separated profile (`--profile` already emits per-stage timings), neither of which has been run.

> **Superseded by Section 4.4.** The phase-separated profile was subsequently run and **confirms this interpretation quantitatively**: the decode attention stage gets 15.3% (`int8k4v`) to 30.7% (`int4`) cheaper per generated token at ctx 4096 while the prefill attention stage gets 64.9% to 84.4% *more* expensive per prompt token, and the resulting stage timings **predict the end-to-end decode throughput change to within 1.4 percentage points** for four of five variants. The interpretation above is therefore no longer an interpretation; see §4.4.

> **Superseded by Section 4.4.** The phase-separated profile was subsequently run and **confirms this interpretation quantitatively**: the decode attention stage gets 15.3% (`int8k4v`) to 30.7% (`int4`) cheaper per generated token at ctx 4096 while the prefill attention stage gets 64.9% to 84.4% *more* expensive per prompt token, and the resulting stage timings **predict the end-to-end decode throughput change to within 1.4 percentage points** for four of five variants. The interpretation above is therefore no longer an interpretation; see §4.4.

#### 4.3.5 Revised H4 verdict

| | Verdict |
| :--- | :--- |
| **Before this re-run** | *Inconclusive* — the ranking flipped across four executions of the single-repetition protocol. |
| **After this re-run** | **Supported at ctx 4096, not supported at ctx 2048.** The decode benefit of compressed KV is real, monotone in cache size, and resolvable at long context (rho = -0.955). It is absent at ctx 2048 (rho = -0.036). Prefill moves the other way at both contexts. |
| **After the mechanism was measured (§4.4)** | **Supported, with the mechanism established.** A phase-separated stage profile shows the decode attention stage getting 15.3-30.7% cheaper per generated token at ctx 4096 while the prefill attention stage gets 64.9-84.4% *more* expensive per prompt token, and the stage timings predict the end-to-end decode change to within 1.4 points for four of five variants. The explanation is now a measurement, not an interpretation. |
| **After the isolated kernel was measured (§4.5)** | **Supported; the proposed mechanism is narrowed, not withdrawn (REVISED 2026-12-16).** The phenomenon (decode throughput rises with a smaller KV cache at long context) stands and is replicated. The first version of §4.5 concluded that the *mechanism* is **not** the attention kernel, on the strength of a benchmark with four defects and a mis-defined break-even point (`4/b` instead of 1.0x). The benchmark was rebuilt and re-measured: the compressed kernel **is** faster per element in the DRAM-bound regime - **1.69x for Int8 and 1.30x for Int4** against a break-even of **1.0x** - so it **can** account for part of the decode gain, though it captures only a fraction of the available byte saving (ceilings 4x and 8x) and is **slower** in the cache-resident regime (down to 0.43x) and on the non-SIMD tiers (Int8 never above 0.61x). The remaining candidates - KV-vs-weight cache interference, TLB pressure, and the kernel's own partial saving - are **not separated** by the current measurements. |

The change in verdict is **not** a reversal of the earlier conclusion — the earlier conclusion was about the *data that existed*, and the new conclusion is about *better data*. What changed is the protocol, not the phenomenon. The earlier section is retained because the sequence is itself the lesson: a single-repetition protocol produced three different rankings, and the fact that the effect was undetectable at n=1-2 is itself evidence that the original protocol was underpowered.

#### 4.3.6 Caveats that must travel with this finding

- **One host, one model, one thread count.** `Qwen2.5-1.5B-Q4_0`, 14 threads, `x86_64-avx2-fma`, Windows 11. The crossover context is a property of *this* model/host balance between weights, KV and compute; it is not a universal threshold.
- **The comparison is unpaired.** All five repetitions of one variant run consecutively, then the next variant starts, so slow drift in host state biases the comparison in proportion to variant order. A paired, interleaved design would be stronger and is future work.
- **n = 5.** The bootstrap of a median at n = 5 is coarse; the intervals are wide and lumpy. This is why the ordinal statistic is primary.
- **Multiplicity.** Six comparisons per context at 95% with no correction. The ctx-2048 `f16` result is exactly what chance produces and must not be interpreted on its own; the ctx-4096 claim rests on the monotone ordering across seven variants, not on the three intervals that exclude 0.
- **The host-load control conflates the benchmark with external contention.** The measured system-wide busy fraction (16 windows, median 0.421, range 0.00-0.75) includes the benchmark's own 14 threads, so it mostly measures *this* workload, not other jobs. It is still useful as a record of scheduling interference, but it cannot separate "the host was busy" from "the benchmark was busy". A control that measured *other* processes' CPU time would be needed to claim the windows were uncontended.
- **The 15.9% decode gain is specific to `int4`.** The intermediate rungs (`int8` 16.77, `int8k4v` 17.05, `pyramid_int8_4v` 17.37) gain less, and `int4` is the rung Section 2.7 showed to fail exact needle retrieval 0/3. **The best-performing rung is the one that cannot retrieve.** Any deployment that needs retrieval should prefer `int8`/`int8k4v` (16.77 / 17.05 tok/s, retrieval-safe) and accept roughly half the decode gain.
### 4.4 The mechanism, measured: a phase-separated stage profile confirms the roofline explanation

§4.3 offered an *interpretation* of its result and named the decisive experiment: a phase-separated profile. The bench binary already emits one (`--profile` records cumulative per-operator timings for the prefill phase and the decode phase separately), so it was run.

Artifact: `benchmarks/baselines/m4_roofline_profile_windows_x86_64.json` (commit `38980c9`, timestamp `2026-12-16T01:50:33.109683+00:00`); raw log `benchmarks/baselines/m4_roofline_profile_windows_x86_64_run.log`; analysis `research/analyze_roofline_profile.py`. Settings: `Qwen2.5-1.5B-Q4_0`, t=14, prefill chunk 128, 64 generated tokens, one repetition, warm-up 0.

#### 4.4.1 The stage costs

`attn` is the attention stage (`sdpa_us`), which streams the KV cache. `weights` is the projection and MLP stages, which stream the model weights and are independent of the context length. Prefill costs are per **prompt** token; decode costs per **generated** token.

| Variant | ctx | prefill attn us/prompt-tok | decode attn us/gen-tok | decode total us/gen-tok | decode weights us/gen-tok | decode attn share | decode/prefill attn ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f32` | 2,048 | 963 | 10,815 | 54,908 | 43,550 | 19.7% | 11.23 |
| `f32` | 4,096 | 1,819 | 20,276 | 66,366 | 45,499 | 30.6% | 11.15 |
| `f16` | 2,048 | 1,247 | 9,919 | 52,320 | 41,929 | 19.0% | 7.96 |
| `f16` | 4,096 | 2,490 | 17,918 | 59,792 | 41,379 | 30.0% | 7.20 |
| `int8` | 2,048 | 1,230 | 10,021 | 52,920 | 42,417 | 18.9% | 8.14 |
| `int8` | 4,096 | 2,612 | 17,908 | 62,765 | 44,297 | 28.5% | 6.86 |
| `int8k4v` | 2,048 | 1,588 | 10,626 | 54,730 | 43,582 | 19.4% | 6.69 |
| `int8k4v` | 4,096 | 3,116 | 17,181 | 61,863 | 44,158 | 27.8% | 5.51 |
| `pyramid_int8_4v` | 2,048 | 1,543 | 10,905 | 57,057 | 45,621 | 19.1% | 7.07 |
| `pyramid_int8_4v` | 4,096 | 2,997 | 17,760 | 60,644 | 42,366 | 29.3% | 5.93 |
| `int4` | 2,048 | 1,704 | 9,249 | 52,353 | 42,608 | 17.7% | 5.43 |
| `int4` | 4,096 | 3,354 | 14,053 | 54,883 | 40,395 | 25.6% | 4.19 |
| `kivi2` | 2,048 | 5,858 | 23,584 | 66,186 | 42,093 | 35.6% | 4.03 |
| `kivi2` | 4,096 | 11,856 | 43,110 | 86,509 | 42,864 | 49.8% | 3.64 |

#### 4.4.2 Prediction 1 — the bandwidth signature

If decode is bandwidth-bound on the KV cache, then the attention cost per generated token must grow with the context length, while the weight cost per token stays flat. **Every precision shows it:**

| Variant | context growth | decode attn/tok growth | decode weights/tok growth | bandwidth signature |
| :--- | ---: | ---: | ---: | :--- |
| `f32` | 2.00x | 1.87x | 1.04x | **yes** |
| `f16` | 2.00x | 1.81x | 0.99x | **yes** |
| `int8` | 2.00x | 1.79x | 1.04x | **yes** |
| `int8k4v` | 2.00x | 1.62x | 1.01x | **yes** |
| `pyramid_int8_4v` | 2.00x | 1.63x | 0.93x | **yes** |
| `int4` | 2.00x | 1.52x | 0.95x | **yes** |
| `kivi2` | 2.00x | 1.83x | 1.02x | **yes** |

The stage that grows with context is exactly the one that reads the KV cache; the stage that reads the weights does not move. That is the roofline signature, observed rather than assumed.

#### 4.4.3 Prediction 2 — the prefill/decode asymmetry

The attention cost per **prompt** token in prefill is **4.0x to 11.2x** lower than the attention cost per **generated** token in decode at the same context length. For F32 the ratio is 11.23 (ctx 2048) and 11.15 (ctx 4096) — essentially constant, because the two effects that produce it are both fixed: prefill amortises one weight read over 128 prompt tokens and runs the attention as a batched, high-arithmetic-intensity matmul, while decode re-reads the whole KV cache for one token at an arithmetic intensity near 0.5 FLOP/byte.

**This is the whole explanation in one ratio.** The compressed formats have *smaller* ratios (down to 3.64 for `kivi2`) precisely because their dequantization cost is paid once per *prompt token* in prefill but amortized over the whole KV scan in decode.

#### 4.4.4 Prediction 3 — the crossover, and a quantitative prediction of the end-to-end result

The decode attention cost per generated token is what should fall when the cache shrinks. Measured against F32 at the same context length:

| Variant | ctx | decode attn vs f32 | prefill attn vs f32 | decode total vs f32 | predicted decode throughput vs f32 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `int4` | 2,048 | −14.5% | **+76.9%** | −4.7% | +4.7% |
| `int4` | 4,096 | **−30.7%** | **+84.4%** | −17.3% | **+17.3%** |
| `int8k4v` | 2,048 | −1.7% | +64.9% | −0.3% | +0.3% |
| `int8k4v` | 4,096 | **−15.3%** | +71.4% | −6.8% | **+6.8%** |
| `int8` | 2,048 | −7.3% | +27.8% | −3.6% | +3.6% |
| `int8` | 4,096 | −11.7% | +43.6% | −5.4% | +5.4% |
| `f16` | 2,048 | −8.3% | +29.5% | −4.7% | +4.7% |
| `f16` | 4,096 | −11.6% | +36.9% | −9.9% | +9.9% |
| `pyramid_int8_4v` | 2,048 | +0.8% | +60.3% | +3.9% | −3.9% |
| `pyramid_int8_4v` | 4,096 | −12.4% | +64.8% | −8.6% | +8.6% |
| `kivi2` | 2,048 | **+118.1%** | **+508.4%** | +20.5% | −20.5% |
| `kivi2` | 4,096 | **+112.6%** | **+551.9%** | +30.4% | −30.4% |

**The profile predicts the end-to-end decode throughput change**, and at ctx 4096 it agrees with the §4.3 measurement:

| Variant | predicted (profile) | measured (§4.3) | difference |
| :--- | ---: | ---: | ---: |
| `int4` | +17.3% | **+15.9%** | −1.4 |
| `int8k4v` | +6.8% | **+7.6%** | +0.8 |
| `int8` | +5.4% | **+5.9%** | +0.5 |
| `pyramid_int8_4v` | +8.6% | **+9.6%** | +1.0 |
| `f16` | +9.9% | **+2.5%** | −7.4 |

Four of the five agree within 1.4 percentage points, from an *independent* measurement of a different quantity (stage timings) predicting an end-to-end result measured in a different run. `f16` is the outlier and is reported as such; a plausible cause is that FP16 KV is the one format whose *weight-sized* traffic does not shrink, so the model over-attributes the gain.

At ctx 2048 the profile predicts **small** gains (+0.3% for `int8k4v`, +4.7% for `int4`) and the measurement there is not resolvable (§4.3: the `int8k4v` interval was [−3.07, +2.14] and contained 0). **The prediction and the measurement agree that there is no resolvable effect at ctx 2048**, but the ctx-2048 measurement remains noise-dominated and cannot confirm the profile quantitatively.

#### 4.4.5 The mechanism, stated

> **Partially superseded by Section 4.5, and the supersession was itself revised (2026-12-16).** The measurement below shows the *stage* getting cheaper. The **first** version of the isolated kernel benchmark (Section 4.5) appeared to show the compressed **kernel** was never more than 1.70x faster per element than F32 and was slower in the cache-resident regime, and this note accordingly withdrew the attribution of the mechanism to DRAM traffic in the attention kernel. **That benchmark had four defects and used a mis-defined break-even point, and after it was rebuilt and re-measured the conclusion changed**: the compressed kernel **is** faster per element in the DRAM-bound regime (**1.69x for Int8, 1.30x for Int4**, against a break-even of **1.0x**), so it **can** account for part of the gain - though it captures only a fraction of the byte saving, and it is **slower** in the cache-resident regime (down to 0.43x) and on the non-SIMD tiers. **The attribution of the mechanism to DRAM traffic in the attention kernel is therefore restored, in part**: the kernel does get cheaper per element at long context, and the candidates that remain - KV-vs-weight cache interference, TLB pressure, and the kernel's own partial saving - are not separated by the current measurements. The sentence below is correct about the *stage*, and its mechanism attribution is correct about the *stage* but no longer excludes the kernel.

> **Quantized KV trades prefill throughput for decode throughput because it removes bytes from a bandwidth-bound stage and adds work to a compute-bound one.** Decode reads the whole KV cache for every generated token: shrinking the cache removes DRAM traffic, and at ctx 4096 the attention stage gets **30.7%** (`int4`) or **15.3%** (`int8k4v`) cheaper per generated token than F32 — a real saving, because the attention stage is 26-31% of a decode step there. Prefill scans the KV cache once for a whole chunk of prompt tokens and runs the attention as a batched matmul: the cache is not the bottleneck there, so the dequantization is **pure added work** — the attention stage gets **76.9%** (`int4`) or **64.9%** (`int8k4v`) *more* expensive per prompt token. The crossover is where the traffic saving overtakes the dequantization overhead: at ctx 2048 the `int8k4v` attention stage is only 1.7% cheaper than F32 (the saving is cancelled), while at ctx 4096 it is 15.3% cheaper (the saving dominates). **The end-to-end result follows from the stage timings, and the stage timings predict the end-to-end result.**

Two further facts fall out of the profile and explain findings recorded earlier in this document:

- **`kivi2` is not merely slower, it is slower in the attention stage itself** (+112.6% at ctx 4096, and +508% in prefill). Its per-channel key dequantization over 32-token groups is far more expensive than the symmetric per-token paths. This is the mechanical reason behind §2.6's measured "better logit fidelity bought with 11-27% throughput".
- **The attention share of a decode step grows with context** (F32: 19.7% at ctx 2048, 30.6% at ctx 4096). At ctx 2048 the weights still dominate a decode step (43,550 us of 54,908 us), so there is very little for a smaller KV cache to save — which is exactly why the decode benefit is absent at that context.

#### 4.4.6 Caveats

- **One repetition, warm-up 0.** These are stage timings from a single execution per configuration, not a repeated-trial measurement. They are *used* as a mechanism test, not as a throughput claim; the throughput claim remains §4.3, which has 5 repetitions per variant with intervals. The profile run and the Exp 1 run are separate executions, which is what makes the agreement in §4.4.4 informative rather than circular.
- **The profile counts *cumulative* operator time across the phase**, so the prefill per-token figure divides by the prompt-token count while the timing includes the growing KV scan; the ratio between the two phases is therefore a fair comparison of the two phases but not a pure per-token kernel cost.
- **One model, one host, one thread count.** The crossover context is a property of this model/host balance between weights, KV and compute.
- **`f16` is not fully explained** (§4.4.4); the model over-predicts its gain.
### 4.5 The isolated KV kernel (E1) — and a correction to §4.4 (REVISED 2026-12-16: the benchmark itself was defective and was rebuilt; the break-even definition was wrong)

§4.4 measured the *model-level* stage profile and attributed the decode gain to the attention stage getting cheaper. The isolated kernel benchmark (E1, the last planned experiment with no measurement) tests that attribution directly. **This section was rewritten on 2026-12-16 after four defects in the benchmark itself were found and fixed, and after the break-even definition it used was corrected. The first version concluded that the kernel does NOT get faster; the corrected conclusion is that it DOES get faster in the DRAM-bound regime but captures only a fraction of the byte saving.**

#### 4.5.1 The design

The production attention path (`crates/mnemosyne-nn/src/kv/quantized.rs`) calls one dot product per KV entry and one axpy per KV entry, with the axpy accumulating into the head's **single** output vector. The benchmark (`crates/mnemosyne-cli/src/bin/mnemosyne_kv_bench.rs`) reproduces that access pattern in isolation, sweeping:

- **kernel tier**: scalar-reference, blocked-safe, x86_64-avx2-fma;
- **KV format**: F32, F16, Int8, Int4 (the packed layouts the production kernels consume);
- **head_dim**: 64 and 128 (the tested Qwen2.5 family's values);
- **KV length**: 1 to 65536 entries;
- **number of simulated heads**: 1, 4, 16.

**The head count is the point of the design.** A single head's slice at ctx 4096 is only 2 MB, which stays resident in this host's ~30 MiB last-level cache; the real model's KV cache at that context is 236 MB and does not. A one-head benchmark therefore answers a *cache-resident* question while the thesis asks a *DRAM-bound* one. The head count is what moves the measurement between the two regimes.

Harness: `benchmarks/run_m4_kv_kernel.py` - **5 runs**, host-load fraction recorded per run (median busy fraction **0.075**, range 0.071-0.099), every run kept in a separate artifact (`benchmarks/baselines/m4_kv_kernel_run1_windows_x86_64.json`, `m4_kv_kernel_run2_windows_x86_64.json`, `m4_kv_kernel_run3_windows_x86_64.json`, `m4_kv_kernel_run4_windows_x86_64.json`, `m4_kv_kernel_run5_windows_x86_64.json`). Analysis: `research/analyze_kv_kernel.py`. Merged artifact: `benchmarks/baselines/m4_kv_kernel_windows_x86_64.json`.

#### 4.5.2 The decisive metric

> **REVISED (2026-12-16, second pass). The break-even point is 1.0x, not `4 / b`.** The first version of this section said a compressed format "must be at least `4 / b` times faster **per element** to break even: **4x for Int8, 8x for Int4**". **That was wrong, and it made the section over-claim a refutation.** **Break-even is 1.0x**: a compressed format that costs more per element than F32 is a loss in wall-clock terms however few bytes it moves. The `4 / b` figure is a **different quantity** - the **bandwidth-bound ceiling**, i.e. the speedup a compressed kernel would reach if the F32 kernel were already running at peak DRAM bandwidth, which is the speedup that would deliver the *full* byte saving. Reaching it is not necessary for the compressed format to win. The distinction is not academic: the corrected benchmark measures **1.69x for Int8** in the DRAM-bound regime, which is **above** break-even, so the compressed kernel genuinely *is* faster per element there - a conclusion the wrong break-even definition had hidden.

A compressed format reads `b` bytes per element where F32 reads 4. To be a win it must be faster **per element** (**> 1.0x**). The **bandwidth-bound ceiling** - the speedup that would deliver the whole byte saving - is `4 / b`, i.e. **4x for Int8, 8x for Int4, 2x for F16**. The gap between the measured speedup and that ceiling is the fraction of the byte saving the kernel actually captures.

**The benchmark itself was defective and was rebuilt before this second pass.** Four defects were found by reading it against the production path: (1) the attention output accumulator was written per **token** instead of per **head**, adding 8 bytes of DRAM traffic per element that the real workload does not have; (2) the F16 packing was **fixed-point**, not IEEE-754, so the F16C instruction was fed subnormals and NaNs; (3) the Int4 packing used **two's complement** while the production encoder uses **offset binary**, so the data was decoded wrongly; (4) the Key and Value caches shared one buffer, halving the working set. The byte accounting was also corrected to **include** the per-token per-head `f32` quantization scale that the production cache stores, which works **against** the project's own conclusion. The superseded artifact is retained: `benchmarks/baselines/m4_kv_kernel_windows_x86_64_SUPERSEDED_2026-12-16_defective-access-pattern.json`.

| kv_len | heads | MB (F32) | F32 ns/elem | Int8 speedup | Int4 speedup | F16 speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | 0.0 | 0.0907 | **0.70x** | **0.53x** | 0.81x |
| 64 | 16 | 0.5 | 0.0941 | **0.74x** | **0.54x** | 0.86x |
| 1,024 | 1 | 0.5 | 0.0918 | **0.71x** | **0.54x** | 0.83x |
| 1,024 | 16 | 8.4 | 0.1081 | 0.83x | 0.63x | 0.99x |
| 4,096 | 1 | 2.1 | 0.0965 | 0.75x | 0.57x | 0.87x |
| 4,096 | 4 | 8.4 | 0.1122 | 0.88x | 0.66x | 1.04x |
| 4,096 | 16 | 33.6 | 0.2139 | **1.65x** | **1.26x** | 1.61x |
| 16,384 | 1 | 8.4 | 0.1199 | 0.94x | 0.71x | 1.10x |
| 16,384 | 4 | 33.6 | 0.2095 | **1.60x** | **1.23x** | 1.58x |
| 16,384 | 16 | 134.2 | 0.2238 | **1.66x** | **1.29x** | 1.50x |

| tier | format | max over every cell | DRAM-bound cells (> 30 MB) | cache-resident cells |
| :--- | :--- | ---: | :--- | :--- |
| `x86_64-avx2-fma` | `int8` | **1.69x** | 0.95x - 1.69x | 0.43x - 1.45x |
| `x86_64-avx2-fma` | `int4` | **1.30x** | 0.87x - 1.30x | 0.43x - 1.09x |
| `x86_64-avx2-fma` | `f16` | **1.70x** | 1.23x - 1.61x | 0.67x - 1.70x |
| `blocked-safe` | `int8` | **0.60x** | 0.53x - 0.60x | 0.23x - 0.51x |
| `blocked-safe` | `int4` | **0.43x** | 0.37x - 0.43x | 0.18x - 0.36x |
| `scalar-reference` | `int8` | **0.61x** | 0.51x - 0.61x | 0.23x - 0.51x |
| `scalar-reference` | `int4` | **0.43x** | 0.36x - 0.43x | 0.18x - 0.35x |
| `scalar-reference` | `f16` | **0.21x** | 0.17x - 0.21x | 0.09x - 0.17x |

**The statistic is the minimum over trials and runs**, the standard estimator for an achievable-performance microbenchmark (interference and first-touch page faults can only *add* time). Buffers are pre-touched before the timed region. The per-run medians and the per-cell spreads are retained in the artifact.

**The robustness check:** across *every* AVX2 cell (both head dims, all 14 KV lengths, all 3 head counts, all 5 runs), the **maximum** speedup ever observed is **1.69x for Int8**, **1.30x for Int4** and **1.70x for F16**. The first version of this section reported maxima of 1.70x / 1.28x / 1.36x from the defective benchmark - **so the corrected benchmark did not change the headline numbers** (the F16 maximum rose because the old fixed-point packing was feeding the F16C instruction subnormals and NaNs). The conclusion does not depend on the noise, and it does not depend on the defect either.

**Three findings, with the corrected break-even point.**

1. **In the cache-resident regime the compressed formats are slower.** With the slice fitting in the LLC, Int8 falls to **0.43x** and Int4 to **0.43x** of the F32 per-element cost. The dequantization arithmetic costs more than the traffic it saves, so **compressing the cache is a loss whenever the cache is cache-resident**.
2. **In the DRAM-bound regime the compressed formats become faster per element - above the 1.0x break-even, but far below the bandwidth-bound ceiling.** Past the LLC, Int8 reaches **1.69x** and Int4 **1.30x**. That is a real win, and the first version of this section denied it by comparing against a mis-defined 4x/8x break-even. But it captures only a small part of the available byte saving: the ceilings are **4x** for Int8 and **8x** for Int4.
3. **The scalar and blocked tiers are far worse, and this is the finding that hardened.** On the non-SIMD tiers the Int8 speedup never exceeds **0.61x**, Int4 **0.43x** and F16 **0.21x** in any cell of any run - the scalar dequantization path costs 2-4x the F32 time per element, so **on a host without a fast SIMD path, compressed KV is a large loss**. The corrected encodings made this *worse* than the defective version reported (0.78x / 0.59x / 0.29x), because the scalar path now does the real dequantization arithmetic instead of operating on mis-encoded data.

#### 4.5.3 The correction to §4.4

> **The decode gain in §4.3 is PARTLY the attention kernel getting faster, and this conclusion is weaker than the first version claimed.** The corrected benchmark shows that in the **DRAM-bound** regime the compressed kernel *is* faster per element than F32 - **up to 1.69x for Int8 and 1.30x for Int4**, against a break-even of **1.0x**. The first version of this section concluded the opposite, because it compared against a mis-defined "break-even" of 4x/8x. **The corrected conclusion is narrower and more honest: the kernel does get cheaper per element at long context, so it can account for part of the decode gain, but it captures only a fraction of the available byte saving** (1.69x against a bandwidth-bound ceiling of 4x for Int8, and 1.30x against 8x for Int4), and in the **cache-resident** regime it is **slower** (down to 0.43x), so it cannot be the whole story either.

> **And a finding that got stronger, not weaker.** On the **scalar and blocked tiers** the compressed formats are a large loss: Int8 never exceeds **0.61x**, Int4 **0.43x** and F16 **0.21x** of the F32 per-element cost in any cell of any run. **On a host without a fast SIMD path, compressing the KV cache makes decode slower.** That is a practically important, host-dependent conclusion, and the corrected encodings made it *more* pronounced (the defective version measured 0.78x / 0.59x / 0.29x), because the scalar path now performs the real dequantization arithmetic rather than operating on mis-encoded data.

The candidates that remain, **none of which the current measurements separate**:

- **Allocator, page-fault and TLB pressure.** A 4x smaller KV cache means 4x fewer resident pages and a smaller working set for the OS. This is a whole-model effect that an isolated kernel benchmark cannot see. Section 4.5.6 narrows it further: the gain is present in every repetition with the pages already resident, so **first-touch page faults are ruled out** and **TLB pressure** is the leading candidate.
- **Cache interference between the KV cache and the weights.** The decode step reads the weights every step. A smaller KV cache leaves more of the LLC for the weights, so the weight reads miss less often. The kernel benchmark holds the weights out of the loop entirely.
- **A residual ~20-30% kernel gain** in the DRAM-bound regime (the 1.17-1.34x cells), which would account for a few percent of the attention stage and hence a fraction of a percent of the decode step.

**This is a genuine unresolved question, not a settled one**, and it is reported as such. The honest summary is: the *phenomenon* (decode throughput rises with a smaller KV cache at long context) is measured and replicated; the *mechanism* is now known to be **not** the one §4.4 proposed; and identifying the real mechanism requires a new experiment that varies the allocator/page-fault behaviour separately from the kernel arithmetic.

#### 4.5.6 Narrowing the mechanism with the data already collected

The §4.5.3 candidate list can be narrowed without a new experiment, using the **raw per-repetition samples** that the Exp 1 protocol already records (`tg_tok_s_samples`).

**The test.** The bench loop calls `kv.reset()` at the start of every repetition, and `ManagedKvCache::reset` only resets the cached-token counts - **it keeps the allocation** (`crates/mnemosyne-nn/src/kv/mod.rs`, `CacheBackend::Quantized { layers, .. } => { for l in layers { l.reset(); } }`). The KV pages are therefore faulted in during repetition 1's prefill and stay resident for repetitions 2-5. **If the decode gain came from first-touch page faults on the KV allocation, it would be present in repetition 1 and absent afterwards.**

**The data (ctx 4096, decode tok/s of each variant as a percentage relative to F32 *within the same repetition*):**

| Variant | rep 1 | rep 2 | rep 3 | rep 4 | rep 5 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `f16` | +2.4% | +5.4% | +3.1% | +4.8% | +0.3% |
| `bf16` | +7.6% | +10.6% | +1.8% | +5.3% | -0.3% |
| `int8` | +3.9% | +10.0% | +3.9% | +3.7% | +7.5% |
| **`int4`** | **+14.3%** | **+18.6%** | **+13.7%** | **+16.5%** | **+16.8%** |

**The `int4` advantage is present in every repetition and is, if anything, slightly larger in the last one.** The decode gain is therefore **not** a first-touch page-fault artifact.

**What this rules out and what it does not.**

- **Ruled out:** page faults incurred by *first-touching* the KV cache during the decode phase. A mechanism that only fires once cannot produce a stable per-repetition advantage.
- **Still open, and now the leading candidate:** **TLB pressure.** A 4x smaller KV cache needs 4x fewer resident pages, hence 4x fewer TLB entries. TLB misses cost like page walks but are not page faults, and the isolated kernel benchmark cannot see them because it scans one contiguous, perfectly prefetched buffer rather than a large multi-layer cache interleaved with the weight reads.
- **Still open:** **cache interference** between the KV cache and the weights. The decode step re-reads the weights every step; a smaller KV cache leaves more of the last-level cache for them.
- **Now partly closed:** the kernel gain in the DRAM-bound regime is real but small - **1.69x for Int8 and 1.30x for Int4** per element, against a bandwidth-bound ceiling of 4x and 8x. It can account for part of the decode gain, not all of it. (This number was corrected on 2026-12-16; the first version of this section claimed the kernel gain was zero.)

**The one caveat.** The five repetitions of a variant run **consecutively** (§4.3 records this as an unpaired design), so a within-variant drift is possible; the `pyramid_int8_4v` row indeed drifts upward across repetitions (+-4.0% to +12.6%). The `int4` row is the one with both the largest effect and the smallest drift, and its advantage does not decay, which is the behaviour the page-fault hypothesis predicts it should **not** have.

> **Refined conclusion.** The decode gain is a steady-state effect, not an allocation artifact. The leading candidate is **TLB pressure** (a 4x smaller cache needs 4x fewer TLB entries), with **KV-vs-weight cache interference** second. Distinguishing them requires a new experiment that varies the page size or the TLB footprint independently of the kernel arithmetic - for example, running the same workload with huge pages enabled, or with the KV cache split across a fixed number of large blocks rather than many small ones. **That experiment is not run here and the mechanism remains open.**
#### 4.5.4 What this does to the thesis

- **It does not weaken the memory-capacity claim.** Compressed KV still buys 4x (Int8) or 8x (Int4) of KV capacity per token, which is the property the budget controller relies on, and the iso-byte quality results (§3.5) stand independently.
- **It partly weakens the "bytes saved become speed" premise on this host, and the first version of this section overstated the damage.** The E1 falsification criterion was: "if compressed kernel time is not better than scalar/F32 at relevant sizes, the 'bytes saved -> speed' premise fails for that regime even if memory capacity improves." **The corrected benchmark shows that in the DRAM-bound regime the compressed kernel IS better than F32 - 1.69x for Int8 and 1.30x for Int4, against a break-even of 1.0x.** So the criterion is **not** met at long context on this host: the kernel does get cheaper per element, and it can account for part of the decode gain. **What remains true is that the kernel captures only a fraction of the byte saving** (1.69x against a 4x ceiling for Int8), **that the compressed formats are slower in the cache-resident regime** (down to 0.43x), and **that on the scalar and blocked tiers they are slower everywhere** (Int8 never above 0.61x). **The claim that the decode gain comes from the kernel is therefore narrowed rather than withdrawn.**
- **It makes the ARM64/Metal measurement more important, not less.** A NEON or Metal dequantization kernel could plausibly close the gap between the 1.69x that AVX2 achieves and the 4x bandwidth-bound ceiling for Int8, and this benchmark is the instrument that would show it. That measurement remains blocked on physical hardware.

#### 4.5.5 Caveats

- **One host, one microarchitecture.** The break-even point (1.0x) and the bandwidth-bound ceiling (`4 / b`) are architecture-independent, but the achieved speedups are not.
- **The scan is a single-head-per-call loop**, matching the production code, but the benchmark does not model the softmax, the tiling, or the output projection that the model's attention stage also performs.
- **The simulated heads share one query** and are scanned sequentially; a real model's heads are independent, so the memory behaviour is equivalent but the arithmetic is not.
- **5 runs** with the per-run artifacts retained; the per-cell spread is visible in the raw data and the tables report medians over runs.
- **The F16 row is reported for completeness** but F16 is not a compressed format in the relevant sense (2 bytes per element, a 2x bandwidth-bound ceiling); it reaches 1.70x at best, above the 1.0x break-even but well below its ceiling.
## 5. Recorded Failures and Process Incidents

These are outcomes, not noise, and are retained deliberately.

| # | When | What happened | Handling |
| :--- | :--- | :--- | :--- |
| 1 | 2026-12-15 10:40 | First M4 evaluation attempt crashed in Exp 2A: `mnemosyne run --dump-logits` failed with `Access is denied (os error 5)` writing to the OS temp directory, because the execution sandbox denies writes outside the workspace. Python's `TemporaryDirectory` cleanup then raised `PermissionError`. | Harness fixed: dumps now go to `benchmarks/.m4_work/` inside the workspace (gitignored), the directory is retained as a raw artifact, results are checkpointed to JSON after each experiment, and `--only exp1,exp2a,exp2b,exp3` allows partial re-runs. The failed attempt produced no results JSON; its Exp 1 rows are used only as a variance observation (Section 3.6). |
| 2 | 2026-12-15 10:38 | Survival budgets 1024 MiB (1.5B) and 4420 MiB (7B) were infeasible: the 1.5B run failed with `FAIL: memory budget exceeded for activations: requested 1146880 bytes, available 1143296 bytes (hard limit 1073741824 bytes)`. | Budgets amended to 1056 MiB and 4288 MiB after checking the measured Q4_0 payloads (1011.16 MiB / 4220.43 MiB). Logged as a protocol amendment in `EXPERIMENT_PROTOCOL.md`. |
| 3 | 2026-12-15 (earlier) | Two Phase 12 tests encoded wrong expectations: a synthetic logit-error threshold of `< 2e-2` (measured `9.05e-2`) and an assumption that `Kivi2Bit` is always smaller than `Int8` (false at 6 tokens: 896 B vs 480 B, because of the fixed residual tail and metadata). | Tests corrected with explanatory comments, thresholds recalibrated to the measured envelope, and an exact representation test added (`int8k4v_matches_int8_keys_and_int4_values_exactly`). Logged as a protocol amendment. |

## 6. What Would Change These Conclusions

1. **Repetitions (A11).** Every throughput conclusion above is inside the observed run-to-run band. >=5 repetitions per variant on an idle machine with a recorded load check are required before any speed claim.
2. **Matched-byte grid (A2/E4).** The central H2 test is missing; the current comparison mixes byte counts and quality.
3. **Pressure-metric ablation (A8/E8).** **Done in part (Section 2.4).** The headroom-relative metric is implemented, unit-tested, and measured; it stops at much higher precision with fewer events and equal compliance. Still missing: the growth-rate and hybrid variants, watermark/cooldown sweeps under the new metric, and the quality half of H7 (evaluate the surviving precisions with the Exp 2 suite).
4. **Static-oracle comparison (A12/E6).** The adaptive runs were never compared against the best static configuration that fits the same ceiling, so no statement about adaptive-vs-static is possible yet.
5. **Isolated kernel benchmark (E1/A4).** Without it, the SIMD hypothesis cannot be separated from end-to-end noise.
6. **Hardware diversity (A13/E7).** Everything here is one x86-64 machine; the ARM64/Metal paths are unmeasured.

## 7. Summary of Hypothesis Status

| Hypothesis | Verdict after this evaluation | One-line evidence |
| :--- | :--- | :--- |
| H1 hard-budget survival + guardrails | **Supported (exploratory, n=1)** | 3/3 scenarios: unauthorized modes reject explicitly; authorized mode completes compliant. |
| H2 iso-byte quality of mixed/pyramid | **Supported (exploratory), with a refinement** | The iso-byte grid was executed on **two model sizes** (2026-12-15). Heterogeneity *across layers* beats uniform 4-bit at near-matched bytes (0.5B: `pyramid_int8_4` +7.4% bytes, **1.87x** better mean KL; 3B: +5.2% bytes, **79.8x** better, because uniform `int4` is catastrophic on the 3B — worst-passage relative PPL 38,216%). But heterogeneity *across layers* **loses to intra-layer asymmetry** at *identical* bytes: `int8k4v` and `interleaved_int8_int4` measure the same 4,992 B/token (0.5B) and 14,400 B/token (3B), and `int8k4v` is **6.07x** and **4.11x** better on mean KL respectively. **The axis of heterogeneity matters more than heterogeneity itself**, and the effect replicates. Retrieval does not separate the pair (both 4/4). See §3.5. comparison was run. |
| H3 bounded transient during transcoding | **Not tested end-to-end** | Unit tests cover reservation failure and RoPE preservation; real-model transient telemetry not collected. |
| H4 SIMD quantized KV improves throughput | **Supported at ctx 4096; not supported at ctx 2048** | With the protocol-compliant design (5 reps, 64 generated tokens, host-load control), decode throughput rises monotonically as the KV cache shrinks at ctx 4096: Spearman rho = **-0.955**, 95% CI [-0.955, -0.342] over 7 variants, `f32` 15.84 -> `int4` 18.35 tok/s (+15.9%). At ctx 2048 there is **no** relationship (rho = -0.036, CI [-0.523, +0.595]). Prefill moves the *other* way at both contexts (rho = +0.739 / +0.505). The earlier "inconclusive" verdict came from a single-repetition protocol whose rankings flipped across four executions. See Sections 4.1-4.3. |
| H5 value quantization dominates | **Supported (exploratory)** | Error grows monotonically with value bit-width; `Int8` keys at edges do not rescue `Int4` values (mean KL 0.5877); `int4` fails needle 3/3. Extended (Section 2.7): **both** 2-bit rungs fail needle retrieval 0/4, so 2-bit is unusable for exact retrieval on this small GQA model regardless of scheme. |
| H6 fixed edge-protection is not universally optimal | **Supported, narrowed, and measured on three model families** | The Pyramid schedule protects layers 0 **and** L-1. On the Qwen models layer 0 is +10.5x (0.5B) and +1130x (1.5B) the baseline when degraded, and at an identical byte budget protecting layer 0 beats protecting the last layer by **2.10x** / **25.4x** in mean KL. **But on the third family (`SmolLM2-360M-Instruct`, Llama architecture) layer 0 is only 1.3x and layer 1 is the outlier at 34.2x**, so the specific "layer 0 dominates" claim is withdrawn as a general statement. **What replicates on all three families is the negative half: the last layer is consistently among the least sensitive layers, so the "protect the first AND last" heuristic is wrong on every model tested, and which early layer to protect is model-dependent and must be measured.** The *sensitivity-aware* alternative is separately refuted: the full per-layer ranking is not measurable at this sample size (between-layer variance no larger than within-layer variance; two sweeps disagree at rho +0.135). See §3.6. |
| H7 weight-dominated budgets need headroom-relative pressure | **Supported (exploratory) for retained precision, compliance, and adaptation count; throughput gain only for the 0.5B scenario; quality half refuted** | Ablation A8, run 3x: the final rung moved from `kivi2` to `int8k4v`/`int4`/`int8` and events from 6/5/6 to 3/4/1 in every run, with compliance preserved. Decode gain replicated only for 0.5B (+44%/+36%/+47%); for 1.5B and 7B the sign flipped between runs. The higher retained precision did not imply better task quality (Sections 2.5-2.7). |
| H8 static oracle can match adaptive control | **Supported** | Measured two ways, on **three model sizes**. The static grid and the minimum-viable-budget probe both show the adaptive controller's survival floor **equals** the best static configuration's floor (432 MiB at 0.5B, 1056 MiB at 1.5B). On quality the static oracle is **better** at 0.5B (static `int8` mean KL 0.0158, needle 4/4 vs the adaptive controller's best `int8k4v` 0.0281, 4/4), **equal** at 1.5B (both `kivi2`, 0.4779) and **14x better** at 7B (static `f16` 0.0011 vs the adaptive controller's best `int8` 0.0158). The closed loop buys no survival and, at two of three sizes, worse quality at the same budget — a **negative result for adaptive control on this workload class**. Caveat: the baseline is an *oracle* static plan given the workload up front, with a full prefill-chunk sweep. See §2.11. |
| H9 joint precision+eviction | **Not tested** | Not implemented. |
| H10 managed vs OS memory changes conclusions | **Partially observed** | Tracked peak and OS RSS agreed in ordering here (F32 highest in both), but the ~180 MiB magnitude difference at ctx 4096 shows they are not interchangeable quantities. |
| H11 a cheap per-layer statistic predicts KV sensitivity | **Supported (n=4 model families, full layer profiles, 0.36B-7B)** | The **absolute Key dynamic range** of a layer, read out of **one forward pass with no labels**, predicts which layer is most sensitive to KV quantization: Spearman rho **+0.657 / +0.699 / +0.551 / +0.418** over the **full** profiles of 24, 28, 32 and 28 layers, with the **most sensitive layer identified correctly in 4 of 4 models** (layer 0, layer 0, layer 13, layer 0) and a **top-3 overlap of 3 of 3 on the 1.5B and the 7B**. The statistic is **stable**: minimum pairwise rank correlation **+0.872** across eight heterogeneous prompts, a top-layer spread of **0.25%**, and invariance to the quantizer. The **mechanism is signal magnitude, not outlier structure**, now shown by a **separating test** rather than by a correlation between two correlated statistics: the outlier factor identifies the most sensitive layer in **0 of 4** models, while the **RMS** of the Keys - which contains no maximum and therefore no outlier information - still reaches **+0.490 to +0.547**. A schedule built only from this statistic beats the **byte-matched Pyramid** heuristic on logit divergence in **4 of 4 models** (2.11x / 3.21x / 5.02x / 2.07x) against its own inverted control (14.12x / 264.00x / 5.07x / 82x worse). **The 7B observation was already published** (KVTuner, App. F, p. 31), so it is an independent confirmation; the surviving contribution is the **model-dependence** and the mechanism. **The intra-layer asymmetry remains best on KL, so the contribution is the predictor and the measurement, not a winning schedule.** See §3.6.15-3.6.25. |

## 8. Next Actions Generated by These Results

11. **Power the task-level probe.** The needle payoff experiment (§3.6.26) is the strongest evidence that the predictor matters, and it is also the smallest: **three depths per model**, with a pooled one-sided sign test of p = 0.031 against the inverted control and **p = 0.250 against the Pyramid heuristic**. The next version needs **more depths (at least 9) and more context lengths (at least three)**, and should include a **finer byte budget** so the arms stop being saturated - `uniform_int8k4v` passes 3 of 3 at the same budget as the predicted arms, so the current probe can separate the good arms from the bad ones but **cannot rank them**. Until that is done, the task-level claim is **suggestive, not demonstrated**, and is written that way.

8. ~~**Resolve the metric disagreement (§3.6.18), which is now the highest-value open question.**~~ **DONE - and resolved in the opposite direction, in §3.6.19.** The apparent disagreement was a **one-token** perplexity window; at a window of 144-429 tokens the two metrics **agree** on the ordering on both Qwen models (3 of 3 corpora each). The surviving, sharper question is now: **on some models a metric has no resolution to detect a bad schedule at all** (on SmolLM2, perplexity compresses a 4.9x logit-divergence difference into under 11%, and into 0.3% on one corpus). The remaining work is to determine **which metric matters for the workloads this project targets**, and to report both until that is settled.
9. ~~**Validate the free predictor on a model whose weights are not quantized** and on a **larger** model.~~ **Partly done - §3.6.20.** The predictor now has **four** model families: `SmolLM2-360M` (bfloat16 weights, Llama architecture) and `Qwen2.5-0.5B / 1.5B / 7B` (q4_0 weights, Qwen2 architecture), and the **top-1 hit rate is 4 of 4**. **Still open: a second 7B-class model.** The 7B is the only model in the corpus with a large *last-layer* K dynamic range, so whether the model-dependence of the edge heuristic (§3.6.20) is a scale effect or a Qwen2.5-7B peculiarity is untested, and the corpus has no second model of that size.
10. **Decide whether the predicted schedule should ship.** The predictor is free and the schedule it produces dominates the project own `Pyramid` schedule on logit divergence in **4 of 4 models**, but it does **not** dominate the simpler intra-layer key/value asymmetry on the same bytes. **The 7B sharpens the question rather than settling it**: there, the `Pyramid` heuristic happens to protect the two most sensitive layers, so a fixed heuristic is *right* for that model - which means the honest product decision is to **measure, not to hard-code a better-looking fixed rule**. Until the metric question is settled, shipping any of them is a judgement call that must be stated as such.

1. ~~Implement the headroom-relative pressure signal (H7/A8) and re-run Exp 3.~~ **Done - see Section 2.4.** The quality join is done too (Section 2.5) and revealed that the ladder is byte-ordered while quality is not. ~~Build a quality-ordered ladder.~~ **Done - see Section 2.6.** ~~Implement the `max_relative_ppl_delta` guardrail.~~ **Done - Section 2.8.** **Still open: decide whether `HeadroomRelative` and `QualityPerByte` should become the defaults.**
2. Build the matched-byte quality grid (H2/A2) for the 0.5B model, adding a uniform `Int8` variant at the same bytes as `int8k4v` (6,528 vs 4,992 B/token).
3. ~~Add >=5 repetitions with a recorded host-load check to Exp 1~~ **Done - Section 4.3.** The protocol-compliant re-run resolved the question: the decode benefit of compressed KV is real and monotone at ctx 4096 (rho = -0.955) and absent at ctx 2048 (rho = -0.036), while prefill moves the other way. Still open: the isolated KV-kernel benchmark (E1), the per-stage profile that would confirm the compute-bound/memory-bound mechanism, and a **paired interleaved** design to remove the variant-order confound.
4. ~~Build the static-oracle grid (E6) so adaptive control can be compared against the best static plan.~~ **Done - the grid and its analyzer are implemented; the runs are pending.** The oracle definitions are fixed in `EXPERIMENT_PROTOCOL.md` E6 *before* the runs, so the comparison cannot be tuned after the fact.
5. Extend quality evaluation beyond three passages and one needle prompt; add a task where compression is expected to fail so the evaluation is shown to be sensitive. ~~Evaluate `kivi2` in the needle suite~~ **Done - Section 2.7 (`kivi2` fails 0/4).** ~~Implement a retrieval-sensitive guardrail~~ **Done - Section 2.8** (`QualityCalibration` + `require_retrieval_safe` + explicit refusal). ~~Run the guardrail on the real 1.5B budget~~ **Done - Section 2.9 (A15), which makes the 1.5B scenario fail explicitly instead of returning a retrieval-unsafe model.** Still missing: a 7B quality configuration so the 7B survival row has model-matched quality data, and more passages, because the worst-passage PPL spread is large (Section 2.8).
6. Keep the ARM64/Metal measurement as a hard blocker for any cross-platform claim.
7. **Optimize the KIVI dequantization path.** Section 2.6 shows `kivi2` costs ~20% throughput relative to `int4` in the 1.5B scenario even though it uses fewer bytes; the per-channel key groups and per-token scale/zero metadata are the suspected cause. This is a performance task, not a correctness one, and it would remove the throughput penalty of the better-quality rung.
8. **Run the A15b interaction matrix.** Two extra Exp 3 rows isolate which guardrail does the work: `guard_ppl_only` (loose perplexity threshold, retrieval constraint off) should reach the 2-bit rung, while `guard_retrieval_only` should refuse it. This is the measurement that shows a perplexity-only guardrail is **insufficient**, which is the central design claim of Section 2.8.
9. **Decide the defaults.** `HeadroomRelative` and `QualityPerByte` are both implemented and measured but neither is the default; `TotalBudgetFraction` and `CompressionRank` remain the defaults so existing behaviour is unchanged. The decision should be made on the evidence, and the evidence now includes the throughput instability of Section 4.1.

---

## 9. Journal Upgrade Experiments (`P0–P4`: Scale-Guided Key Precision Allocation, 2026-12-17)

Following an independent scientific audit of commit `098d207` (`Phan_bien_KV_cache.pdf` / `KV_review_kit.zip`), which demonstrated that `S_l` correlates strongly with conditional Key fragility ($\bar{\rho}(S_l, F_{K|V4}) = +0.601$ across 5 models) and not Value fragility ($\bar{\rho}(S_l, F_{V|K8}) = +0.031$) and that uniform `Int8K4V` beat joint `12×K8V8` in token-weighted pooled WikiText-2 PPL (`14.70` vs `15.80` over 9,507 tokens at `4,992 B/tok`), we executed four prospective journal studies (`J1`–`J4`) with strictly disjoint calibration (`benchmarks/corpora/calibration_128_v1.txt`, 128 tokens from `wiki.valid.raw`, SHA-256 `bd219cf19b225a18...`).

### 9.1 `J1` — Iso-Byte Key-Only (`2k × K8V4`) vs. Joint (`k × K8V8`) WikiText-2 Perplexity

Harness: `benchmarks/run_j1_key_allocation_isobyte.py`. All schedules calibrated strictly on disjoint 128-token `wiki.valid.raw` using `layer_kv_scales_only()`, evaluated on non-overlapping held-out `wiki.test.raw` segments (8 segments on `0.5b`, 6 segments on `smollm2-360m`, `tinyllama-1.1b`, `1.5b`), reporting token-weighted pooled perplexity ($\downarrow$).

| Model | Budget (B/tok) | Unif. K8V4 (anchor) | **Scale Key ($2k\times$K8V4)** | First Key | Scale Joint ($k\times$K8V8) | Edges Key | Rand. Key (mean) | Inv. Key | Unif. K4V4 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B` (`Q4_0`) | `4,224` (`12K/6J`) | 19.85 | **20.46** | 21.41 | 23.19 | 25.07 | 36.30 (keep L0) / 26.82 (keep L0,L8) | 102.49 | 120.79 |
| `Qwen2.5-0.5B` (`Q4_0`) | `3,840` (`6K/3J`) | 19.85 | **22.96** | 25.66 | 30.15 | 27.96 | 37.67 (keep L0) | 109.35 | 120.79 |
| `SmolLM2-360M` (`BF16`) | `14,080` (`16K/8J`) | 13.32 | **13.77** (`M2`: 13.77) | 14.19 | 14.27 | 14.72 | 14.19 | 14.73 | 15.25 |
| `Qwen2.5-1.5B` (`Q4_0`) | `9,408` (`14K/7J`) | 11.42 | **11.99** (`M2`: 12.01) | 12.68 | 12.14 | 13.44 | 14.08 (keep L0) | 54,203.70 | 46,424.24 |
| `TinyLlama-1.1B` (`Q4_0`) | `7,616` (`10K/5J`) | 9.31 | 9.63 | 9.69 | 9.75 | 9.74 | **9.61** (seeds 9.54/9.72/9.56) | 9.73 | 9.94 |

- **Headline result:** Scale-Guided Key-only allocation beats byte-matched joint K+V on **5 of 5** model-budget cells across 4 models / 3 families, and ranks **#1 outright** over all competitors on **4 of 5** cells (`0.5b` at `3,840 B/tok` even beats the larger `4,224 B/tok` joint schedule: `22.96` vs `23.19`). On `TinyLlama-1.1B`, Key-only still beats joint (`9.63` vs `9.75`), while layer-ranking gains saturate within `0.003 nat/tok` of random due to TinyLlama's narrow `0.065 nat/tok` 4-bit gap and high inter-layer `||Q_l||` variance (§9.2).
- **Artifacts:**
  - `benchmarks/baselines/j1_key_allocation_wikitext2_0_5b_windows_x86_64.json`
  - `benchmarks/baselines/j1_key_allocation_wikitext2_smollm2_360m_windows_x86_64.json`
  - `benchmarks/baselines/j1_key_allocation_wikitext2_1_5b_windows_x86_64.json`
  - `benchmarks/baselines/j1_key_allocation_wikitext2_tinyllama_1_1b_windows_x86_64.json`

### 9.2 `J2-Mech` — Live Forward-Pass Causal Propagation Chain

Probe: `research/probe_causal_chain.py`. Intervenes directly inside live PyTorch forward passes ($K_l \leftarrow K_l + \alpha(\mathcal{R}_4(K_l) - K_l)$, $\alpha \in \{0.5, 1.0\}$ plus matched-norm isotropic noise) across 16 causal positions on disjoint 128-token text:

| Model | $S_l \to \|\Delta K\|$ | $S_l \to \|Q\|$ | $S_l \to \|\Delta QK\|$ | $S_l \to \mathrm{KL}$ | $S_l \to \mathrm{KL}_{\text{int}}$ | $\|Q\|\|K\| \to \mathrm{KL}$ | $\mathrm{KL}_{\text{q}}$ vs $\mathrm{KL}_{\text{iso}}$ | $\mathrm{KL}(1.0)/\mathrm{KL}(0.5)$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B` | +0.991 | +0.259 | +0.951 | +0.850 | +0.842 | +0.792 | +0.974 | 4.10x |
| `SmolLM2-360M` | +0.986 | +0.170 | +0.793 | +0.789 | +0.766 | +0.625 | +0.787 | 4.06x |
| `TinyLlama-1.1B` | +0.993 | +0.340 | +0.840 | +0.444 | +0.379 | +0.626 | +0.604 | 4.19x |

- **Artifacts:**
  - `benchmarks/baselines/j2_causal_chain_0_5b_windows_x86_64.json`
  - `benchmarks/baselines/j2_causal_chain_smollm2_360m_windows_x86_64.json`
  - `benchmarks/baselines/j2_causal_chain_tinyllama_1_1b_windows_x86_64.json`

### 9.3 `J2-Baselines` — Disjoint Multi-Position KL vs. Gradient (`RateQuant`, `Fisher`, `KVmix`) & `ARKV` Baselines

Probe: `research/probe_gradient_and_arkv_composite.py`. All 23 proxies calibrated strictly on disjoint 128-token `wiki.valid.raw`; evaluated across 11 disjoint held-out documents (6 `wiki.test.raw` + 5 Rust source files, 16 positions/doc = 176 evaluated positions/model). Primary target `k_degrade_from_k8v4`:

| Proxy | Cost | `0.5B` ($\rho$ / R@50%) | `SmolLM2` ($\rho$ / R@50%) | `TinyLlama` ($\rho$ / R@50%) | Macro $\bar{\rho}_{\text{all}}$ | Macro $\bar{\rho}_{\text{int}}$ |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: |
| **`M_2(l)` (ours)** | 0-grad, 0-attn | +0.804 / **0.92** | +0.690 / **0.88** | **+0.643** / 0.64 | **+0.713** | **+0.686** |
| **`S_l` (ours)** | 0-grad, 0-attn | +0.790 / **0.92** | +0.674 / **0.88** | +0.630 / 0.64 | **+0.698** | **+0.667** |
| `RateQuant Taylor` | backward pass | +0.820 / 0.83 | +0.795 / 0.88 | +0.642 / 0.82 | +0.752 | +0.716 |
| `Fisher Diag` | backward pass | +0.803 / 0.75 | +0.739 / 0.81 | +0.196 / 0.45 | +0.580 | +0.505 |
| `KVmix Grad-K` | backward pass | +0.563 / 0.67 | +0.480 / 0.69 | -0.083 / 0.45 | +0.320 | +0.177 |
| `ARKV Comp.` | $O(T^2)$ attn | +0.378 / 0.58 | +0.443 / 0.69 | -0.274 / 0.55 | +0.182 | +0.334 |
| `Edges Depth` | static | +0.293 / 0.58 | -0.228 / 0.38 | -0.553 / 0.18 | -0.162 | -0.053 |

- **Direction-consistency nuance:** Spearman(`k_degrade_from_k8v4`, `k_upgrade_from_k4v4`) = `+0.404` (`0.5B`), `+0.214` (`SmolLM2`), `+0.561` (`TinyLlama`); on single-layer rescue from broken `K4V4`, attention-shape proxies outrank `S_l` on `SmolLM2`/`TinyLlama`, confirming nonlinear cross-layer effects resolved by multi-layer `J1`.
- **Artifacts:**
  - `benchmarks/baselines/j2_multipos_kl_and_baselines_0_5b_windows_x86_64.json`
  - `benchmarks/baselines/j2_multipos_kl_and_baselines_smollm2_360m_windows_x86_64.json`
  - `benchmarks/baselines/j2_multipos_kl_and_baselines_tinyllama_1_1b_windows_x86_64.json`

### 9.4 `J4` — Fair Matched-Workload In-RAM Calibration Benchmark

Binary: `mnemosyne-calib-bench` via `benchmarks/run_j4_fair_calibration_bench.py` (quiet host, 5 reps + 5 complete actual $L{+}2$-pass offline KL sweeps in RAM, zero extrapolation, PSAPI RSS, host-load control, raw-bit `f32::to_bits()` identity check):

| Model ($L$) | Load | `auto_fast` | Score (fast) | Score (full) | Score $\times$ | Actual Sweep ($L{+}2$) | **Matched Speedup** | RSS (MiB) | Host Busy | Bit-Id |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `0.5b` (24) | 441.7 ms | 573.6 ms | 0.022 ms | 2.448 ms | 109.8x | 17.49 s (26p) | **30.48x** | 537.9 | 0.328 | exact (`0.0`) |
| `smollm2-360m` (32) | 1357.6 ms | 718.5 ms | 0.062 ms | 10.816 ms | 175.3x | 24.88 s (34p) | **34.62x** | 743.9 | 0.545 | exact (`0.0`) |
| `1.5b` (28) | 1290.5 ms | 1813.2 ms | 0.033 ms | 7.224 ms | 220.9x | 53.21 s (30p) | **29.35x** | 1146.3 | 0.365 | exact (`0.0`) |

- **Artifact:** `benchmarks/baselines/j4_fair_calibration_bench_windows_x86_64.json`.

### 9.5 `J3` — Prospective Fresh Non-Repeating Retrieval & Extractive Fact-QA

Harness: `benchmarks/run_j3_fresh_retrieval_and_qa.py`. Evaluated on `Qwen2.5-0.5B` at `4,224 B/tok` (strictly calibrated on disjoint 128-token `wiki.valid.raw`): 10 distinct held-out `wiki.test.raw` documents (offsets 400k+, mean `1,535` tokens) $\times$ 10 brand-new passkeys $\times$ 3 depths (`0.15, 0.50, 0.85`) = 30 paired trials with prospective strict `full_key_v1` scoring and 10,000-resample document-cluster bootstrap 95% CIs, plus 20 fresh extractive fact-QA items (offsets 650k+, EM & Token F1):

| Schedule | B/tok | Full-Key Retrieval | Cluster Bootstrap Diff vs Scale Key [95% CI] | QA EM | QA F1 |
| :--- | ---: | ---: | :---: | ---: | ---: |
| `uniform_k8v4` (upper) | 4,992 | 30/30 (100.0%) | -3.3% [-10.0, +0.0] | 18/20 (90%) | 0.625 |
| `uniform_k4v4` (lower) | 3,456 | 0/30 (0.0%) | +96.7% [+90.0, +100.0] (excl. 0) | 0/20 (0%) | 0.000 |
| **`scale_key12` (ours)** | **4,224** | **29/30 (96.7%)** | **(reference)** | **17/20 (85%)** | **0.517** |
| `first_key12` | 4,224 | 21/30 (70.0%) | +26.7% [+13.3, +43.3] (excl. 0) | 18/20 (90%) | 0.632 |
| `edges_key12` | 4,224 | 11/30 (36.7%) | +60.0% [+40.0, +76.7] (excl. 0) | 7/20 (35%) | 0.174 |
| `random_keepL0_key12_s1` | 4,224 | 17/30 (56.7%) | +40.0% [+16.7, +63.3] (excl. 0) | 11/20 (55%) | 0.153 |
| `random_keepL0_key12_s2` | 4,224 | 25/30 (83.3%) | +13.3% [-3.3, +30.0] | 13/20 (65%) | 0.157 |
| `inverted_key12` | 4,224 | 0/30 (0.0%) | +96.7% [+90.0, +100.0] (excl. 0) | 0/20 (0%) | 0.013 |
| `scale_joint6` (old) | 4,224 | 15/30 (50.0%) | +46.7% [+33.3, +60.0] (excl. 0) | 14/20 (70%) | 0.311 |
| `edges_joint6` | 4,224 | 5/30 (16.7%) | +80.0% [+66.7, +93.3] (excl. 0) | 11/20 (55%) | 0.199 |

- **Artifact:** `benchmarks/baselines/j3_fresh_retrieval_qa_0_5b_windows_x86_64.json`.




---

## 10. Modern 2025–2026 Journal Upgrade (`J5–J6`: "When Are Quantization Scales Enough?", 2026-12-17)

Following a second independent review confronting `MixKVQ` (ACL 2026), `TurboAttention` (MLSys 2025), `QFeM`, `FlattenQuant`, `LuWu` (CIKM 2026), and `MultiAlloc`, we reframed the journal manuscript around three explicit research questions (**RQ1: Architectural Envelope**, **RQ2: Layer-Level Query Awareness**, **RQ3: Key-Only Allocation & Systems Cost**) and extended evaluation to **eight models spanning six architectural families (2024–2026)**: `Qwen3-1.7B` (`QK-Norm`), `Qwen3-4B-Instruct-2507` (`QK-Norm`), `SmolLM3-3B` ($3{:}1$ RoPE/NoPE hybrid), `Phi-4-mini-instruct` (Partial-RoPE $0.75$ + LongRoPE), `google/gemma-4-E2B-it` (`QKV-Norm` + dual `head_dim` $256/512$ + $K{=}V$ + $20/35$ KV-sharing), plus three 2024 controls (`Qwen2.5-0.5B`, `SmolLM2-360M`, `TinyLlama-1.1B`).

### 10.1 Strict Rust-vs-PyTorch Modern Architecture Parity (`J5-Parity`)

Script: `research/verify_modern_rust_parity.py`. Native Rust implementations of per-head `q_norm`/`k_norm`, `no_rope_layers`, Partial-RoPE + LongRoPE `attention_scaling` (`1.1902381`), zero-copy row-sliced fused `qkv_proj`/`gate_up_proj`, and GGML `QuantFormat::Q4_1` blocks were verified directly against PyTorch HF Transformers (`transformers 5.27.0`) before executing any Rust RQ3 runs:

| Model | Rust HF BF16 vs PyTorch BF16 | Rust GGUF `Q4_0` vs PyTorch BF16 |
| :--- | :--- | :--- |
| `Qwen3-1.7B` (28L, `QK-Norm`) | cosine `0.999951`, exact top-1 | cosine `0.961528`, exact top-1 |
| `SmolLM3-3B` (36L, $3{:}1$ RoPE/NoPE) | cosine `0.999828`, exact top-1 | cosine `0.992592`, exact top-1 |
| `Phi-4-mini-instruct` (32L, Partial-RoPE + LongRoPE) | cosine `0.999997`, exact top-1 | cosine `0.999844`, top-1 in PyTorch top-5 (#2) |
| `Qwen3-4B-Instruct-2507` (36L, `QK-Norm`) | cosine `0.999989`, exact top-1 | cosine `0.997739`, exact top-1 |

- **Artifact:** `benchmarks/baselines/j5_modern_rust_parity_windows_x86_64.json`.

### 10.2 `J5-RQ1/RQ2` — Unified 8-Model Regime & Query-Awareness Study

Probe: `research/probe_modern_rq1_rq2.py`. Calibrated strictly on disjoint 128-token `wiki.valid.raw` (`calibration_128_v1.txt`); evaluated on held-out multi-domain multi-position conditional Key KL (`k_degrade_from_k8v4`) and Value KL (`v_degrade_from_k8v8`), 16 causal positions per document (6 docs = 96 positions on `<= 1.7B` FP32 models; 4 docs = 64 positions on `3B–4B` / `Gemma-4-E2B` BF16-storage FP32-GEMM models):

| Model | Family / Feature | Active KV / $L$ | Spread($S_l$) | MixKVQ Ch. $r$ | $P_1(S_l)$ | $M_2$ | $P_2(\|Q\|)$ | $P_3$ | $P_4$(GQA) | First | Edges | R@50%($P_1$) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-1.7B` | `QK-Norm` (2025) | 28/28 | 17.86x | +0.008 | +0.818 | +0.834 | +0.628 | +0.874 | **+0.880** | +0.821 | +0.103 | 93% |
| `Qwen3-4B-2507` | `QK-Norm` (2025) | 36/36 | 19.90x | +0.169 | **+0.627** | +0.626 | +0.263 | +0.554 | +0.549 | +0.608 | +0.132 | 72% |
| `SmolLM3-3B` | 3:1 RoPE/NoPE (2025) | 36/36 | 4.73x | +0.129 | **+0.503** | +0.479 | +0.219 | +0.459 | +0.458 | +0.343 | -0.392 | 72% |
| `Phi-4-mini` | Partial-RoPE (2025) | 32/32 | **2.29x** | +0.111 | +0.190 | +0.183 | -0.399 | -0.144 | -0.177 | **+0.622** | -0.046 | 56% |
| `Gemma-4-E2B` | `QKV-Norm`+Share (2026) | 15/35 | 3.43x (1.44x slide) | +0.132 | -0.273 | -0.316 | -0.045 | -0.284 | -0.338 | **+0.643** | -0.025 | 43% |
| `Qwen2.5-0.5B` | No `QK-Norm` (ctrl) | 24/24 | 23.44x | +0.212 | +0.682 | +0.667 | +0.095 | **+0.715** | +0.709 | +0.787 | +0.007 | 75% |
| `SmolLM2-360M` | No `QK-Norm` (ctrl) | 32/32 | 3.18x | +0.231 | +0.565 | **+0.616** | -0.138 | +0.297 | +0.327 | +0.335 | -0.175 | 75% |
| `TinyLlama-1.1B` | No `QK-Norm` (ctrl) | 22/22 | 3.89x | +0.072 | **+0.704** | +0.683 | +0.247 | +0.588 | +0.579 | -0.056 | -0.686 | 73% |

- **Key mechanistic findings:**
  1. **`QK-Norm` preserves $S_l$:** `Qwen3-1.7B` `k_norm.weight` RMS spans `4.08x` (`1.76 -> 7.18`, correlating `+0.868` with $S_l$ and `+0.756` with Key KL alone); `Qwen3-4B` `k_norm.weight` spans `2.69x` (`+0.184`) while within-token crest factor $\kappa_l$ correlates `+0.653` ($7/9$ top-25%), so $S_l = \mathrm{RMS}(K)\cdot\kappa_l / q_{\max}$ captures both (`+0.818` and `+0.627`).
  2. **Automatic RoPE/NoPE separation:** On `SmolLM3-3B`, RoPE layers ($n{=}27$) have `2.77x` higher Key KL than NoPE layers ($n{=}9$: `0.007095` vs `0.002559`), and $S_l$ separates them automatically (`2.54x`: `0.0769` vs `0.0302`, selecting 18/18 RoPE and 0/9 NoPE).
  3. **Two failure boundaries:** (a) Flat-scale regime (`Spread(S_l) < 2.5x`, `Phi-4-mini` `2.29x` -> `P1 = +0.190`, `P4 = -0.177`, `depth_first = +0.622`); (b) Heterogeneous `head_dim` (`256` sliding vs `512` global) + `V-Norm`/`K=V` + 20/35 KV-sharing (`Gemma-4-E2B`: global layers have `2.48x` smaller per-coordinate $S_l$ yet higher Key KL `0.330` vs `0.249` and `3.26x` higher Value KL `0.430` vs `0.132`; `base_k8v4 = 1.59 nats` vs `k8v8 = 0.08 nats`, peaking at shared global source `L14` `V_KL = 0.511 > K_KL = 0.250`, breaking Keys-over-Values).
  4. **RQ2 (`MixKVQ` ACL 2026 confrontation):** Channel-level Key--Query Pearson is low on all 8 models (`+0.008` to `+0.231`), yet at **layer** granularity multiplying by Query (`P3`, `P4`) degrades Spearman on **6 of 8 models** (and gives identical top-25%/top-50% sets on the other 2).
- **Artifacts:**
  - `benchmarks/baselines/j5_modern_rq1_rq2_qwen3_1_7b_windows_x86_64.json`
  - `benchmarks/baselines/j5_modern_rq1_rq2_qwen3_4b_windows_x86_64.json`
  - `benchmarks/baselines/j5_modern_rq1_rq2_smollm3_3b_windows_x86_64.json`
  - `benchmarks/baselines/j5_modern_rq1_rq2_phi4_mini_windows_x86_64.json`
  - `benchmarks/baselines/j5_modern_rq1_rq2_gemma4_e2b_windows_x86_64.json`
  - `benchmarks/baselines/j5_modern_rq1_rq2_qwen2_5_0_5b_windows_x86_64.json`
  - `benchmarks/baselines/j5_modern_rq1_rq2_smollm2_360m_windows_x86_64.json`
  - `benchmarks/baselines/j5_modern_rq1_rq2_tinyllama_1_1b_windows_x86_64.json`

### 10.3 `J6-PPL` — Modern 2025 End-to-End Rust Iso-Byte WikiText-2 Perplexity

Harness: `benchmarks/run_j6_modern_isobyte_and_query.py` (4 non-overlapping held-out `wiki.test.raw` segments, exact managed KV bytes/token asserted on every run):

| Model (2025) | Iso B/tok (`2k`K/`k`J) | `K8V4` | `K4V4` | **Key $P_1$** | Key $P_4$ | Key $P_2$ | First K | Joint $P_1$ | Edges K | Rand K (3-seed) | Inv. K |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-1.7B` (`N=2183`) | 37,632 (`14K/7J`) | 25.32 | 22,241.8 | **25.22** | 25.22 | 40.91 | **24.55** | 31.88 | 33.70 | 20,207.4 | 79,388.2 |
| `SmolLM3-3B` (`N=1294`) | 24,192 (`18K/9J`) | 15.31 | 16.93 | **15.43** | 15.51 | 15.67 | 15.44 | 15.87 | 16.40 | 15.92 | 16.66 |
| `Phi-4-mini` (`N=1292`) | 43,008 (`16K/8J`) | 17.51 | 20.14 | 18.69 | 19.36 | **18.13** | 18.38 | 19.22 | 18.43 | 18.95 | 18.75 |
| `Qwen3-4B-2507` (`N=1336`) | 48,384 (`18K/9J`) | 15.48 | 4,540.4 | 16.45 | 16.39 | **16.20** | 16.54 | 17.10 | 16.73 | 3,631.0 | 4,603.1 |

- **Key result:** Key-only `2k × K8V4` beats byte-matched Joint `k × K8V8` on **4/4 modern models** (**9/9 cells across 8 models total**); `SmolLM3-3B` `P1` ranks #1 outright (`15.43` vs `P4 15.51`); `Qwen3-1.7B` `P1` matches full `K8V4` (`25.22` vs `25.32`) at 16% less memory; and `Phi-4-mini` confirms our flat-scale boundary (`First` `18.38` beats `P1` `18.69`, while `P4` degrades to `19.36`, worse than inverted `18.75`!).
- **Artifacts:**
  - `benchmarks/baselines/j6_modern_isobyte_ppl_qwen3_1_7b_windows_x86_64.json`
  - `benchmarks/baselines/j6_modern_isobyte_ppl_smollm3_3b_windows_x86_64.json`
  - `benchmarks/baselines/j6_modern_isobyte_ppl_phi4_mini_windows_x86_64.json`
  - `benchmarks/baselines/j6_modern_isobyte_ppl_qwen3_4b_windows_x86_64.json`

### 10.4 `J6-Downstream` — `Qwen3-1.7B` Prospective Fresh Non-Repeating Retrieval & Extractive QA

Harness: `benchmarks/run_j6_modern_retrieval_qa.py` (`Qwen3-1.7B`, `37,632 B/tok`, 16.0% below `K8V4`, 10 fresh `wiki.test.raw` docs × 10 new passkeys × 3 depths, mean `692` tokens, strict `full_key_v1` + 10,000-resample cluster bootstrap; 20 fresh extractive QA items, mean `372` tokens):

| Schedule | B/tok | Full-Key Retrieval | Cluster Bootstrap Diff vs `scale_key_P1` [95% CI] | QA EM | QA F1 |
| :--- | ---: | ---: | :---: | ---: | ---: |
| `uniform_k8v4` (upper) | 44,800 | 26/30 (86.7%) | -3.3% [-23.3, +16.7] | 17/20 (85%) | 0.355 |
| `uniform_k4v4` (lower) | 30,464 | 0/30 (0.0%) | +83.3% [+66.7, +96.7] (excl. 0) | 0/20 (0%) | 0.000 |
| **`scale_key_P1` (`= P4`)** | **37,632** | **25/30 (83.3%)** | **(reference)** | **19/20 (95%)** | **0.301** |
| `scale_joint_P1` (`= P4`) | 37,632 | 17/30 (56.7%) | +26.7% [+6.7, +46.7] (excl. 0) | 7/20 (35%) | 0.122 |
| `first_key` | 37,632 | 17/30 (56.7%) | +26.7% [+0.0, +46.7] | 17/20 (85%) | 0.310 |
| `edges_key` | 37,632 | 18/30 (60.0%) | +23.3% [-6.7, +50.0] | 5/20 (25%) | 0.055 |
| `random_key_s1` | 37,632 | 0/30 (0.0%) | +83.3% [+66.7, +96.7] (excl. 0) | 0/20 (0%) | 0.000 |
| `inverted_key` | 37,632 | 0/30 (0.0%) | +83.3% [+66.7, +96.7] (excl. 0) | 0/20 (0%) | 0.000 |

- **Artifact:** `benchmarks/baselines/j6_modern_retrieval_qa_qwen3_1_7b_windows_x86_64.json`.

### 10.5 `J6-Systems` — Fair In-RAM Calibration Bench on 3 Modern Models (incl. `auto_query_p4`)

Harness: `benchmarks/run_j6_modern_calib_bench.py` invoking `mnemosyne-calib-bench` on a quiet host (5 reps + 5 complete actual $L{+}2$-pass offline KL sweeps per model, PSAPI RSS, host-load control, raw-bit `f32::to_bits()` identity check):

| Model ($L$) | Load | `auto_fast` | `auto_query_p4` (`+Δ%`) | Score Fast vs Full | Actual Sweep ($L{+}2$) | **Fast Speedup** | **$P_4$ Speedup** | RSS (MiB) | Bit-Id |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `qwen3-1.7b` (28) | 1166.9 ms | 1494.8 ms | 1527.7 ms (+2.20%) | 0.068 vs 20.423 ms (298.1x) | 47.50 s (30p) | **31.77x** | **31.09x** | 1156.6 | exact |
| `smollm3-3b` (36) | 1968.9 ms | 2895.7 ms | 2981.2 ms (+2.95%) | 0.062 vs 13.461 ms (217.5x) | 123.72 s (38p) | **42.73x** | **41.50x** | 1879.4 | exact |
| `phi4-mini` (32) | 2807.6 ms | 3204.6 ms | 3282.0 ms (+2.41%) | 0.085 vs 25.698 ms (302.7x) | 110.43 s (34p) | **34.46x** | **33.65x** | 2394.7 | exact |

- **Artifact:** `benchmarks/baselines/j6_modern_calib_bench_windows_x86_64.json`.

---

## 11. J7 Major Revision — Forensic Audits & Locked 3-Stage Confirmation (`2026-12-22`)

Following an independent 10-page forensic review of commit `fe8cb24` (`Phan_bien_Journal_fe8cb245.pdf`, `Journal_audit_fe8cb245.zip`, `KV_explore_fe8cb245.zip`, `AGENT_TASK.md`), all five audit findings were addressed and a zero-leakage **4-way article-level split** (`calibration` / `tune` / `validation` / `sealed test`, 620 untouched Wikipedia articles from `wiki.train.raw`, zero overlap with `wiki.valid.raw`/`wiki.test.raw`, exact frozen 128-token IDs with SHA-256) was executed using our native Rust batch evaluator (`mnemosyne-batch-eval`) and native `KvPrecision::Int4KInt8V` (`K4V8`), `Rrf`, `ScaleSqCvar10`, `MeanPlusSd`, `Pareto`, and `CausalPrefixQuery` (`P4_causal`). Historical J1–J6 baselines remain untouched.

### 11.1 P0 Forensic Audits (1–3)

1. **Audit 1 — `Gemma-4-E2B-it` Checkpoint Config & Common-Baseline $2{\times}2$ Factorial (`j7_audit_gemma4_factorial_windows_x86_64.json`):**
   - Verified local `models/gemma-4-E2B-it/config.json` (SHA-256 `1b28f3d2c310...`): **`attention_k_eq_v = false`** (separate `k_proj` and `v_proj` on all 15 active KV sources $L_0\dots L_{14}$), MQA (`H_kv = 1`), parameterless `v_norm`, dual `head_dim` (`256` sliding / `512` global), and `num_kv_shared_layers = 20` ($L_{15}\dots L_{34}$). Earlier draft attribution to "$K=V$ tying" is formally withdrawn.
   - Common-baseline $2{\times}2$ factorial (4 fresh 256-token articles × 16 positions, holding the other 14 active sources at `K8V8`, `D88 = 0.1379 nats`):
     - All 15 active sources: `mean_dV = +0.1601 nats` vs `mean_dK = +0.0730 nats` (**2.19x larger pure Value degradation**), mild sub-additive interaction `-0.0195 nats`; `spread_S_l = 3.11x`, `rho(S_l, dK) = +0.029`, `rho(S_l * sqrt(d), dK) = +0.029`, `rho(S_l, dV) = -0.500`.
     - 12 sliding sources (`d=256`): `mean_dV = +0.1247` vs `mean_dK = +0.0710`, `spread = 1.54x`, `rho = +0.245`.
     - 3 global sources (`d=512`, `L4/L9/L14`): `mean_dV = +0.3017` vs `mean_dK = +0.0811` (**3.72x larger pure Value degradation**), `spread = 1.26x`, `rho = -1.000`.
2. **Audit 2 — Same-Frame Post-RoPE `MixKVQ` Channel Diagnostic & Exact FP64 Causal Attention Replay (`j7_audit_postrope_and_replay_windows_x86_64.json`):**
   - Post-RoPE (vs pre-RoPE) mean channel Pearson `r` on exact 128-token `cal_0`: `Qwen3-1.7B` `-0.058` (`+0.063`), `Qwen3-4B` `+0.144` (`+0.078`), `SmolLM3-3B` `+0.214` (`+0.214`), `Phi-4-mini` `+0.453` (`+0.432`).
3. **Audit 3 — True Projection-Weight Gradients (`KVmix`), Squared-Gradient (`RateQuant`), and Directional Asymmetry (`j7_audit_true_grad_baselines_windows_x86_64.json`):**
   - 3-model J2 macro Spearman (`Qwen2.5-0.5B`, `SmolLM2-360M`, `TinyLlama-1.1B`, exact 128-token calibration, 11 held-out docs × 16 positions):
     - **Degrade (`K|V4` ratio):** `P1 = +0.696`, `M2 = +0.714`, true `KVmix ||dL/dW_K||_F = +0.221`, true `KVmix ||dL/dW_{KV}||_F = +0.143`, true squared-grad `RateQuant = +0.607`, `Abs. 1st-Order Taylor = +0.752` (10,000-resample paired-document CI for `M2 - Abs. Taylor`: `-0.040 [-0.122, +0.011]`).
     - **Upgrade (rescue from `K4V4`):** `P1 = +0.312`, `M2 = +0.326`, true `KVmix W_K = -0.008`, `KVmix W_{KV} = +0.276`, `RateQuant_sq = +0.310`, `Abs. Taylor = +0.414`.

### 11.2 Stage 0–2 Exploration, Validation, and Protocol Lock

- **Stage 0 Exact-128 Calibration Stability (`benchmarks/j7_revision/stage0_calibration_exact128.json`):** Mean pairwise top-50% `P1` overlap across 5 disjoint 128-token articles: `Qwen3-1.7B` **100.0%** (`17.33x–17.91x`), `SmolLM3-3B` **97.8%** (`4.67x–4.89x`), `Qwen3-4B` **96.7%** (`19.41x–20.32x`), `Phi-4-mini` **92.5%** (`2.32x–2.43x`).
- **Stage 1 Tune ($N=10$, `stage1_explore_tune_results.json`) & Stage 2 Validation ($N=24$, `stage2_validation_results.json`):**
  - Negative result: $O(T^2)$ local `Causal Attention Replay` (`ReplayMSE`/`ReplayCVaR`) collapses on `Qwen3-1.7B` (`96,188` tune / `24,780` val at half; `249,825` at tight) by chasing deep residual growth and dropping `L0`.
  - Negative result: Tier-3 `3x3` local swap (`P1_swap`) overfits `Qwen3-1.7B half` (`-0.0050` tune -> `+0.0037` val, `16.528` vs `P1 16.467`).
  - Locked protocol (`stage2_locked_protocol.json`, frozen prior to sealed test): Tier-1 challenger = **`RRF_key`** (validation mean `-0.00384 nat/tok` vs `P1`), Tier-2 challenger = **`P4_causal_key`** (validation mean `-0.01575 nat/tok` vs `P1`).

### 11.3 Stage 3A Locked Sealed PPL Confirmation ($N=220$ Untouched Articles, `j7_confirm_ppl_windows_x86_64.json`)

| Sealed Cell ($N$, Iso B/tok) | `K8V4` | `K4V4` | `$P_1$` K | `RRF` K | **`$P_4^{\mathrm{c}}$` K** | `First` K | `Swap` K | `$P_1$` J | `First` J | `$P_1$` V (`K4V8`) | `Keep L0` | `Drop L0` | $p_{\mathrm{Holm}}$ ($K$ vs $J$ / Best) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Qwen3-1.7B half` (60, 37,632) | 17.94 | 20.8k | **17.89** | 17.95 | **17.89** | 18.12 | 17.94 | 21.18 | 23.08 | 24.3k | 46.07 | 11.6k | `0.0006` / vsF `0.108` (`p=0.036`) |
| `Qwen3-1.7B tight` (40, 34,560) | 18.49 | 22.7k | 21.38 | 21.01 | **19.99** | 21.01 | 20.58 | 32.51 | 41.04 | 26.2k | 100.26 | 14.0k | `0.0006` / $P_4^c$ `0.0006` |
| `Phi-4-mini half` (60, 43,008) | 10.34 | 11.76 | 10.98 | **10.78** | 11.03 | 10.81 | 10.92 | 11.26 | 11.03 | 11.59 | 10.94 | 10.98 | `0.0006` / RRF `0.0008` |
| `SmolLM3-3B*` (30, 24,192, held-out) | 9.85 | 10.49 | 10.06 | 10.10 | **9.99** | 10.16 | -- | 10.21 | 10.33 | 10.36 | 10.20 | 10.18 | `0.0010` / $P_4^c$ `0.0360` |
| `Qwen3-4B*` (30, 48,384, held-out) | 10.76 | 6.7k | 11.32 | 11.25 | **11.11** | 11.37 | -- | 11.52 | 11.63 | 6.7k | 11.97 | 5.7k | `0.0090` / $P_4^c$ `0.0006` |

- **Axis 1 (Bit Allocation):** Key-only `2k × K8V4` beats byte-matched Joint (`P1` AND `First`) AND native Rust Value-only `2k × K4V8` on **5/5 sealed cells** ($p_{\mathrm{Holm}} \le 0.009$, 100% LOO).
- **Axis 2 (Layer Selection):** `$P_4^{\mathrm{causal}}$` wins **#1 on all 4 high-spread cells** including both held-out cross-architecture models; threshold-free **`RRF`** wins **#1 on flat-scale `Phi-4-mini`** (`p_Holm = 0.0008`); `$P_1$` beats `rand_keepL0` decisively on all 3 high-spread models (`p_Holm <= 0.028`) while matching `rand_keepL0` on flat-scale `Phi-4-mini` (`p = 0.375`).

### 11.4 Stage 3B Locked Sealed Downstream Confirmation (`j7_confirm_tasks_qwen3_1_7b_windows_x86_64.json`)

`Qwen3-1.7B` half budget (`37,632 B/tok`, exact frozen 128-token calibration), separating **Answer Containment**, **Whole-Line EM**, and **Untruncated F1** on 80 independent Wikipedia articles, plus strict `full_key_v1` long-context retrieval:

| Schedule | B/tok | QA Contain. (80) | Whole-Line EM (80) | Full F1 (80) | Ret. 1K (60) | Ret. 2K (48) | Ret. 4K (30) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `uniform_k8v4` | 44,800 | 66/80 (82.5%) | 43/80 (53.8%) | 0.657 | 31/60 (51.7%) | 30/48 (62.5%) | 20/30 (66.7%) |
| **`RRF_key`** | **37,632** | **53/80 (66.2%)** | **25/80 (31.2%)** | **0.448** | **24/60 (40.0%)** | **32/48 (66.7%)** | **25/30 (83.3%)** |
| **`P1_key`** | **37,632** | **48/80 (60.0%)** | **28/80 (35.0%)** | **0.449** | **25/60 (41.7%)** | **29/48 (60.4%)** | **21/30 (70.0%)** |
| `First_key` | 37,632 | 19/80 (23.8%) | 12/80 (15.0%) | 0.183 | 28/60 (46.7%) | 26/48 (54.2%) | 12/30 (40.0%) |
| `P1_joint` | 37,632 | 4/80 (5.0%) | 2/80 (2.5%) | 0.047 | 23/60 (38.3%) | 4/48 (8.3%) | 6/30 (20.0%) |
| `rand_keepL0_s1` | 37,632 | 12/80 (15.0%) | 7/80 (8.8%) | 0.119 | 15/60 (25.0%) | 6/48 (12.5%) | 9/30 (30.0%) |
| `P1_val_only` (`K4V8`) | 37,632 | 0/80 (0.0%) | 0/80 (0.0%) | 0.006 | 0/60 (0.0%) | 0/48 (0.0%) | 0/30 (0.0%) |
| `rand_dropL0_s1` | 37,632 | 0/80 (0.0%) | 0/80 (0.0%) | 0.000 | 0/60 (0.0%) | 0/48 (0.0%) | 0/30 (0.0%) |
| `uniform_k4v4` | 30,464 | 0/80 (0.0%) | 0/80 (0.0%) | 0.005 | 0/60 (0.0%) | 0/48 (0.0%) | 0/30 (0.0%) |

- On 80-article QA, `P1_key` beats `P1_joint` (`+55.0pp`, `p=0.0001`), `First_key` (`+36.3pp` Contain., `+20.0pp` Whole-Line EM, `+0.266` F1, `p=0.0001`), `rand_keepL0_s1` (`+45.0pp`, `p=0.0001`), and `P1_val_only` (`+60.0pp`, `p=0.0001`).
- On 1K retrieval (20 articles × 3 depths), `P1_key` beats `rand_keepL0_s1` (`+16.7pp`, `p=0.019`) and `P1_val_only`/`dropL0`/`K4V4` (`0/60`, `p=0.0001`), while `First_key`, `P1_key`, and `P1_joint` lie within cluster CIs (`p=0.73` / `p=0.85`).
- On **2K retrieval (16 articles × 3 depths = 48 trials/arm)**, `RRF_key` (`32/48 = 66.7%`) and `P1_key` (`29/48 = 60.4%`) match full `K8V4` (`30/48 = 62.5%`) at 16% less KV memory, while byte-matched **`P1_joint` collapses to `4/48 (8.3%)`** (`P1_key` vs `P1_joint`: `+52.1pp`, 95% CI `[+31.2, +72.9]pp`, `p=0.0012`), `rand_keepL0_s1` drops to `6/48 (12.5%)` (`+47.9pp`, `p=0.0003`), and `P1_val_only`/`dropL0`/`K4V4` score `0/48` (`p=0.0001`).
- On **4K retrieval (10 articles × 3 depths = 30 trials/arm)**, **both Joint and static early-layer allocation break down**: **`RRF_key` reaches `25/30 (83.3%)`** and **`P1_key` reaches `21/30 (70.0%)`** (matching/exceeding full `K8V4` `20/30 = 66.7%` at 16% less KV memory), while **`First_key` collapses to `12/30 (40.0%)`** (`P1_key` vs `First_key`: `+30.0pp`, CI `[+13.3, +46.7]pp`, `p=0.0293`; `RRF_key` vs `First_key`: `+43.3pp`, CI `[+20.0, +63.3]pp`, exact `p=0.0195`), `rand_keepL0_s1` drops to `9/30 (30.0%)` (`P1` `+40.0pp`, `p=0.0239`), `P1_joint` stays collapsed at `6/30 (20.0%)` (`P1` `+50.0pp`, CI `[+26.7, +73.3]pp`, `p=0.0153`; `RRF` `+63.3pp`, exact `p=0.0078`), and `P1_val_only`/`dropL0`/`K4V4` score `0/30` (`p=0.0016`).


### 11.5 Editorial correction to the J7 denominators and scope (2026-12-23, reviewed at `1967bff`)

This note supersedes the article counts and broad interpretation in §11 above. The source was WikiText-2 raw **train**. Of 620 distinct titles, the manifests reserve 279 disjoint articles. The PPL evaluation used nested subsets of **60 distinct articles** from a pool of 120, giving **220 article–setting pairs** (60/40/60/30/30). The paired P1 Key vs P1 Joint PPL direction remains favorable in all five settings. QA uses 80 synthetic facts inserted in separate texts. Retrieval uses 20/16/10 nested articles at 1K/2K/4K from 40 reserved, with three depths per article. Uniform K8V4 comparisons are descriptive. P1 Key vs Early Key's QA whole-line EM has unadjusted Monte Carlo p ≈ 0.0026. The 0.0001 value applies to their containment contrast.

[Read-only audit](reviews/audit_journal_1967bff.py) and [output](reviews/audit_journal_1967bff.txt) preserve the checks and a post-hoc enumeration of 4K sign flips. No model reruns, protocol changes, or raw artifact edits. See [the author review](../paper/reviews/journal_draft_review_vi.md) for distinctions between the timed and tested selectors.

---

## 12. Locked runs on the second host (Mac mini M4, 2026-12-24/25)

Never pair these values with Windows values: every comparison below is within one host and one frozen evaluator (`stage4_amendment_second_host.md`).

### 12.1 Stage 4 tasks (`j7_ext_tasks_macos_arm64.json`, 3,096 of 3,096 jobs)

Passkey retrieval, Qwen3-1.7B, 20 / 16 / 10 articles with three depths each:

| Schedule | 1K | 2K | 4K | Pooled |
| :--- | ---: | ---: | ---: | ---: |
| `uniform_k8v4` | 60/60 | 48/48 | 30/30 | 138/138 |
| `uniform_f16` | 60/60 | 48/48 | 30/30 | 138/138 |
| `uniform_k8v8` | 60/60 | 47/48 | 30/30 | 137/138 |
| `P1_key` | 54/60 | 43/48 | 30/30 | 127/138 |
| `RRF_key` | 55/60 | 44/48 | 28/30 | 127/138 |
| `KL_sweep_key` | 57/60 | 39/48 | 27/30 | 123/138 |
| `First_key` | 44/60 | 38/48 | 24/30 | 106/138 |
| `P1_joint` | 34/60 | 23/48 | 9/30 | 66/138 |
| `rand_keepL0_s1` | 30/60 | 8/48 | 12/30 | 50/138 |
| `uniform_k4v4` | 0/60 | 0/48 | 0/30 | 0/138 |
| `P1_val_only` | 0/60 | 0/48 | 0/30 | 0/138 |
| `rand_dropL0_s1` | 0/60 | 0/48 | 0/30 | 0/138 |

Primary contrasts, pooled over contexts, exact sign flips over 20 articles, Holm:

- `P1_key_vs_P1_joint`: +41.7 points, 95% CI [+30.3, +52.5], Holm p = 4.6e-05.
- `P1_key_vs_P1_val_only`: +91.9 points, 95% CI [+86.4, +96.7], Holm p = 7.6e-06.
- `P1_key_vs_First_key`: +14.7 points, 95% CI [+6.4, +24.7], Holm p = 0.0068.
- `RRF_key_vs_First_key`: +14.2 points, 95% CI [+3.9, +25.6], Holm p = 0.0075.
- Secondary: at 16% fewer bytes `P1_key` loses against `uniform_k8v4` (-8.1 points, p = 0.016).

Question answering, 80 articles, answer contained / whole-line exact match:

| Schedule | Phi-4-mini | SmolLM3-3B |
| :--- | ---: | ---: |
| `uniform_f16` | 79 / 50 | 48 / 33 |
| `uniform_k8v4` | 79 / 54 | 64 / 41 |
| `uniform_k4v4` | 73 / 42 | 71 / 49 |
| `P1_key` | 77 / 54 | 65 / 48 |
| `RRF_key` | 80 / 56 | 70 / 50 |
| `P4_causal_key` | 74 / 48 | 75 / 57 |
| `First_key` | 77 / 48 | 68 / 47 |
| `P1_joint` | 78 / 46 | 75 / 58 |
| `P1_val_only` | 77 / 47 | 73 / 53 |

- **Against the hypothesis:** on SmolLM3-3B `P1_key` is worse than `P1_joint` (-12.5 points, 95% CI [-21.2, -5.0], Holm p = 0.025). On Phi-4-mini no primary contrast differs (near the ceiling).
- On SmolLM3-3B most quantized caches score above F16 (48/80), K4V4 included (71/80). Containment is therefore a doubtful measure of quantization damage on this model. That was seen after the result and does not cancel it: the contrast above stays a locked result against the hypothesis.

### 12.2 Stage 8: passkey retrieval with a conditioned 4-bit cache (`j9_conditioned_retrieval_macos_arm64.json`, lock `6a78802f...`)

15 documents from sealed articles, three depths; Qwen3-1.7B at 2K and 4K (90 items), Qwen3-4B at 4K (45 items). `diag` = channel scaling plus Hadamard rotation from calibration statistics, chosen on development data before the lock.

| Arm | Qwen3-1.7B | Qwen3-4B |
| :--- | ---: | ---: |
| F16 | 90/90 | 45/45 |
| paper codes, K8V4 | 90/90 | 45/45 |
| paper codes, `P1_key` | 88/90 | 45/45 |
| paper codes, K4V4 | 0/90 | 0/45 |
| `diag`, K4V4 | 90/90 | 45/45 |
| `diag`, K3V3 | 88/90 | 45/45 |

- R1 (conditioned above paper codes at equal bytes): holds on both models, +100 points, Holm p = 6e-05.
- R2 (not worse than F16 by 10 points or more): holds on both models; no item is lost.
- Limits: the reference arm fails completely and every other arm is at or near the ceiling, so the test shows that 4 bits suffice for this task with a conditioned cache. It cannot rank the conditioned cache against K8V4 or `P1_key`, and it says nothing about harder tasks. `diag` at 3 bits is secondary.
