# Results — Milestone 4 / Phase 12 Adaptive Memory Budgeting

> **Status:** First recorded Milestone 4 evaluation (exploratory). 2026-12-15, Windows 11 x86-64.
> **All numbers below are produced by** `python research/analyze_m4_results.py` **from** `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json`. No value in this document was typed by hand.
> **Raw artifacts:** `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json`, `benchmarks/baselines/m4_adaptive_memory_windows_x86_64_run.log`, `benchmarks/baselines/m4_adaptive_memory_windows_x86_64_tables.md`, and the dumped logit tensors under `benchmarks/.m4_work/` (gitignored).
> **Companions:** [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md), [`HYPOTHESES.md`](HYPOTHESES.md), [`LIMITATIONS.md`](LIMITATIONS.md), [`BASELINES.md`](BASELINES.md).

## 0. How to Read This Document

Every measurement here is **exploratory**. The run used one repetition per configuration for Exp 2 and Exp 3 and 1-2 repetitions for Exp 1, on one machine, with one model family, and with a harness that was modified while it was running. The protocol requires >=3 repetitions and a matched-byte grid before any confirmatory claim; that work has not been done yet. Section 6 lists what would change the conclusions.

## 1. Provenance

- source JSON: `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json`
- git commit: `cc85af5` (the refreshed baseline was produced by this commit)
- rustc: `rustc 1.100.1 (20ddd0171 2026-11-25)`
- host: `Windows-11-10.0.26300-SP0` / `AMD64`
- python: `3.14.8`
- timestamp (UTC): `2026-12-15T05:28:11.398682+00:00`
- working tree at run time: DIRTY (see JSON field `git_status_porcelain`)
- raw log: `benchmarks/baselines/m4_adaptive_memory_windows_x86_64_run.log`; generated tables: `benchmarks/baselines/m4_adaptive_memory_windows_x86_64_tables.md`

### 1.0 Baseline history (superseded baselines are retained, not deleted)

| Baseline | Commit | Timestamp (UTC) | What changed | Status |
| :--- | :--- | :--- | :--- | :--- |
| Original | `ac913ef` | `2026-12-15T04:10:12` | First full M4 run (Exp 1/2/3). Needle suite had no `kivi2`. Exp 3 had no headroom or quality-ladder rows. | Superseded; the numbers it produced are quoted in Sections 3.6 and 4.1 as the *first* execution of each protocol |
| Ablation A8 | `a42b2e5` | same session | Exp 3 re-run with the headroom-relative pressure metric, written to a **separate** artifact so the full baseline was not overwritten. | Retained as `m4_adaptive_memory_exp3_windows_x86_64.json` |
| Ablation A14 | `ebbee89` | same session | Exp 3 re-run with the headroom metric *and* the quality-ordered ladder. | Retained as `m4_adaptive_memory_exp3_windows_x86_64.json` (run 2) |
| **Refreshed (current)** | `cc85af5` | `2026-12-15T05:28:11` | Full protocol re-run with `kivi2` added to the needle suite and the quality-ladder row added to Exp 3. | **Current** |

The refreshed baseline is the one quoted by this document unless a section explicitly says otherwise. All four artifacts are in `benchmarks/baselines/`.

### 1.1 Protocol deviations in this run

1. **Working tree was dirty at run time.** The evaluation started while the benchmark script and research documents were still uncommitted. The JSON now records `git_status_porcelain`; the script and documents were committed immediately afterwards. The committed script differs from the one that produced these numbers only by the workspace-local artifact directory, per-experiment checkpointing, and the `--only` selector (the failing first attempt is documented in Section 5).
2. **A discarded pilot run existed.** A first attempt of the same protocol ran 10:20-10:40 and crashed in Exp 2A because the harness wrote dumped logits into the OS temp directory, which the execution sandbox denies (see Section 5). Its Exp 1 numbers are quoted in Section 3.6 as a variance observation only; they are not part of the recorded baseline.
3. **Repetition counts are below protocol.** Exp 1 used 2 reps (ctx 2048, warm-up 1) and 1 rep (ctx 4096, warm-up 0); Exp 2A/2B/Exp 3 used one run per configuration.
4. **No matched-byte grid.** Variants were compared at their natural byte costs, not at equal managed KV bytes (Section 3.4 discusses the consequences).

## 2. Experiment 3 — Hard-Budget Survival and Guardrail Integrity (H1)

### 2.0 Exp 3 — hard-budget survival

| Scenario | Mode | metric | succeeded | exit | pp tok/s | tg tok/s | final KV | events | tracked peak B | compliant | OS RSS MiB | error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.5B_ctx4096_432mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 538.43 | `FAIL: memory budget exceeded for kv_cache: requested 4243456 bytes, av` |
| `0.5B_ctx4096_432mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 538.36 | `FAIL: memory budget exceeded for kv_cache: requested 4227072 bytes, av` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy` | total | true | n/a | 91.40 | 21.36 | kivi2 | 6 | 437,315,072 | true | 538.41 | `` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 137.05 | 31.37 | int8k4v | 3 | 452,273,664 | true | 538.40 | `` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_quality_ladder` | headroom | true | n/a | 133.67 | 29.64 | int8k4v | 3 | 452,273,664 | true | 538.39 | `` |
| `1.5B_ctx4096_1056mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.83 | `FAIL: memory budget exceeded for kv_cache: requested 8486912 bytes, av` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.81 | `FAIL: memory budget exceeded for kv_cache: requested 8454144 bytes, av` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy` | total | true | n/a | 40.08 | 13.71 | kivi2 | 5 | 1,090,783,744 | true | 1146.86 | `` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 53.33 | 12.88 | int4 | 4 | 1,104,265,728 | true | 1146.85 | `` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_quality_ladder` | headroom | true | n/a | 43.41 | 10.11 | kivi2 | 4 | 1,104,265,728 | true | 1146.80 | `` |
| `7B_ctx1024_4288mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 3720.46 | `FAIL: memory budget exceeded for kv_cache: requested 4358144 bytes, av` |
| `7B_ctx1024_4288mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 4270.73 | `FAIL: memory budget exceeded for kv_cache: requested 4292608 bytes, av` |
| `7B_ctx1024_4288mb` | `adaptive_lossy` | total | true | n/a | 15.62 | 4.54 | kivi2 | 6 | 4,447,326,208 | true | 4356.15 | `` |
| `7B_ctx1024_4288mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 15.18 | 4.08 | int8 | 1 | 4,490,317,824 | true | 4356.27 | `` |
| `7B_ctx1024_4288mb` | `adaptive_lossy_quality_ladder` | headroom | true | n/a | 15.23 | 4.95 | int8 | 1 | 4,490,317,824 | true | 4356.22 | `` |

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

**Reproduction table — three executions of the same ablation** (run 1 = the table above, run 2 = the `A14` ladder run, run 3 = the refreshed full baseline; all three on the same host, same binary family, same protocol):

| Scenario | Configuration | Run 1 decode tok/s | Run 2 decode tok/s | Run 3 decode tok/s | Final KV (all runs) | Events (all runs) |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| `0.5B_ctx4096_432mb` | total / `kivi2` | 23.26 | 23.46 | 21.36 | `kivi2` | 6 |
| `0.5B_ctx4096_432mb` | headroom / `int8k4v` | 33.48 | 31.89 | 31.37 | `int8k4v` | 3 |
| `1.5B_ctx4096_1056mb` | total / `kivi2` | 14.43 | 14.79 | 13.71 | `kivi2` | 5 |
| `1.5B_ctx4096_1056mb` | headroom / `int4` | 18.35 | 18.07 | 12.88 | `int4` | 4 |
| `7B_ctx1024_4288mb` | total / `kivi2` | 6.87 | 6.66 | 4.54 | `kivi2` | 6 |
| `7B_ctx1024_4288mb` | headroom / `int8` | 6.96 | 7.04 | 4.08 | `int8` | 1 |

**Observations.**

1. **The controller stops compressing at a much higher precision.** The final rung moved from the most aggressive (`kivi2`) to `int8k4v` (0.5B), `int4` (1.5B) and `int8` (7B).
2. **Fewer adaptations are needed.** The 7B scenario needed **one** event (an initial `int8` KV selection) instead of six, and the 0.5B scenario needed three instead of six.
3. **Throughput improves — but only the 0.5B effect reproduced.** Run 1 measured decode +44% (0.5B: 23.26 -> 33.48 tok/s), +27% (1.5B: 14.43 -> 18.35 tok/s), +1% (7B: 6.87 -> 6.96 tok/s); prefill +46% / +46% / +8%. The refreshed baseline (run 3) reproduced the 0.5B gain (**+47%**, 21.36 -> 31.37 tok/s) but **reversed** the other two (1.5B: 13.71 -> 12.88, i.e. 6% *slower*; 7B: 4.54 -> 4.08, i.e. 10% *slower*). Run 2 sits between the two. The absolute throughput of the *unchanged* `total`/`kivi2` configuration also fell by 34% for 7B across runs (6.87 -> 6.66 -> 4.54 tok/s), which is a host-state effect, not a policy effect.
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
### 2.6 Ablation A14 — quality-ordered ladder — the 1.5B regression is fixed, at a throughput cost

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

**Replication in the refreshed baseline** (run 3; the compression column is the headroom-metric run, the quality column is the headroom + quality-ladder run):

| Scenario | Ladder | Final KV | Events | Prefill tok/s | Decode tok/s | Tracked peak | Compliant |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `0.5B_ctx4096_432mb` | compression | `int8k4v` | 3 | 137.05 | 31.37 | 452,273,664 B | yes |
| `0.5B_ctx4096_432mb` | **quality** | `int8k4v` | 3 | 133.67 | 29.64 | 452,273,664 B | yes |
| `1.5B_ctx4096_1056mb` | compression | **`int4`** | 4 | 53.33 | 12.88 | 1,104,265,728 B | yes |
| `1.5B_ctx4096_1056mb` | **quality** | **`kivi2`** | 4 | 43.41 | 10.11 | 1,104,265,728 B | yes |
| `7B_ctx1024_4288mb` | compression | `int8` | 1 | 15.18 | 4.08 | 4,490,317,824 B | yes |
| `7B_ctx1024_4288mb` | **quality** | `int8` | 1 | 15.23 | 4.95 | 4,490,317,824 B | yes |

**Observations.**

1. **The 1.5B regression is eliminated.** The compression ladder ends at `int4` — the only tested format that fails needle retrieval (0/3, degenerate output) and 2.3x worse in mean KL than `kivi2`. The quality ladder ends at `kivi2` instead, at an identical tracked peak (1,104,265,728 B) and identical event count (4), still compliant.
2. **The other two scenarios are unaffected**, as expected: both ladders reach the same rung (`int8k4v` and `int8`), because the quality-ordering difference only matters where the two orderings disagree.
3. **The fix costs throughput in that scenario, and this replicated**: run 2 measured prefill 66.46 -> 54.49 tok/s (-18%) and decode 18.07 -> 13.34 tok/s (-26%); run 3 measured prefill 53.33 -> 43.41 tok/s (-19%) and decode 12.88 -> 10.11 tok/s (-22%). The reason is mechanical: `Kivi2Bit` dequantizes **per-channel keys over 32-token groups** plus per-token values with scale/zero metadata, which is more work per byte than the symmetric per-token `Int4` path in the current CPU implementation. **Better logit fidelity was bought with ~20% throughput, in both runs.**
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
## 3. Experiment 2 — Quality of KV Compression (H2, H5, H6)

### 3.1 Exp 2A — perplexity and logit divergence (`Qwen2.5-0.5B-Q4_0`, 3 passages)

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

| Variant | target ctx | actual tokens | depth | pass | TTFT ms | decode tok/s | OS RSS MiB | generated (truncated) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `f32` | 512 | 528 | 0.15 | true | 7415.1 | 19.98 | 1146.88 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.15 | true | 7368.7 | 22.25 | 1146.82 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `pyramid_int8_4v` | 512 | 528 | 0.15 | true | 7558.7 | 20.89 | 1146.84 | `ALPHA-7492-MNEMO. 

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

### 3.4 H2 verdict: **Partially supported, but not at matched bytes** — and H2's iso-byte test is still missing

The recorded comparison is *not* iso-byte, and the byte gap is large:

- `int8k4v` (4,992 B/token) vs `int8` (6,528 B/token): mixed uses **24% fewer bytes** with a **larger** KL (0.0281 vs 0.0158 mean). This is a real memory win at a modest quality cost — a useful operating point, but not evidence that mixed precision is *better* at equal bytes.
- `pyramid_int8_4v` (5,120 B/token) vs `int8k4v` (4,992 B/token): nearly matched bytes (2.6% apart). Pyramid's KL is better on 2 of 3 passages (`ml_systems` 0.0249 vs 0.0295, `astrophysics` 0.0205 vs 0.0325) and worse on one (`rust_lockfree` 0.0332 vs 0.0245). Perplexity tells the same mixed story: `ml_systems` favours mixed (166.96 vs 173.66), `astrophysics` favours pyramid (48.02 vs 49.35), `rust_lockfree` favours mixed (268.00 vs 258.99).
- Against uniform `int4` at *more* bytes, `int8k4v` is dramatically better in quality (mean KL 0.0281 vs 1.0984, ~39x lower) for ~44% more bytes (4,992 vs 3,456 B/token). That is a large, practically meaningful Pareto improvement over uniform 4-bit, but again it is not an iso-byte comparison.

**Conclusion:** the iso-byte experiment required by H2/E4 has not been run. Until it is, we can say mixed/pyramid formats dominate uniform 4-bit in quality at comparable-or-lower byte cost than uniform 8-bit, but we cannot say they dominate uniform formats *at equal bytes*. That experiment is the top priority in [`ABLATION_PLAN.md`](ABLATION_PLAN.md) (A2) and [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md) (E4).

### 3.5 H6 verdict: **Inconclusive** — the fixed edge-protected schedule was not isolated

`pyramid_int8_4v` and `int8k4v` differ only in the precision of the two edge layers, and they land within each other on quality. This is consistent with (but does not prove) the reading that on this 0.5B model the interior layers dominate the error budget, so protecting the edges buys little. A per-layer sensitivity sweep (E4/A3) is required to answer H6.

### 3.6 A measurement-hygiene observation from the discarded pilot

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

1. **Absolute throughput moved by up to 50%** (F32 prefill 57.07 -> 79.66 tok/s) purely with host load. Any throughput claim from a single run on a shared machine is unreliable.
2. **The ranking flipped.** In the pilot, `int8` had the *best* decode throughput and `f32` the worst (14.29 vs 21.06 tok/s, a 47% spread). In the recorded, quieter run, `f32` had the *best* decode throughput and `int8` the worst (21.42 vs 17.22 tok/s, a 24% spread in the opposite direction). **A third run (the refreshed baseline) flipped it back**: `int8` was fastest at ctx 2048 (21.16 tok/s) and `int4` fastest at ctx 4096 (18.32), with `f32` at 20.33 and 16.63. With n=1-2 per variant, this ordering is not measurable at the effect size claimed — and the fact that the sign has now changed twice is the strongest evidence in this project that single-run throughput rankings must not be reported as findings.

## 4. Experiment 1 — SIMD Quantized KV Throughput (H4)

## Exp 1 — SIMD quantized KV throughput (Qwen2.5-1.5B-Q4_0, t=14, chunk 256)

| Variant | ctx | pp tok/s | tg tok/s | TTFT ms | TPOT ms | KV B/token | tracked peak B | OS RSS MiB | reps | pp stddev |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `f32` | 2,048 | 69.20 | 20.33 | 29773.0 | 50.52 | 58237.0 | 1,212,721,664 | 1197.45 | 2 | 0.21 |
| `f16` | 2,048 | 69.09 | 20.93 | 30481.3 | 48.90 | 28672.0 | 1,151,240,704 | 1146.85 | 2 | 0.95 |
| `bf16` | 2,048 | 69.12 | 20.21 | 29759.0 | 53.40 | 28672.0 | 1,151,240,704 | 1146.82 | 2 | 0.15 |
| `int8` | 2,048 | 69.67 | 21.16 | 29805.9 | 51.44 | 14784.0 | 1,122,798,080 | 1146.78 | 2 | 0.48 |
| `int8k4v` | 2,048 | 70.49 | 20.04 | 29297.6 | 50.58 | 11200.0 | 1,115,458,048 | 1146.79 | 2 | 0.29 |
| `pyramid_int8_4v` | 2,048 | 66.93 | 19.94 | 30695.1 | 50.32 | 11456.0 | 1,115,982,336 | 1146.79 | 2 | 0.11 |
| `int4` | 2,048 | 65.98 | 18.68 | 31260.4 | 55.33 | 7616.0 | 1,108,118,016 | 1146.73 | 2 | 0.23 |
| `f32` | 4,096 | 63.27 | 16.63 | 64740.7 | 60.15 | 57792.2 | 1,330,162,176 | 1309.74 | 1 | 0.00 |
| `f16` | 4,096 | 58.08 | 16.96 | 70521.4 | 58.97 | 28672.0 | 1,209,960,960 | 1192.18 | 1 | 0.00 |
| `bf16` | 4,096 | 60.60 | 16.11 | 67586.7 | 62.06 | 28672.0 | 1,209,960,960 | 1193.37 | 1 | 0.00 |
| `int8` | 4,096 | 59.33 | 17.09 | 69039.3 | 58.53 | 14784.0 | 1,153,075,712 | 1146.90 | 1 | 0.00 |
| `int8k4v` | 4,096 | 58.28 | 17.19 | 70286.6 | 58.16 | 11200.0 | 1,138,395,648 | 1146.74 | 1 | 0.00 |
| `pyramid_int8_4v` | 4,096 | 60.42 | 17.23 | 67791.7 | 58.05 | 11456.0 | 1,139,444,224 | 1146.88 | 1 | 0.00 |
| `int4` | 4,096 | 58.77 | 18.32 | 69690.8 | 54.59 | 7616.0 | 1,123,715,584 | 1146.90 | 1 | 0.00 |

### 4.1 H4 verdict: **Inconclusive — the verdict flips between runs of the identical protocol**

H4 predicted that at long context, quantized KV with SIMD dot/axpy kernels would beat F32 KV on end-to-end decode throughput. Three executions of the same Exp 1 protocol on this host have now been recorded, and **they disagree**:

| Run | ctx 2048 fastest | ctx 2048 slowest | ctx 4096 fastest | ctx 4096 slowest |
| :--- | :--- | :--- | :--- | :--- |
| Pilot (discarded, under concurrent load) | `int8` 21.06 | `f32` 14.29 | not run | not run |
| Original baseline (commit `ac913ef`) | `f32` 21.42 | `int8` 17.22 | `int4` 16.82 | `int8k4v` 15.73 |
| **Refreshed baseline (this document)** | `int8` 21.16 | `int4` 18.68 | `int4` 18.32 | `bf16` 16.11 |

In the refreshed baseline, compressed KV **is** faster than F32 at both contexts (`int8` 21.16 vs `f32` 20.33 tok/s at ctx 2048; `int4` 18.32 vs `f32` 16.63 at ctx 4096, a 10% advantage). In the original baseline it was **slower** at ctx 2048 (`f32` 21.42 vs `int8` 17.22, a 24% deficit). The ranking has now flipped **twice** across three runs of an identical protocol on the same binary.

**The correct conclusion is not "H4 is supported" and not "H4 is refuted". It is:**

> **The decode-throughput difference between KV precisions on this host is smaller than the run-to-run variance of the measurement procedure.** A 10% spread within one run and a sign flip between runs of the same protocol mean the effect size cannot be resolved at n=1-2 per variant. The hypothesis remains **inconclusive**; the earlier "not supported" reading was an artifact of taking a single run at face value, and this document does not repeat that mistake in the opposite direction.

The **capacity** benefit, by contrast, is unambiguous and stable across every run: managed peak tracked bytes fall from 1,212,721,664 (F32, ctx 2048) to 1,115,458,048 (`int8k4v`), and OS peak RSS falls from 1,197.5 MiB to 1,146.8 MiB at ctx 2048 and from 1,309.7 MiB to 1,146.7 MiB at ctx 4096 (a 12.5% reduction in physical footprint). Those numbers did not move between runs.

This is the strongest argument in the whole session for the protocol in [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md) §5: **the reporting discipline is not bureaucracy, it is the finding.** Resolving H4 requires >=5 repetitions per variant with a recorded host-load check (A11) and ideally an isolated kernel benchmark (E1) so that kernel-level differences can be separated from end-to-end noise.

### 4.2 Why the ranking is unstable, and what to measure instead

Three candidate explanations are consistent with the data, and the current protocol cannot separate them:

1. **Host noise.** Background load, CPU frequency/thermal state, and hybrid-core placement differ between runs; the pilot (run while literature-retrieval work was in flight) showed up to 50% absolute prefill drift.
2. **Measurement boundary.** Each `mnemosyne-bench` invocation includes model load, allocator warm-up, and the first-touch page faults of a freshly mapped 1 GiB GGUF; a variable fraction of that lands inside the timed window.
3. **A real but small effect.** The compressed caches genuinely reduce DRAM traffic, and the benefit is real but partially masked by dequantization ALU cost, leaving a residual that varies with cache/DRAM state.

The way to tell them apart is **not** more end-to-end runs: it is (a) >=5 repetitions with a host-load check, (b) the isolated kernel benchmark E1 so the kernel cost is measured without load and allocator noise, and (c) a forced-kernel ablation A4 so the same workload runs through the scalar and SIMD paths back to back. All three are already specified in [`ABLATION_PLAN.md`](ABLATION_PLAN.md); none has been executed yet.

An additional oddity worth recording: in the original baseline `int8` decode (17.22 tok/s) was *slower* than `int8k4v` (20.66) and `int4` (20.51) despite using **more** bytes per token, and the int8 path is the simplest of the three. In the refreshed baseline that inversion is gone (`int8` 21.16 is the fastest at ctx 2048). This is a textbook signature of measurement noise rather than a code-path effect, and it is a further reason not to read any single row as a mechanism.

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
| H2 iso-byte quality of mixed/pyramid | **Not tested as specified** (partial support) | Mixed/pyramid dominate uniform 4-bit in quality at similar-or-lower bytes than uniform 8-bit, but no equal-byte comparison was run. |
| H3 bounded transient during transcoding | **Not tested end-to-end** | Unit tests cover reservation failure and RoPE preservation; real-model transient telemetry not collected. |
| H4 SIMD quantized KV improves throughput | **Inconclusive — the ranking flipped across three runs of the identical protocol** | Original baseline: F32 fastest at ctx 2048 (21.42 vs 17.22). Refreshed baseline: `int8` fastest (21.16 vs F32 20.33) and `int4` fastest at ctx 4096 (18.32 vs F32 16.63). The effect size is smaller than run-to-run variance. Capacity benefit is unambiguous and stable (RSS 1,309.7 -> 1,146.7 MiB at ctx 4096). |
| H5 value quantization dominates | **Supported (exploratory)** | Error grows monotonically with value bit-width; `Int8` keys at edges do not rescue `Int4` values (mean KL 0.5877); `int4` fails needle 3/3. Extended (Section 2.7): **both** 2-bit rungs fail needle retrieval 0/4, so 2-bit is unusable for exact retrieval on this small GQA model regardless of scheme. |
| H6 fixed edge-protection is not universally optimal | **Inconclusive** | Edge protection changed KL by <0.01 either way; a per-layer sensitivity sweep is required. |
| H7 weight-dominated budgets need headroom-relative pressure | **Supported (exploratory) for retained precision, compliance, and adaptation count; throughput gain only for the 0.5B scenario; quality half refuted** | Ablation A8, run 3x: the final rung moved from `kivi2` to `int8k4v`/`int4`/`int8` and events from 6/5/6 to 3/4/1 in every run, with compliance preserved. Decode gain replicated only for 0.5B (+44%/+36%/+47%); for 1.5B and 7B the sign flipped between runs. The higher retained precision did not imply better task quality (Sections 2.5-2.7). |
| H8 static oracle can match adaptive control | **Not tested** | No static-oracle grid was run. |
| H9 joint precision+eviction | **Not tested** | Not implemented. |
| H10 managed vs OS memory changes conclusions | **Partially observed** | Tracked peak and OS RSS agreed in ordering here (F32 highest in both), but the ~180 MiB magnitude difference at ctx 4096 shows they are not interchangeable quantities. |

## 8. Next Actions Generated by These Results

1. ~~Implement the headroom-relative pressure signal (H7/A8) and re-run Exp 3.~~ **Done - see Section 2.4.** The quality join is done too (Section 2.5) and revealed that the ladder is byte-ordered while quality is not. ~~Build a quality-ordered ladder.~~ **Done - see Section 2.6.** The 1.5B regression (`int4`) is fixed by `LadderOrdering::QualityPerByte`, at a ~20% throughput cost in that scenario. **Still open: decide whether `HeadroomRelative` and `QualityPerByte` should become the defaults, and implement the `max_relative_ppl_delta` guardrail that would let a workload express the quality/throughput preference these two knobs currently leave to the operator.**
2. Build the matched-byte quality grid (H2/A2) for the 0.5B model, adding a uniform `Int8` variant at the same bytes as `int8k4v` (6,528 vs 4,992 B/token).
3. Add >=5 repetitions with a recorded host-load check to Exp 1, and add the isolated KV-kernel benchmark (E1).
4. Build the static-oracle grid (E6) so adaptive control can be compared against the best static plan.
5. Extend quality evaluation beyond three passages and one needle prompt; add a task where compression is expected to fail so the evaluation is shown to be sensitive. ~~Evaluate `kivi2` in the needle suite~~ **Done - Section 2.7 (`kivi2` fails 0/4).** ~~Implement a retrieval-sensitive guardrail~~ **Done - Section 2.8** (`QualityCalibration` + `require_retrieval_safe` + explicit refusal). Still missing: a 7B quality configuration so the 7B survival row has model-matched quality data; a **real-model experiment (A15)** that runs the guardrail against the 1.5B budget and records the refusal event; and more passages, because the worst-passage PPL spread is large (Section 2.8).
6. Keep the ARM64/Metal measurement as a hard blocker for any cross-platform claim.
7. **Optimize the KIVI dequantization path.** Section 2.6 shows `kivi2` costs ~20% throughput relative to `int4` in the 1.5B scenario even though it uses fewer bytes; the per-channel key groups and per-token scale/zero metadata are the suspected cause. This is a performance task, not a correctness one, and it would remove the throughput penalty of the better-quality rung.
8. **Run A15: the guardrail refusal experiment.** Configure the 1.5B scenario with `research/kv_quality_calibration.json` and `--require-retrieval-safe`, and record whether the runtime emits `refuse_quality_degradation` instead of transcoding to a 2-bit rung. This is the measurement that closes the loop between Section 2.7's prediction and Section 2.8's implementation.
9. **Decide the defaults.** `HeadroomRelative` and `QualityPerByte` are both implemented and measured but neither is the default; `TotalBudgetFraction` and `CompressionRank` remain the defaults so existing behaviour is unchanged. The decision should be made on the evidence, and the evidence now includes the throughput instability of Section 4.1.
