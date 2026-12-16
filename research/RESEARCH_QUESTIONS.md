# Research Questions — Project Mnemosyne

> **Status:** Working research questions, not results. Last updated 2026-12-16 (goal-v2 sync against [`WORKSHOP_PLAN.md`](WORKSHOP_PLAN.md) v2).
> **Purpose:** Define falsifiable questions that can be answered with the Mnemosyne artifact and public models, separating engineering milestones from scientific claims.
> **Scope lock:** [`WORKSHOP_PLAN.md`](WORKSHOP_PLAN.md) (v2) is authoritative. The deliverable is **one 4-page workshop paper** built around a **single central question** (§0.1), and the questions below are re-scoped by it. Stale answers are marked `REVISED` / `WITHDRAWN` **in place** with a pointer to the section that supersedes them; nothing is silently deleted.

## 0. System Model and Boundary Conditions

We consider autoregressive LLM inference on a single commodity machine with an externally imposed managed-memory ceiling $B_{\max}$. At any time the managed footprint is

$$B_{\text{live}} = W + K(p, \pi, S) + A(c, S) + R,$$

where $W$ is weight bytes, $K$ is KV bytes determined by precision(s) $p$, per-layer schedule $\pi$, and retained tokens $S$; $A$ is activation/scratch bytes for prefill chunk size $c$ and sequence state; and $R$ is other managed buffers. The controller may take actions from a finite ladder (switch attention mode, shrink prefill chunk, reclaim free paged blocks, transcode KV precision layer-by-layer, tighten SnapKV retention). Lossy KV compression and eviction require explicit authorization (`allow_lossy_kv`, `allow_eviction`); otherwise the controller must fail explicitly rather than silently degrade.

This boundary matters for interpreting all questions: Mnemosyne’s `MemoryLedger` accounts for managed backing allocations, not every byte of OS process memory. OS resident-set measurements are reported separately. Unless stated otherwise, “budget compliance” means `peak_tracked_bytes <= hard_limit_bytes`; “survival” means the workload completes and the budget is compliant.

## 0.1 The Goal-v2 Central Question (Workshop Plan v2, 2026-12-16)

The active scope lock ([`WORKSHOP_PLAN.md`](WORKSHOP_PLAN.md) v2) replaces the Milestone-4 question list with **one** central question and three pillars. The questions below are retained — with their revision history — and are re-scoped by it:

> **Central question.** *Can existing quantization metadata predict layer-wise KV-cache sensitivity without gradients, attention-map extraction, or configuration search?*

**The three pillars and the questions they answer.**

| Pillar | Content | Question | Backlog |
| :--- | :--- | :--- | :--- |
| Empirical | The stored per-token Key scale ranks the measured per-layer fragility and identifies its peak — and where it fails | `RQ4` | `W1`, `W2` |
| Mechanistic | Absolute magnitude, not the relative outlier factor (`max_abs / RMS`), carries the fragility profile under per-token symmetric quantization | `RQ4` | `W3`, `W6` |
| Systems | One forward pass over 128–512 tokens; no gradients, no attention probabilities, no configuration search | `RQ5` | `W5` |

**The strict novelty boundary that governs every answer below.**

- **Not claimed as novel:** *“keys matter more than values”*; weight-norm / magnitude principles in general; *“automated per-layer KV precision allocation”* **as a concept** (KIVI, KVQuant, `Quantize What Counts`, KVTuner, KVmix).
- **Not claimed as novel:** the 7B layer-0 / last-layer observation, which **KVTuner (ICML 2025) already published** (Appendix F, Figure 16 caption, PDF p. 31). This project reproduces its **failure on other models**; that is an independent confirmation plus a model-dependence finding, **not** a discovery.
- **The scoped claim:** within **per-token symmetric** KV quantization, in the **deployment-time, zero-backward** regime, **existing KV quantization scales act as a practical sensitivity proxy** — with its failure modes reported rather than smoothed over.

## RQ1 — Hard-Budget Survival and Guardrail Integrity

**Question:** Under fixed managed-memory ceilings that are infeasible for static F32 KV caches, can the closed-loop controller complete workloads for all tested model/context/budget triples while (a) never exceeding the tracked ceiling, (b) never enabling lossy KV or eviction unless explicitly authorized, and (c) emitting an auditable event for every adaptation?

- **Variables:** model (Qwen2.5-0.5B/1.5B/7B Q4_0 and optionally larger), context length, hard budget, thread count, repeat index; controller authorization flags.
- **Primary metrics:** completion rate; budget-violation count (with ceiling, peak, and failing category); silent-lossy count (lossy event when `allow_lossy_kv=false`); explicit rejection correctness; number/type of adaptation events; final KV precision/schedule.
- **Falsification:** any run with `peak_tracked_bytes > hard_limit_bytes`; any successful run that used a lossy precision or eviction without authorization; any run that clearly could not fit but appeared to succeed with unreported degradation.
- **Baselines:** static F32; static best-fit precision chosen offline; adaptive lossless-only; adaptive lossy; adaptive with different watermarks.
- **Current evidence:** A single-run M4 survival evaluation was executed on Windows x86-64 for 0.5B/1.5B/7B after budget corrections; see `research/RESULTS.md` and `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json`. Repeated trials and seeds are still required before treating this as robust evidence.

## RQ2 — Iso-Budget Quality–Memory Pareto Frontier

**Question:** At matched managed KV bytes, how do uniform precision levels, the asymmetric `Int8KInt4V` format, and per-layer `Pyramid` schedules compare on language-modeling quality and long-context retrieval for small Qwen2.5 models?

- **Variables:** precision/schedule (`F32`, `F16`, `BF16`, `Int8`, `Int8KInt4V`, `Pyramid(Int8, Int8KInt4V)`, `Int4`, `Kivi2Bit`), model size, context length, task (perplexity passages, logit divergence, needle retrieval, greedy continuation).
- **Primary metrics:** held-out perplexity and $\Delta$PPL; logit cosine similarity, KL divergence, relative L2; exact needle pass rate; greedy token match rate; managed KV bytes per logical token; OS peak RSS.
- **Controls:** same model files/hashes, tokenizer, prompts, context, sampling scale, attention mode, prefill chunk, thread count. For iso-budget comparisons, choose budgets such that the tested configurations have equal (within documented tolerance) KV bytes, not equal nominal bit-width labels.
- **Falsification:** if heterogeneous schedules do not outperform uniform schedules at matched bytes on any quality metric across repeated passages/models, the engineering complexity is not justified; if `Int8KInt4V` is not better than uniform `Int4` at matched bytes, the asymmetric format adds no measured quality value on these models.
- **Current evidence:** **REVISED (2026-12-16) — the iso-byte grid now exists; the statement below predates it.** *As first written:* “M4 evaluation includes PPL/KL and needle ablations, but not yet a fully matched iso-byte grid. Pilot observations show that on synthetic random-weight tiny models, Int4 Value quantization dominates logit error; this is a pilot signal, not a general claim.” **Current state:** the matched-byte grid was executed on 0.5B / 1.5B / 3B (§3.5) and the quality axis was re-measured at a proper perplexity window of 144-429 tokens (§3.6.19, §3.6.21). At identical bytes, intra-layer key/value asymmetry beats layer heterogeneity by **6.07x** in mean KL on the 0.5B and **4.11x** on the 3B, and retrieval does **not** discriminate between the two equal-byte rungs (§3.5). Under the goal-v2 scope lock this is **framing evidence only**, not a standalone novelty claim.

## RQ3 — Online Adaptation vs Static Preconfiguration

**Question:** When does closed-loop, pressure-triggered adaptation outperform a static configuration chosen with knowledge of the workload and budget, considering quality, latency, and over-compression?

- **Variables:** static optimal configured baseline (oracle-like grid search over allowed precision/chunk/eviction), static conservative baseline (safe for worst-case context), adaptive closed-loop with fixed watermarks; sequence length; weights-to-budget ratio.
- **Primary metrics:** peak managed bytes, OS peak RSS, final precisions, KVs actually compressed (over-compression), TTFT/prefill tok/s, decode tok/s/TPOT, mean adaptation actions per 1K tokens, transcoding time and transient headroom, quality metrics at completed output.
- **Falsification/negative-result handling:** If static configuration matches or beats adaptive on quality at equal peak memory and lower latency across the tested grid, adaptive overhead is not justified for that regime. Reporting such a null result is a required outcome, not a failure.
- **Current evidence (measured 2026-12-15).** Two experiments answer this question, and the answer is **negative for the closed loop**. **(a) The static-oracle grid** (`benchmarks/run_m4_static_oracle.py`): at 0.5B/432 MiB five static configurations survive; at 1.5B/1056 MiB only `int4` and `kivi2` survive. **(b) The minimum-viable-budget probe** (`benchmarks/run_m4_budget_probe.py`): the **smallest memory ceiling at which each configuration survives**, found by scanning a geometric budget ladder. The adaptive controller's floor **equals** the best static floor in both scenarios (432 MiB and 1056 MiB). On quality the static oracle is **better** at 0.5B (static `int8`: mean KL 0.0158, needle 4/4; the adaptive controller's best: `int8k4v`, 0.0281, 4/4) and **equal** at 1.5B (both `kivi2`, 0.4779). The mechanism is measured: the adaptive run's *initial* plan cannot survive at all at 1056 MiB; it survives by transcoding to `kivi2` mid-prompt and releasing ~13 MB of KV bytes, ending 0.27% under the ceiling — the same end state a static `kivi2` plan reaches in advance. **Scope limit:** the static baseline is an *oracle* given the workload up front, with a full prefill-chunk sweep, so this bounds what closed-loop control is worth against a perfectly informed static plan; the comparison against a conservative single-plan deployment on *varying* workloads is still unmeasured. See `research/RESULTS.md` §2.11.

## RQ4 — Layer/Head/Channel Sensitivity and Schedule Granularity

**Question:** How consistent are quantization sensitivities across Transformer depth, attention heads, channels, model families/sizes, and tasks, and can a small fixed schedule (e.g., edge-protected Pyramid) approximate sensitivity-aware allocation?

- **Variables:** per-layer sensitivity measured by perturbing each layer’s KV precision and recording quality change; per-head/per-channel variants where instrumented; model size and architecture (Qwen2 Llama-family), GQA ratio, head_dim; task type.
- **Primary metrics:** rank correlation between sensitivity rankings across tasks/models; quality improvement at matched average bits for sensitivity-aware vs fixed schedules; cost of calibration.
- **Falsification:** if layer rankings are unstable across tasks or model sizes, offline per-model calibration (as in KVTuner) is necessary and a fixed edge-interior heuristic cannot be justified generally. If edge layers are not consistently more sensitive, the current Pyramid assumption is falsified for the tested models.
- **Current evidence (measured 2026-12-16; the paragraph below is the original single-model reading and is superseded by §3.6.13–§3.6.27).** *As first written:* “**(1) The Pyramid assumption is half falsified.** A per-layer sensitivity sweep (degrade exactly one layer at a time, using the new `KvPrecisionSchedule::Single { layer, precision }`; artifact `benchmarks/baselines/m4_layer_sensitivity_windows_x86_64.json`) shows layer 0 degraded to Int4 gives mean KL **0.207951** against an all-`int8` baseline of **0.019842** (**+10.5x**), while the **last layer gives 0.018884 — below the baseline, i.e. not measurably sensitive**. A byte-matched test (artifact `benchmarks/baselines/m4_layer_confirm_windows_x86_64.json`) at an identical **3584 B/token** gives **2.10x better mean KL and 2.70x better mean perplexity** for protecting layer 0 than protecting layer 23, winning in all three passages; at 3712 B/token, protecting layers 0 and 2 beats the Pyramid choice (0 and 23) by **2.42x** in KL and **1.80x** in perplexity. **(2) The ranking itself is not usable.** The between-layer variance is no larger than the within-layer passage-to-passage variance, only layer 0 sits outside the 2-SD noise band, and two sweeps of the same model give rankings that disagree (Spearman rho **+0.135**). A schedule built from the ranking beats its inverted control by 15.2x at an identical 4992 B/token (so the structure is real) but **reverses** when built from the second sweep, and never beats the uniform `int8k4v` intra-layer asymmetry (0.044605). **Answer so far: sensitivity across depth is real but concentrated in layer 0; the last-layer half of the edge heuristic is falsified for the tested model; and ‘which layer’ is a second-order decision relative to ‘which KV component’.** Head-level and channel-level sensitivity remain unmeasured, as does a second model size.”

  **What the later sections establish.**

  1. **The sensitivity structure is real and is model-dependent, not Qwen-specific.** The full per-layer sweep was run on **four** model families — `Qwen2.5-0.5B` (24 layers), `Qwen2.5-1.5B` (28), `SmolLM2-360M` (32) and `Qwen2.5-7B` (28) — so the “only the 0.5B was swept” limitation is **withdrawn** (§3.6.13, §3.6.20).
  2. **Both halves of the original edge-heuristic verdict were falsified by the 7B.** On the 0.5B and 1.5B the last layer is near-insensitive, so protecting it wastes half the protection budget; on the 7B the last layer is the **second most sensitive of 28** (74.61x), and the Pyramid heuristic protects exactly the two most sensitive layers there. The surviving statement is that **the edge heuristic is model-dependent, and one forward pass says which case a model is** (§3.6.20, §3.6.22).
  3. **The ranking itself *is* usable, through a different statistic.** The absolute Key dynamic range, read from one forward pass, ranks the profile at Spearman rho **+0.657 / +0.699 / +0.551 / +0.418** (§3.6.16, §3.6.20), and a schedule built from it beats its inverted control by **14.12x / 264.00x / 5.07x / 82x** in logit divergence and beats the byte-matched Pyramid heuristic in **4 of 4** models (§3.6.18, §3.6.22).
  4. **The identification claim carries one explicit partial failure.** On `SmolLM2` the exact top-1 is **prompt-dependent**: across the eight heterogeneous prompts the peak **splits 15:16** (layer 15 on four prompts, layer 16 on four), because the sensitive layers form a cluster of near-ties rather than a peak. The predictor identifies the **region** (minimum pairwise rho **+0.872** on every model) and the exact layer only where the profile has a sharp peak (§3.6.23).
  5. **The mechanism is magnitude, not outlier structure, and the separation is decisive.** `k_outlier_factor` identifies the most sensitive layer in **0 of 4** models, while the RMS of the Keys — which contains **no maximum** and therefore no outlier information — reaches **+0.490 to +0.547** and identifies it in **3 of 4** (§3.6.25).
  6. **The task-level payoff is a pilot.** At a measured **4224 B/logical token** the free statistic’s schedule passes **9 / 9**, the inverted control **1 / 9** and the byte-matched Pyramid heuristic **3 / 9** — but over **one** passkey at **one** context, which is one sample of the needle protocol (§3.6.27). The powered version is `W1`.
  7. **The one-pass competitors have now been measured against the same ground truth — on one model.** On `Qwen2.5-0.5B` (24 layers), the project statistic reaches **+0.657** in the Rust engine and **+0.658** in an independent PyTorch re-derivation, against **+0.455** for the best `ARKV`-style attention statistic, **+0.274** for the `RateQuant`-style `Q` activation norm and **-0.545** for the `RateQuant`-style `V` activation norm; two `ARKV`-style statistics are negatively correlated (**-0.260** variance, **-0.359** kurtosis), and the Rust and PyTorch implementations of the statistic agree at Spearman **+0.990** (§3.6.28). **The 1.5B, `SmolLM2` and 7B probes are not measured, and the gradient half of the `RateQuant` objection remains unmeasured.**
  8. **What is still unmeasured.** Head-level and channel-level sensitivity; the cross-family and weight-format control (`W2`); the proxy probes on the other three models (`W3`); and the controlled causal magnitude-vs-outlier ablation (`W6`).

## RQ5 — Hardware Portability and Performance of Quantized KV on Commodity CPUs

**Question:** Under what conditions do reduced KV bytes translate into lower latency/throughput gains on x86-64 AVX2 and ARM64 NEON/Metal commodity hardware, and when does dequantization/metadata overhead dominate?

- **Variables:** kernel path (scalar vs AVX2+FMA+F16C vs NEON vs Metal if available), precision, context length, head_dim, batch/prefill size, thread count, CPU hybrid-core placement.
- **Primary metrics:** kernel-level time and effective bandwidth; end-to-end TTFT/prefill/decode tok/s; memory traffic estimates; energy (optional future); variance across repeats.
- **Falsification:** if quantized KV with SIMD does not improve end-to-end throughput over F16/F32 at long context on at least one target hardware, the “bytes saved -> speed” premise fails for that regime even if memory capacity improves.
- **Current evidence (measured 2026-12-15 with the protocol-compliant design: 5 repetitions, 64 generated tokens, host-load control).** On `Qwen2.5-1.5B-Q4_0` at ctx=4096, decode throughput rises **monotonically** as the KV cache shrinks: Spearman rho = **-0.955** (95% CI [-0.955, -0.342]) over seven variants, with `f32` 15.84 tok/s and `int4` 18.35 tok/s (+15.9%). At ctx=2048 there is **no** relationship (rho = -0.036, CI [-0.523, +0.595]). **Prefill moves the other way** at both contexts (rho = +0.739 at ctx 2048, +0.505 at ctx 4096): compression costs prefill throughput because every prompt token pays the dequantization cost. **The mechanism has since been measured** (`research/RESULTS.md` §4.4): a phase-separated stage profile confirms the bandwidth signature for every precision (the attention cost per generated token grows 1.52-1.87x when the context doubles, while the weight cost per token stays flat), shows the decode attention stage getting 15.3-30.7% cheaper per generated token at ctx 4096 and only 1.7% cheaper at ctx 2048, and shows the prefill attention stage getting 64.9-84.4% *more* expensive per prompt token. The stage timings predict the end-to-end decode change to within 1.4 points for four of five variants. ARM64 NEON and Metal measurements remain pending physical Mac mini M4 hardware, and the crossover context observed here is a property of this model's weights-to-KV balance on this host, not a portable threshold.
- **REVISED (2026-12-16, §4.5): the mechanism attribution is narrowed, not confirmed.** The rebuilt isolated-kernel benchmark measures the compressed kernel at **1.69x** (Int8) and **1.30x** (Int4) per element in the DRAM-bound regime against a **1.0x** break-even, so the kernel **can** account for part of the decode gain; §4.5.6 **rules out** first-touch page faults, leaving **TLB pressure** and **KV-vs-weight cache interference** as the open candidates. The §4.4 stage-cost measurements themselves are unaffected. Under the goal-v2 scope lock the ARM64/Metal row is **deferred**; the systems evidence for the paper is instead the **CPU profiling overhead of the one-pass predictor** (`W5`), which is **not yet measured**.

## RQ6 — What Is the Right Pressure Signal When Weights Dominate?

**Question:** Is pressure defined as live-plus-projected bytes divided by total hard budget the right control signal when weights already occupy a large fraction of the budget, or do headroom-relative and growth-rate-relative signals produce better quality/latency outcomes?

- **Motivating observation:** In a 0.5B Q4_0 pilot with 432 MiB ceiling, weights alone are 403.20 MiB (~93.3% of which bytes?), so total-utilization watermarks (0.70/0.82/0.90) are exceeded immediately and the controller enters Critical quickly, potentially applying extreme quantization before the KV cache itself is large. This is a legitimate design/scientific concern.
- **Variables:** pressure metric (total-utilization watermarks, free-headroom to remaining-context forecast, growth-rate threshold, hybrid), watermark thresholds, cooldown length, check interval, activation estimate formula.
- **Primary metrics:** amount of unnecessary compression (precision at points where quality-neutral precision would still fit), budget compliance, failure rate, latency, adaptation count, quality.
- **Falsification:** if headroom-relative/rate-based signals do not reduce over-compression without increasing violations or failures, the simpler total-utilization rule is preferable.
- **Current evidence:** Not yet implemented or measured beyond pilot observations of early Critical classification. This is a concrete next engineering iteration after M4 closure.

## RQ7 — Unified Precision-Eviction Allocation (Future Work)

**Question:** At a fixed managed memory budget, can a policy that jointly chooses per-layer/per-head/per-token precision and retention (rather than separate SnapKV eviction or uniform KV precision modes) achieve a better quality–latency frontier than each separately?

- **Related work:** MiKV retains information of evicted tokens at low precision; RDKV performs joint bit allocation post-prefill; SnapKV/Ada-KV handle eviction; KVTuner handles layer-wise precision.
- **Variables:** mode (quantization-only, eviction-only, adaptive quantization, combined), budget, task, context position of important content.
- **Primary metrics:** quality at fixed budget, retrieval performance by depth, memory/latency, implementation complexity.
- **Falsification:** if combined policies do not improve quality at matched bytes over the best single policy, the added complexity is unjustified.
- **Current evidence:** Not implemented; current modes are separate. The M4 benchmark covers only the first three. This is prospective work and must not be reported as completed.

## RQ8 — Measurement and Reporting Effects

**Question:** How do different memory and quality metrics (managed ledger peak vs OS peak working set, single-run vs repeated-trial medians, perplexity vs task accuracy, average vs worst-case budget behavior) affect the conclusions drawn about adaptive KV inference?

- **Primary metrics:** rank stability of methods across metrics; coefficient of variation across repeats; frequency of outliers; direction of conclusions under average vs worst-case reporting.
- **Falsification:** if method rankings are invariant across these reporting choices on our test grid, simpler reporting is acceptable; if not, our papers must report the full set.
- **Current evidence:** The project already observes differences between managed peak bytes and OS RSS (e.g., model weight loading and allocator effects); formal analysis is pending.

## Prioritization and Mapping to Experiments

| Priority | Question | Experiment IDs (see EXPERIMENT_PROTOCOL.md) | Status |
| :--- | :--- | :--- | :--- |
| P0 | RQ1 hard-budget survival and guardrails | E3, E5 | **Measured 2026-12-16**: the survival grid, the static-oracle comparison and the minimum-viable-budget probe are all done. The offline quality guardrail (A15) is implemented and measured; the **online** `max_relative_ppl_delta` interface field is **not** consumed by the controller and is not claimed to be |
| P0 | RQ2 iso-budget quality–memory frontier | E2, E4 | **Measured 2026-12-16**: the matched-byte grid is done (§3.5) over 3 model sizes and the quality axis was re-measured at a proper perplexity window of 144-429 tokens (§3.6.19, §3.6.21) after the original one-token window was found and withdrawn |
| P0 | RQ5 cross-platform performance | E1, E2, E7 | **Windows measured** (E1 re-measured on 2026-12-16 after four benchmark defects were found and fixed, with the break-even definition corrected - §4.5). **ARM64/Metal is still pending physical hardware** and no Apple Silicon number is claimed |
| P1 | RQ3 online vs static adaptation | E6 | **Measured 2026-12-16 - a negative result**: the closed loop bought **no** survival over the static oracle and lost quality on the 0.5B and the 7B. The oracle grid and the minimum-viable-budget probe are recorded; this is a published negative outcome, not a pending measurement |
| P1 | RQ6 pressure-signal design | E8 | **Partly measured**: the headroom-relative pressure metric is implemented and measured (ablation A8) and the quality-ordered ladder is implemented and measured (A16); the growth-rate and hybrid variants do not exist, and the *quality* effect of the retained higher precision is unmeasured |
| P1 | RQ4 sensitivity/schedule granularity | E4, `W1`-`W3`, `W6` | **Measured 2026-12-16, and revised since.** The first measurement said the per-layer ranking was too unstable to schedule on; a **label-free per-layer statistic** (the Key dynamic range, one forward pass, no labels) was then shown to rank the per-layer fragility profile and identify its peak on **3 of 3 Qwen models, prompt-stable**, with a **partial failure** on `SmolLM2` where the peak is a prompt-dependent cluster (§3.6.23). The **edge heuristic was shown to be model-dependent** rather than simply wrong, and the 7B observation was found to be **already published** (KVTuner), so the contribution is the mechanism and the model-dependence, not the observation (§3.8). The **task-level** payoff is a **pilot** at a de-saturated budget (§3.6.27); the powered test is `W1` |
| P2 | RQ7 joint precision–eviction | E9 (future) | Not implemented |
| P2 | RQ8 measurement/reporting effects | E10 (meta-analysis) | Partially observable from existing runs |

### Goal-v2 Backlog Mapping (`W1`–`W6`)

The status below is the position at the goal-v2 sync (2026-12-16). Items marked `Pending` have **no** recorded measurement, so nothing about them may be claimed in the paper.

| Item | Question it answers | Status (2026-12-16) |
| :--- | :--- | :--- |
| `W1` powered paired needle evaluation | `RQ4` — does the statistic change what the model can actually do? | `In Progress` — the de-saturating pilot is done (§3.6.27: **4224 B/logical token**, `predicted_top6` **9 / 9**, inverted control **1 / 9**, Pyramid **3 / 9**); the powered run (10 depths × 3 passkeys, ctx 2048 and 4096, `k = L/2` and a tight `k`, with `kl_oracle_topk` and multi-seed `random_topk` arms) has been started — raw log under `benchmarks/baselines/` |
| `W2` cross-family models, weight-format control, multi-slice WikiText-2 | `RQ4` — is the proxy family- and weight-format-invariant? | `Pending` — the runner accepts `0.5b-bf16` and `0.5b-q8_0` variants, but **no artifacts are recorded**; `Llama-3.2` is not pinned and its RoPE-scaling parity gate is outstanding |
| `W3` head-to-head 1-pass proxies | `RQ4`/`RQ5` — is the stored scale better than `ARKV`-style attention statistics or `RateQuant`-style `Q`/`V` norms? | `In Progress` — **measured on `Qwen2.5-0.5B`** (§3.6.28): the project statistic reaches **+0.657** (Rust) / **+0.658** (independent PyTorch re-derivation) against **+0.455** for the best `ARKV`-style attention statistic, **+0.274** for the `RateQuant`-style `Q` norm and **-0.545** for the `V` norm; the Rust and PyTorch implementations agree at Spearman **+0.990**. **Still outstanding:** the 1.5B, `SmolLM2` and 7B probes, and the **gradient** half of the `RateQuant` objection |
| `W5` single CPU profiling overhead table | `RQ5` — what does one-pass profiling cost on the deployment host? | `Pending` — not started |
| `W6` controlled magnitude-vs-outlier causal ablation | `RQ4` — is magnitude really the mechanism, causally? | `Pending` — §3.6.25 is a correlational **separation** test, not the controlled causal ablation |
| `W4` reproducible artifact, auto-generated tables/figures, 4-page draft | all three pillars | `In Progress` — the figure generator (committed artifacts only), the table generator (no hand-typed numbers), the bibliography generator (fails on an uncited key), `paper/build_paper.py`, `paper/configs/workshop_experiments.json` (every experiment's exact configuration, as data), `research/reproduce_workshop.py` (one script that runs that list and checks each promised artifact exists) and the 4-page draft all exist; the **doc sync is done** in this round. **Still missing:** the `W1`-`W6` measurements themselves, and human review of the draft |

## Rules for Interpreting Answers

1. A hypothesis is only “supported” if the prespecified metric and threshold are met with the required repetitions and controls; otherwise it is “not supported” or “inconclusive”.
2. Negative results are reported as outcomes. A failed hypothesis is not hidden by changing the metric after seeing the data; any change to metrics/thresholds must be recorded as a protocol amendment with timestamp and reason.
3. No causal claim is made from a one-factor comparison unless confounders (memory footprint, thread count, prompt token IDs, attention mode, prefill chunk, background load) are controlled and reported.
4. Findings are scoped to the tested models, hardware, budgets, and tasks until replicated on additional models and on Apple Silicon.
