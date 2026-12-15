# AI Usage Disclosure — Project Mnemosyne

> **Status:** Running disclosure, last updated 2026-12-15. This file must be updated whenever AI assistance materially contributes to code, experiments, analysis, or manuscript text.

## 1. Summary

Project Mnemosyne is developed with substantial AI assistance under human direction. AI agents have been used for code design and implementation, debugging, test and benchmark orchestration, literature search and metadata retrieval, documentation, and research-protocol drafting. The human user has not yet performed a line-by-line independent verification of all code, citations, or results. **No research claim in this repository should be treated as independently validated or publication-ready until a human has verified the code, raw data, citations, and analysis and, ideally, another party has reproduced the experiments.**

All numerical results recorded in DEVLOG.md, benchmark JSON files, and research/RESULTS.md must come from executed commands whose outputs are retained in the repository/workspace. The AI agents were instructed not to fabricate results, measurements, or citations. The disclosure below records what was done, the tools involved, and known incidents where AI-generated work required correction.

## 2. AI Systems and Roles

| Period (local) | Tool / agent | Model / identity as recorded | Roles in this project |
| :--- | :--- | :--- | :--- |
| 2026-12-11 to 2026-12-14 | Google Antigravity coding agent (local desktop environment) | Local conversation logs label model turns with internal names such as `gemini-4-neon-high` and `gemini-4-hydrogen-high`; described to the user as Gemini 4 family models | Autonomous implementation and maintenance of Phases 0–9 / Milestones 1–3, later Milestone 4 Wave 1–2 (Rust runtime/kernels/tests/benchmarks/docs), local git commits, Python/PyTorch oracle and benchmark orchestration. The user supplied milestone instructions and occasionally direct requests (e.g., commit/push, continue, spawn agents). |
| 2026-12-15 | DeepSeek Harness (DSH) coding agent | DeepSeek-Flash (as identified by the running harness) | Read the prior Antigravity conversation transcript for handoff; fixed clippy/test failures in the Phase 12 work; calibrated two flawed Phase 12 tests (documented in DEVLOG/research); completed Milestone 4 Wave 2 commits locally; corrected M4 survival budgets after pilot failures; launched and analyzed the M4 evaluation; wrote the initial `research/` documents, performed literature searches/metadata checks, and updated documentation and AI-usage records. |

The model identifiers above are those available in local logs/system context. Exact provider-side model version identifiers and parameters are not fully known to the authors. The local Antigravity conversation transcripts and task logs live outside the submitted repository (under the user’s local profile); they were used as operational handoff material and are not part of the peer-review artifact unless archived separately.

## 3. Human Contributions and Oversight

- The human user defined the project mission, engineering principles, hardware assumptions, milestone structure, and acceptance criteria; selected the model/benchmark scope; authorized autonomous work and local git checkpoints; and explicitly requested some actions (for example, an earlier commit-and-push request).
- The human user set the requirement not to push code or publish releases without approval; the repository records which pushes occurred when requested.
- The human user has **not** yet independently verified: source-code correctness beyond compiled/tested behavior, all citation metadata, benchmark protocol fairness, statistical analyses, or the claims in research documents. Human review is a required next step before any external submission.
- No human co-author or independent reviewer has signed off on the research/ documents as of 2026-12-15. AI systems are not authors and cannot take responsibility for the work.

## 4. AI Activities in the Research Process

### Literature search and references
- Web search and page-fetch tools were used by the DSH agent on 2026-12-15 to locate candidate papers on adaptive KV-cache compression, eviction, mixed precision, tiered/memory-aware inference, and on-device memory management.
- Bibliographic metadata in `research/references.bib` (titles, authors, dates, arXiv IDs, some venues) were copied/structured from arXiv abstract pages, proceedings listings, and search-result metadata on that date. **Most full papers were not read beyond abstracts.** Venue fields were omitted where they could not be verified; one or more may still be wrong or outdated. Human verification against final publication records is required.
- The initially guessed arXiv ID for MiKV (2405.17726) pointed to an unrelated physics paper; the correct paper was subsequently identified as “No Token Left Behind…” (arXiv:2402.18096). This illustrates the need to verify AI-supplied citations.
- Literature-review prose, comparison tables, novelty assessments, research questions, hypotheses, protocols, and limitations were drafted by the AI agent based on the retrieved abstracts and project context. They are working documents, not verified scholarship.

### Code, tests, and benchmarks
- AI agents wrote and edited Rust code, tests, documentation, benchmark scripts, and supporting Python scripts. Executed commands produced the recorded test results and benchmark JSON files.
- AI agents wrote `benchmarks/run_m4_adaptive_eval.py` and ran it on the Windows host. The evaluation’s survival budgets were amended after pilot runs failed because the assumed weight sizes were wrong: 1.5B budget 1024 -> 1056 MiB; 7B budget 4420 -> 4288 MiB. The 1.5B 1024 MiB failure produced an explicit `MemoryBudgetExceeded` error; it was not hidden.
- AI agents initially wrote Phase 12 tests with unrealistic expectations: a synthetic-model threshold assumed mixed-precision logit error `< 2e-2`, but measured errors were around 0.09 for Int4-V-containing configs; a transcode test assumed Kivi2Bit would always be smaller than Int8, which is false for a 6-token sequence with residual 4 (fixed overhead). These tests were corrected with explanatory comments and an added exact representation test; the changes are recorded in DEVLOG and the protocol amendments log.
- AI agents fixed compiler/clippy warnings and borrow errors revealed by test runs. All final results are tied to actual command output at a recorded git commit (with a known dirty-worktree/dirty-script caveat documented in LIMITATIONS.md and EXPERIMENT_PROTOCOL.md).

### Analysis
- Summary tables, interpretations, and research documents are AI-drafted from raw JSON/DEVLOG results. Statistical reasoning in the research documents (repetitions, confidence intervals, effect sizes, protocol amendments) is advice; it has not been independently audited.
- No simulated or fabricated data were intentionally generated. If a citation or analysis is wrong, it must be corrected in the repository; this disclosure and the research documents should record the correction.


### Session 10 addendum (2026-12-15, DeepSeek Harness / DeepSeek-Flash, continuing the same project)

- **New mechanism implemented and measured:** `mnemosyne_engine::PressureMetric::HeadroomRelative` (Ablation A8) and `mnemosyne_engine::LadderOrdering::QualityPerByte` (Ablation A16), with CLI flags `--adaptive-pressure-metric` / `--pressure-metric` / `--ladder-ordering`, plus 3 new unit tests (the Phase 12 suite now has 10 tests, all passing in debug and release).
- **Two AI-caused corrections that are recorded rather than hidden:**
  1. The first `LadderOrdering` implementation placed the *pyramid* `Kivi2Bit` rung ahead of uniform `Kivi2Bit`, which made the quality-ordered ladder select the **more expensive** rung and failed the new unit test. The ladder was reordered so uniform `Kivi2Bit` precedes it (the pyramid variant protects edge layers at `Int8` and therefore costs more bytes). This was an AI reasoning error caught by a test, not by the benchmark.
  2. The first draft of `research/RESULTS.md` §2.5 argued that the quality-ordered ladder "restores retrieval quality". That argument was **false** and was retracted in §2.7 after measuring `kivi2` in the needle suite (0/4, fluent-but-wrong answers). The claim was narrowed to a logit-fidelity claim in the same session.
- **Measurement-hygiene correction:** the full baseline was re-run **twice more** in this session (commits `cc85af5` and `a389ae1`, the latter final). Every re-run reproduced the *policy* outcomes of A8/A16 exactly (final precision and event counts in all 3 scenarios) but the throughput numbers moved, and the H4 decode ranking flipped sign twice. The original "H4 not supported" reading and the later "+44%/+27%/+1% throughput" reading were both single-run artifacts; the documents now report H4 as inconclusive and quote only the replicated 0.5B throughput delta. This is recorded as a protocol failure of the original single-repetition design, not hidden.
- **Superseded artifacts were retained, not deleted** (`m4_adaptive_memory_run2_windows_x86_64.json`, `m4_adaptive_memory_exp3_*.json`, `m4_adaptive_memory_exp2b_*.json`, and the original baseline values quoted in `RESULTS.md` §1.0). The harness refuses to let a partial `--only` run overwrite the full baseline, but **partial Exp 3 runs overwrite each other** — that gap was found the hard way (the A16 partial JSON was replaced by the A15 partial JSON) and is now handled by copying each partial artifact to a distinct name before the next partial run.
- **Analysis text** in `RESULTS.md` §2.4-2.11, §3.4-3.7, §4.1-4.3 and `LIMITATIONS.md` is AI-drafted from the raw JSON and is not independently audited. The statistical machinery (bootstrap percentile intervals for a difference of medians, bootstrapped Spearman correlation, the rank-based significance rule, the minimum-viable-budget ladder) was designed and implemented by the AI agent; the choice of statistic, the resolution rule, the ladder resolution and the multiplicity caveat are **methodological decisions, not established facts**, and a statistician should review them before publication.
- **Design decisions made by the AI that materially shape the results:** (a) the choice of the **Spearman rank correlation** as the primary statistic for H4, on the reasoning that a consistent ordering across seven variants is harder to produce by chance than one isolated significant comparison; (b) the decision to **pre-register the oracle definitions** in `EXPERIMENT_PROTOCOL.md` before the grid ran; (c) the decision to add a **prefill-chunk sweep** to the static baseline after observing that the fixed-chunk grid failed every configuration, and (d) the decision to introduce the **minimum-viable-budget probe** after observing that a pass/fail grid could not distinguish a policy win from an allocation difference. Decisions (c) and (d) were made *after* seeing partial results and are logged as protocol amendments; a reviewer should treat the affected comparisons as exploratory.
- **The negative result in §2.11 is AI-reported against the project's own thesis.** The closed-loop controller was built to be the contribution; the measurement showed it bought no survival over an oracle static plan. The result is reported as found, and `research/NOVELTY_ANALYSIS.md` C1 was rewritten to state that the original claim is contradicted by our own measurement.
- **Citation verification (2026-12-15, second pass):** all 19 arXiv identifiers in `references.bib` were re-checked against the live arXiv abstract pages and the arXiv API (title, first author, author count all matched); venues were confirmed from arXiv comment fields, the NeurIPS proceedings site, and the Crossref API for the mzCache DOI. The venue claim for every entry is therefore backed by a primary source. **Full-text reading remains outstanding** for every paper.
- **Quality guardrail implementation (Session 10):** the AI agent designed and implemented `QualityCalibration`, `require_retrieval_safe`, `quality_refusal`, and `AdaptationAction::RefuseQualityDegradation`, and derived `research/kv_quality_calibration.json` by computing relative PPL deltas from the recorded baseline JSON. The design decisions (worst-passage rather than mean threshold; retrieval as a separate constraint; unmeasured rungs rejected) were chosen by the agent from the measurements and are **engineering design choices, not measured results**. The guardrail has not yet produced a recorded benchmark row (ablation A15 is outstanding), so no performance or quality claim is made for it.

## 5. Known Limitations and Risks of AI Assistance

- **Citation hallucination/error risk:** even with metadata verification, author lists, venues, and claims extracted from abstracts may contain errors; full-text verification is incomplete.
- **Overconfident prose:** AI drafting can sound more certain than the evidence warrants. The hypotheses and novelty assessments explicitly mark untested claims, but human editors must check that final text does not overstate.
- **Test-oracle bias:** AI wrote both implementation and tests for several components. Passing tests verify internal consistency, not correctness against independent ground truth, except where independent PyTorch/HF oracles are used. Test thresholds were sometimes adjusted after observing failures; such changes are documented but require human scrutiny.
- **Benchmark design bias:** model selection, prompt set, budgets, repetition counts, and metrics were chosen by AI under the user’s direction; there is no guarantee this is an unbiased evaluation of the research questions. Negative results are retained where observed; more may be missed.
- **Measurement-protocol bias:** the Exp 1 protocol was upgraded after seeing that the original design could not resolve the effect (5 repetitions, 64 generated tokens, host-load control). That upgrade was necessary, but it means the protocol was not fixed in advance for the measurement that eventually resolved H4. The protocol amendment log records this explicitly, and the pre-upgrade data is retained in full. A confirmatory study would preregister the repetition count and the analysis rule.
- **Protocol drift:** budgets, tests, and research hypotheses were changed while results were being collected; the amendments log is the source of truth. Confirmatory studies must be preregistered/prospective.
- **Reproducibility gaps:** initial M4 per-run raw stdout was not archived separately; some environment metadata is incomplete; AI agents may have run benchmarks while other background work was active. These are disclosed limitations.
- **Security/privacy:** local transcripts and model logs may contain environment details; they are not included in the repository. Do not commit API tokens or credentials (the Antigravity OAuth token file exists locally outside the repo and must never be committed).

## 6. Commitments and Recommended Practice

1. **Human accountability:** a human author must verify all code, data, citations, claims, and AI-policy compliance before submission; AI systems will not be listed as authors.
2. **Verify citations** against publisher/arXiv records and read full texts of key related work; do not trust AI-generated BibTeX without checking.
3. **Reproduce results** from raw artifacts on a clean checkout and, where possible, on a second machine/person; report discrepancies.
4. **Check venue AI policies** (IEEE/ACM/ACL/NeurIPS/ICML/etc.) for disclosure requirements and permitted AI use; update this disclosure accordingly. Some venues prohibit listing AI as an author and require disclosure of generative-AI use in writing/figures; policies change and must be checked at submission time.
5. **Maintain this file** with dated entries of AI involvement, model/tool identity if known, and any AI-caused errors found and fixed.
6. **Archive evidence** (prompts, commands, raw outputs, gits) sufficient for audit without exposing credentials or private data. Do not fabricate logs.
7. **No paper claims before measurement and independent review:** as instructed by the user, do not prematurely write a paper claiming success before results are measured and independently reviewed.

## 7. Disclosure Template for Future Manuscripts

“This work was developed with assistance from AI coding agents (Google Antigravity with Gemini-family models, 2026-12-11 to 2026-12-14; DeepSeek Harness/DeepSeek-Flash, 2026-12-15) used for code implementation, debugging, test/benchmark orchestration, literature search, and drafting of research documentation. The human authors defined the research direction, verified [describe verification], and are solely responsible for the content. All reported measurements were produced by executing the provided code; raw data and commands are available at [artifact URL]. AI-generated citations and claims were independently checked by [person(s)/procedure].”

*The final sentence must only be used once such verification has actually occurred.*

