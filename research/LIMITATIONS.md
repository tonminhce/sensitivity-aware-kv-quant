# Limitations — Project Mnemosyne

> **Status:** Working limitations register, 2026-12-15. Every paper draft, report, or claim must reference the applicable limitations here. Missing entries should be added rather than omitted.
> **Companions:** [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md), [`RESULTS.md`](RESULTS.md), [`NOVELTY_ANALYSIS.md`](NOVELTY_ANALYSIS.md).

## 1. Hardware and Platform Scope

- **Only one physical machine has been measured:** Windows 11 x86-64, Intel Core i5-14600K (14C/20T), 15.77 GB RAM, CPU-only (integrated UHD 770 unused), active `x86_64-avx2-fma` tier with AVX2/FMA/F16C/AVX-VNNI. No Windows/Linux CI result on another x86 machine is included in the research evidence.
- **Apple Silicon is unmeasured:** the Home Mac mini M4 (ARM64 NEON, Metal, unified memory) has not run the code in this evidence set. ARM64 NEON kernels and Metal shaders compile/are gated but their runtime correctness and performance are **Pending (macOS ARM64 / Mac mini M4)**. No performance or quality claims may be made for them.
- **No GPU measurements** (CUDA, Metal, Vulkan) exist. Published GPU numbers from KIVI/KVQuant/Kitty/etc. are context only.
- **Thread/OS behavior:** thread count is fixed (mostly 14) in M4; CPU frequency scaling, Windows scheduling, background processes, and thermal state were not tightly controlled. Repetitions are low (some configurations are single-run).
- **Hardware metadata completeness:** the M4 script records rustc, OS/arch, and Python versions plus timestamps, but does not capture the full CPU model, git dirty state, memory clock, power plan, or thermal state in the JSON. Those details live partly in DEVLOG; this is a reproducibility gap.

## 2. Model and Workload Scope

- **Models:** primary evidence uses Qwen2.5-0.5B/1.5B/7B-Instruct in **Q4_0 GGUF weight quantization**; prior sessions used SmolLM2-135M/360M and Qwen2.5 Q4_0/Q8_0 variants. These are small consumer models. Results may not generalize to larger models (>7B, >8B/70B), different architectures/families, MoE models, long-trained models, or non-instruction checkpoints.
- **Synthetic models:** unit tests use a random-weight 4-layer tiny Transformer for deterministic mechanics tests (Int8KInt4V, Pyramid, transcoding, survival). These test engineering invariants, not language-model quality.
- **Quality tasks:** M4 uses a small set of held-out technical passages for PPL/logit divergence and a single needle-in-a-haystack prompt style for retrieval. It lacks broad task benchmarks (e.g., long-context QA suites, mathematical reasoning, code, multilingual tasks) and does not measure user-facing utility or safety.
- **Prompt/task selection bias:** passages are technical English prose; needle matching is a simple substring criterion; results may not transfer to other languages, modalities, or adversarial prompts. Only a subset of depths and context lengths is covered (e.g., M4 needle at ctx~512 for more variants and ctx~1024 for fewer variants).
- **Weight vs KV quantization confound:** Q4_0 weights introduce error already present in F32 KV baselines. Quality deltas measure KV-policy effects relative to a Q4_0-weight model, not full-precision weights. Mixing results across weight dtypes requires explicit labeling.
- **Single-sequence, single-request workloads:** M4 runs measure one sequence per process; no concurrent batching, prefix sharing, continuous batching, preemption, or multi-tenant memory pressure was evaluated on real hardware. mzCache/TierKV-style multitasking pressure is literature context, not measured here.
- **Context lengths:** M4 focuses on ctx up to 4096 (0.5B/1.5B) and 1024 (7B), with a handful of point evaluations. Behavior at 16K–128K+ on this hardware was explored only in earlier M3 runs for some configurations (0.5B up to 16384) and is not comprehensively re-baselined after M4 changes.

## 3. Memory Accounting and Measurement

- **MemoryLedger tracks managed buffers, not process RSS:** its bytes cover tracked backing capacity (`Vec` capacity × element size) in categories such as Weights/KvCache/Activations/Scratch/Other. It excludes allocator metadata/slab overhead, stack, global/static memory, kernel/OS structures, memory-mapped files, temporary untracked allocations, and portions of the tokenizer/runtime. A run can be “budget compliant” in the ledger while OS RSS is higher.
- **OS peak working set is measured separately** (PSAPI `PeakWorkingSetSize` on Windows in the benchmark harness). It is a physical memory proxy affected by page caching, allocator behavior, and OS accounting; it is not a hard guarantee either.
- **Budget conversion:** `--budget-mb` is interpreted in MiB (multiplied by 1024² in code); the script comments and reports use MiB. Comparisons with decimal MB or GiB rounding must be normalized; otherwise apparent budget differences can be artifacts.
- **Peak timing granularity:** `MemoryLedger` tracks peak high-water mark, but adaptation event logs record snapshots around decisions, not every allocation; transient peaks between events are not fully reconstructed. OS RSS sampling is after process completion (peak counter), not time-series.
- **Reserved vs used capacity:** contiguous caches preallocate max context capacity; quantized caches grow dynamically, so B/token and peak depend on history (residual KIVI tail, vector capacities, page sizes). `kv_bytes_per_logical_token` is an effective/final figure and may not equal nominal steady-state estimates.
- **M4 script provenance gap:** the initial M4 evaluation was launched at git commit `ac913ef` while the evaluation script/docs were still uncommitted; the JSON records `ac913ef` and the script was committed afterward. Per-run raw stdout JSON for every variant is not archived; only the aggregated JSON and console log are retained. Future runs must fix both issues.
- **Initial budget amendment:** pilot runs showed the original survival budgets (1024 MiB for 1.5B, 4420 MiB for 7B) were infeasible because actual Q4_0 payloads are 1011.16 MiB and 4220.43 MiB; budgets were amended to 1056 MiB and 4288 MiB. The rejected original runs are evidence of the infeasibility and are documented as protocol amendments; they must not be hidden.

## 4. Controller and Policy Limitations

- **Pressure definition:** the current controller classifies pressure as `(live + projected_delta) / hard_limit`, with fixed fractions (default soft 0.70, high 0.82, critical 0.90). When fixed weights consume a large share of the ceiling, this can mark the state Critical from the start and trigger aggressive compression before KV growth requires it. This is a known design concern and the motivation for H7/E8, not a resolved issue.
- **Projected delta is heuristic:** `estimate_chunk_activation_bytes` uses an approximate formula based on `n_kv_heads` and `head_dim`; it was not calibrated against actual allocations. It may overestimate (causing over-compression) or underestimate (risking a budget failure).
- **Initial plan fallback is not guaranteed feasible:** `plan_initial` falls back to an allowed lossy precision if no ladder entry fits the derived headroom, but the fallback itself is not re-checked against the budget. Feasibility then relies on live chunk shrinking and transcoding; a truly infeasible ceiling still fails with `MemoryBudgetExceeded` (as observed with 1024 MiB for 1.5B).
- **Extreme precision under Critical:** when pressure reaches `Critical`, `evaluate_live` may select extreme ladder steps (Int4/Kivi2Bit) even if `allow_extreme_quant` is false; `allow_extreme_quant=false` is therefore not an absolute prohibition under critical pressure. This policy is described in ADR-0017 but can surprise users and must be clarified in any user-facing claim. It still requires `allow_lossy_kv=true`.
- **No enforced online quality constraint:** `QualityConstraints.max_relative_ppl_delta` exists in the interface but `AdaptiveMemoryController` does not consume it. The controller can measure memory pressure, not whether the current precision still meets a quality target. Claims about “quality-preserving” adaptation must be limited to what was measured offline.
- **Cooldown/hysteresis scope:** cooldown is based on rope position for non-critical KV transitions; action records/reclaim tracking are simple; the controller is reactive and may not anticipate future sequence growth optimally. Whether a predictive/planning policy would be better is untested.
- **Transcoding is not transactional across layers:** `ManagedKvCache::downgrade_precision_schedule` iterates layers; if a later layer fails (e.g., `MemoryBudgetExceeded` during transient reserve), earlier layers may already have been converted while the aggregate `precision`/`cfg.precision` fields are not updated until the end. The error is propagated (no silent ignore), but state may require careful handling/retry; atomic rollback is not implemented.
- **Live transcoding cost:** every precision change re-reads/writes the populated cache layer-by-layer; latency and CPU work are not free and are not yet included in a charged budget or in the quality/latency model. For short contexts or frequent pressure oscillations this may be a net loss.
- **No eviction/precision integration:** SnapKV tightening and quantized precision are separate modes; the controller cannot retain evicted tokens at reduced precision (MiKV-style) or jointly optimize precision and retention (RDKV-style). See H9/E9.
- **Paged/eviction features not exercised in all survival runs:** the survival evaluation uses `KvMode::Contiguous` input with `--adaptive --allow-lossy-kv`, not paged/SnapKV tight-budget settings; `ReclaimPagedBlocks` and `TightenSnapKv` are unit-tested but not systematically benchmarked end-to-end in M4.
- **No multi-request budget arbitration:** no scheduler or concurrent sequence controller; budgets are per-process/single-session.

## 5. Quantization and Numerical Limitations

- **Aggressive quantizers are uncalibrated/simple:** Int8/Int4 use symmetric per-token/per-head scales from max-abs; KIVI uses per-channel keys over 32-token groups and per-token values; there is no per-channel Int8 K for the Int8/Int4 mixed format, no pre-RoPE quantization, no outlier-channel/residual handling (KVQuant-style), no non-uniform datatypes, no calibration search (KVTuner-style), and no dynamic channel-wise boost (Kitty-style).
- **Quality collapse on small models is known:** earlier M3 evaluations showed severe degradation for uncalibrated Int4 and Kivi2Bit on small GQA models and 0/3 needle failures at some settings. M4 adds mixed/pyramid formats and SIMD kernels, but does not implement outlier-aware quantizers; some quality failures are expected and must be reported as limitations of the current implementation, not hidden as “quantization is useless”.
- **Odd head_dim and metadata overhead:** packed 4-bit/2-bit handling has tail paths and fixed overhead; KIVI can be larger than Int8 at short sequences. Tests exercise odd head dims and fixed-overhead behavior, but not all shapes/alignments.
- **Numerical policy:** scalar references and SIMD kernels are tested for parity within documented tolerances; passing these tests does not establish that quantization error is negligible for every model/task. The synthetic fixture has random weights and only one deterministic seed/pattern; its error magnitudes are not representative of language-model quality.
- **No stochastic rounding or calibration data:** quantization errors may be biased; the project has not evaluated unbiased rounding or learned/calibrated steps.
- **Q4_0 weight quantization is outside the controller:** weight precision is fixed by the loaded GGUF; the controller cannot trade weight quantization vs KV precision (the roadmap mentions weight bit-width but current implementation does not implement joint weight/KV decisions).
- **No mixed precision within a layer/head/channel besides implemented modes:** `Int8KInt4V` mixes K vs V precision; there is no per-channel Int8 K within the same format or per-head budget adaptation in the controller.

## 6. Benchmarking and Statistical Limitations

- **Low repetition counts:** M4 Exp 1 uses 2 reps/warmup=1 at ctx=2048 and 1 rep/warmup=0 at ctx=4096; Exp 2 and Exp 3 are single runs per variant. Reported means/medians/p95 with n=1 are not inferential; even n=2–3 standard deviations are noisy. Conclusions must be treated as exploratory until repeated.
- **Multiple comparisons and exploratory analyses:** several variants, contexts, passages, and metrics are reported (or planned) without a full confirmatory family-wise design. Post-hoc selection among them risks overstating effects.
- **Quality evaluation sample size:** a handful of passages and one needle task is too small for general claims about model quality; task difficulty/passage content may dominate effects. Per-passage results are necessary; aggregate scores alone can mislead.
- **External comparisons are not matched:** the recorded llama.cpp and HF comparisons from M2/M3 differ in measurement boundaries (e.g., isolated kernel loop vs full CLI, load time excluded/included), and are not a controlled benchmark for research claims. Any formal comparison needs its own protocol and matched settings.
- **No energy, cost, or carbon measurements:** memory/throughput are not the only commodity-hardware concerns; energy and wall-clock cost of adaptation are unmeasured.
- **No real multitasking/OS pressure:** the controller sees its own `MemoryLedger`, not arbitrary OS memory pressure from other apps; mzCache-style experiments would require controlled external pressure, not currently implemented.
- **Measurement environment:** runs may share a machine with background developer processes (editing/docs/literature searches) unless separately isolated; CPU frequency/thermal/variance are not exhaustively controlled. Future formal runs should log machine load and avoid concurrent work.
- **Artifact gaps:** no dedicated kernel-level KV timing baseline yet; per-run raw JSON not preserved in the initial M4 run; `git status`/dirty diff not captured in the JSON; hardware metadata fields incomplete; model files are large and not committed (hashes/revisions in manifest are the source of truth).

## 7. Research Process and Evidence Limitations

- **Abstract-level literature review:** the 2026-12-15 review verified titles/authors/dates/venues from arXiv and proceedings metadata, but most method details were read from abstracts, not full papers. Venue information is missing for some preprints and may change; citations must be re-verified against final published versions before submission.
- **Search coverage:** search was performed through a web search/fetch tool on 2026-12-15; it may miss non-English work, non-arXiv systems papers, very recent publications, workshop papers, or work not indexed by the tool. The review cannot establish priority/novelty by itself.
- **No independent review or replication:** all results and documents in this repository were produced by the project’s AI-assisted workflow and have not been independently replicated or peer reviewed. Human verification is required before any publication or external claim.
- **Hypotheses were written after pilot observations:** the first HYPOTHESES.md draft was written while the initial M4 evaluation was running; it is not a preregistration. Some threshold/budget changes were made after observing pilot failures (documented as amendments). Confirmatory studies must be run prospectively from the protocol.
- **AI-assisted content:** code, docs, benchmark orchestration, literature search, and BibTeX entries were generated with AI assistance (see AI_USAGE_DISCLOSURE.md). AI systems can hallucinate citations, analyses, or claims; no citation or numerical result should be trusted without human verification and reproduction.
- **No publication-ready paper yet:** this directory contains research plans and working documents, not a manuscript. Results are partial and negative results are included; no claims of successful publication-level findings are made.

## 8. Known Gaps We Must Close Before Strong Claims

1. Run repeated, isolated trials for throughput/quality/survival; report variance and all failures.
2. Add matched-byte comparisons and sensitivity calibration; implement alternative pressure signals and evaluate over-compression.
3. Archive every raw stdout/stderr/JSON per run and capture full environment metadata (git dirty state, CPU model/thermal/power, exact library versions).
4. Complete ARM64 NEON and Metal verification on physical Mac mini M4; do not use unmeasured platform claims.
5. Implement or explicitly mark unimplemented the `max_relative_ppl_delta` guardrail; clarify `allow_extreme_quant` semantics under Critical.
6. Extend quality evaluation beyond the tiny passage set and single needle; include tasks where aggressive compression is expected to fail and report per-task results.
7. Independently verify all BibTeX entries and conduct a full-text, systematic prior-art review before any novelty claim.
8. Obtain human review and independent reproduction before submission.

