# Experiment Protocol — Project Mnemosyne

> **Status:** Working protocol; version 0.1 (2026-12-15). Applies to all future Milestone 4+ experiments.
> **Companions:** [`BASELINES.md`](BASELINES.md), [`ABLATION_PLAN.md`](ABLATION_PLAN.md), [`RESULTS.md`](RESULTS.md), [`HYPOTHESES.md`](HYPOTHESES.md).

## 1. Principles

1. **Measure, do not assert.** No number enters `RESULTS.md`, `DEVLOG.md`, or any paper draft unless produced by an executed command on a recorded artifact. Failed runs and anomalies stay in the record.
2. **Separate exploratory from confirmatory.** Analyses rushed after observing data are exploratory and must be labeled as such. Confirmatory runs use the protocol and thresholds in this document, with amendments logged before analysis.
3. **Control the confounders.** Model hash, tokenizer, prompt token IDs, context length, sequence seed/temperature, attention mode, prefill chunk size, thread count, quantization flags, and memory budget must match across compared configurations unless the factor is the variable under study.
4. **Report both managed and physical memory.** `MemoryLedger` peak is the control variable; OS `PeakWorkingSetSize` (PSAPI on Windows, `resource.getrusage`/`ps` equivalents elsewhere) is the physical proxy. They are not interchangeable.
5. **Repetition and variance.** Performance measurements use warm-up plus repeated trials; report all trials and summary statistics (median, mean, standard deviation, min/max, p95 where meaningful). Quality measurements report per-unit (passage/task) values alongside aggregates.
6. **No p-hacking.** Primary endpoints and thresholds are specified before a confirmatory experiment. Post-hoc thresholds, comparisons, or exclusion of outliers must be disclosed with the reason.
7. **Reproducible artifacts.** Preserve raw JSON/log outputs, exact commands, software revisions, model SHA-256 hashes, hardware metadata, and timestamps.

## 2. Environment and Provenance Record

Every experiment record must include:
- UTC timestamp (and local timezone if helpful) at run start/end;
- host OS/version/architecture, CPU model, physical/logical cores, enabled ISA features, RAM size, GPU presence/availability;
- repository commit hash and `git status --porcelain` snapshot; if the working tree is dirty, archive the diff or a patch;
- `rustc --version`, `cargo --version`, Python version and package versions (NumPy, PyTorch, Transformers);
- model identifiers, downstream file paths, and SHA-256 checksums (or reference to `models.manifest.json` plus verification output);
- exact CLI command lines, benchmark script version/path, environment variables that affect threading/OS behavior.

### Current machine profiles

| Profile | Recorded hardware | Status |
| :--- | :--- | :--- |
| Work PC (Windows 11 x86-64) | Intel Core i5-14600K, 14C/20T, 15.77 GB RAM, detected `avx, avx2, fma, f16c, avx-vnni`; integrated Intel UHD 770 treated as CPU-only; active tier `x86_64-avx2-fma` | Used for all measurements through 2026-12-15 |
| Home Mac (macOS ARM64) | Apple Mac mini M4, 16 GB unified memory, NEON + Metal | Hardware measurements pending; do not claim any ARM64/Metal result until executed |

Toolchain record from DEVLOG and the current environment: Rust pinned by `rust-toolchain.toml` (1.100.1 at time of writing); Python reference environment pinned via `reference-python/requirements.lock.txt`. Re-verify and record actual versions at the start of each formal run.

### Models

Authoritative hashes and revisions: [`models.manifest.json`](../models.manifest.json), verified with:

```bash
python reference-python/mnemosyne_ref/verify_models_manifest.py --check
```

Models used in Milestone 4 evaluation:
- `models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf` (Qwen2.5-0.5B Q4_0; measured GGUF payload 422,782,464 B = 403.20 MiB; file 428,730,208 B); tokenizer directory `models/Qwen2.5-0.5B-Instruct` for PPL runs;
- `models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf` (measured payload 1,060,276,736 B = 1011.16 MiB; file 1,066,227,232 B);
- `models/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf` (split-shard Q4_0; measured payload 4,425,437,184 B = 4220.43 MiB; first shard file 3,983,228,352 B).

These are **Q4_0 weight-quantized GGUF** models; the qualifier “Q4_0” in result tables refers to weights, not KV cache precision. Do not compare them with F32/BF16-weight HuggingFace results without labeling the difference.

## 3. Metrics and Operational Definitions

| Metric | Definition | Primary use |
| :--- | :--- | :--- |
| Completion | Process exits 0 and produces requested tokens/output | Survival |
| Managed peak (`peak_tracked_bytes`) | Maximum `MemoryLedger` tracked bytes over the run | Budget compliance; capacity |
| Budget limit (`hard_limit_bytes`) | Configured `--budget-mb` × 1024² (check CLI conversion) | Control |
| Budget violation | `peak_tracked_bytes > hard_limit_bytes` | Fatal failure for H1 |
| Silent lossy | Any lossy KV precision or eviction used with `allow_lossy_kv=false` / `allow_eviction=false` respectively | Guardrail failure |
| KV bytes per logical token | Final cache tracked bytes divided by logical tokens (also reported by CLI JSON) | Iso-byte comparisons |
| TTFT / prefill tok/s | Time from prefill start to first generated token; prompt tokens divided by TTFT | Performance |
| Decode tok/s / TPOT | Generated tokens per second during decode; milliseconds per generated token | Performance |
| OS peak RSS / working set | Maximum OS-reported resident set (PSAPI `PeakWorkingSetSize` on Windows) | Physical memory proxy |
| Perplexity (PPL) | Exponential of mean negative log-likelihood on held-out tokens, with `--eval-prefix-len` and documented tokenizer/prompt | Quality |
| Logit divergence | Max absolute error, relative L2, cosine similarity, KL(ref || got) on dumped logits vs F32 reference with identical tokens | Quality |
| Needle pass | Exact retrieval of a designated passkey string in generated text (documented matching criterion) | Long-context retrieval |
| Greedy parity | Fraction of generated tokens matching a deterministic reference under temperature 0 and same seed (where applicable) | Correctness |
| Adaptation event | Controller log row: phase, rope position, pressure, utilization, action, KV bytes before/after, total bytes after | Explainability/overhead |

### Correctness tolerance principles

- SIMD/scalar parity tests use the tolerances documented in `tests/phase12_adaptive_memory.rs` and `docs/methodology.md`; passing those tests is a gate, not a research result.
- Cross-implementation comparisons against PyTorch/Transformers use the project’s documented tolerances and report actual observed errors, not just pass/fail.

## 4. Experimental Units, Baselines, and Controls

### Baselines
1. **Internal static baselines:** `F32` contiguous; `F16`, `BF16`, `Int8`, `Int8KInt4V`, `Pyramid(Int8, Int8KInt4V)`, `Pyramid(Int8, Int4)`, `Int4`, `Kivi2Bit` quantized caches; `SnapKV` where budgeted. These isolate mechanisms within Mnemosyne.
2. **Internal adaptive baselines:** adaptive lossless-only; adaptive lossy; adaptive with different watermarks/check intervals (future).
3. **External baselines:** Hugging Face Transformers CPU (`torch.bfloat16`/`fp32` as specified) for quality/generation parity and CPU performance; `llama.cpp` (recorded build tag) for engine throughput. External runs use matched prompts/threads where possible and must disclose boundary differences (e.g., isolated kernel loop vs full CLI). Do not compare numbers from different papers/hardware as if they were matched baselines.
4. **Static oracle baseline (future):** offline-selected configuration from the static grid for the known workload; distinguish from static F32 default.

### Controls held fixed unless being varied
- Model file (SHA-256) and tokenizer; prompt token IDs (not just text, where possible); context length; number of generated tokens; sampling settings (temperature 0 or fixed seed); stop-token policy;
- attention mode (`tiled` vs `standard`), prefill chunk size, thread count, quantization flags, memory budget;
- process isolation, idle machine, no concurrent CPU/memory-heavy jobs; record any unavoidable background load.

### Confound checklist
Background processes; CPU frequency/thermal throttling; allocator page-cache state; cold vs warm load; OS file cache; model load time boundaries; prefill vs decode sample boundaries; rounding of MiB vs MB; activation quantization interaction with KV errors; output length variance affecting decode time; tokenizer/template differences; public benchmark difficulty.

## 5. Statistical Reporting

- Report per-run raw values **and** summaries. For $n$ repeats, provide median, mean, sample standard deviation (if $n \ge 2$), min/max, and p95 where meaningful. With $n=1$, report the single value and explicitly label it non-inferential.
- For paired quality comparisons across passages/tasks, use paired differences (e.g., PPL variant minus PPL reference) and report each pair. If $n$ is large enough, use Wilcoxon signed-rank or paired bootstrap confidence intervals; do not apply normal-theory tests to $n \le 5$.
- When multiple configurations are compared, designate primary endpoints and apply multiple-comparison control (e.g., Holm–Bonferroni) to confirmatory family-wise claims; label other comparisons exploratory.
- Report effect sizes and uncertainty; avoid treating numerical differences without variance as real effects.
- Preserve outliers unless a pre-specified, justified rule excludes them; disclose any exclusion and rerun with the rule.
- Negative results are reported in RESULTS.md and LIMITATIONS.md with the same prominence as positive ones.

## 6. Experiment Catalog

### E1 — Kernel-level parity and SIMD performance
- **Purpose / hypotheses:** H4; verify scalar/SIMD parity; measure kernel time and effective bandwidth of quantized KV dot/axpy vs scalar/blocked tiers.
- **Status: MEASURED (2026-12-16); RE-MEASURED (2026-12-16, second pass) after four defects in the benchmark were found and fixed.** Parity tests exist (`simd_quantized_kv_dot_and_axpy_match_scalar_across_edge_lengths`). The dedicated KV-kernel timing benchmark is `crates/mnemosyne-cli/src/bin/mnemosyne_kv_bench.rs` (binary `mnemosyne-kv-bench`), driven by `benchmarks/run_m4_kv_kernel.py` (5 runs, host-load fraction recorded per run) and analysed by `research/analyze_kv_kernel.py`. It sweeps kernel tier x format x head_dim x KV length x **number of simulated heads** - the head count is what moves the measurement between the cache-resident and the DRAM-bound regime.
- **Four defects in the first version of the benchmark, found by reading the code against the production path and all fixed before the re-measurement.** (1) **The output accumulator was wrong.** The attention output for a head is a **single** `head_dim` vector, but the benchmark wrote each token's axpy into its own slice of an `n`-element output buffer. That added **8 bytes of DRAM traffic per element** (a 4-byte read and a 4-byte write) that the real workload does not have, and it **artificially capped the achievable speedup** at `16 / (2 + 8) = 1.60x` for Int8 and `16 / (1 + 8) = 1.78x` for Int4 - which is the same order as the speedups the first version measured. (2) **The F16 packing was not IEEE-754.** It used a fixed-point `(v * 1024.0) as i16 as u16`, which the F16C instruction reinterpreted as a half, feeding the kernel subnormals and NaNs. (3) **The Int4 packing used the wrong encoding.** It used the two's-complement mask `q & 0x0f`, while the production encoder in `crates/mnemosyne-nn/src/kv/quantized.rs` stores `q + 8` (offset binary); the benchmark data was therefore decoded wrongly by the kernel. (4) **The Key and Value caches shared one buffer**, halving the working set and making the measurement more cache-friendly than production.
- **A fifth correction is to the byte accounting, and it works against the project's own conclusion.** The production cache stores a per-token per-head `f32` quantization scale; the first version ignored it. The corrected accounting **includes** it (4 bytes per head-token, i.e. 0.031 B/element at `head_dim = 128`), so the advertised saving for the quantized formats is slightly smaller than the payload alone would suggest.
- **A correction to the interpretation of "break-even".** The first version wrote that "break-even needs 4x for Int8, 8x for Int4". That is wrong: **break-even is 1.0x** - any per-element speedup over F32 is a win, because the compressed format also moves fewer bytes. The 4x and 8x figures are the **theoretical DRAM-bound saturation ceilings** (a 4x and an 8x byte reduction), which are *not* break-even points. The corrected reading of the re-measurement is in `research/RESULTS.md` §4.5.
- **Procedure (planned):** Build a benchmark harness over lengths 0,1,3,7,8,15,16,31,32,63,64,128 and realistic head dims (64, 128), tiers scalar/blocked/AVX2+FMA+F16C/NEON, warm-up + repeated trials, report median/p95 and bytes/s. Confirm scalar reference equality within tolerance first.
- **Metrics:** time, GFLOP/s-style operation counts with exact definitions, effective GB/s, parity max error.
- **Falsification:** SIMD parity failure, or compressed kernel time not better than scalar/F32 at relevant sizes.

### E2 — End-to-end KV precision throughput sweep
- **Purpose / hypotheses:** H4, RQ5; quantify memory/throughput trade-off across precisions and context lengths.
- **Script:** `benchmarks/run_m4_adaptive_eval.py` (Exp 1).
- **Command (Windows):**
  ```powershell
  $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
  cargo build --release -p mnemosyne-cli --bin mnemosyne --bin mnemosyne-bench
  python -u benchmarks/run_m4_adaptive_eval.py
  ```
- **Settings:** Qwen2.5-1.5B-Q4_0; `p_len` 2048/4096; `n_gen=16`; threads 14; tiled attention; chunk 256; variants F32 contiguous, F16/BF16/Int8/Int8KInt4V/Int4 quantized uniform, Pyramid(Int8, Int8KInt4V); reps 2 (ctx=2048, warm-up 1) and 1 (ctx=4096, no warm-up). The low repetition counts at 4096 are a known limitation; future confirmatory runs must add repetitions.
- **Metrics:** prefill tok/s, decode tok/s, TTFT, TPOT, KV bytes/token, tracked peak, OS peak RSS, exact command/commit.
- **Output:** `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json` (versioned; do not overwrite without preserving old file).

### E3 — Quality evaluation: PPL, logit divergence, needle retrieval
- **Purpose / hypotheses:** H2, H3, H4; measure quality cost across precisions/schedules and retrieval failure modes.
- **Script:** same script, Exp 2A (Qwen2.5-0.5B-Q4_0, 3 passages, prefix-length 128, variants F32/F16/Int8/Int8KInt4V/Pyramid Int8-Int8KInt4V/Pyramid Int8-Int4/Int4/Kivi2Bit) and Exp 2B (Qwen2.5-1.5B-Q4_0 needle at ctx~512 and 1024, depths 0.15/0.50/0.85 for a subset).
- **Metrics:** PPL, ΔPPL, max-abs error, rel-L2, cosine, KL(ref||got), needle pass/fail, kv_stats, RSS, exact generated text.
- **Notes:** Passages are short and the needle test is a single task; results are scoped accordingly. Logit divergence uses F32 contiguous reference for the same tokens.

### E4 — Iso-byte precision grid and layer sensitivity
- **Purpose / hypotheses:** H2, H5, H6; find whether mixed/pyramid schedules beat uniform at equal bytes and whether fixed edge protection generalizes.
- **Status:** Planned; requires (a) computing actual bytes per token for each schedule, (b) choosing ceilings so compared schedules are byte-matched (±2%), (c) running per-layer sensitivity sweeps or training-free probes.
- **Procedure:** evaluate all precision/schedule variants on ≥3 passages and ≥2 model sizes; measure managed KV bytes per token and final runtime; compare primary metric (PPL and KL) paired across passages; calculate layer sensitivity by forcing individual layers to a lower precision and measuring output shift/PPL; report rank correlations across tasks/models.
- **Falsification:** see H2/H5/H6.

### E5 — Hard-budget survival and guardrail integrity
- **Purpose / hypotheses:** H1, RQ1; check completion, compliance, and explicit refusal/silence behavior.
- **Script / commands:** Exp 3 of `benchmarks/run_m4_adaptive_eval.py`; scenarios (amended 2026-12-15):
  - `0.5B_ctx4096_432mb`: Qwen2.5-0.5B Q4_0, p_len=4096, n_gen=16, budget 432 MiB;
  - `1.5B_ctx4096_1056mb`: Qwen2.5-1.5B Q4_0, p_len=4096, n_gen=16, budget 1056 MiB;
  - `7B_ctx1024_4288mb`: Qwen2.5-7B Q4_0, p_len=1024, n_gen=8, budget 4288 MiB.
- **Modes per scenario:** `static_f32` (no adaptive); `adaptive_lossless_only` (`--adaptive` only); `adaptive_lossy` (`--adaptive --allow-lossy-kv`); optionally future `--allow-eviction`, `--allow-extreme-quant`.
- **Expected classification (H1):** static F32 and lossless-only reject with explicit `MemoryBudgetExceeded`; adaptive lossy succeeds with `budget_compliant=true` and no silent lossy in lossless runs.
- **Current limitations:** one repetition per configuration in the initial run; future confirmatory work should use ≥3 runs where runtime permits, record process state, and also report cases where the controller over-compresses (final precision more aggressive than needed).

### E6 — Online transcoding/adaptation vs static oracle
- **Purpose / hypotheses:** H3, H8, RQ3; quantify event overhead and over-compression.
- **Status:** **Implemented and executed** (2026-12-15). Script `benchmarks/run_m4_static_oracle.py`; artifact `benchmarks/baselines/m4_static_oracle_windows_x86_64.json`; analysis `research/analyze_static_oracle.py`.
- **Procedure:** for each model/context/budget, run static configurations from the grid; choose oracle by quality under ceiling; run adaptive; compare completion, peak, quality, TTFT, decode tok/s, total runtime, number/type of events, final precision.
- **Static grid:** `f32` (contiguous), `f16`, `int8`, `int8k4v` (uniform), `pyramid_int8_4v`, `int4`, `kivi2` — each run **without** `--adaptive`, at the scenario's hard ceiling, 1 repetition, warm-up 0.
- **Amendment (logged before the grid was re-run, 2026-12-15) — prefill chunk sweep.** The first execution of the grid used a **fixed prefill chunk of 256** and every configuration failed on the *activation* budget, not on the KV budget. The adaptive controller survives those same scenarios precisely because it *shrinks the prefill chunk* under pressure (128 -> 64 -> 32). Comparing the adaptive controller against a static plan that was denied the only mitigation it used would rig the comparison against the static side, so the grid now sweeps the prefill chunk (`256, 128, 64, 32`) for every configuration and keeps **the largest chunk at which it completes** — a larger chunk is the faster setting, so this is the conservative choice for the static baseline. Every attempt, successful or not, is retained in the artifact.
- **Amendment (logged before the probe was run, 2026-12-15) — minimum-viable-budget probe.** The pass/fail grid cannot answer RQ3 when *every* static configuration fails: it cannot distinguish "the adaptive controller won because of its policy" from "the two code paths allocate differently". A **minimum-viable-budget probe** was therefore added (`benchmarks/run_m4_budget_probe.py`): for each scenario, each static configuration, and the adaptive controller, the **smallest memory ceiling at which the run survives** is found by scanning a geometric ladder of budgets around the target budget (upward for a configuration that failed at the target, downward for one that survived). The RQ3 comparison is then

  ```
  adaptive_floor  vs  min over static configurations of static_floor
  ```

  where a *lower* adaptive floor means the closed-loop controller buys survival that no static plan can buy at the same budget. This is a **decision** comparison; throughput is recorded but never used to decide the winner.
- **Oracle definitions (fixed before the runs):** the *quality oracle* is the surviving static configuration with the lowest measured mean KL from the Exp 2A suite; the *memory oracle* is the surviving configuration with the smallest tracked peak. Both are reported, and the **quality axis and the retrieval axis are reported separately** because the Exp 2B measurement shows they do not agree (Section 2.7 of `RESULTS.md`).
- **Comparison rule:** an adaptive mode *beats* the oracle when its final rung has a strictly lower measured mean KL; *matches* when it is equal; and is *below* the oracle when a static plan would have produced a better model at the same ceiling. Only the **policy outcomes** (which rung is selected, and whether the run completes) are compared against the oracle; **throughput is not used for the oracle comparison**, because Section 4.1 of `RESULTS.md` shows the throughput ordering is not resolvable at this sample size.
- **Falsification:** see H8.

### E7 — Cross-platform verification (macOS ARM64 / Metal / Linux)
- **Purpose / hypotheses:** RQ5, H4; portability and hardware-specific performance.
- **Status:** **Blocked/Pending** physical Apple Silicon hardware. Do not mark complete until executed on the Mac mini M4.
- **Procedure:** run the full Rust verification suite, NEON parity tests and benchmarks, `cargo check -p mnemosyne-metal --features metal` and on-device Metal kernel parity/real-model inference; record macOS version, chip, unified memory, and GPU details; compare with `llama.cpp` Metal and MLX-LM using matched prompts/threads where possible.

### E8 — Pressure-signal and over-compression ablation
- **Purpose / hypotheses:** H7, RQ6; compare total-utilization watermarks against headroom-relative/rate-based control.
- **Status:** Planned; requires implementation of alternative pressure metrics and guardrail instrumentation.
- **Procedure:** same survival scenarios/context lengths; compare watermarks (e.g., defaults vs shifted thresholds), cooldown lengths, check intervals; measure final precision, number of events, attained quality (PPL/KL/needle), peak bytes, completion. Record over-compression by comparing controller’s precision to the highest-precision schedule that would have fit the realized workload.

### E9 — Joint precision–eviction allocation
- **Purpose / hypotheses:** H9, RQ7; combine SnapKV retention and KV precision under one budget.
- **Status:** Not implemented; future work. No results exist.

### E10 — Measurement/meta-analysis
- **Purpose / hypotheses:** H10, RQ8; compare metrics and reporting statistics.
- **Status:** Planned; uses archived raw files and future repeated runs. Compare method rankings under managed peak vs OS RSS, single-run vs median/p95, and average vs worst-case.

## 7. Data Retention and Artifact Layout

Raw outputs must be retained, not just summary tables:
- Versioned baseline JSON files under `benchmarks/baselines/` (existing `m3_*`, `m4_*` and future names with date/hardware suffixes). Do not overwrite an existing recorded baseline; add a new version or preserve the previous copy first.
- Console logs and stderr from each benchmark invocation (UTF-8) alongside the JSON; if a log is large, archive compressed and record its checksum.
- Any analysis scripts that transform raw JSON into tables must be committed and deterministic; derived values in docs must cite the raw path and analysis script.
- Model hashes: `models.manifest.json` plus `verify_models_manifest.py --check` output; model files themselves are not committed (too large) but their exact paths/hashes are recorded.
- Environment snapshot: git commit/status, rustc/cargo/Python/package versions, OS/CPU/RAM, and timestamp in each experiment record or accompanying manifest. The M4 script currently records git commit, rustc version, OS, architecture, and Python version; hardware details are additionally recorded in DEVLOG. Extending the script to capture `git status`/diff and full hardware metadata is a planned improvement.
- **Known gap in initial M4 run:** per-run raw stdout JSON for Exp 1–3 is not archived separately; the aggregated JSON plus the console log are retained. Future versions of the harness should archive every run’s raw output and failure stderr. This limitation is disclosed rather than hidden.

## 8. Protocol Amendments and Deviations Log

| Date (local) | Amendment/deviation | Reason | Where recorded |
| :--- | :--- | :--- | :--- |
| 2026-12-15 | Survival budgets changed from 1024 MiB to 1056 MiB (1.5B) and from 4420 MiB to 4288 MiB (7B) | Actual Q4_0 payloads (1011.16 MiB and 4220.43 MiB) made the original ceilings infeasible even with minimal KV. The original settings were based on underestimated weight sizes in script comments. | `benchmarks/run_m4_adaptive_eval.py` comments; DEVLOG Session 10; RESULTS.md |
| 2026-12-15 | KIVI transcode unit test changed from 6 tokens/residual 4 to 64 tokens/residual 32; mixed-precision logit-bound test thresholds calibrated | Observed that KIVI fixed residual/metadata overhead makes it larger than Int8 at tiny lengths (896 B vs 480 B), and synthetic random-weight logit error was V-dominated (mixed=0.0905, Int4=0.0884, threshold originally 0.02). Test corrected with comments and added exact representation test. | `tests/phase12_adaptive_memory.rs`; `crates/mnemosyne-nn/src/kv/quantized.rs`; DEVLOG Session 10 |
| 2026-12-15 | Research hypotheses written while the initial M4 evaluation was running, before full result inspection | This is a retrospective first draft of the research program, not prospective preregistration. Confirmatory studies must be registered from this protocol going forward. | This file; HYPOTHESES.md header |
| 2026-12-15 | M4 results generated at commit `ac913ef` with a test/benchmark script that was committed afterward | The script and docs were still uncommitted while the long-running evaluation started. The exact script content is preserved in git history; results JSON records HEAD `ac913ef`. | RESULTS.md; DEVLOG Session 10 |

| 2026-12-15 | Ablation **A15** (quality-constraint enforcement) implemented against an **offline per-model calibration** instead of the *online/low-cost proxy* specified in the original design | The measurements showed that logit-fidelity proxies do **not** predict retrieval success: on `Qwen2.5-1.5B-Q4_0` both 2-bit rungs fail every needle probe (0/4, 0/3) while differing 2.3x in mean KL. A perplexity proxy would have accepted both. The guardrail therefore consumes measured per-model numbers, compares against the **worst** measured passage (the per-passage spread is 5.3x for uniform `int4`), and treats an unmeasured precision as not permitted. | `research/ABLATION_PLAN.md` A15; `research/RESULTS.md` §2.8; ADR-0017 decision 6; `research/kv_quality_calibration.json` |
| 2026-12-15 | The KV ladder-ordering ablation was renumbered **A16**; the plan's pre-existing A14 (joint precision+eviction) keeps its ID | A numbering collision: the quality-ordered ladder was provisionally called A14 in the session notes while the plan already reserved A14 for a different, unimplemented experiment. | `research/ABLATION_PLAN.md` matrix and §3; DEVLOG §4.5; RESULTS.md §2.6 |
| 2026-12-15 | Exp 3 gained an `adaptive_lossy_quality_guard` row, and that row is allowed to **fail** and be recorded rather than raising | A guardrail refusal legitimately surfaces as a run failure (the controller stops compressing and the next allocation does not fit). The harness must record that failure as a measured outcome instead of aborting the sweep. | `benchmarks/run_m4_adaptive_eval.py`; RESULTS.md §2.9 |
| 2026-12-15 | Full-baseline artifact re-generated after the A15 row was added; the previous full baseline preserved as `m4_adaptive_memory_run2_windows_x86_64.json` | The A15 row must live in the same artifact as the rest of the protocol so the baseline is one coherent execution. Prior baselines are retained, never overwritten. | `benchmarks/baselines/`; RESULTS.md §1.0 |

| 2026-12-15 | **Exp 1 protocol upgraded to the A11 target**: repetitions raised from 2 (ctx 2048) / 1 (ctx 4096) to **5 for both contexts**, warm-up fixed at 1, and generated tokens per repetition raised from **16 to 64** | The earlier data showed a 3.6-47% ctx-2048 decode spread across four executions of an identical protocol, and a 16-token decode window is itself a large measurement-noise source. Longer decode windows and more repetitions are required before any throughput difference is interpretable. The bench binary now also emits the raw per-repetition samples (`pp_tok_s_samples`, `tg_tok_s_samples`) so that intervals can be computed. | `benchmarks/run_m4_adaptive_eval.py` (`EXP1_REPS`, `EXP1_N_GEN`); `crates/mnemosyne-cli/src/bin/mnemosyne_bench.rs`; `research/analyze_exp1_significance.py`; RESULTS.md §4 |
| 2026-12-15 | **Host-load control added to every Exp 1 measurement window** | The discarded pilot (Section 3.6 of RESULTS.md) showed that host load alone moved prefill throughput by up to 50%, and every prior throughput claim in this repository was made without recording host state. The system-wide CPU busy fraction is now sampled over each measurement window (`benchmarks/host_load.py`, `kernel32.GetSystemTimes` on Windows) and recorded per row as `host_busy_fraction`. It is a **control, not a correction**: it is never used to adjust a measured value. | `benchmarks/host_load.py`; `benchmarks/run_m4_adaptive_eval.py`; the `host_load_summary` field of the results JSON |
| 2026-12-15 | **New experiment: static-oracle grid (E6 / H8 / A12)** | The central thesis question — does closed-loop adaptive control earn its complexity, or would a well-chosen static plan do at least as well? — had no measurement. A separate script runs every static KV configuration at every survival budget and records completion and peak bytes, so the adaptive controller's outcome can be scored against the best static plan that fits. | `benchmarks/run_m4_static_oracle.py`; `benchmarks/baselines/m4_static_oracle_windows_x86_64.json` |

| 2026-12-16 | **New experiment: phase-separated stage profile (E1 / E5 mechanism test).** `benchmarks/run_m4_roofline_profile.py` runs the bench with `--profile` for seven KV precisions at ctx 2048 and 4096 and records the per-operator timings of the prefill phase and the decode phase separately. | The Exp 1 result (§4.3) was an *interpretation* whose decisive test was named but not run. The stage decomposition tests the mechanism directly and, for the first time, makes a **prediction** (of the end-to-end decode throughput change) from a *different* measurement than the one being predicted. | `benchmarks/run_m4_roofline_profile.py`; `benchmarks/baselines/m4_roofline_profile_windows_x86_64.json`; `research/analyze_roofline_profile.py`; RESULTS.md §4.4 |
| 2026-12-16 | **New code path `KvPrecisionSchedule::Single { layer, precision }` and `KvPrecisionSchedule::LayerList { list, len }`.** These override the KV precision of one named layer, or of a named subset of layers, leaving every other layer at the base precision. | RQ4/H6/E4/A3 asked whether the fixed edge-protection schedule is justified, and nothing could answer it without the ability to perturb a single layer. `MAX_TRACKED_LAYERS = 64` keeps the schedule enum `Copy`. Two new unit tests (Phase 12 suite: 15 -> 17). | `crates/mnemosyne-nn/src/kv/mod.rs`; `tests/phase12_adaptive_memory.rs`; RESULTS.md §3.6 |
| 2026-12-16 | **New experiments: per-layer sensitivity sweep, byte-matched protection test, ranking-based schedule comparison, and an actionable follow-up.** Four new scripts (`run_m4_layer_sensitivity.py`, `run_m4_layer_confirm.py`, `run_m4_measured_schedule.py`, `run_m4_layer_actionable.py`), each parameterised by model size. | These are the measurements RQ4 and H6 required, and they are the first experiments in this project designed around **paired** statistics with a deliberately chosen control arm (the *inverted* ranking, and the *last layer* instead of the *first*), so that a positive result cannot be confused with noise. | `benchmarks/run_m4_layer_*.py`; `benchmarks/run_m4_measured_schedule.py`; `benchmarks/baselines/m4_layer_*.json`; `benchmarks/baselines/m4_measured_schedule_rank_*.json`; `research/analyze_layer_sensitivity.py`; `research/analyze_measured_schedule.py`; `research/analyze_layer_actionable.py`; RESULTS.md §3.6 |
| 2026-12-16 | **Statistical convention changed for passage-paired comparisons: the geometric mean of the per-passage ratios (mean log-ratio) plus a sign test, replacing the arithmetic mean of the per-passage values.** The arithmetic mean is retained and reported alongside, but is no longer the deciding statistic. | The actionable follow-up (§3.6.7) was first read with the arithmetic mean, which reported "the L0 upgrade is 17.7% better" because the three passages differ in divergence magnitude by up to 7x and the mean was dominated by the largest one. The paired statistic overturned that: the L0 upgrade is **neutral** (+5.9% / -1.1%) while the last-layer upgrade is **consistently worse** (+13.9% / +10.2%). The same re-check was then applied backwards to the §3.5 iso-byte claims, which **survive** it with unanimous sign tests (3/3 and 0/3). | `research/analyze_isobyte_paired.py`; `research/analyze_layer_actionable.py`; `research/analyze_measured_schedule.py`; RESULTS.md §3.5.6, §3.6.5, §3.6.7-3.6.8; `research/AI_USAGE_DISCLOSURE.md` Session 11 |
| 2026-12-16 | **The 7B scenario was un-skipped in the static-oracle grid and the minimum-viable-budget probe.** The scripts pointed at a single-file GGUF name; the 7B model is distributed as two shards. | The whole 7B scenario had been **silently skipped** in the first execution, so the RQ3/H8 verdict rested on two model sizes. The loader now resolves shard 2 from the same directory. The 7B scenario turned out **not to be discriminating** (six of seven static configurations survive at 4288 MiB), which is itself recorded. | `benchmarks/run_m4_static_oracle.py`; `benchmarks/run_m4_budget_probe.py`; `benchmarks/baselines/m4_static_oracle_windows_x86_64.json`; `benchmarks/baselines/m4_budget_probe_windows_x86_64.json`; RESULTS.md §2.11.1-2.11.5 |
| 2026-12-16 | **Three benchmark scripts no longer abort when `rustc` is absent from `PATH`.** A `_tool_version` helper records `"unknown (tool not found on PATH)"` instead of raising. | The scripts called `subprocess.check_output(["rustc", "--version"])` unconditionally, and `rustc` lives in `%USERPROFILE%\.cargo\bin`, which is not on the default PowerShell PATH. A missing tool aborted the **whole measurement run** after the measurements had been taken. | `benchmarks/run_m4_layer_sensitivity.py`; `benchmarks/run_m4_budget_probe.py`; `benchmarks/run_m4_roofline_profile.py` |
| 2026-12-16 | **New experiment: needle-retrieval suite on a third model (`Qwen2.5-3B-Q4_0`), using the *identical* protocol.** `benchmarks/run_m4_needle_3b.py` imports `run_needle_variant` from `benchmarks/run_m4_adaptive_eval.py` and swaps only the model path, so the prompt construction, context length, depth fractions, variant list and pass criterion are byte-identical to the 1.5B run. | The retrieval axis existed on one model size only, so a project conclusion about 2-bit KV and retrieval rested on a single model. The 3B already contributed a *quality* axis to the iso-byte grid but no retrieval axis, and adding it cost one script because the protocol was factored into an importable function. | `benchmarks/run_m4_needle_3b.py`; `benchmarks/baselines/m4_needle_3b_windows_x86_64.json`; `research/kv_quality_calibration_3b.json`; RESULTS.md §3.5.7 |
| 2026-12-16 | **A second, model-scoped quality-calibration file** (`research/kv_quality_calibration_3b.json`) was derived, and the 1.5B file was amended to cross-reference it. | The 3B needle run showed `kivi2` **passing 3/3** where it failed 0/4 on the 1.5B, so the earlier project statement *"2-bit KV is not retrieval-safe on small GQA models"* was **false as stated**. A guardrail calibration is model-specific by construction; reusing one across model sizes would both admit an unsafe 2-bit rung and refuse a safe one. | `research/kv_quality_calibration_3b.json`; `research/kv_quality_calibration.json`; RESULTS.md §3.5.7; LIMITATIONS.md |
| 2026-12-16 | **Third model family added to the per-layer experiments: `SmolLM2-360M-Instruct`** (Llama architecture, 32 layers, 5 KV heads, loaded from safetensors in bfloat16 rather than a Q4_0 GGUF). The scripts `run_m4_layer_confirm.py` and `run_m4_layer_sensitivity.py` were parameterised by `--model-size`, and the tokenizer directory was made model-dependent. | The literature check found a **contradicting** result for phi-1.5 - a same-size-class model - so a claim resting on Qwen alone would be weak. A non-Qwen family is the only way to separate a model-family effect from a Qwen effect. | `benchmarks/run_m4_layer_confirm.py`; `benchmarks/run_m4_layer_sensitivity.py`; `benchmarks/baselines/m4_layer_confirm_smollm2-360m_windows_x86_64.json`; `benchmarks/baselines/m4_layer_sensitivity_smollm2_360m_windows_x86_64.json`; RESULTS.md §3.6.13 |
| 2026-12-16 | **New diagnostic: the `kv-stats` CLI subcommand**, reporting the per-layer KV quantization scale and outlier factor. `QuantizedLayerKvCache::kv_range()` and `::kv_outlier_factor()` were added in `crates/mnemosyne-nn/src/kv/quantized.rs`, with the `LayerKvRange` record in `crates/mnemosyne-nn/src/kv/range.rs` and `ManagedKvCache::layer_kv_ranges()` in `crates/mnemosyne-nn/src/kv/mod.rs`. **The outlier factor is computed from the dequantized values and therefore stores nothing.** | The per-layer sensitivity finding was *not actionable* because identifying the sensitive layer appeared to require a per-model evaluation sweep costing more than the schedule saves. The quantization scale is exactly `max_abs / qmax`, so it reads the layer dynamic range out of **one forward pass with no labels**. Computing the outlier factor from the dequantized values rather than storing it keeps the **cache memory accounting unchanged**, which the byte-matched comparisons in §3.5 and §3.6 depend on. | `crates/mnemosyne-nn/src/kv/quantized.rs`; `crates/mnemosyne-nn/src/kv/range.rs`; `crates/mnemosyne-nn/src/kv/mod.rs`; `crates/mnemosyne-cli/src/main.rs`; `benchmarks/run_m4_kv_range.py`; RESULTS.md §3.6.15 |
| 2026-12-16 | **The full per-layer sensitivity sweep was extended to the 1.5B (28 layers) and SmolLM2 (32 layers)**, and the predictor was evaluated over those **full** profiles rather than over the six-layer confirmation subsets. | The confirmation subsets were chosen *before* the models were run (layers 0, 1, 2, the last, and two mid-depth controls) and on SmolLM2 that choice **excluded the actually most sensitive layer (13, 50.58x)**. A conclusion drawn from a pre-chosen subset is not evidence of generality, so the predictor must be tested against a complete profile. | `benchmarks/run_m4_layer_sensitivity.py`; `benchmarks/baselines/m4_layer_sensitivity_1.5b_windows_x86_64.json`; `benchmarks/baselines/m4_layer_sensitivity_smollm2_360m_windows_x86_64.json`; `research/analyze_layer_predictor.py`; RESULTS.md §3.6.15-3.6.17 |
| 2026-12-16 | **The consistency verifier was extended with two checks: artifact *existence* (every artifact path quoted in RESULTS.md must exist on disk) and artifact *adoption* (every raw artifact under `benchmarks/baselines/` must be mentioned in RESULTS.md or DEVLOG.md).** | A number can be written up against an artifact that was never produced, and a measurement can be taken but never reported - both are the failure modes the research-integrity rules forbid, and neither was detectable by eye. The new checks immediately found **11 measured-but-unreported artifacts**. | `research/verify_results_consistency.py`; DEVLOG §4.21 |

| 2026-12-16 | **New experiment: long-window perplexity re-measurement (E7).** `benchmarks/run_m4_longwindow_metric.py` re-runs the §3.6.18 schedule arms at ctx 1024 on three real long documents from the repository, truncating each to 3,686 characters so the evaluation window is 144-429 tokens. The byte budgets are verified from the artifacts rather than assumed. | §3.6.18 reported a *systematic disagreement* between logit divergence and perplexity. The candidate explanation was that the perplexity had been measured over too short a window: the per-layer passages are 80 tokens long and `--eval-prefix-len 128` is clamped to `prompt_ids.len() - 2`, so the engine evaluated **one** step. **The `eval_steps` field was not recorded in the artifacts, so the window size was invisible.** | `benchmarks/run_m4_longwindow_metric.py`; `benchmarks/baselines/m4_longwindow_metric_*.json`; `research/analyze_longwindow_metric.py`; RESULTS.md §3.6.19 |
| 2026-12-16 | **`eval_steps` is now recorded in every benchmark artifact.** `run_passage` in `run_m4_layer_sensitivity.py`, `run_m4_layer_confirm.py` and `run_m4_predicted_schedule.py` return and store the number of tokens the perplexity was averaged over. | A quality metric is only as meaningful as its evaluation window, and a window size that is not recorded is a window size that will not be checked. Two scientific conclusions had to be retracted because of it (§3.6.18, §3.6.12). | `benchmarks/run_m4_layer_sensitivity.py`; `benchmarks/run_m4_layer_confirm.py`; `benchmarks/run_m4_predicted_schedule.py`; RESULTS.md §3.6.19 |

| 2026-12-16 | **Fourth model family added to the per-layer and predictor experiments: `Qwen2.5-7B-Q4_0`** (28 layers, GQA 7x, head_dim 128, two GGUF shards, embedded tokenizer, no `--tokenizer-dir`). The scripts `run_m4_layer_sensitivity.py`, `run_m4_kv_range.py`, `run_m4_predicted_schedule.py` and `run_m4_longwindow_metric.py` were parameterised for it. | The predictor and the per-layer sensitivity measurement were established on models of 0.36B-1.5B parameters. **Scale is the obvious remaining objection**, and the corpus contains a 7B. The 7B also turned out to **falsify a claim this project was making** about the last layer, which is exactly the kind of thing a larger model is for. | `benchmarks/run_m4_layer_sensitivity.py`; `benchmarks/baselines/m4_layer_sensitivity_7b_windows_x86_64.json`; `benchmarks/baselines/m4_kv_range_7b_windows_x86_64.json`; `benchmarks/baselines/m4_predicted_schedule_7b_windows_x86_64.json`; `benchmarks/baselines/m4_longwindow_metric_7b_windows_x86_64.json`; RESULTS.md §3.6.20-3.6.22 |

| 2026-12-16 | **Citation-verification standard raised to full-text, and applied to the project's own novelty claims.** The §3.7 literature check read abstracts. From this amendment, **any citation used to support or bound a novelty claim must be verified against the primary text**, and the procedure is: download the PDF, extract it with `pypdf`, locate the quoted string programmatically, and record the PDF page number. **Abstract-level reading is no longer sufficient** for a novelty claim, because a full-text re-check of KVTuner found that the project's own 7B observation had already been published (§3.8). The re-check also corrected a misreading of a table in RateQuant. All arXiv identifiers added or referenced were re-verified against `arxiv.org/abs/<id>` and the resolved title checked; two identifiers previously in use were wrong (Ada-KV is `2407.11550`, MiniCache is `2405.14366`) and MiniCache was missing from the bibliography entirely. | A novelty claim about a *layer-level* finding cannot be supported by an abstract. The project had already invested in a prior-art check and treated it as sufficient; the full-text pass found a published statement of the project's own headline 7B observation, which would have been a **retraction after submission**. The standard is recorded so that the failure mode is prevented rather than merely patched. | `research/LITERATURE_REVIEW.md` §3.8; `research/references.bib` (41 entries, all identifiers re-verified); `research/NOVELTY_ANALYSIS.md` §4 C3b; `research/RESULTS.md` §3.6.20 |
## 9. Reproducibility Checklist (copy per formal run)

- [ ] `git rev-parse HEAD`, `git status --porcelain` captured (and diff archived if dirty)
- [ ] rustc/cargo/Python/package versions captured
- [ ] host OS/CPU/RAM/GPU details and available ISA features captured
- [ ] model paths and SHA-256 verification recorded
- [ ] exact commands and environment variables recorded
- [ ] warm-up and repeat counts recorded; all raw outputs and failures retained
- [ ] baseline/control configuration matches protocol or deviation logged
- [ ] raw JSON/log files versioned and not overwritten
- [ ] summary tables generated by committed script from raw files
- [ ] `python research/verify_results_consistency.py` passes (tables, quoted numbers and provenance in `RESULTS.md` match the artifact)
- [ ] negative results and anomalies recorded in RESULTS.md and LIMITATIONS.md

