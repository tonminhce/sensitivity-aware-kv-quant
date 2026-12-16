# Baselines — Project Mnemosyne

> **Status:** Baseline registry, version 0.1 (2026-12-15). All internal numbers below refer to executed runs recorded in this repository; published-method numbers are context only and are not treated as matched baselines.
> **Companions:** [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md), [`RESULTS.md`](RESULTS.md), [`references.bib`](references.bib).

## 1. Baseline Policy

1. **Internal baselines are configs we can run today** on our models/hardware with raw files in the repository. They are the primary comparison set for hypotheses about Mnemosyne.
2. **Published-method numbers are not our measurements.** They come from different hardware, models, prompt distributions, and measurement methods. They motivate research questions but must not be tabulated as if we had reproduced them. To compare against a published method, either reproduce it under our protocol or clearly label the comparison as cross-paper context.
3. **Every result table must name** the JSON/raw source, commit, model hash, thread count, attention/prefill settings, and budget. If a comparison changes more than one factor, it is descriptive, not causal.
4. **A baseline is chosen for its role:** static F32 is the correctness/default reference; static compressed configs isolate precision effects; provided reference engines (llama.cpp, HF Transformers) test external competitiveness; adaptive/lossless and static oracle answer budget-control questions.

## 2. Models and Environment Baselines

Authoritative model metadata: [`models.manifest.json`](../models.manifest.json) (revision + SHA-256 per file). Verification command:

```bash
python reference-python/mnemosyne_ref/verify_models_manifest.py --check
```

| Role | Model | Download revision (manifest) | Primary file SHA-256 | Measured payload (MiB) |
| :--- | :--- | :--- | :--- | :--- |
| Tiny parity/survival | Qwen2.5-0.5B-Instruct (HF safetensors) | `7ae557604adf67be50417f59c2c2f167def9a775` | `model.safetensors`: `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` | 942.32 MiB (file 988,097,824 B) |
| M4 small | Qwen2.5-0.5B-Instruct-GGUF Q4_0 | `9217f5db79a29953eb74d5343926648285ec7e67` | `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed` (file 428,730,208 B) | 403.20 MiB (payload 422,782,464 B) |
| M4 medium | Qwen2.5-1.5B-Instruct-GGUF Q4_0 | `91cad51170dc346986eccefdc2dd33a9da36ead9` | `dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb` (file 1,066,227,232 B) | 1011.16 MiB (payload 1,060,276,736 B) |
| M4 large | Qwen2.5-7B-Instruct-GGUF Q4_0 (2 shards) | `bb5d59e06d9551d752d08b292a50eb208b07ab1f` | shard 1: `09cda9ec3aff8b5d3a760ddd16d26351e2dbf01f5c4ad4d05e18ac666708a6a2` (3,983,228,352 B); shard 2: `db92b5c30da42fbfa33af1c501f4be6fcba1c85348d879d794b475154c0fe564` (448,162,496 B) | 4220.43 MiB (payload 4,425,437,184 B) |
| Earlier M2/M3 | SmolLM2-135M/360M, Qwen2.5-0.5B/1.5B/3B/7B Q4_0/Q8_0 | see manifest | see manifest | see manifest/benchmarks |

Payload sizes were observed via `mnemosyne inspect-model` and/or file sizes; hashes/revisions come from the manifest. The M4 evaluation uses Q4_0 **weights**; KV precision is a separate variable.

### Hardware/toolchain baselines
- Work PC: Windows 11 x86-64, Intel Core i5-14600K (14C/20T), 15.77 GB RAM, AVX2/FMA/F16C/AVX-VNNI, integrated UHD 770 ignored for inference. Active tier `x86_64-avx2-fma`. Exact OS build and Rust/Python/torch versions are recorded in DEVLOG and the M4 JSON (`rustc_version`).
- Home Mac: Apple Mac mini M4 (ARM64, 16 GB unified memory, Metal) — **no performance baseline exists yet**; ARM64/Metal measurements are pending hardware access. Do not cite numbers for it from other papers as if ours.

## 3. Internal Static KV Baselines (Nominal Bytes per Logical Token)

These are expected steady-state KV bytes (payload + scale metadata) used by the controller estimator (`estimated_bytes_per_token_per_layer`, which sums across layers); they exclude weights, activations, scratch, and OS/allocator overhead. Actual benchmark JSON values include runtime/allocator details and may differ slightly (for example, reserved maximum context and temporary buffers).

| KV precision / schedule | Qwen2.5-0.5B (L=24, Hkv=2, D=64) B/token | Qwen2.5-1.5B (L=28, Hkv=2, D=128) B/token | Qwen2.5-7B (L=28, Hkv=4, D=128) B/token |
| :--- | ---: | ---: | ---: |
| F32 | 24,576 | 57,344 | 114,688 |
| F16 / BF16 | 12,288 | 28,672 | 57,344 |
| Int8 (K and V) | 6,528 | 14,784 | 29,568 |
| Int8KInt4V (K Int8, V packed Int4) | 4,992 | 11,200 | 22,400 |
| Pyramid(edge=Int8, interior=Int8KInt4V) | 5,120 | 11,456 | 22,912 |
| Pyramid(edge=Int8, interior=Int4) | 3,712 | 8,128 | 16,256 |
| Int4 (K and V) | 3,456 | 7,616 | 15,232 |
| Kivi2Bit (group 32, 2-bit asym; steady-state) | 2,688 | 5,824 | 11,648 |

Caution: KIVI has a fixed residual tail (up to 32 tokens per layer at FP32) and per-group metadata; at short sequences it can exceed Int8 (observed explicitly in a unit test: Hkv=2, D=16, residual 4, S=6 -> KIVI 896 B vs Int8 480 B; S=64, residual 32 -> KIVI 2560 B vs Int8 4608 B). For planning, the ledger-observed bytes are authoritative.

## 4. Internal Empirical Baselines Already Recorded

### 4.1 Milestone 3 long-context evaluation (Qwen2.5 Q4_0, Windows i5-14600K, t=14)
Source: `benchmarks/baselines/m3_long_context_eval_windows_x86_64.json`; summarized in DEVLOG Session 9. Representative values:

| Model / context | Precision/KV mode | Prefill tok/s | Decode tok/s | B/token (as reported) |
| :--- | :--- | ---: | ---: | ---: |
| Qwen2.5-0.5B, ctx=16384 | F32 | 90.18 | 22.02 | 24,625 |
| Qwen2.5-0.5B, ctx=16384 | Int8 | 50.35 | 14.07 | 6,528 |
| Qwen2.5-0.5B, ctx=16384 | Kivi2Bit | 30.73 | 9.81 | 2,699 |
| Qwen2.5-1.5B, ctx=4096 | F32 | 67.97 | 17.41 | 57,681 |
| Qwen2.5-1.5B, ctx=4096 | F16 | 26.07 | 8.08 | 28,672 |
| Qwen2.5-1.5B, ctx=4096 | Int8 | 49.32 | 16.22 | 14,784 |
| Qwen2.5-1.5B, ctx=4096 | Int4 | 43.41 | 13.69 | 7,616 |
| Qwen2.5-1.5B, ctx=4096 | Kivi2Bit | 40.06 | 14.22 | 5,924 |
| Qwen2.5-1.5B, ctx=4096 | SnapKV 50% | 36.35 | 8.82 | 28,728 (reported) |

These M3 numbers predate the M4 SIMD KV dot/axpy changes and must be re-baselined before mixing them with M4 runs. They show the pre-M4 symptom: compressed KV consumed fewer bytes but was often slower than F32 due to scalar dequantization, which M4 aims to address.

### 4.2 Milestone 3 quality/retrieval baseline highlights
From the same baseline JSON/DEVLOG Session 9 (Qwen2.5-1.5B Q4_0 needle, ctx~512/1024):
- F32, F16, and Int8 passed 3/3 at ctx~512 (depths 0.15/0.50/0.85);
- SnapKV 50% passed only at depth 0.85 (near observation window) and truncated at 0.15/0.50; Int4 and Kivi2Bit passed 0/3 under the tested uncalibrated config;
- at ctx~1024, depth 0.50, F32 and Int8 passed; Kivi2Bit and SnapKV 50% failed/corrupted digits.
These are **per-configuration observations on a small model/single needle** and not general claims about the methods; M4 re-evaluates some variants after SIMD changes and with mixed/pyramid additions.

### 4.3 Milestone 2/3 engine comparisons (external context, not matched by default)
From `m2_engine_comparison_windows_x86_64.json` and `m3_engine_bench_windows_x86_64.json` (Windows i5-14600K):
- HF Transformers CPU (`torch.bfloat16`, t=6): SmolLM2-135M Mnemosyne 52.15 vs HF 31.49 tok/s, OS RSS 286.1 vs 691.7 MiB; Qwen2.5-0.5B 26.44 vs 16.00 tok/s, RSS 1011.4 vs 1437.2 MiB.
- `llama.cpp` b13171 (`llama-bench.exe`, isolated kernel loop, compared with Mnemosyne full CLI/cold+tok+sample): e.g., Qwen2.5-0.5B-Q4_0 t=14 `pp=1076.83, tg=109.81` vs Mnemosyne `167.80/44.84`; Qwen2.5-1.5B-Q4_0 `278.30/37.68` vs `64.90/21.71`; Qwen2.5-3B-Q4_0 `119.14/19.12` vs `33.94/12.51`; Qwen2.5-7B-Q4_0 `57.95/9.41` vs `18.54/6.94` (with 6,144 MiB budget). Boundary differences are explicitly disclosed in DEVLOG; these are not apples-to-apples kernel comparisons.

## 5. M4 Baselines and Current Status

The M4 evaluation script defines these baselines/variables (see EXPERIMENT_PROTOCOL.md):
- **Exp 1 (throughput):** F32 contiguous; F16, BF16, Int8, Int8KInt4V, Int4, and Pyramid(Int8, Int8KInt4V) quantized; Qwen2.5-1.5B-Q4_0 at ctx=2048/4096, t=14. **Protocol-upgraded 2026-12-15:** 5 repetitions per variant (warm-up 1) and 64 generated tokens per repetition, with the system-wide host-load fraction recorded for every measurement window (`benchmarks/host_load.py`).
- **Exp 2A (quality):** Qwen2.5-0.5B-Q4_0, 3 passages, prefix 128, variants F32/F16/Int8/Int8KInt4V/Pyramid Int8-Int8KInt4V/**Interleaved Int8-Int4**/Pyramid Int8-Int4/Int4/Kivi2Bit. **The interleaved variant was added 2026-12-15**: it is byte-identical to uniform `Int8KInt4V` on an even-layer model, so it isolates the question of whether the asymmetry should be spread *within* a layer (Int8 keys + Int4 values) or *across* layers (full Int8 on half the layers, full Int4 on the rest). See `ABLATION_PLAN.md` A1/A2.
- **Exp 2B (needle):** Qwen2.5-1.5B-Q4_0 at ctx~512 (depths 0.15/0.50/0.85) and ctx~1024 (depth 0.50), variants F32/Int8/Pyramid Int8-Int8KInt4V/Int8KInt4V/Kivi2Bit/**Interleaved Int8-Int4** and (at 512) Int4. **Kivi2Bit was added 2026-12-15** — its absence was the reason the ladder argument in `RESULTS.md` §2.5 had to be withdrawn in §2.7.
- **Exp 3 (budget survival):** scenarios defined in EXPERIMENT_PROTOCOL.md (amended budgets 432/1056/4288 MiB); modes static F32, adaptive lossless-only, adaptive lossy, plus the A8 headroom-pressure, A16 quality-ladder and A15 quality-guard rows, plus the **A15b guard-interaction matrix** (perplexity-only and retrieval-only guardrails).
- **Static-oracle grid (E6/A12, new 2026-12-15):** the same seven KV configurations run **without** adaptive control at each survival ceiling, recorded in `benchmarks/baselines/m4_static_oracle_windows_x86_64.json`. This is the baseline the adaptive controller must be measured against; the definitions of the quality and memory oracles are fixed in `EXPERIMENT_PROTOCOL.md` E6. **The grid sweeps the prefill chunk** so the static side is not denied the mitigation the adaptive controller uses.
- **Minimum-viable-budget probe (new 2026-12-15):** for each configuration and each scenario, the **smallest memory ceiling at which the run survives**, found by scanning a geometric ladder of budgets around the target. Recorded in `benchmarks/baselines/m4_budget_probe_windows_x86_64.json`. This is the baseline that decides RQ3, because a pass/fail grid cannot separate a policy win from an allocation difference.

- **Phase-separated stage profile (new 2026-12-16):** the same seven KV configurations as Exp 1, run with `--profile` at ctx 2048 and 4096, recording the per-operator timings of the prefill phase and the decode phase separately. Recorded in `benchmarks/baselines/m4_roofline_profile_windows_x86_64.json`. This is the baseline that tests the **mechanism** behind the Exp 1 throughput result rather than the result itself: the attention stage is the one that streams the KV cache, and the weight stages are the ones that do not depend on the context length.
- **Per-layer sensitivity sweep (new 2026-12-16):** each layer `k` degraded to a cheap precision with every other layer at the baseline, using `KvPrecisionSchedule::Single { layer, precision }`. Two degraded precisions (Int4, Int8KInt4V), 3 passages, `Qwen2.5-0.5B-Q4_0`. Recorded in `benchmarks/baselines/m4_layer_sensitivity_windows_x86_64.json`.
- **Byte-matched protection test (new 2026-12-16):** schedules that put Int8 on one named layer and Int4 on the others, at an **identical** byte budget whatever layer is chosen, plus two-layer variants. The matched comparison between protecting layer 0 and protecting the last layer is the baseline that decides the Pyramid assumption. Two model sizes (0.5B, 1.5B). Recorded in `benchmarks/baselines/m4_layer_confirm_0.5b_windows_x86_64.json` and `..._1.5b_windows_x86_64.json`.
- **Ranking-based schedule comparison (new 2026-12-16):** schedules built from a measured sensitivity ranking and from its **inverted** control, at an identical 4992 B/token, alongside the uniform `int8k4v` and the interleaved schedule. Run with two different ranking sources to test whether the conclusion depends on which probe produced the ranking. Recorded in `benchmarks/baselines/m4_measured_schedule_rank_int4_windows_x86_64.json` and `..._rank_int8k4v_....json`.
- **Actionable allocation follow-up (new 2026-12-16):** starting from `uniform_int8k4v`, move a fixed +1.3% of bytes onto layer 0, onto the last layer, onto layers 0 and 2, or (the control) remove them from layer 0. The L0-vs-last-layer arms cost **exactly** the same number of bytes. Two model sizes. Recorded in `benchmarks/baselines/m4_layer_actionable_0.5b_windows_x86_64.json` and `..._1.5b_....json`.
- **Predictor robustness baseline (new 2026-12-16).** The per-layer Key dynamic range is measured on **eight deliberately heterogeneous prompts** (`benchmarks/prompts/`: source code, a legal contract, poetry, a group-theory proof, a shell session, a biology exposition, a JSON configuration, a history essay), at three nominal cache sizes and along a **sequence-length ladder** from 227 to 2207 tokens, and under the `int8`, `int4` and `int8k4v` quantizers. This is the baseline that decides whether the predictor is a property of the **model** or of the **input**. Recorded in `benchmarks/baselines/m4_predictor_robustness_{0.5b,1.5b,smollm2_360m,7b}_windows_x86_64.json`; analysed by `research/analyze_predictor_robustness.py`. See `research/RESULTS.md` §3.6.23.
- **Mechanism-separation baseline (new 2026-12-16).** For every layer, the **per-channel maximum** `max_t |K[t, c]|` is taken over all tokens and heads, and from that vector the **RMS**, the **median** and the **90th percentile** of the per-channel maxima are derived alongside the raw maximum and the outlier factor. This is the baseline that separates the **magnitude** explanation of layer fragility from the **outlier-structure** explanation, because the RMS contains **no maximum at all** and therefore no outlier information. The ground truth is the same **paired** per-passage KL ratio used everywhere else. Recorded in `benchmarks/baselines/m4_mechanism_test_{0.5b,1.5b,smollm2_360m,7b}_windows_x86_64.json`; analysed by `research/analyze_mechanism_test.py`. See `research/RESULTS.md` §3.6.25. **A previous version of this baseline used a defective percentile helper and was re-measured from scratch; the superseded numbers are not retained separately because the artifact was overwritten by the corrected run and the defect is documented in `research/AI_USAGE_DISCLOSURE.md`.**
- **Task-level payoff baseline (new 2026-12-16).** The six schedules of the payoff experiment - `uniform_int8k4v`, `uniform_int8`, `uniform_int4`, `predicted_topk`, `predicted_bottomk` (the inverted control) and the byte-matched `pyramid_edgesk` - run through the **imported** needle protocol at **measured** byte budgets. The byte budget of every arm is probed separately, because the needle protocol does not report it and the iso-byte property must be **verified rather than asserted**. Recorded in `benchmarks/baselines/m4_needle_payoff_*_k*_ctx*_windows_x86_64.json`; analysed by `research/analyze_needle_payoff.py` into `benchmarks/baselines/m4_needle_payoff_analysis_windows_x86_64.json`. See `research/RESULTS.md` §3.6.26.
- **Runtime-derived schedule equivalence baseline (new 2026-12-16).** The schedule that `--kv-profile auto` derives at runtime is compared against the hand-written `layers-...` schedule for the same selection, on the same model and prompt, and the **perplexity is compared bit-for-bit** along with the bytes per logical token. This is the baseline that makes the `auto` mode verifiable rather than merely plausible. Recorded in `benchmarks/baselines/m4_auto_schedule_equivalence_windows_x86_64.json`.
- **Superseded isolated-kernel artifact (new 2026-12-16).** The first version of the isolated KV-kernel measurement had four defects in the benchmark itself and used a wrong break-even definition. The defective artifact is **retained** under the name `benchmarks/baselines/m4_kv_kernel_windows_x86_64_SUPERSEDED_2026-12-16_defective-access-pattern.json` so the before-and-after comparison is possible; the corrected measurement is in `benchmarks/baselines/m4_kv_kernel_windows_x86_64.json`. See `research/RESULTS.md` §4.5.
The M4 JSON output is located at `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json`; the baseline history (four full-protocol executions) is in `RESULTS.md` §1.0. Superseded baselines are retained, never overwritten.

### Candidate future baselines
1. ~~Static oracle (offline-selected configuration per model/context/budget) — needed for H8.~~ **Executed 2026-12-15**; see the static-oracle grid above and `RESULTS.md`.
2. Headroom-relative/rate-based controller variants — needed for H7. **Headroom-relative implemented and measured**; growth-rate and hybrid variants still to implement.
3. ~~Sensitivity-aware schedules (per-layer search) — needed for H6.~~ **Executed 2026-12-16** on two model sizes; the result is a **negative** one (the ranking is not stable enough to schedule on, and the fixed edge-protection heuristic protects the wrong layer). See the per-layer baselines above and `RESULTS.md` §3.6.
4. Reproduced published methods under our protocol (KIVI-like, SnapKV-like, KVTuner-like search, RDKV-style post-prefill allocation, TierKV-style predictive tiers if feasible) — only if implementation is faithful and clearly documented; otherwise cite published numbers as context only.
5. External engines (llama.cpp, HF Transformers, MLX-LM on macOS) with matched prompts/threads — future formal comparison.

## 6. Baseline Reproduction Quick Commands

```powershell
# Environment and model integrity
python reference-python/mnemosyne_ref/verify_env.py
python reference-python/mnemosyne_ref/verify_models_manifest.py --check

# Rust quality gates
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --release

# M4 evaluation (only after building release binaries)
cargo build --release -p mnemosyne-cli --bin mnemosyne --bin mnemosyne-bench
python -u benchmarks/run_m4_adaptive_eval.py

# Static-oracle grid (E6 / H8 / A12)
python -u benchmarks/run_m4_static_oracle.py

# Minimum-viable-budget probe (RQ3 / H8) - the decision comparison
python -u benchmarks/run_m4_budget_probe.py

# Iso-byte quality grid (H2 / A2) - Exp 2A + Exp 2B only, with the interleaved variant
python -u benchmarks/run_m4_adaptive_eval.py --only exp2a,exp2b

# Analysis: regenerate the tables, the bootstrap intervals, the oracle comparison,
# and verify that research/RESULTS.md still matches the artifact
python research/analyze_m4_results.py
python research/analyze_exp1_significance.py
python research/analyze_static_oracle.py
python research/analyze_budget_probe.py
python research/analyze_exp1_context.py
python research/verify_results_consistency.py
```

Use `git rev-parse HEAD` to record the commit. Do not publish a baseline table without checking that it was generated from the committed code/script at that commit (or disclose the dirty-tree diff).

