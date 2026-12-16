# Workshop Paper Scope Lock — Project Mnemosyne

> **Status:** **Active Scope Lock** (2026-12-16), anchored at commit `be9b9d9`.  
> **Deliverable:** One **4-page (+ references & appendix)** reproducible Workshop Paper.  
> **Working Title:** *"Magnitude, Not Outliers: Free One-Pass Layer-Sensitivity Prediction and Iso-Byte Allocation for KV-Cache Quantization"*  
> **Target Venues:** **ES-FoMo (ICML)**, **ENLSP (NeurIPS)**, **ICBINB (ICLR/NeurIPS)**, or **On-Device / Resource-Constrained LLM Inference Workshops (MLSys / EMNLP)**.  
> **Hardware Scope:** **Windows 11 x86-64 CPU (Intel Core i5-14600K, 16 GB RAM)** — all required experiments run locally on the current host; no macOS/Metal or GPU cluster required.  
> **Companions:** [`RESULTS.md`](RESULTS.md), [`NOVELTY_ANALYSIS.md`](NOVELTY_ANALYSIS.md), [`HYPOTHESES.md`](HYPOTHESES.md), [`LIMITATIONS.md`](LIMITATIONS.md), [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md), [`references.bib`](references.bib), [`AI_USAGE_DISCLOSURE.md`](AI_USAGE_DISCLOSURE.md).

---

## 1. Explicit DO-NOT-DO Cut List (Mandatory Scope Guardrails)

To avoid diluting a crisp 4-page workshop submission into an unfocussed engineering report, **agents MUST NOT spend cycles on the following items** while this Workshop scope lock is active:

1. **NO Mac mini M4 / macOS ARM64 / NEON / Metal porting or benchmarking.** Cross-platform systems evaluation belongs to a future systems paper, not this workshop submission.
2. **NO further work on the closed-loop `AdaptiveMemoryController` (`H1`, `H7`, `H8`).** Those findings are already recorded in [`RESULTS.md`](RESULTS.md) §2 and [`NOVELTY_ANALYSIS.md`](NOVELTY_ANALYSIS.md) §4 (C1/C2); keep the closed-loop controller out of the 4-page workshop story.
3. **NO hardware performance-counter / TLB-vs-LLC deep dives for E1 (`RESULTS.md` §4.5.6).** Kernel roofline and decode-latency attribution belong in a separate systems writeup.
4. **NO new runtime/product features.** Do not implement speculative decoding, continuous batching, OpenAI-compatible HTTP servers, profiling studio UIs, or new GGUF architecture loaders outside existing `Llama`/`Qwen2` support (`crates/mnemosyne-nn/src/config.rs`).
5. **NO heavy multi-hour GPU-scale sweeps.** Do not build 32K full-LongBench/RULER harnesses or backward-pass/Fisher `RateQuant` comparisons; explicitly scope this paper to the **deployment-time, zero-backward** regime.

---

## 2. Four-Page Paper Blueprint (Claim-to-Evidence Map)

| Page | Core Narrative | Currently Verified Evidence (commit `be9b9d9`) | Remaining Gap / Action |
| :--- | :--- | :--- | :--- |
| **Page 1** | **Problem, Motivation & Prior-Art Positioning:** Under hard KV budgets on commodity hardware, sensitivity sweeps (`KVTuner`) or gradient proxies (`RateQuant`) are expensive, while fixed depth heuristics (`Pyramid`: first+last) are model-dependent. Directly answers the end-to-end proxy objection in `arXiv:2610.05685` (PDF p. 9). | `Pyramid` right on `Qwen2.5-7B` (layer 27 = `74.61x`, confirming `KVTuner` PDF p. 31), wrong on `Qwen2.5-0.5B`, `Qwen2.5-1.5B`, and `SmolLM2-360M` (`RESULTS.md` §§3.6.14, 3.6.20–3.6.22). | Check `BF16` vs `Q4_0` weight precision confounder + add 1 non-Qwen `Q4_0` model (`W2`). |
| **Page 2** | **Two-Axis Priority (`H2`) & Free One-Pass Predictor (`H11`):** Intra-layer K/V asymmetry beats inter-layer bit-splitting at equal bytes; a single label-free prefill (`k_scale_mean`, `--kv-profile auto`) identifies sensitive layers and stays stable across prompt domains and lengths. | At matched bytes (`4,992 B/tok` on `0.5B`, `14,400 B/tok` on `3B`), `int8k4v` beats `interleaved_int8_int4` by **6.07×** (`0.5B`) and **4.11×** (`3B`) mean KL, winning 3/3 paired passages on both (`§3.5`). `k_scale_mean` ranks layers (`Spearman rho = +0.657 / +0.699 / +0.551 / +0.418`), hits top-1 on **4/4** models (3/3 Qwen prompt-stable; `SmolLM2` cluster splits 15:4 / 16:4), and holds across 8 heterogeneous prompts (`min pairwise rho >= +0.872`) and 227–2207 tokens (`§3.6.23`). | Compare 1-pass `k_scale_mean` / `k_rms` against 1-pass attention-entropy proxy (`ARKV`-style) + FlashAttention compatibility (`W3`). |
| **Page 3** | **Mechanism Separation (`§3.6.25`) & Powered Task Payoff (`§3.6.26`):** Layer fragility under per-token symmetric KV quantization tracks **magnitude**, not **outlier structure** (`max_abs / RMS`), and drives measurable retrieval gains at iso-byte budgets. | Post-`897ed89` separating test (`§3.6.25`): `k_outlier_factor` ranks `+0.139 / +0.337 / +0.077 / +0.018` and picks top-1 **0/4**; outlier-free `k_rms` reaches `+0.498 / +0.547 / +0.529 / +0.490` (**3/4** top-1, best on `7B`); `k_scale_mean` captures the actual per-token quantizer scale and hits **4/4**. Needle payoff (`§3.6.26`): `predicted_topk` passes **3/3** vs inverted `0/3` (`1.5B`) and `1/3` (`0.5B`), and **3/3** vs `Pyramid` `1/3` (`0.5B`). | Current needle probe has `n = 3` depths (two-sided pooled `p = 0.062`) and `uniform_int8k4v` saturates at `3/3`. Power to `n = 30` + tighter budget (`W1`). |
| **Page 4** | **Evaluation Pitfalls, Explicit Scope & Reproducible Artifact:** Why PPL-only evaluation misleads, explicit limitations, and artifact availability. | Perplexity compresses a **4.9×** KL gap on `SmolLM2-360M` into `<11%` (`0.3%` on one corpus, `§3.6.21`); `kivi2` fails retrieval **0/4** with fluent wrong answers on `1.5B` while passing **3/3** on `3B` (`§3.5.7`). Scope: per-token symmetric KV quantization, zero-backward deployment regime, `0.36B–7B` models. | Add held-out WikiText-2 slice (`W2c`), sync doc tables, generate publication figures & 4-page `.tex` (`W4`). |

---

## 3. Focused Execution Backlog (`W1`–`W4`)

Execute strictly in order (`W1 -> W2 -> W3 -> W4`). Preserve all existing baselines under `benchmarks/baselines/`; write new experiments to distinct, non-overwriting JSON artifacts and register them cleanly so `python research/verify_results_consistency.py` continues to pass.

### `W1` — Power and De-Saturate the Task-Level Needle Payoff
- **Files:** [`benchmarks/run_m4_adaptive_eval.py`](../benchmarks/run_m4_adaptive_eval.py), [`benchmarks/run_m4_needle_payoff.py`](../benchmarks/run_m4_needle_payoff.py), new analysis script/output under `research/` and `benchmarks/baselines/`.
- **Design:**
  1. Add a backward-compatible `passkey: str = "ALPHA-7492-MNEMO"` keyword parameter to `run_needle_variant()` in `benchmarks/run_m4_adaptive_eval.py` so existing `EXP 2B` behavior is unchanged.
  2. Run **10 depths × 3 distinct passkeys = 30 paired trials per model** on `Qwen2.5-0.5B-Q4_0` and `Qwen2.5-1.5B-Q4_0` (plus `Qwen2.5-3B-Q4_0` if runtime budget permits).
  3. Test **two iso-byte budgets**:
     - **(a) Matched to `uniform_int8k4v` (`k = L/2`):** replicates the current `§3.6.26` setup at `n = 30` (`predicted_topk` vs `predicted_bottomk` vs `pyramid_edgesk` vs `uniform_int8k4v`).
     - **(b) Tighter non-saturated budget (`k = 4` or `k = 6` protected `Int8` layers on an `Int4` base):** operates strictly **below** `uniform_int8k4v` bytes where neither `uniform_int4` nor saturated uniform schedules fit, testing whether selective protection rescues retrieval at tight budgets.
- **Acceptance Criteria:**
  - Every arm's `kv_bytes_per_logical_token` is measured via CLI JSON probe (not asserted).
  - Raw outputs saved to versioned files (e.g., `benchmarks/baselines/m4_needle_payoff_powered_<model>_windows_x86_64.json`).
  - Report paired exact McNemar / sign-test two-sided `p`-values targeting `p < 0.01` (or honestly record null/negative outcomes if observed).

### `W2` — Control the Weight-Precision Confounder & Expand Architecture Coverage
- **`W2a` — Weight-Precision Control (zero new downloads):**
  - `models.manifest.json` already pins `Qwen2.5-0.5B-Instruct` in `BF16` (`model.safetensors`), `Q8_0` (`qwen2.5-0.5b-instruct-q8_0.gguf`), and `Q4_0` (`qwen2.5-0.5b-instruct-q4_0.gguf`).
  - Verify `mechanism_test` and layer sensitivity ranking across `BF16`, `Q8_0`, and `Q4_0` on `Qwen2.5-0.5B-Instruct` to test whether `Q4_0` weight quantization changes layer sensitivity or `k_scale_mean` / `k_rms` / `k_outlier_factor` behavior.
- **`W2b` — Non-Qwen `Q4_0` Model Compatibility Check:**
  - `crates/mnemosyne-nn/src/config.rs` natively supports `ModelArchitecture::Llama` and `ModelArchitecture::Qwen2`. Do **not** build a new model loader (`Phi`/`Gemma`) unless justified separately.
  - Add **1 non-Qwen `Q4_0` GGUF model** compatible with `ModelArchitecture::Llama` (e.g., `SmolLM2-1.7B-Instruct-Q4_0` or `TinyLlama-1.1B-Chat-v1.0-Q4_0`; if evaluating `Llama-3.2-1B-Instruct-Q4_0`, verify RoPE scaling metadata compatibility first), record its SHA-256 in `models.manifest.json`, and run `mechanism_test` + powered `needle_payoff` (`W1`).
- **`W2c` — Held-Out Perplexity Slice (WikiText-2):**
  - Run a deterministic held-out **WikiText-2** evaluation slice (`eval_steps >= 512`, `eval_steps` logged in JSON) across the headline iso-byte and predictor-derived schedules so the paper does not rely solely on 3 internal passages.

### `W3` — One-Pass Competitor Comparison & FlashAttention Compatibility
- **Baseline:** Implement or probe a 1-pass **attention-entropy / attention-variance proxy** following `ARKV` (`lei2025arkv`, CCGRID 2025) on the same calibration prompts (in `reference-python/` PyTorch or an isolated non-intrusive probe) and compare its Spearman correlation / top-1 hit rate against `k_scale_mean` and `k_rms` on the measured KL ground truth.
- **Systems Positioning:** Document the concrete architectural distinction: `k_scale_mean` reads cached Key quantization scales (`O(L * T)` metadata) with **zero attention-matrix materialization**, preserving full compatibility with tiled / FlashAttention execution, whereas attention-shape probes must materialize `O(T^2)` attention probabilities.

### `W4` — Document Sync, Publication Figures & 4-Page Draft
- **Document Cleanup & Sync:**
  - Update stale/contradictory tables in [`research/HYPOTHESES.md`](HYPOTHESES.md), [`research/LIMITATIONS.md`](LIMITATIONS.md) (resolve remaining self-contradictions), [`research/RESEARCH_QUESTIONS.md`](RESEARCH_QUESTIONS.md), [`research/AI_USAGE_DISCLOSURE.md`](AI_USAGE_DISCLOSURE.md), and [`TASKS.md`](../TASKS.md).
  - Add an executive summary table at the top of [`research/RESULTS.md`](RESULTS.md) pointing cleanly to the workshop-relevant sections (`§3.5`, `§3.6.21`, `§3.6.23`, `§3.6.25`, `§3.6.26`, plus `W1`–`W3` artifacts).
- **Reproducible Figure Pipeline:**
  - Write `research/make_workshop_figures.py` reading strictly from committed JSON artifacts under `benchmarks/baselines/` to generate 3–4 camera-ready plots:
    1. Per-layer sensitivity profiles across models (`0.5B`, `1.5B`, `7B`, `SmolLM2-360M` + `W2b`).
    2. Separating mechanism test (`k_scale_mean`, `k_rms`, `k_p90_max`, `k_outlier_factor` Spearman $\rho$ & top-1 hit rate).
    3. Powered iso-byte needle payoff (`W1`, with exact 95% confidence intervals and $p$-values).
    4. Evaluation resolution gap (KL divergence vs. PPL on `SmolLM2-360M` & `kivi2` fluent-wrong failure).
- **Manuscript:** Draft `paper/workshop_draft.tex` (strictly 4 pages main body + references/appendix), citing [`research/references.bib`](references.bib).

---

## 4. Workshop Submission Go / No-Go Checklist

- [ ] `W1`: Powered needle payoff (`n = 30` paired trials/model) + non-saturated tight-budget regime measured and analyzed.
- [ ] `W2`: `BF16` vs `Q8_0` vs `Q4_0` weight control + 1 non-Qwen `Q4_0` (`Llama` architecture) model + WikiText-2 (`eval_steps >= 512`) measured.
- [ ] `W3`: 1-pass attention-entropy baseline (`ARKV`-style) compared head-to-head against `k_scale_mean` / `k_rms`.
- [ ] `W4`: All research summary tables synced; `make_workshop_figures.py` generates all figures directly from raw JSONs; 4-page LaTeX draft compiled cleanly.
- [ ] `python research/verify_results_consistency.py` exits `0` (includes `research/check_references_bib.py`).
- [ ] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test -p mnemosyne-integration-tests --test phase12_adaptive_memory` all exit `0`.
- [ ] Independent human audit completed for every table number, citation page reference, and statistical test before submission.
