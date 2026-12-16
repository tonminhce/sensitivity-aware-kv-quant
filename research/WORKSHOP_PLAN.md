# Workshop Paper Scope Lock (v2) — Project Mnemosyne

> **Status:** **Active Scope Lock** (2026-12-16), anchored at commit `be9b9d9`.  
> **Deliverable:** One **4-page (+ references & appendix)** reproducible Workshop Paper.  
> **Working Title (Empirical Track — Recommended):** *"Where Should the Bits Go? One-Pass Layer Sensitivity Estimation from Existing KV-Cache Quantization Scales"*  
> **Alternative Title (Method Track):** *"Existing Quantization Scales as Training-Free Sensitivity Proxies for Mixed-Precision KV Caches"*  
> *(Naming note: **"ScaleKV"** is already taken by a NeurIPS Visual Autoregressive KV-cache paper — *"Memory-Efficient Visual Autoregressive Modeling with Scale-Aware KV Cache Compression"* — do not reuse that acronym.)*  
> **Target Venues:** **ES-FoMo (ICML)**, **ENLSP (NeurIPS)**, **ICBINB (ICLR/NeurIPS)**, or **On-Device / Resource-Constrained LLM Inference Workshops (MLSys / EMNLP)**.  
> **Hardware Scope:** **Windows 11 x86-64 CPU (Intel Core i5-14600K, 16 GB RAM)** — all required experiments run locally on the current host; no macOS/Metal or GPU cluster required.  
> **Companions:** [`RESULTS.md`](RESULTS.md), [`NOVELTY_ANALYSIS.md`](NOVELTY_ANALYSIS.md), [`HYPOTHESES.md`](HYPOTHESES.md), [`LIMITATIONS.md`](LIMITATIONS.md), [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md), [`references.bib`](references.bib), [`AI_USAGE_DISCLOSURE.md`](AI_USAGE_DISCLOSURE.md).

---

## 1. Single Central Research Question & Three Supporting Pillars

Instead of pitching four disconnected discoveries, the entire 4-page paper centers on **one falsifiable question**:

> **Central Question:** *Can existing quantization metadata predict layer-wise KV-cache sensitivity without gradients, attention-map extraction, or configuration search?*

**Three Pillars Supporting the Central Claim:**
1. **Empirical:** Existing per-token Key quantization scale metadata predicts layer sensitivity across models, weight formats, and prompt domains — and we characterize honestly both where it works and where it fails.
2. **Mechanistic:** Under symmetric per-token KV quantization, **absolute magnitude** predicts layer fragility better than **relative outlier factor** (`max_abs / RMS`), and we directly confront `RateQuant`'s finding against generic (`Q`/`V`-norm) activation proxies.
3. **Systems:** Sensitivity profiling executes directly inside an inference engine in **one forward pass** (`128–512` tokens) with minimal CPU/RSS overhead and **zero attention-kernel instrumentation** (100% FlashAttention / tiled-attention compatible).

**Supporting Evidence (Explicitly NOT Standalone Novelty Claims):**
- **`H2` (Iso-byte K/V vs. layer-axis ablation):** Retained strictly to frame the problem setup (intra-layer K/V asymmetry beats inter-layer bit-splitting at equal bytes by `6.07×` on `0.5B` and `4.11×` on `3B`, establishing why layer allocation sits alongside/below K/V asymmetry).
- **Metric Pitfall (`SmolLM2` PPL blindness + `kivi2` fluent-wrong retrieval):** Retained strictly to justify our evaluation protocol (reporting KL divergence, retrieval accuracy, and multi-slice PPL rather than single-number PPL alone).

---

## 2. Method Summary (One Equation, Zero New Instrumentation)

Given a short calibration prompt of $T \in [128, 512]$ tokens, run **one forward pass** using the runtime's existing symmetric per-token KV quantizer and read the stored Key quantization scales $s_{l,t}$ for each layer $l \in \{0, \dots, L-1\}$:

$$S_l = \frac{1}{T}\sum_{t=1}^{T} s_{l,t}$$

```text
1. Run 1 prefill pass on a short calibration prompt (128-512 tokens) using existing KV quantizer.
2. Read existing per-token Key scales s_{l,t} already written to KV cache metadata (no attention map, no backward pass).
3. Compute S_l = mean_t(s_{l,t})  [ablation in W3 also tests mean_t(s_{l,t}^2) and k_rms].
4. Rank layers l by S_l descending; assign high precision (e.g., Int8) to top-k layers and base precision (e.g., Int4) to the rest under the fixed byte budget.
5. Run static mixed-precision inference (no gradients, no configuration search, no runtime attention instrumentation).
```

---

## 3. Prior-Art Positioning & Strict Novelty Boundaries

| Method | 1-Pass (No Search) | No Gradients | No Attention Matrix (FlashAttention-Safe) | Zero New Instrumentation |
| :--- | :---: | :---: | :---: | :---: |
| Fixed Heuristics (`Pyramid` / `AsymKV`) | ✅ | ✅ | ✅ | ✅ *(model-dependent / brittle)* |
| Calibration Search (`KVTuner` ICML'25, `NVIDIA AutoQuant KV` Oct'26) | ❌ | ✅ | ✅ / ❌ *(KL sweep + ILP / offline search)* | ❌ |
| Gradient / Fisher (`RateQuant` 2026, `KVmix` AAAI'26) | ❌ | ❌ | ❌ *(needs backward)* | ❌ |
| 1-Pass Attention Probes (`ARKV` CCGrid'25 / arXiv:2603.08727) | ✅ | ✅ | ❌ *(needs $O(T^2)$ attention probs)* | ❌ |
| **Existing KV Scales ($S_l$ / `k_scale_mean`)** | **✅** | **✅** | **✅** | **✅ *(reads stored `scale` metadata)*** |

**Explicit Novelty Boundaries:**
- **NOT claimed as novel:**
  - *"Keys matter more than Values"* or weight spectral/Frobenius norm dominance (`Quantize What Counts`, Findings of ACL 2026; `KIVI`, ICML 2024; `KVQuant`, NeurIPS 2024; `KVTuner`, ICML 2025).
  - *"Automated per-layer KV precision allocation"* itself (`KVTuner`, `KVmix`, `NVIDIA AutoQuant KV`).
- **Strictly scoped claim:**
  - Within **per-token symmetric KV quantization** in the **deployment-time, zero-backward** regime, existing KV quantization scales ($S_l$) serve as a practical, FlashAttention-safe, zero-search sensitivity proxy — and we directly evaluate its strengths, failure modes (e.g., late-layer accuracy, cluster-profile models like `SmolLM2`), and comparison against `RateQuant`-style generic activation proxies (`Q`/`V` norms) and `ARKV`-style attention-shape probes.

---

## 4. Explicit DO-NOT-DO Cut List (Mandatory Scope Guardrails)

While this Workshop scope lock is active, **DO NOT** spend cycles on:
1. **NO Mac mini M4 / macOS ARM64 / NEON / Metal** porting or benchmarking.
2. **NO further work on the closed-loop `AdaptiveMemoryController` (`H1`, `H7`, `H8`).**
3. **NO E1 kernel / TLB-vs-LLC counter deep dives (`RESULTS.md` §4.5.6).**
4. **NO new runtime/product features** (speculative decoding, continuous batching, OpenAI API server, profiling studio UI, or unrelated architecture loaders).
5. **NO GPU-scale 32K sweeps or 7B backward-pass training pipelines** (keep `W5` strictly as **one compact CPU benchmark table**, not a new subsystem).

---

## 5. Focused Execution Backlog (`W1`–`W6`)

Execute in order (`W1 -> W2 -> W3 -> W5 -> W6 -> W4`, or run `W5`/`W6` right before finalizing `W4`). Preserve all prior artifacts in `benchmarks/baselines/`; write new outputs to distinct versioned files so `python research/verify_results_consistency.py` always passes.

### `W1` (Mandatory) — Powered Task-Level Evaluation with Strong Controls
- **Goal:** Upgrade `benchmarks/run_m4_needle_payoff.py` + `benchmarks/run_m4_adaptive_eval.py` (`run_needle_variant` with backward-compatible `passkey` parameter) to eliminate low power (`n = 3`, two-sided `p = 0.062`) and saturation (`uniform_int8k4v` `3/3`).
- **Required Arms at Identical Measured Managed Bytes/Token:**
  1. `predicted_topk` (ranked by $S_l$ / `k_scale_mean`)
  2. **`kl_oracle_topk`** (true top-$k$ layers from measured per-layer KL sensitivity sweep — upper bound for layer selection)
  3. **`random_topk`** (multi-seed, e.g., 5–10 random $k$-layer draws — null baseline showing whether ranking beats chance)
  4. `pyramid_edgesk` (byte-matched first+last heuristic)
  5. `predicted_bottomk` (inverted control)
  6. Reference anchors: `uniform_int8k4v`, `uniform_int8`, `uniform_int4`
- **Grid & Statistics:**
  - **Paired evaluation:** `10 depths × 3 distinct passkeys = 30 paired trials` per model/regime.
  - **Multiple context lengths:** at least `ctx = 2048` and `ctx = 4096`.
  - **Two byte budgets:** `k = L/2` (matched to `uniform_int8k4v`) AND a **tighter non-saturated budget** (`k = 4` or `k = 6` protected `Int8` layers on `Int4` base, strictly below `uniform_int8k4v` bytes).
  - Verify `kv_bytes_per_logical_token` via CLI JSON for every arm; report paired exact two-sided McNemar / sign-test `p`-values and 95% CIs.

### `W2` (Mandatory) — Cross-Family Models, Weight-Format Control & Multi-Slice WikiText-2
- **`W2a` — Weight-Precision Control (zero new downloads):** Run `mechanism_test` and layer sensitivity ranking on `Qwen2.5-0.5B-Instruct` across **`BF16`** (`model.safetensors`), **`Q8_0`** (`qwen2.5-0.5b-instruct-q8_0.gguf`), and **`Q4_0`** (`qwen2.5-0.5b-instruct-q4_0.gguf`) — all already pinned in `models.manifest.json` — to isolate whether weight quantization confounds layer fragility or $S_l$.
- **`W2b` — `Llama-3.2-1B-Instruct` and/or `Llama-3.2-3B-Instruct` (`Q4_0` GGUF):**
  - Pin SHA-256 in `models.manifest.json` and verify with `verify_models_manifest.py --check`.
  - **Mandatory Engineering Gate Before Benchmarking:** `crates/mnemosyne-nn/src/config.rs` currently uses standard `rope_theta` without `llama3` smooth-frequency RoPE scaling. Verify logit parity against Hugging Face Transformers on `Llama-3.2` at the target context lengths (`2048` / `4096`) FIRST; if `llama3` RoPE frequency scaling diverges, implement the small RoPE scaling factor support in `mnemosyne-nn` (with PyTorch parity unit test) before recording research numbers.
  - Run `mechanism_test`, prompt robustness, and `W1` needle payoff on `Llama-3.2`.
- **`W2c` — Multiple Independent WikiText-2 Segments:** Evaluate headline schedules across **`>= 5` non-overlapping held-out WikiText-2 segments** (`eval_steps >= 512` each, logging `eval_steps` and per-segment paired ratios).

### `W3` (Mandatory) — Head-to-Head 1-Pass Proxies & Direct Response to `RateQuant`
- On the same calibration prompts (via `reference-python/` PyTorch or lightweight non-intrusive probe), compare every candidate 1-pass proxy against measured per-layer KL ground truth (Spearman $\rho$, top-1 hit, top-$k$ overlap, and downstream iso-byte KL/PPL):
  1. **`k_scale_mean`**: $S_l = \frac{1}{T}\sum_t s_{l,t}$ (existing KV metadata).
  2. **`k_scale_sq_mean`**: $\frac{1}{T}\sum_t s_{l,t}^2$ (directly proportional to uniform quantization MSE $\Delta^2 / 12$).
  3. **`k_rms`**: outlier-free Key RMS.
  4. **`ARKV`-style attention stats**: 1-pass attention **entropy, variance, and kurtosis** (CCGrid 2025 / `arXiv:2603.08727`, requiring $O(T^2)$ attention-matrix materialization).
  5. **`RateQuant`-style generic activation proxy**: layer-wise **`Q` and `V` activation norms** (`arXiv:2605.06675`).
- **Direct confrontation with `RateQuant`:** Do **not** dismiss `RateQuant` merely because it uses gradients. Explicitly test: (a) whether quantizer-specific Key scale ($S_l$ or $S_l^{(2)}$) outperforms generic `Q`/`V` activation proxies in the zero-backward regime (reinforcing why `v_scale_mean` is anti-predictive at `-0.560..-0.127`), AND (b) **where $S_l$ still fails** (e.g., late layers, tie-clustered layers like `SmolLM2`, or low-bit regimes), reporting both wins and failure cases honestly.

### `W5` (Strongly Recommended) — Single CPU Profiling Overhead Benchmark Table
- **NOT a new subsystem** — strictly **one compact benchmark table** answering: *what is the real CPU cost and benefit of one-pass scale profiling?*
- Measure on Windows i5-14600K (`>= 5` repetitions per cell + `benchmarks/host_load.py` busy fraction, raw per-rep samples preserved):
  - **Calibration wall-clock time** (`128` vs `256` vs `512` tokens, 1-pass `--kv-profile auto`) vs **offline per-layer KL sensitivity sweep cost** ($L$ passes).
  - **Peak OS RSS** and **tracked `MemoryLedger` peak bytes**.
  - **Prefill & decode throughput** (`tok/s`) of `--kv-profile auto` vs pre-specified static `LayerList` (isolating profiling overhead).

### `W6` (Recommended) — Controlled Mechanistic Ablation (Magnitude vs. Outlier)
- Move beyond correlational evidence (`§3.6.25`) with a **controlled causal ablation** on `Qwen2.5-0.5B` / `1.5B` (in `reference-python/` or isolated test harness):
  - **Test A (Hold RMS constant, vary outlier factor):** Inject or clamp sparse Key channel spikes while keeping layer RMS constant, and check whether per-token symmetric quantization error tracks the resulting `max_abs` scale $s_{l,t}$ vs `max/RMS`.
  - **Test B (Hold outlier ratio `max/RMS` constant, scale absolute magnitude by $c$):** Scale a layer's Keys uniformly and verify how quantization error propagates to output KL.
  - **Test C (Per-token vs. per-channel boundary check):** Compare layer-sensitivity rankings under **per-token symmetric** quantization vs **per-channel Key quantization** (`KIVI`-style) on the same model to empirically establish the exact scope boundary of the magnitude mechanism.

### `W4` (Mandatory) — Reproducible Artifact, Auto-Generated Tables/Figures & 4-Page Draft
- **Bibliography & Doc Sync:**
  - Update and verify [`research/references.bib`](references.bib) (`python research/check_references_bib.py`) with exact verified entries for `Quantize What Counts` (Findings of ACL 2026), `KVmix` (AAAI 2026, Vol. 40, No. 37, pp. 31563–31572, DOI `10.1609/aaai.v40i37.40422`), `ARKV` (IEEE/ACM CCGrid 2025; `arXiv:2603.08727`, Mar 2026), `RateQuant` (`arXiv:2605.06675`, 2026), and `NVIDIA AutoQuant KV` (Model Optimizer announcement, Oct 2026).
  - Sync stale/contradictory tables in `research/HYPOTHESES.md`, `research/LIMITATIONS.md`, `research/RESEARCH_QUESTIONS.md`, `research/AI_USAGE_DISCLOSURE.md`, `TASKS.md`, and add a concise **Workshop Executive Summary** at the top of `research/RESULTS.md`.
- **Zero-Manual-Number Pipeline:**
  - `research/make_workshop_figures.py`: reads strictly from committed JSON artifacts under `benchmarks/baselines/` to emit **all LaTeX tables + 4 publication-ready figures** (`paper/figures/`, `paper/tables/`).
  - Publish exact configs (`paper/configs/`) and a single reproducibility entrypoint (`research/reproduce_workshop.py`).
- **4-Page Manuscript (`paper/workshop_draft.tex`):**
  - Strictly **4 pages main body** (+ references & appendix):
    - **Page 1:** Central Research Question, 4-Axis Positioning Table, One-Equation Method + Pseudocode.
    - **Page 2:** Empirical Evidence (`W1` powered needle payoff vs random/oracle/Pyramid across contexts + `W2` cross-family Llama-3.2/Qwen/SmolLM2, weight-format control, multi-slice WikiText-2 + `H2` framing).
    - **Page 3:** Proxy Comparison & Mechanism (`W3` $S_l$ vs $S_l^{(2)}$ vs `k_rms` vs `ARKV` entropy vs `RateQuant` `Q`/`V` norms + `W6` controlled magnitude-vs-outlier ablation + honest failure cases).
    - **Page 4:** Systems Overhead (`W5` single CPU profiling table), Evaluation Pitfalls (PPL blindness + `kivi2` fluent-wrong retrieval), Explicit Limitations, & Reproducibility Statement.

---

## 6. Workshop Submission Go / No-Go Checklist

- [ ] `W1`: Powered paired needle evaluation (`n = 30`/model, `ctx = 2048 & 4096`, `k = L/2` & tight `k`, with `random_topk` + `kl_oracle_topk` + `pyramid` + inverted control).
- [ ] `W2`: `Llama-3.2-1B`/`3B` (RoPE parity verified) + `BF16`/`Q8_0`/`Q4_0` weight control + `>= 5` independent WikiText-2 slices (`eval_steps >= 512`).
- [ ] `W3`: Head-to-head comparison of `k_scale_mean`, `k_scale_sq_mean`, `k_rms`, `ARKV` entropy/variance/kurtosis, and `RateQuant` `Q`/`V` activation proxy (including explicit failure analysis).
- [ ] `W5`: Single CPU profiling table (calibration time, peak RSS, prefill/decode throughput, profiling overhead, `>= 5` reps + host load).
- [ ] `W6`: Controlled magnitude-vs-outlier causal ablation completed and reported honestly.
- [ ] `W4`: All docs/BibTeX synced; tables & 4 figures auto-generated from JSON; configs + `reproduce_workshop.py` + 4-page `paper/workshop_draft.tex` complete.
- [ ] `python research/verify_results_consistency.py` exits `0` (includes `check_references_bib.py`).
- [ ] `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test -p mnemosyne-nn` + `phase12_adaptive_memory` all exit `0`.
- [ ] Independent human review of all claims, citations, code, and failure modes completed before submission.
