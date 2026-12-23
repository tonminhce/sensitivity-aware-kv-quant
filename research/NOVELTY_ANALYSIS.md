# Novelty Analysis — Project Mnemosyne

> **Status:** Working assessment, 2026-12-15. This is deliberately conservative. It is not a novelty claim for a paper.
> **Companions:** [`LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md), [`HYPOTHESES.md`](HYPOTHESES.md), [`references.bib`](references.bib).

## 1. Rules for This Assessment

1. Being written in Rust is **not** a scientific contribution. Rust is an implementation choice; any value it provides must be shown through measured properties (memory safety, portability, performance), not asserted.
2. An algorithm or mechanism is **not** novel if prior work published the same core idea, even if our implementation differs in language or integration.
3. A research contribution must be a falsifiable claim backed by measurements under specified controls, not merely a feature list.
4. We have performed an abstract-level literature review, not an exhaustive full-text search. Any novelty statement below is provisional and requires a systematic full-text prior-art check and independent review.
5. This project will not claim that its results are “successful” before the corresponding experiments have been executed and independently reviewed.

## 2. Engineering Contributions (Not, by Themselves, Scientific Novelty)

The following are real engineering artifacts of Project Mnemosyne. They are useful for reproducibility, education, and future experiments, but each overlaps with existing practice:

- **Explicit tensor runtime and `MemoryLedger`:** checked tensor layouts, RAII reservations, hard budgets. Memory accounting and allocators exist in many systems; our accounting scope is narrower than OS RSS and is not itself a research finding.
- **Portable CPU inference implementation (Rust; scalar/blocked/AVX2+FMA/NEON paths):** CPU LLM inference engines and SIMD kernels are well established (llama.cpp, etc.). Portability claims require measured verification on both architectures.
- **GGUF/Safetensors loaders, tokenizer, generation loop:** necessary infrastructure; not novel.
- **Quantized KV storage and kernels:** KIVI, KVQuant, and others already explore 2-bit/low-bit KV caches; our `Int8KInt4V` and `Kivi2Bit` implementations follow known asymmetry ideas. Mechanisms are not claimed as novel.
- **Paged KV, prefix cache, SnapKV-style eviction:** PagedAttention/vLLM and SnapKV/H2O/Scissorhands/StreamingLLM are prior art. Our `SnapKvLayerKvCache` adds engineering invariants (explicit positions, monotonic RoPE, budget tightening) but is not a new eviction algorithm.
- **SIMD quantized KV dot/axpy kernels:** useful performance engineering; comparable vectorized KV kernels are central to KIVI/KVQuant/Kitty-style implementations. We claim no new kernel algorithm.
- **`AdaptiveMemoryController` / `AdaptiveSession`:** an engineering integration of pressure monitoring, planning, and live transitions. Whether its behavior yields a scientific contribution depends on experimental comparison against relevant baselines and hypotheses (Section 4).
- **Deterministic PyTorch/HF oracles and documentation:** reproducibility infrastructure; valuable, not a novelty claim.
- **Research artifact package (this directory, benchmark scripts, raw baselines, protocol):** contributes to transparency/reproducibility; the research community values artifacts, but artifact existence alone is usually not a paper’s core contribution.

## 3. Overlap With Prior Work (Candidate Mechanism vs Prior Art)

| Mnemosyne mechanism/claim | Closest prior work (verified citations) | Overlap and what remains | Can we claim novelty for the mechanism? |
| :--- | :--- | :--- | :--- |
| Asymmetric key/value precision (`Int8KInt4V`), KIVI-like 2-bit cache | KIVI [liu2024kivi], KVQuant [hooper2024kvquant], KVTuner [li2025kvtuner], Kitty [xia2025kitty], MiKV [yang2024mikv] | Higher precision for keys than values is established; KIVI also quantizes keys per-channel, values per-token. Mnemosyne’s current K is per-token/head symmetric Int8, not per-channel over time, so it is not even a stronger version. | **No** |
| Mixed-precision layer schedule (`Pyramid` edge/interior) | KVTuner [li2025kvtuner], PyramidKV [cai2024pyramidkv], Ada-KV [feng2025adakv], Kitty [xia2025kitty] | Layer-wise sensitivity and non-uniform budgets are established; fixed first/last-layer protection is a heuristic. Our schedule is not sensitivity-calibrated. | **No** |
| Eviction with importance/sink/window protection and budget tightening | H2O [zhang2023h2o], Scissorhands [liu2023scissorhands], StreamingLLM [xiao2024streamingllm], SnapKV [li2024snapkv], Ada-KV [feng2025adakv], MiKV [yang2024mikv] | Core eviction ideas are prior art. Live tightening under budget is a systems policy feature that must be evaluated, not assumed novel. | **No** for eviction algorithm; maybe an empirical question for live budget tightening |
| Joint eviction + quantization budget allocation | MiKV [yang2024mikv], RDKV [zhang2026rdkv] | MiKV retains evicted tokens at low precision; RDKV formulates joint bit allocation with reverse water-filling. Mnemosyne currently keeps modes separate, so it cannot claim to advance joint allocation yet. | **No current claim**; future work must compare against these |
| Runtime memory-pressure-driven adaptation under hard ceilings | TierKV [shu2026tierkv] (predictive multi-tier), mzCache [yu2026mzcache] (OS/app memory pressure), FlexGen [sheng2023flexgen], CacheGen [liu2024cachegen], PagedAttention [kwon2023pagedattention] | Memory pressure, tiering/offload, adaptive compression to bandwidth, and paged management are all prior art. The specific combination of an explicit managed ledger + opt-in precision ladder + live layer-wise transcoding + audit events on commodity CPU might be an integration/empirical contribution if shown to matter; it is not a new fundamental mechanism. | **No mechanism novelty claim**; candidate empirical contribution |
| CPU-first/portable implementation across x86-64 and ARM64/Metal | TierKV/mzCache target mobile; llama.cpp/MLX/vLLM span hardware; CPU inference engines exist | Rust implementation is not novel; cross-architecture evidence under a shared protocol with hard-budget survival may be a useful empirical contribution, currently unmeasured on ARM64/Metal. | **No implementation novelty**; possible empirical value when measured |
| Weight-dominated budget pressure observation (pilot) | We did not find a reviewed abstract focused on this exact phenomenon; serving-system literature often assumes larger memory pools | This could be a genuine empirical finding/gap **if** confirmed with controlled experiments and a full-text prior-art check. It originated from our pilot observation, not from a published claim. | **Potential research question**, not yet a result |
| **Quality-ordered KV ladder** (prefer `Kivi2Bit` over uniform `Int4`; reject rungs that fail an exact-retrieval probe) | KVTuner [li2025kvtuner] and Kitty [xia2025kitty] already rank precisions by measured quality; MiKV [yang2024mikv] ranks by importance | The *idea* of ordering precisions by measured quality is established. Our specific contribution, if it survives review, is narrower: (a) the **measurement** that on small GQA models **both** 2-bit schemes fail exact retrieval while differing 2.3x in logit fidelity, so a perplexity-only quality floor is insufficient; and (b) the **engineering** of a runtime that refuses to select a rung its calibration forbids, with an explicit refusal event. | **No mechanism novelty**; the empirical observation and the refusal semantics are the candidate contributions |
| **Protocol-compliant repeated-trial throughput protocol with a host-load control** | Benchmark paper [yuan2024kvbench] and the KV-cache review [liu2025kvreview] both call for standardized evaluation; reporting variance is standard practice | Reporting repeats and a host-load control is not novel. The *lesson* that a single-repetition protocol produced three different rankings of the same seven variants on the same binary is a useful cautionary data point for the field, and the accompanying protocol is reusable — but it is process contribution, not scientific novelty. | **No stand-alone novelty**; a reusable protocol and a cautionary measurement |
| Reproducible negative results / artifact instrumentation | Benchmark paper [yuan2024kvbench], review [liu2025kvreview] | Systematic benchmarking and artifact sharing exist; our contribution could be the specific hard-budget protocol and cross-precision/eviction evidence, not the idea of benchmarking. | **No stand-alone novelty** |

## 4. Candidate Scientific Contributions (Conditional on Results)

The following are framed as **candidate** contributions that require evidence. They should not be submitted as claims until the listed experiments pass and survive independent review.

### C1 (Empirical): Hard-budget closed-loop adaptation under an explicit managed memory ledger
**Claim under test:** On commodity CPU inference with weight-quantized models, a closed-loop controller that combines zero-loss mitigations and opt-in layer-wise KV transcoding can complete workloads under hard managed-memory ceilings where static lossless configurations fail, while maintaining traceable guardrails. **Novelty condition:** prior work on adaptive KV compression/paging/offloading (RDKV, TierKV, mzCache, KVTuner) does not already report this specific combination and its failure modes; a full-text search is required. **Evidence needed:** repeated survival runs (H1), comparison to static oracle (H8), quality/latency cost, negative results. **Current status: the claim as written is now contradicted by our own measurement.** The static-oracle grid and the minimum-viable-budget probe (H8, `research/RESULTS.md` §2.11) show that the closed-loop controller's survival floor **equals** the best static configuration's floor in both probed scenarios, and that a static plan chosen offline achieves *better* quality at the same budget in the 0.5B case. The surviving, narrower version of this contribution is therefore: *"closed-loop control under a hard ceiling is **not** necessary for survival in static workloads, and the closed loop must be justified against a realistic — not oracle — static baseline and against workloads that vary across requests."* That narrower claim is **not yet measured**. Not a paper claim.

### C2 (Empirical/Analysis): Pressure signals under weight-dominated budgets
**Claim under test:** Fraction-of-total-budget watermarks misclassify pressure when weights dominate the ceiling, causing avoidable lossy compression; a headroom-relative or growth-rate-relative signal improves the quality–memory frontier at equal compliance. **Novelty condition:** not found in reviewed abstracts, but requires broader search (resource-management/serving literature). **Evidence needed:** controlled comparison of pressure metrics (H7/E8). **Current status:** measured in three runs of the identical protocol (H7 supported for retained precision, compliance, and adaptation count; the throughput component did **not** replicate for the 1.5B and 7B scenarios, and the quality component was **refuted** — see `research/RESULTS.md` §§2.4-2.7). The claim must be narrowed accordingly.

### C3 (Empirical): Iso-byte quality of asymmetric and layer-wise mixed-precision KV on small Qwen2.5 models
**Claim under test:** At matched managed KV bytes, heterogeneous schedules yield better PPL/KL/needle performance than uniform precisions on the tested models, or reveal where they fail. **Novelty condition:** KIVI/KVTuner/Kitty/MiKV/RDKV already study mixed precision; a simple replication/extension on a new setting is incremental unless it reveals a new trade-off or falsifies a common assumption (e.g., “keys always dominate” on small GQA models). **Evidence needed:** matched-byte grid, repeated passages, model sizes, failure analysis. **Current status: MEASURED, on two model sizes, with a refinement and a falsified sub-claim.**

- **The matched-byte grid was run** on `Qwen2.5-0.5B-Q4_0` and `Qwen2.5-3B-Q4_0` (`research/RESULTS.md` §3.5). The finding is a **refinement of the original framing**: heterogeneous schedules *do* beat uniform precisions at matched bytes (`pyramid_int8_4` beats uniform `int4` by 1.87x mean KL on the 0.5B and by 79.8x on the 3B), **but the axis of heterogeneity matters more than heterogeneity itself**. At *identical* bytes, the intra-layer asymmetry (`int8k4v`: Int8 keys + Int4 values) beats the inter-layer heterogeneity (`interleaved_int8_int4`: full Int8 on half the layers, full Int4 on the rest) by **6.07x** (0.5B) and **4.11x** (3B) in mean logit divergence. The effect **replicates on two model sizes**.
- **A common assumption was falsified, and this is the most publishable part of C3 - but the prior-art check (2026-12-16) substantially narrows what can be claimed.** The fixed *edge-protection* heuristic - used by Mnemosyne's own `Pyramid` schedule - protects layers 0 **and** L-1. The per-layer sensitivity measurement (`research/RESULTS.md` §3.6) shows layer 0 is an order of magnitude more sensitive than any other single layer, while **the last layer is not measurably sensitive at all**: at an identical byte budget, protecting layer 0 beats protecting the last layer by **2.10x** in mean KL on the 0.5B and by **25.4x** on the 1.5B. **However:**
  - **KVTuner (ICML 2025) already publishes a per-layer KV-quantization sensitivity ranking in which layer 0 is in the highly-sensitive set and a late layer is in the insensitive set**, and it explicitly states that *"there are not clear heuristic rules based on layer depths to identify layer importance and sensitivity to KV cache quantization."* The general observation is therefore **not novel**.
  - **AsymKV (COLING 2025) is the peer-reviewed precedent for protecting the FIRST layers** (higher bit for the first `l` decoder layers, lower for the rest) - i.e. an edge-protection schedule that does *not* protect the last layer already exists in the literature.
  - **The mechanism is known at the layer level but not connected to layer-wise quantization sensitivity.** *Massive Activations* reports that massive activations *"emerge in the initial layers and start to diminish in the last few layers"* and act as *"fixed but crucial bias terms"* - a plausible mechanism for exactly the measured asymmetry. *KVSink* states that the principles behind preserving sinks under KV quantization *"remain insufficiently understood"*. The synthesis gap (sink/massive-activation origination -> layer-wise KV-quantization fragility) is real but **narrow**.
  - **Contradicting evidence exists.** *TurboAngle* reports the *earliest* layer group as the *least* sensitive for **phi-1.5** - the same size class as this project's 1.5B - under a perplexity metric. The most likely reconciliation is **metric dependence** (this project measures logit divergence; KVTuner measures attention-output error; the contradicting results measure perplexity), and that is testable.
  - **A third model family narrows the claim further (2026-12-16).** On `SmolLM2-360M-Instruct` (Llama architecture) the layer-0 effect is **1.3x** (against 7.58x on the 0.5B and 1144.93x on the 1.5B) and **layer 1** is the outlier at **34.2x**. The *specific* claim "layer 0 dominates" is therefore **Qwen-specific** and is withdrawn as a general statement. What survives across all three families is the **negative** half: **the last layer is consistently among the least sensitive layers, so the "protect the first AND last" heuristic is wrong on every model tested**, and *which* early layer to protect is **model-dependent and must be measured**.
  - **What survives as novel:** the *magnitude* (a single layer costing 10.5x-1130x the baseline), the *isolation of layer 0*, the *last-layer insensitivity*, and the *byte-matched head-to-head falsification of the first+last heuristic* - none of which appears in the literature. **What does not survive:** "early layers are more KV-quantization sensitive than late layers" (KVTuner, AsymKV).
- **But the sensitivity-*aware* alternative is also refuted**, which is a second falsification: the full per-layer ranking is not measurable at this sample size (between-layer variance no larger than within-layer variance; two sweeps of the same model disagree at Spearman rho +0.135), so a schedule built from the ranking is unstable even though it beats its inverted control by 15.2x. **The measured conclusion is therefore narrow and precise: “which layer” is a second-order decision relative to “which KV component”, and the specific layer that matters is the first one, not the last.**
- **What C3 is now:** a two-model-size iso-byte comparison that (a) quantifies the intra-layer-vs-inter-layer trade-off, and (b) falsifies a specific, widely-held scheduling assumption in a way that is actionable. **What it is not:** evidence that a sensitivity-aware scheduler is the right design. The evidence points the other way.
- **The prior-art check was performed on 2026-12-16 and is recorded in `LITERATURE_REVIEW.md` §3.7.** It found that the general early-layer-concentration observation is already published (KVTuner, AsymKV), that the mechanism has known ingredients (massive activations, attention sinks) that have not been connected to layer-wise quantization sensitivity, and that **two contradicting results exist for other models and metrics**. The claims above are scoped accordingly.
- **Still outstanding:** a second model size for the full per-layer *sweep* (only the confirmation experiment has been replicated); **a third model family** (the contradicting result is on phi-1.5, and a Qwen-only claim would be weak); **the same sensitivity ranking under a second metric** (perplexity as well as logit divergence) to test the metric-dependence reconciliation; head-level and channel-level sensitivity; ARM64/Metal replication; and independent reproduction.

### C4 (Empirical/Systems): Transient cost and bounded peak of live layer-by-layer KV transcoding
**Claim under test:** Layer-by-layer transcoding of a populated cache can stay within a documented $O(1/L)$ transient bound and complete inside a tight ceiling, with a measurable latency overhead; when preconfiguration beats it, that is also a finding. **Novelty condition:** online retuning/transcoding cost is not prominently reported in the reviewed abstracts; must check systems papers and KIVI/KVQuant implementation sections. **Evidence needed:** transient ledger telemetry, microbenchmarks, static oracle comparison. **Current status:** analytical design + unit tests; real-model analysis pending.

### C5 (Protocol/Reproducibility): A transparent hard-budget benchmark and artifact
**Claim under test:** Existing KV compression evaluations rarely report managed-ledger vs OS-RSS simultaneously, repeated-trial variance, explicit rejection behavior, and full adaptation traces. **Novelty condition:** benchmark papers [yuan2024kvbench] and reviews already call for standardized evaluation; our addition is a specific protocol and artifact, not the idea of benchmarking. **Evidence needed:** artifact usability, independent reproduction, documented negative results. **Current status:** protocol drafted; artifact partially built; ARM64/Metal pending. **Evidence added this session:** the protocol now includes a **minimum-viable-budget probe** (the smallest ceiling at which each configuration survives), which turned out to be necessary — a pass/fail grid cannot distinguish a policy win from an allocation difference when every static configuration fails. The probe also produced a **documented negative result** (H8: the closed loop bought no survival over an oracle static plan), which is exactly the kind of output this contribution is meant to make publishable.

- **C3b (NEW, 2026-12-16) — A cheap, label-free predictor of per-layer KV-quantization sensitivity.** Over the **full** per-layer profile of three model families (24, 28 and 32 layers), the **absolute dynamic range of the layer's Key cache** predicts which layer is most sensitive to KV quantization: Spearman rho **+0.657 / +0.699 / +0.551**, with the **most sensitive layer identified correctly in 3 of 3 models** (layer 0, layer 0, layer 13). The statistic is reproducible to within 0.12% across three unrelated passages and costs **one forward pass, no labels and no model evaluation**.
  - **What is genuinely new:** the *predictor*, not the sensitivity measurement. Per-layer sensitivity measurement is prior art (KVTuner). What is not prior art is a **label-free, calibration-free procedure that identifies the sensitive layer from a single forward pass** - which is the thing that makes a sensitivity-aware schedule usable at all, since the alternative is a per-model evaluation sweep that costs far more than the schedule saves.
  - **A mechanism claim that goes against the literature reading.** The *massive activation* / *attention sink* literature predicts **outlier structure** as the cause of layer fragility. The measurement says otherwise: the **outlier factor** (`max_abs / RMS`) is a weak and inconsistent predictor (**+0.139 / +0.337 / +0.077**), and the **Value scale** is **anti**-predictive (**-0.560 / -0.472 / -0.127**). The predictor that works is the **absolute magnitude** of the Keys. **So the project's mechanism claim is signal magnitude, not massive activations** - a claim that is *in tension* with the framing the literature would invite, and one that therefore needs independent replication before it is asserted.
  - **The payoff result.** A schedule built **only** from the free statistic was compared at an **identical byte budget** against the byte-matched Pyramid heuristic, the intra-layer key/value asymmetry, and an **inverted-ranking control**. The control arm confirms the predictor carries real information: the inverted ranking is **14.12x / 264.00x / 5.07x** worse in logit divergence, worse in **3 of 3 passages on all three models**. The predictor-derived schedule **beats the byte-matched Pyramid heuristic** on logit divergence on all three models (2.11x / 3.21x / 5.02x) while costing one forward pass and no labels. The intra-layer key/value asymmetry remains ahead on logit divergence.
  - **What this means for the novelty claim:** the *procedure* (identify the sensitive layer from one forward pass, protect it, drop the last layer) is new and cheap. The *schedule* it produces is **not** the best one this project knows of. **The honest contribution is the predictor and the measurement, not a winning schedule.**
  - **A methodological finding that came out of a retracted claim, and is worth more than the retracted claim.** The perplexity measurements in the §3.6 experiments were computed over **one token**, which produced an apparent *systematic disagreement* between logit divergence and perplexity (RESULTS.md §3.6.18). The disagreement was **an artifact**, and at a proper window of 144-429 tokens the two metrics **agree** on the ordering on both Qwen models (3 of 3 corpora each). But the re-measurement surfaced something the retracted claim got wrong in a *useful* way: **on `SmolLM2-360M` the perplexity metric compresses a 4.9x logit-divergence difference into under 11% (and into 0.3% on one corpus), so a perplexity-only evaluation would have accepted a badly-wrong layer allocation.** *The choice of quality metric determines whether the measurement can detect a bad schedule at all* - which is a citable, evidence-backed argument for reporting both, and a concrete defect in how the field evaluates KV-cache schedules (the literature perplexity numbers are usually over a short prefix). **The window size is now recorded in every artifact this project produces.**
  - **Fourth model family, and a falsification of the project's own claim.** The predictor identifies the most sensitive layer correctly on `Qwen2.5-7B-Q4_0` as well (layer 0, KL cost **2163x** the uniform-`int8` baseline; top-3 overlap 3 of 3; rank correlation +0.418), and the outlier factor on the 7B is **+0.018** - useless - while the Value scale is **-0.345** - anti-predictive - exactly as on the three smaller models. **The top-1 hit rate across four model families spanning two architectures and 0.36B-7B parameters is 4 of 4.** On the 7B the **last layer is the second most sensitive of 28** (74.61x) and the free statistic identifies it, so **the "protect the first AND last" heuristic is *right* on the 7B and wrong on the three smaller models**. The claim this project can make is therefore *not* "the heuristic is wrong" but **"the heuristic is model-dependent, and one forward pass with a free statistic tells you which case you are in"** - which is a stronger and more defensible statement than any fixed alternative rule.
  - **A FULL-TEXT PRIOR-ART REVIEW (2026-12-16) RE-SCOPED THIS CLAIM, AND DAMAGED ONE OF ITS COMPONENTS.** The §3.7 check read **abstracts**; §3.8 of `research/LITERATURE_REVIEW.md` reads the **primary texts** (the KVTuner PDF was downloaded and every quote located with `pypdf`, page numbers given). The consequences are recorded here in full because they are the kind of finding that must not be softened:
    - **The 7B last-layer observation is ALREADY PUBLISHED and is therefore NOT a contribution of this project.** KVTuner reports it for the same model family: *"Note that in the 8-bit key cache quantization precision, only the first layer-0 and last layer-27 show significantly high errors"* (Appendix F, Figure 16 caption, PDF p. 31, `Qwen2.5-7B-Instruct`). This project's §3.6.20 result is an **independent confirmation by a different method**, not a discovery. **The last-layer claim is withdrawn as novel** and the remaining contribution is the **model-dependence** (the rule is right on the 7B and wrong on the 0.5B and 1.5B), which KVTuner's own Appendix B (PDF p. 17, *"Statically retaining the first or last several layers with more sparse budgets ... may not general well"*) and Appendix D.2 (PDF p. 19, *"there are not clear heuristic rules based on layer depths"*) already make space for.
    - **The mechanism claim gains published support at channel granularity.** MixKVQ states the dynamic-range principle explicitly: *"The scaling factor s, which is determined by the dynamic range of the tensor, serves as a direct proxy for its quantization sensitivity."* The project's mechanism claim is therefore **not new as a principle**; what is new is the **layer axis**, the **one-forward-pass** procedure, and the **measurement that the outlier factor is the wrong statistic**.
    - **The mechanism claim also gains a serious objection.** RateQuant reports that *"gradient-based head importance yields a 1.07 PPL improvement over activation-based importance at 3.5 bits"* and that *"gradient-based sensitivity is the correct proxy ... [whereas] activation-based proxies bound only forward-pass error amplification"* (PDF pp. 2, 4). A negative-result preprint goes further: *"Offline attention error and per-head probes did not identify the bit-width, so we would not set it without an end-to-end run"* (PDF p. 9). **The project's statistic is an activation-based proxy, so this is the sharpest available threat to its central contribution**, and the project must answer it head-on rather than omit it.
    - **The nearest prior work on the exact procedure is peer-reviewed.** ARKV (IEEE CCGrid 2026; the arXiv comments field still claims 2025, which the publisher record contradicts) computes per-layer statistics from a short prefill with no labels and no evaluation - *"ARKV estimates the original quantization (OQ) ratio of each layer by computing statistical scores such as attention entropy, variance and kurtosis"* - but with a different statistic (attention shape, not KV magnitude) and a different decision (a tri-state token budget, not a per-layer bit-width). **Kitty** (MLSys 2026) uses a magnitude heuristic in a single pass, but at channel granularity.
    - **Net position after the review:** the *predictor* (a per-layer **magnitude** statistic, `max_abs/qmax`, from one forward pass, with no labels and no evaluation, that identifies the most KV-sensitive layer) is **not found in prior work** and remains claimable **provided** ARKV, Kitty, MixKVQ, RateQuant, Quantize What Counts and the negative-result preprint are cited and the axis distinctions stated. **The observation that the last layer is fragile on a 7B is withdrawn as novel.**
  - **The predictor is stable across prompts, sequence lengths and quantizers (§3.6.23).** The precondition that the statistic must not depend on the input was untested until now. Over **eight deliberately heterogeneous prompts** (source code, a legal contract, poetry, a group-theory proof, a shell session, a biology exposition, a JSON configuration, a history essay), the per-layer ranking has a **minimum pairwise Spearman of +0.872** across all four models, the top layer's statistic varies by at most **0.0079** in absolute terms (**0.25%** of its magnitude), and the **top layer is unchanged** under `int8`, `int4` and `int8k4v`. A **sequence-length ladder** from 227 to 2207 tokens does not move it. **One negative result:** on `SmolLM2` the exact winner splits four-and-four between layers 15 and 16, because the sensitive layers there form a cluster rather than a peak - so the *exact* top-1 identification is **prompt-dependent** on that model and the claim there is about the region.
  - **The engineering contribution, separated from the science (§3.6.24).** Mnemosyne now **derives the per-layer precision schedule at runtime** from the measured Key dynamic range: `--kv-profile auto` runs one calibration prefill, selects the layers with the widest range, and builds a `LayerList` schedule. The derived schedule is **bit-identical** to the hand-specified one for the same selection on all three tested models (perplexity 2.830750019040 / 2.444096429855 / 1.861403051370, at the same 4992 / 11200 / 16640 bytes per token). **This is an engineering contribution and is recorded as such** - the *idea* is the scientific result above, the Rust implementation is not, and **the scientific claim does not depend on the implementation being in Rust**: the measurement (a quantization scale) is framework-independent, and the same procedure would work in any framework.
  - **The mechanism claim is now supported by a SEPARATING test, not by a correlation between two correlated statistics (RESULTS.md §3.6.25).** §3.6.16 argued for magnitude from the fact that the outlier factor (`max_abs / RMS`) predicts poorly while the Key scale (`max_abs / qmax`) predicts well - but the scale *contains* the outlier, so that was suggestive rather than decisive. The new test measures statistics designed to separate the two explanations and correlates them against the **measured** per-layer sensitivity:
    - `k_rms` (the RMS of the Keys - **no maximum at all**, so it cannot see an outlier) reaches **+0.498 / +0.547 / +0.529 / +0.490**, identifies the most sensitive layer in **3 of 4** models, and is the **best statistic on the 7B** (+0.490 against +0.418 for the raw maximum). **So the fragility profile is carried by how large the Keys are, not by outlier structure.**
    - The **outlier-structure** statistic `k_outlier_factor` ranks at **+0.139 / +0.337 / +0.077 / +0.018** and **identifies the most sensitive layer in 0 of 4 models** - it points at the wrong layer every time.
    - **The refinement, which matters for the claim's precision:** the *typical* magnitude (`k_rms`, and the median of the per-channel maxima at +0.491 / +0.359 / +0.470 / +0.400, 3 of 4) describes the fragility **profile**, while the **raw maximum** - which is exactly what a per-token symmetric quantizer's scale is set by - is what identifies the single **worst** layer (**4 of 4**). Notably the **90th percentile of the per-channel maxima is the worst magnitude statistic** (+0.243 / +0.156 / +0.090 / +0.456, 2 of 4), because it is the one most contaminated by the outlier channel.
    - **A correction, recorded because it was this project's own error:** the first version of this claim rested on a `percentile` helper that compared each element's *value* against a *rank threshold* instead of taking the element at that rank. The two statistics it produced were neither a median nor a 90th percentile. The affected numbers and the narrative built on them were **withdrawn**, the helper was fixed, a **unit test that fails against the defective implementation was added and verified**, and the whole experiment was **re-run**. The figures above are the corrected ones. See `research/AI_USAGE_DISCLOSURE.md` for the tenth recorded AI-caused error.
  - **Scope:** a moderate correlation, not a law. The predictor gets the **top** of the ranking right and the **middle** wrong. The claim is about *ranking* and *top-1 identification*, not about predicting a layer's sensitivity magnitude. **(Sharpened by §3.6.23: the *exact* top-1 layer is prompt-stable on the three Qwen models but NOT on `SmolLM2`, whose sensitive layers form a near-tied cluster - so the claim is "the region of sensitive layers" there, not the layer. The "4 of 4 top-1" figure is restated as "3 of 3 Qwen models, prompt-stable; the SmolLM2 hit is prompt-dependent".)**
  - **The mechanism claim is now supported by a CAUSAL INTERVENTION, and the intervention partly CORRECTED the original story (§3.6.29).** The separating test above is still a **correlation**: a layer statistic is measured on real Keys and correlated with the measured fragility, which cannot separate two explanations that co-vary in real models. A controlled intervention can. Starting from the **real post-RoPE Keys** of every layer, the probe constructs a **scaled** variant (every Key multiplied by 4, so the RMS and the maximum both grow by 4 and the outlier factor `max/RMS` is **unchanged** - the pure-magnitude intervention) and a **spiked** variant (a few **within-token** spikes injected, 1.56% of the channels of the middle token, with the bulk scaled down so the **RMS is held fixed** while `max/RMS` grows 8x - the pure-outlier intervention), and quantizes each under **per-token symmetric** (this project's regime) and **per-channel symmetric** (KIVI-style) quantization, measuring both the **relative** and the **absolute** reconstruction error. Measured on **two** models (`Qwen2.5-0.5B` and `SmolLM2-360M`); artifacts `benchmarks/baselines/m4_magnitude_vs_outlier_ablation_windows_x86_64.json` and `benchmarks/baselines/m4_magnitude_vs_outlier_ablation_smollm2_360m_windows_x86_64.json`; probe `research/probe_magnitude_vs_outlier.py`.
    - **What was confirmed.** A symmetric quantizer is **exactly scale-invariant in the relative error** (**1.00x** on both models, under both quantizers), and the **absolute** error is **exactly proportional to the magnitude** (**4.00x** on both models, under both quantizers). The absolute error is the quantity that enters a residual stream whose scale is set by the whole network, not by this layer - so the layer-level magnitude story survives in exactly the form the correlation could **not** distinguish: *a large-magnitude layer injects a large **absolute** error into a fixed-scale residual stream*. Any mechanism story of the form "big numbers are relatively more damaged" is refuted.
    - **What the intervention corrected.** The original framing - "the outlier structure does not matter" - was **too strong**. The layer-level outlier factor failed because it measures **between-token** dispersion, and the **within-token** factor is the better-posed statistic. Under **per-channel** quantization the within-token spike is **4.49x** (0.5B) and **6.35x** (`SmolLM2`) more damaging than under per-token symmetric quantization, which **reverses** the original story's implicit conclusion that outliers are irrelevant. The project statistic nevertheless remains the better statistic on both models tested: the **within-token** factor - the quantity that actually governs the relative error of a per-token symmetric quantizer, and which this project had never measured before - correlates at **+0.603** (0.5B) and **+0.394** (`SmolLM2`) against **+0.657** and **+0.551** for the project statistic, and identifies the peak layer on **neither** model (it picks layer 1 against a measured peak of 0, and layer 6 against a measured peak of 13). **So the claim is now a statement about PER-TOKEN symmetric quantization, and it does NOT transfer to the per-channel (KIVI-style) regime.**
    - **What did NOT replicate, and is reported with the same prominence.** The **per-token** effect of a within-token spike is **model-dependent**: it raises the relative error by **1.88x** on the 0.5B but **lowers** it by **0.76x** on `SmolLM2`. The reason is the intervention itself - holding the RMS fixed forces a coarser step on the one spiked token, while the compensation scales every **other** token down, and by scale invariance a smaller token has a smaller absolute error. **The robust, replicating statement is the per-channel-over-per-token ratio (4.49x / 6.35x), not the per-token spike effect.** The causal evidence also covers **two** models, not the four the predictor is measured on: the **1.5B and the 7B have not been measured with this probe.**

## 5. Explicitly Not Claimed

- Not claiming “first adaptive KV runtime” (prior work on adaptive eviction/quantization/tiering exists).
- Not claiming “first mixed-precision KV cache” (MiKV, KVTuner, Kitty, RDKV are prior art).
- Not claiming “first paged KV cache”, “first quantized KV cache”, or “first KV eviction”.
- Not claiming Rust or SIMD as a research contribution.
- Not claiming that a journal/conference will consider this novel before a systematic search and independent peer review.
- Not claiming any published number as our own; our numbers are separate and measured on different hardware/software.
- Not claiming that the initial M4 pass proves the hypotheses; most experiments lack repetitions, iso-byte matching, sensitivity calibration, or hardware diversity.
- Not claiming that the implemented **quality guardrail** (`QualityCalibration`, `require_retrieval_safe`, explicit refusal) is novel: offline calibration tables and quality floors are common in serving systems, and the specific mechanism here is an engineering composition of known ideas. It is reported as an **engineering contribution** that makes a previously inert interface field enforceable, and the *measurement* that motivated it — that both 2-bit KV schemes fail exact retrieval on small GQA models while differing 2.3x in logit fidelity — is a separate empirical observation that still needs a systematic prior-art check.
- Not claiming that a memory budget and a quality floor can always be satisfied jointly: the measurements show they often cannot, and the guardrail's value is in making that conflict **explicit and refusable**, not in resolving it.

## 6. Prior-Art Search Gaps To Close Before Any Submission

1. **Full-text reading** of RDKV, TierKV, mzCache, KVTuner, Kitty, MiKV, KIVI, KVQuant, KV cache compression benchmark and survey, including appendices/implementation sections for transient memory and online decisions.
2. **Systems venues** (OSDI, SOSP, ASPLOS, MLSys, NSDI, ATC, MobiSys/MobiCom, EuroSys) beyond arXiv-indexed papers: memory-pressure control, tiered KV caching, GPU–CPU offloading, ML serving schedulers.
3. **Search terms not yet exhausted:** “KV cache budget constraint”, “memory-aware KV cache”, “KV cache compression under memory limit”, “closed-loop memory management LLM”, “online KV precision adaptation”, “KV cache quantization under hard memory budget”, “resource-adaptive inference”, “LLM serving memory pressure”, “unified memory LLM inference”, “adaptive bit allocation KV cache”.
4. **Related mechanisms:** attention-head budget allocation, channel-wise precision boost, low-rank KV compression, KV quantization with outlier preservation, token importance prediction, recomputation/swap policies. Some of these (Kitty, TierKV, mzCache) are already in the review; others may exist.
5. **Negative-result literature:** papers reporting when adaptive/quantized KV fails or when simple baselines suffice. Our search did not systematically target negative results; doing so is necessary to avoid rediscovering known failures.
6. **Citation checks:** verify every BibTeX entry against the final published version (some arXiv-only preprints may have been accepted since the search date), including exact author order, venue, and DOI.

## 7. Positioning Statement (Draft, Conditional)

If the planned experiments support them, the strongest defensible positioning is: *“We present a reproducible empirical study and open artifact examining closed-loop memory-budget control for LLM inference on commodity hardware, with explicit managed-memory accounting, opt-in lossy KV adaptation, and an analysis of when adaptive control helps or hurts relative to static configurations. We characterize the behavior of existing compression mechanisms under weight-dominated budgets and report negative results alongside positive ones.”* This would be an **empirical systems** contribution, not a claim of a new compression algorithm or a new language runtime. If the controlled experiments show static baselines match adaptive control or that published mechanisms do not transfer, those negative results must be the headline, not buried.

No paper claiming successful results should be written until: (a) hypotheses have been tested with the protocol, (b) a stronger prior-art review is complete, (c) results have been reproduced by someone other than the agent that produced them, and (d) an independent human reviewer has checked citations, code, and claims.


## 8. Goal-v2 Contribution Assessment (workshop paper scope)

`research/WORKSHOP_PLAN.md` (v2) narrows the deliverable to one 4-page
workshop paper with a single central question: *can existing quantization
metadata predict layer-wise KV-cache sensitivity without gradients,
attention-map extraction, or configuration search?* This section assesses the
novelty of that contribution against the same rules as §1.

### C6 (Empirical + Mechanistic + Systems): One-pass layer-sensitivity estimation from existing KV quantization scales

**The contribution.** Under symmetric per-token KV quantization the runtime
**already** computes a per-token Key scale $s_{l,t}$ for every layer and
token. The contribution is that the layer mean $S_l = T^{-1}\sum_t s_{l,t}$
predicts which layers are fragile under that quantization, ranks the measured
per-layer fragility at $\rho \in [0.418, 0.699]$ across **five** models of **three** model
families, and identifies the measured peak layer in **4 of 5**. The fifth,
`TinyLlama-1.1B`, is the second model on which **no statistic identifies the
peak**, because its fragility profile is a cluster of near-ties. All of this
comes from **one forward pass over 128 tokens**, with no gradients, no
attention probabilities and no configuration search.

**The three pillars, and what each is worth.**

1. *Empirical*: the prediction holds across models, prompts, context lengths
   and weight formats, and the mechanism is **magnitude**, not outlier
   structure (`k_outlier_factor` identifies the peak in 0 of 5 models).
2. *Mechanistic*: the separating experiment is what turns a correlation into
   a method, and it is the part that distinguishes this from "we found a
   number that correlates". The **causal ablation** (§3.6.29) goes one step
   further and intervenes on the Keys themselves, which turns the mechanism
   from a correlational separation into a **statement about what the quantizer
   does** - and corrects part of the original story in the process.
3. *Systems*: the statistic reads metadata the quantizer writes anyway, so the
   method is FlashAttention-safe by construction and needs no attention-kernel
   instrumentation.

**The head-to-head against the one-pass competitors (measured & revised 2026-12-17, §3.6.28).**
After fixing the causal-mask/`q=0` attention bug (`research/check_attention_stats.py`) and
expanding to **all three architectures** (`Qwen2.5-0.5B`, `SmolLM2-360M`, `TinyLlama-1.1B`),
every proxy is well-defined on all 3 models: pooled Spearman $\rho$ is **+0.617** ($S_l^2$)
and **+0.598** ($S_l$; Key RMS **+0.549**) versus **+0.324** for `RateQuant`-style `Q` norm,
**+0.185** for the best causal `ARKV`-style attention stat (`attn_entropy_max`; `attn_variance_max`
drops from the buggy `+0.455` to **+0.032**), **+0.097** for the outlier factor, and **-0.060**
for `V` norm (which flips sign across models: `-0.545`, `-0.145`, `+0.510`). Rust and PyTorch
implementations of $S_l$ agree at Spearman **+0.990 / +0.999 / +0.995**.

**The mechanism, measured causally across all three families (revised 2026-12-17, §3.6.29).**
After fixing the Layer-0 spike-energy overflow bug (`research/check_causal_ablation.py`), all
**3 model families** (`0.5B`, `SmolLM2-360M`, `TinyLlama-1.1B`, 78/78 layers) replicate cleanly:
`4x` rescaling leaves relative error at **1.00x** and scales absolute error by **4.00x**; an
RMS-conserving `4x` spike hurts all 78/78 layers modestly under per-token symmetric quantization
(**1.28x / 1.33x / 1.25x**) versus **3.54x / 4.66x / 3.95x** under per-channel (`KIVI`-style)
quantization (**2.76x / 3.50x / 3.16x** ratio). Within-token `max/RMS` correlates at
**+0.603 / +0.394 / +0.383** (0/3 peak hits), trailing $S_l$ on every model. The earlier
"SmolLM2 per-token 0.76x did not replicate" claim was an artifact of the Layer-0 RMS-overflow
bug and is withdrawn.

**What is explicitly NOT claimed (extends §5 to this contribution).**

- Not claiming "keys matter more than values", or any weight-norm or
  magnitude principle - `Quantize What Counts` (Findings of ACL 2026), `KIVI`
  (ICML 2024) and `KVQuant` (NeurIPS 2024) already establish those.
- Not claiming "automated per-layer KV precision allocation" as a concept -
  `KVTuner` (ICML 2025), `KVmix` (AAAI 2026) and NVIDIA AutoQuant KV already
  do that.
- Not claiming the 7B layer-0 / last-layer observation - `KVTuner` published
  it; our contribution is that the depth heuristic **fails on three of four
  primary models**, which is a model-dependence finding and not a discovery.
- Not claiming that the gradient-free statistic beats a gradient-based
  criterion. `RateQuant` reports that gradient-based selection beats
  activation-based selection by 1.07 perplexity points; no gradient
  comparison has been run here, so no claim is made about the two. The
  claim is scoped to the **deployment-time, zero-backward** regime.
- Not claiming a new quantization scheme. The mechanism claim covers
  **per-token symmetric** quantization only.
- Not claiming that the mechanism transfers to the **per-channel (KIVI-style)**
  regime. The causal ablation (§3.6.29) measures that regime across all three
  families and shows within-token outliers are **2.76x–3.50x** more damaging
  under per-channel quantization than under per-token symmetric quantization.

**The weakest link, stated plainly.** `W3` and `W6` now cover **three model
families** (`0.5B`, `SmolLM2-360M`, `TinyLlama-1.1B`), but `1.5B` and `7B`
remain unprobed (no local safetensors weights). Single-layer peak selection
fails on near-tie profiles (`SmolLM2` 15:16 split; `TinyLlama` 0/all peak
hits), `W1` powered needle and `W2c` WikiText-2 cover `Qwen2.5-0.5B` only,
and the `RateQuant` gradient baseline remains unmeasured.

## 9. Journal Upgrade Assessment (`P0–P5`, 2026-12-17)

Following an independent scientific audit of commit `098d207` (which surfaced
the conditional K-vs-V separation: $\bar{\rho}(\Sl, F_{K|V4}) = +0.601$ vs.\
$\bar{\rho}(\Sl, F_{V|K8}) = +0.031$ across five models, and showed that
uniform `K8V4` beat joint `12×K8V8` at `4,992 B/tok` in token-weighted pooled
WikiText-2 PPL: `14.70` vs.\ `15.80`), the journal manuscript
(`paper/journal_draft.tex`) pivots to a sharper, defensible thesis:

### C7 (Journal Candidate): Scale-Guided Key Precision Allocation Below Uniform `K8V4`

- **Algorithmic contribution (new axis of allocation):** At tight sub-`K8V4`
  memory budgets, allocating every byte above `K4V4` exclusively to **Key-only**
  upgrades (`2k × K8V4`) on the top-$2k$ scale-ranked layers matches joint K+V
  (`k × K8V8`) byte-for-byte while protecting twice as many layers. On held-out
  `wiki.test.raw` (strictly calibrated on disjoint 128-token `wiki.valid.raw`),
  `scale_key` beats byte-matched `scale_joint` on **5 of 5** tested model-budget
  cells across 4 models and 3 families (`Qwen2.5-0.5B` `20.46` vs `23.19` at
  `4,224 B/tok` and `22.96` vs `30.15` at `3,840 B/tok`; `SmolLM2-360M` `13.77`
  vs `14.27`; `Qwen2.5-1.5B` `11.99` vs `12.14` where `K4V4` collapses to
  `46,424`; `TinyLlama-1.1B` `9.63` vs `9.75`), and wins #1 outright over
  `first`, `edges`, `random` (even keeping L0 and L0+L8), and `inverted` on
  **4 of 5** cells (`TinyLlama-1.1B` saturates within `0.003 nat/tok` of random
  as predicted by its narrow `0.065 nat/tok` dynamic range and dominant
  `||Q_l||` variance).
- **Mechanistic closure (directly answering the `Q'=Q/4, K'=4K` counterexample):**
  Live forward-pass perturbations (`j2_causal_chain_*.json`) verify
  $S_l \to \|\Delta K\| \ge +0.986$, positive $S_l \to \|Q\|$ coupling on real
  weights (`+0.259 / +0.170 / +0.340`), $S_l \to \|\Delta(QK^\top/\sqrt{d})\|
  \in [+0.793, +0.951]$, quadratic $\alpha$-scaling (`4.06x–4.19x`), and explain
  `TinyLlama-1.1B` via `||Q_l||` variance (`||Q||·||K|| -> KL = +0.626` vs
  `S_l = +0.444`).
- **Gradient-baseline closure (directly answering `RateQuant` and `KVmix`):**
  Across 11 disjoint held-out WikiText-2 + Rust-code documents (176 positions/model,
  `j2_multipos_kl_and_baselines_*.json`), zero-gradient `M_2(l)` (`+0.713` macro
  $\bar{\rho}$, `+0.686` interior) and `S_l` (`+0.698`, `+0.667` interior)
  beat full-backward `Fisher Diag` (`+0.580`), `KVmix Grad-K` (`+0.320`), and
  $O(T^2)$ `ARKV` composites (`+0.182`), capturing `94.8%` of full-backward
  `RateQuant Taylor` (`+0.752`) with zero backward passes.
- **Systems contribution (separated cleanly from science):** Zero-dequantization
  `ManagedKvCache::layer_kv_scales_only()` cuts metadata scoring `109.8x–220.9x`
  (`22–62 µs`), runs `29.35x–34.62x` faster than actual complete in-RAM
  `L+2`-pass offline KL sweeps (replacing the invalid `216x` extrapolation),
  and preserves raw-bit `f32::to_bits()` logit identity (`j4_fair_calibration_bench_windows_x86_64.json`).
- **Explicit non-claims retained:** Not claiming novelty for Key>Value asymmetry
  itself (`KIVI`, `KVQuant`, `Quantize What Counts`), not claiming novelty for
  per-layer mixed precision as a concept (`KVTuner`, `KVmix`, `AutoQuant KV`),
  not claiming transfer to per-channel quantization, and not claiming GPU/Apple
  Silicon measurements yet.

## 10. Modern 2025–2026 Journal Reframing Assessment (`J5–J6`, 2026-12-17)

Following a second independent review confronting `MixKVQ` (ACL 2026), `TurboAttention` (MLSys 2025), `QFeM`, `FlattenQuant`, `LuWu` (CIKM 2026), and `MultiAlloc`, we reframed `paper/journal_draft.tex` around **"When Are Quantization Scales Enough?"** (RQ1, RQ2, RQ3) and expanded evaluation to **eight models spanning six architectural families (2024–2026)**, including `Qwen3-1.7B`, `Qwen3-4B-Instruct-2507`, `SmolLM3-3B`, `Phi-4-mini-instruct`, and `google/gemma-4-E2B-it`:

### C8 (Modern Reframing — Empirical Envelope + Granularity Resolution)
1. **RQ1 — Empirical Envelope & Two Exact Failure Boundaries:**
   - **QK-Norm refutation (`Qwen3-1.7B/4B`):** Directly resolves the open `QK-Norm` limitation from §9: per-head `QK-Norm` does *not* flatten $S_l$ (`17.86x` / `19.90x` spreads; `P1` Spearman `+0.818` / `+0.627`; `top50` `93%` / `72%`) because learned `k_norm.weight` RMS (`4.08x` on `1.7B`, `+0.756` alone) and within-token crest factor (`+0.653` on `4B`) jointly preserve the multiplicative decomposition $S_l = \mathrm{RMS}(K)\cdot\kappa_l / q_{\max}$.
   - **Automatic RoPE/NoPE separation (`SmolLM3-3B`):** $S_l$ separates 27 RoPE layers from 9 NoPE layers automatically (`2.54x` mean scale matching `2.77x` Key KL gap; selects 18/18 RoPE and 0/9 NoPE layers; `P1` wins #1 outright on held-out PPL at `15.43` vs `15.44` First, `15.51` `P4`, `15.87` Joint, and `16.40` Edges).
   - **Boundary #1 (Flat-Scale Regime — `Phi-4-mini`, `Spread(S_l) = 2.29x`):** Explicitly documents that when calibration spread drops below `~2.5x`, `P1` degrades (`+0.190`; PPL `18.69` trailing `First` `18.38`) and Query-weighted `P4` becomes anti-correlated (`-0.177`, `0/8` top-25%; PPL `19.36`, worse than inverted `18.75`). Yielding a zero-cost runtime diagnostic (`Spread(S_l) < 2.5x => depth_first fallback`).
   - **Boundary #2 (Heterogeneous Geometry + `V-Norm`/`K=V`/KV-Sharing — `Gemma-4-E2B`, 2026):** Explicitly documents that dual `head_dim` (`256` sliding vs `512` global) inverts raw per-coordinate $S_l$ (`-0.273`), flat sliding `k_norm.weight` (`1.10x`, sliding spread `1.44x`) confirms the flat-scale boundary (`depth_first = +0.643`), AND **`V-Norm` + `K=V` tying + 20/35 KV-sharing breaks the classical "Keys > Values" assumption itself** (`base_k8v4 = 1.59 nats` vs `k8v8 = 0.08 nats`, global `V_KL = 0.430 > K_KL = 0.330`, peaking at shared global source `L14` `V_KL = 0.511`).
2. **RQ2 — Confronting `MixKVQ` (ACL 2026) Across Granularities:**
   - Reproduces `MixKVQ`'s low within-layer channel Pearson correlation (`mean r = 0.008–0.231`) across all 8 models while demonstrating that at **layer** granularity, multiplying by Query (`P3`, GQA-aligned `P4`) *hurts* Spearman correlation on **6 of 8 models** (because layer-wise `P2_Q_rms` is weakly or negatively correlated with downstream KL on 7 of 8 models: `-0.399` to `+0.263`).
3. **RQ3 — Cross-Generation Key-Only Allocation & Fair Systems Cost:**
   - Key-only `2k × K8V4` beats byte-matched Joint `k × K8V8` on **9 of 9 model-budget cells across 8 models and 5 families**, while opt-in streaming GQA `P4` costs only `+2.20%–+2.95%` overhead over `auto_fast` (`29.35x–42.73x` matched speedup vs complete `L+2`-pass sweeps across 6 models, `22–85 µs` scoring, exact `f32::to_bits()` logit identity).
- **Explicit non-claims:** Not claiming universal superiority over `MixKVQ` at channel granularity (different axes!), not claiming `Gemma-4` native Rust execution (PyTorch boundary probe only), not claiming `>= 7B` modern BF16 sweeps (exceed local `15.77 GiB` RAM), and not claiming GPU/Apple Silicon verification.

## 11. J7 Major Revision Positioning (`2026-12-22`)

Following the forensic review of commit `fe8cb24`, `paper/journal_draft.tex` separates its contributions strictly into three testable axes under exact managed byte equality (`2k×K8V4` vs `k×K8V8` vs `2k×K4V8`):
1. **Primary Scientific Contribution — Bit Allocation vs. Layer Selection Decomposition:** In a zero-leakage `tune -> validation -> sealed test` study ($N=220$ untouched Wikipedia articles across 5 cells incl. held-out `SmolLM3-3B` and `Qwen3-4B`, Holm--Bonferroni controlled), Key-only bit allocation is verified as the dominant, universal gain (5/5 sealed cells $p_{\mathrm{Holm}} \le 0.009$, 100% LOO; 80-article QA $48/80$--$53/80$ vs $4/80$ Joint and $0/80$ `K4V8`, $p=0.0001$; 2K retrieval `60.4%–66.7%` vs `8.3%` Joint, $p=0.0012$; and 4K retrieval `70.0%–83.3%` vs `40.0%` `First_key` $p=0.029$ and `20.0%` Joint $p=0.015$).
2. **Three-Tier Calibration-Compute Frontier & Causal-Prefix Query Resolution:** Reconciles `MixKVQ` at layer granularity by showing that while naive same-token $P_4$ hurts KL correlation on 6/8 models, **causal-prefix GQA-aligned $P_4^{\mathrm{causal}}$** (+2.20%–+2.95% prefill overhead, zero $O(T^2)$ attention maps) wins #1 on all 4 high-spread sealed cells including both held-out 3B–4B architectures ($p_{\mathrm{Holm}} \le 0.036$), whereas **threshold-free RRF** (0% extra cost) wins #1 on flat-scale `Phi-4-mini` ($p_{\mathrm{Holm}}=0.0008$), and both dominate $O(T^2)$ local attention replay (catastrophic collapse) and Tier-3 local swaps (overfit at 50% budget).
3. **Corrected Architectural Boundary (`Gemma-4-E2B-it`) & Audit Integrity:** Retracts the erroneous "$K=V$ tying" attribution (verified `attention_k_eq_v = false`, separate `v_proj`), establishes via a common-baseline $2{\times}2$ factorial that pure Value degradation exceeds Key degradation by `2.19x` overall (`3.72x` global), separates QA metrics (`Answer Containment` / `Whole-Line EM` / `Untruncated F1`), measures true weight-gradient `KVmix` and squared-gradient `RateQuant` alongside upgrade-direction asymmetry, and enforces all claims via `research/check_journal_claims.py`.



