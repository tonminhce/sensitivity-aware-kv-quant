# Literature Review — Budget-Constrained Adaptive LLM Inference on Commodity Hardware

> **Status:** Working research document (not a paper draft). Literature verified 2026-12-15.
> **Scope:** Adaptive KV-cache quantization, dynamic eviction, mixed-precision and layer-wise allocation, heterogeneous/tiered execution, memory-pressure management, and on-device inference.
> **Companion files:** [`RESEARCH_QUESTIONS.md`](RESEARCH_QUESTIONS.md), [`NOVELTY_ANALYSIS.md`](NOVELTY_ANALYSIS.md), [`references.bib`](references.bib).

## 1. Review Method and Evidence Boundary

This review was compiled by searching arXiv, conference proceedings, and ACM metadata on 2026-12-15, followed by fetching and reading the arXiv abstract pages for the cited papers. For each paper we recorded title, authors, date, and any venue information stated on the arXiv page; where a peer-reviewed venue could not be verified from those sources, the reference is cited as arXiv only. This is currently an **abstract-level review**, not a full-text systematic review. Claims in the tables below therefore summarize what each paper reports in its abstract and should be re-checked against the paper PDFs and appendices before submission. Search coverage is biased toward English-language arXiv-indexed work and may miss recent workshop papers, non-arXiv systems papers, and work published after the search date.

The review deliberately separates (a) mechanisms reported by prior work, (b) mechanisms implemented in Project Mnemosyne, and (c) scientific claims that remain to be tested locally. Project Mnemosyne does not claim novelty for individual mechanisms such as asymmetric KV quantization, token eviction, or paged memory management; several already have substantial prior art.

### 1.1 Citation verification status (2026-12-15, second pass)

All 24 bibliography entries were re-verified against primary sources after the first compilation:

- **19 arXiv entries**: each identifier was checked against the live arXiv abstract page *and* the arXiv API. Title, first author and total author count matched the BibTeX in every case.
- **Venues**: confirmed from the arXiv `comment` field (KIVI → ICML 2024; KVTuner → ICML 2025; Ada-KV → NeurIPS 2025; KVQuant → NeurIPS 2024; StreamingLLM → ICLR 2024; LLM-in-a-flash → ACL 2024; mzCache → MobiCom 2026) and from the NeurIPS proceedings site for H2O (NeurIPS 2023) and SnapKV (NeurIPS 2024). The mzCache DOI was confirmed through the Crossref API, which resolves `10.1145/3795866.3844495` to the mzCache paper in the proceedings of the 32nd Annual MobiCom (2026-10-26).
- **Two entries have no venue by nature**: the llama.cpp software entry and the Qwen2.5 technical report.
- **Still outstanding**: full-text reading of every paper. The tables in this review summarize **abstracts**; method details such as the exact quantization groups, the calibration procedure, and the reported baselines have not been read from the PDFs. The prior-art search gaps in [`NOVELTY_ANALYSIS.md`](NOVELTY_ANALYSIS.md) §6 remain open for exactly this reason.

A cautionary note on numbering: the *Advances in Neural Information Processing Systems* volume number is one below the conference ordinal (NeurIPS 2023 = volume 36, 2024 = 37, 2025 = 38). Several venues are cited by both numbers, which makes it easy to introduce a one-year error; the entries in `references.bib` use the volume number with the year in parentheses, and both were checked.

## 2. Why the KV Cache Becomes the Budget Bottleneck

A decoder LLM caches key and value tensors for every processed token and every layer. For a model with $L$ layers, $H_{kv}$ KV heads, head dimension $D$, sequence length $S$, batch size $B$, and $b$ bytes per element, the KV cache occupies $2 L H_{kv} D S B b$ bytes (ignoring metadata). At decode time each new token must read this growing cache once per layer. The operation has low arithmetic intensity: a single-token query multiplies against all cached keys/values, so inference becomes memory-bandwidth-bound as $S$ grows. KIVI attributes the problem to both growing memory demands and the loading of KV cache causing computational cores to idle [liu2024kivi]; the KVQuant authors report that with large context windows the KV cache can become the dominant memory consumer and make sub-4-bit precision necessary [hooper2024kvquant].

On a commodity machine the hard budget is shared by model weights, KV cache, activations, scratch buffers, tokenizer/model metadata, and OS overhead. Many KV compression papers optimize a *compression ratio* on GPU/HBM systems. A budget-constrained runtime must instead answer a different question: which configuration can execute a given workload without exceeding a ceiling, and what quality/latency price is paid when the ceiling is tight?

## 3. Adaptive and Mixed-Precision KV Cache Quantization

### 3.1 KIVI: tuning-free asymmetric 2-bit quantization
KIVI studies element distributions in KV caches and finds that **keys should be quantized per channel** (groups along the channel dimension) whereas **values should be quantized per token** [liu2024kivi]. It constructs a tuning-free 2-bit algorithm with hardware-friendly kernels. The paper reports almost unchanged quality with **2.6x lower peak memory** (including weights) and up to **4x larger batch size** with **2.35x–3.47x throughput** on Llama, Falcon, and Mistral models. This asymmetric insight directly motivates Mnemosyne’s `KvPrecision::Int8KInt4V` (higher-precision keys, lower-precision values) and its `Kivi2Bit` implementation. KIVI is not a hard-budget controller: it provides a compression method, not a runtime policy for choosing among precision levels under an externally imposed memory limit.

### 3.2 KVQuant: sub-4-bit quantization with outlier handling
KVQuant introduces per-channel key quantization, **pre-RoPE key quantization**, per-layer sensitivity-weighted non-uniform datatypes, and per-vector dense-and-sparse isolation of outliers [hooper2024kvquant]. It reports **< 0.1 perplexity degradation with 3-bit quantization** on Wikitext-2 and C4 for several Llama/Mistral models, and motivates extremely long contexts. For Mnemosyne, KVQuant is a reminder that naive symmetric integer scales without outlier treatment are a likely cause of the poor quality observed for aggressive KV quantization on small models. Our current implementation does **not** yet implement pre-RoPE quantization, dense-and-sparse outliers, or calibrated non-uniform types; these are candidate improvements.

### 3.3 KVTuner: sensitivity-aware layer-wise mixed precision
KVTuner argues that prior KV quantization overlooks layer-wise sensitivity, incurs high online decision overhead, and adapts poorly to different models and constraints [li2025kvtuner]. It analytically relates layer-wise attention patterns to quantization error and searches for hardware-friendly layer-wise key/value precision pairs with multi-objective optimization, then reuses **offline-searched configurations** during inference. The authors report nearly lossless **3.25-bit** mixed-precision KV for Llama-3.1-8B-Instruct and **4.0-bit** for Qwen2.5-7B-Instruct on mathematical reasoning, and up to **21.25% higher inference throughput** than KIVI-KV8 across context lengths. Mnemosyne’s current `Pyramid` schedule is a fixed heuristic (first and last layers at higher precision) and is not calibrated per model; KVTuner is the closest prior work for the hypothesis that sensitivity-aware schedules can beat uniform schedules at equal average bits.

### 3.4 MiKV: importance-aware mixed-precision retention
MiKV starts from the observation that evicting KV pairs entirely can cause safety breaches, hallucination, and context loss; retaining even a small amount of information about supposedly unimportant tokens at reduced precision recovers much of the degradation, while important KV pairs must stay at higher precision [yang2024mikv]. This is a direct antecedent of **mixed-precision eviction-plus-quantization**: “evict” and “quantize” are not binary opposites but points on a precision scale. Mnemosyne currently treats eviction (SnapKV) and quantization (quantized caches) as separate modes; a research gap is whether a unified precision budget can dominate both.

### 3.5 Kitty: 2-bit cache with dynamic channel-wise boosts
Kitty targets 2-bit KV quantization and proposes **Dynamic Channel-wise Precision Boost**, ranking key-cache channels by sensitivity and keeping a small fraction at higher precision while keeping the rest near 2-bit [xia2025kitty]. The paper also contributes a page-centric layout with unified 2-bit precision, page dequantization kernels, and a runtime pipeline designed for coalesced access. It reports **nearly 8x KV memory reduction** with negligible accuracy loss, up to **8x larger batches**, and **2.1x–4.1x higher throughput** under the same memory budget across seven tasks and two model families (Qwen3, LLaMA3). Kitty is a recent example of algorithm–system co-design; its focus on GPU page layouts contrasts with Mnemosyne’s CPU/unified-memory context.

### 3.6 RDKV: joint eviction and quantization under rate-distortion
RDKV frames KV compression as a rate-distortion problem in which eviction and quantization are endpoints of one bit-allocation scheme [zhang2026rdkv]. It derives per-token or per-channel distortion weights from attention computation and assigns bit-widths from full precision down to zero using reverse water-filling after prefill. The paper reports **9.1% average improvement over the best evaluated baseline**, recovering **97.81% of full-cache accuracy at 2.48% cache retention** on LongBench, and up to **4.5x decode speedup / 1.9x peak memory reduction** at 128K context compared with full-cache FlashAttention-2. RDKV is strongly related to the idea of a unified quality budget. However, its bit allocation is computed **once after prefilling**; Mnemosyne’s controller is designed to make decisions online under live memory pressure. Whether online control adds value over a well-tuned post-prefill allocation is an empirical question, not an established claim.

### 3.7 Layer-wise KV quantization sensitivity: what is already known (verified 2026-12-16)

This subsection was added after the project measured a per-layer sensitivity profile (§3.6 of `RESULTS.md`) and then checked the literature for prior art. **The check materially changes what can be claimed.**

**KVTuner [li2025kvtuner] already publishes a per-layer KV-quantization sensitivity ranking.** Its appendix states, for `Llama-3.1-8B-Instruct` with per-token asymmetric KV quantization: *"the highly sensitive layers include layer-{0, 1, 2, 3, 4, 23, 24, 25, 27, 28, 29}, while the insensitive layers include layer-{8, 9, 10, 11, 13, 14, 15, 20, 30}"*. Layer 0 is in the highly-sensitive set and a late layer (30) is in the insensitive set. Its per-model clustering table for `Qwen2.5-7B-Instruct` puts **layer 0 in a singleton cluster** and clusters the **last layer (27) with mid layers {3, 13}**. KVTuner also states explicitly that *"there are not clear heuristic rules based on layer depths to identify layer importance and sensitivity to KV cache quantization"* - the strongest published argument against the first+last edge heuristic.

**AsymKV [tao2025asymkv] is the peer-reviewed precedent for protecting the FIRST layers specifically** (not the last): it *"employ[s] a higher-bit quantization strategy (for instance, a 4-bit strategy) for the first l decoder layers, whilst a lower-bit strategy is applied for the remaining decoder layers."*

**The mechanistic explanation already exists, at the layer level, but has not been connected to layer-wise quantization sensitivity.** *Massive Activations* [sun2024massive] reports that massive activations *"emerge in the initial layers and start to diminish in the last few layers"*, and that they *"act as fixed but crucial bias terms"*. That asymmetry - born early, dissolved late - is a plausible mechanism for exactly the asymmetry this project measured. *Why do LLMs attend to the first token?* [barbero2025firsttoken] connects attention sinks to *"quantisation difficulties"*, and *KVSink* [su2025kvsink] quantifies the sink-token effect on KV quantization error while explicitly stating that *"its underlying principles remain insufficiently understood"*. **All of these are token-level or mechanism-level; none makes the layer-wise link.**

**Contradicting evidence exists and must be reported.** Two results point the other way:

- *TurboAngle* [patel2026turboangle] measures per-layer-group sensitivity for **phi-1.5** - the same size class as this project's 1.5B - and reports the **earliest** group (layers 0-3) as the **least** sensitive. (This entry is marked UNVERIFIED beyond the abstract in `references.bib`: the table was obtained through a search-engine crawl of the primary URL, not a direct fetch.)
- A practitioner experiment on a 35B MoE reports the opposite head-to-head: *"Early layers are insensitive to quantization. Late layers are very sensitive."* (unreviewed GitHub documentation; recorded here as a lead to check, not as evidence).

**The most likely reconciliation is metric dependence.** This project measures **logit divergence**; KVTuner measures **relative attention output / attention score error**; the contradicting results measure **perplexity**. A sensitivity ranking that flips with the metric is a real possibility and is directly testable.

**What this changes for the project.** The general observation "early layers are more KV-quantization sensitive than late layers" is **already in the literature** (KVTuner, AsymKV). The *magnitude* (a single layer costing 10.5x-1130x the baseline), the *isolation of layer 0*, the *last-layer insensitivity*, and the *byte-matched head-to-head falsification of the first+last heuristic* are **not** in the literature, but they are now measured on **two small Qwen2.5 models with one metric** against a contradicting 1.5B-model result with a different metric. The claim must be scoped accordingly; see `NOVELTY_ANALYSIS.md` C3 and `LIMITATIONS.md`.
### 3.8 Full-text prior-art review, and the novelty claim it damaged (2026-12-16, adversarial)

§3.7 reviewed **abstracts**. That is not enough to support a novelty claim about a *layer-level* finding, so the primary texts of the closest works were read in full (KVTuner, 35-page PDF, page numbers below). The result **damages one of this project's own claims**, and the damage is recorded here rather than buried.

**Method.** The KVTuner PDF was downloaded from `https://arxiv.org/pdf/2502.04420v5` and every quote below was located with `pypdf` and is **verbatim from the primary source**, with the PDF page number. The other works were read from their arXiv HTML. Every arXiv identifier used here was **re-verified against `arxiv.org/abs/<id>`** on 2026-12-16 and the resolved title checked.

**Two identifiers in the original review were wrong and have been corrected:** Ada-KV is [arXiv:2407.11550](https://arxiv.org/abs/2407.11550) (not `2410.02750`), and MiniCache is [arXiv:2405.14366](https://arxiv.org/abs/2405.14366) (not `2405.14314`). Both wrong IDs resolve to entirely unrelated papers. The project's own `references.bib` already carried the correct Ada-KV identifier; MiniCache was **missing entirely** and has been added.

#### 3.8.1 The damaging finding: the 7B last-layer result is already published

§3.6.20 reported that on `Qwen2.5-7B` the last layer is the **second most sensitive of 28**, and §3.6.22 presented it as the 7B falsifying this project's own last-layer claim. **That observation is not novel.** KVTuner states it for the same model family:

> "Note that in the 8-bit key cache quantization precision, only the first layer-0 and last layer-27 show significantly high errors, while in the 4-bit and 2-bit key cache quantization precision, the attention output errors of layer-3, 7, 10, 13, and 23 become noticeable compared with the first and last layers."
> - KVTuner, Appendix F, Figure 16 caption, PDF **p. 31**, for **Qwen2.5-7B-Instruct**

Qwen2.5-7B has 28 layers (0-27), so **layer-27 is the last layer**, and KVTuner reports it as having "significantly high errors" - the same finding, on the same model family, in peer-reviewed ICML 2025 literature. KVTuner's own searched configuration table puts layer 27 in the highest-precision tier alongside layer 0.

**The project's §3.6.20 result must therefore be re-scoped.** It is **not** a discovery; it is an **independent confirmation by a different method**, and the only genuinely new part is the *model-dependence*: the last layer is fragile on the 7B but **not** on the 0.5B or 1.5B, which is why a fixed edge rule cannot be right for every model. That model-dependence is a real contribution, but it is a smaller one than §3.6.20 implied, and it is recorded as such in `research/RESULTS.md` §3.6.20 and `research/NOVELTY_ANALYSIS.md` §4.

KVTuner also already established the **general** framing:

> "layer-wise sensitivity to KV cache quantization is an inherent characteristic of LLMs"
> - KVTuner, §4.5, PDF **p. 6**

#### 3.8.2 The favourable finding: the edge heuristic is folklore, and the peer-reviewed literature refuses it

The "protect the first **and** last layer" rule is deployed in shipping code - `vLLM`'s TurboQuant config keeps the first and last two attention layers in BF16 - but **no peer-reviewed paper establishes it**, and the strongest peer-reviewed statement about it says it does not generalize:

> "Statically retaining the first or last several layers with more sparse budgets (Tang et al., 2024) may not general well in KV cache quantization."
> - KVTuner, Appendix B, PDF **p. 17**

> "the significantly diverse layer-wise KV precision pair distribution in Table 11 indicates that there are not clear heuristic rules based on layer depths to identify layer importance and sensitivity to KV cache quantization."
> - KVTuner, Appendix D.2, PDF **p. 19**

The justification in the `vLLM` code is a **single-model, single-task anecdote in a code comment**, and the code itself disables the behaviour for hybrid models. The TurboQuant paper does not state the rule. **AsymKV** (COLING 2025) protects **early layers only**, with no late-layer component.

**This is the project's strongest publishable angle, and it is now properly grounded**: the project can show a case where the rule is *right* (`Qwen2.5-7B`) **and** cases where it is *wrong* (`Qwen2.5-0.5B`, `Qwen2.5-1.5B`), which is a substantive challenge to a widely deployed heuristic - provided the project **cites KVTuner's refutation as prior art against itself**. The project must **not** claim the 7B observation as new.

#### 3.8.3 The near-misses that must be cited, and what they rule out

**ARKV** ([arXiv:2603.08727](https://arxiv.org/abs/2603.08727), **published at IEEE CCGrid 2026** (doi 10.1109/ccgrid68966.2026.00015, pp. 54-63) - **the arXiv comments field still claims CCGRID 2025, which the publisher record contradicts** (venue corrected 2026-12-16)) is the closest structural match to "a per-layer statistic from one forward pass, no labels, no evaluation":

> "During a short prefill phase, ARKV estimates the original quantization (OQ) ratio of each layer by computing statistical scores such as attention entropy, variance and kurtosis."

It differs on the **statistic** (attention-distribution *shape*, not KV *magnitude*) and on the **decision** (a tri-state per-token budget, not a per-layer bit-width). **Kitty** ([arXiv:2511.18643](https://arxiv.org/abs/2511.18643), MLSys 2026) is the closest *statistic* match but at the wrong granularity:

> "we approximate channel importance using lightweight heuristics that can be computed in a single pass. In this work, we use magnitude-based selection heuristic to approximate the channel importance."
> "First, channels with larger average magnitudes are more susceptible to quantization error."

That is **channel**-granular within a layer, not layer-granular across depth, and it uses mean absolute magnitude rather than the per-token scale `max_abs / qmax`.

**Quantize What Counts** ([arXiv:2502.15075](https://arxiv.org/abs/2502.15075), ACL 2026 Findings) supplies the magnitude *theory* the project's mechanism claim leans on, but on the **key-versus-value** axis rather than the layer axis:

> "our systematic analysis - examining singular value distributions, spectral norms, and Frobenius norms - reveals, for the first time, that key matrices consistently exhibit higher norm values and are more sensitive to quantization than value matrices. Furthermore, our theoretical analysis shows that matrices with higher spectral norms amplify quantization errors more significantly."

**Quantize What Counts computes layer-wise KV norms and layer-wise quantization error and never correlates the two.** That is precisely the gap the project's predictor occupies, and the project must cite the paper rather than present the magnitude argument as original.

**Adversarial counter-evidence** that the project must engage rather than omit. **MixKVQ** ([arXiv:2512.19206](https://arxiv.org/abs/2512.19206)) reports that query-magnitude alone correlates with key scales at only **Pearson r = 0.16**: *"Figure 3 (a) shows that the magnitude of Query activations exhibits little correlation with Key scales, with a Pearson correlation coefficient of merely 0.16."* **RateQuant** ([arXiv:2605.06675](https://arxiv.org/abs/2605.06675)) is the strongest objection to any *activation-magnitude* proxy: *"the sensitivity proxy is decisive: gradient-based head importance yields a **1.07 PPL improvement** over activation-based importance at 3.5 bits"* (p. 2), and *"This formalizes why gradient-based sensitivity is the correct proxy: it appears directly in the loss expansion, whereas activation-based proxies bound only forward-pass error amplification"* (p. 4). A **negative-result preprint** ([arXiv:2610.05685](https://arxiv.org/abs/2610.05685), p. 9) states that *"Offline attention error and per-head probes did not identify the bit-width, so we would not set it without an end-to-end run"* - a direct caution that cheap offline proxies can fail, and the sharpest available threat to the project's central contribution.

Two findings in this body of work **favour** the project and must be reported alongside the objections. First, **MixKVQ itself states the dynamic-range principle**: *"The scaling factor s, which is determined by the dynamic range of the tensor, serves as a direct proxy for its quantization sensitivity. A larger s implies that a wider value distribution is compressed into the 2^B discrete levels"* - the project's mechanism claim has published support at channel granularity, from a paper written for a different purpose. Second, **RateQuant's gradient proxy has a U-shaped depth profile**: *"Gradient sensitivity exhibits a U-shaped pattern ... both early and late layers carry high loss curvature. Activation sensitivity monotonically increases with depth"* (p. 8). The gradient proxy therefore recovers the **early-and-late** pattern by an independent route, which is consistent with the project's model-dependence finding that the last layer is fragile on the 7B but not on the 0.5B or 1.5B.

> **A correction to an earlier reading of RateQuant.** A first pass over its tables was read as reporting an optimal key/value split of "4.1/3.9 bits at a 4-bit budget", which would have been weak indirect evidence against the project's §3.6.18 result. **That was a misreading**: the 3/5, 3/6 and similar entries in Table 2 are the *bit-width bounds per head*, not a key/value split. The paper's actual key/value figure is **2.85/2.15 at a 2.5-bit budget** (Figure 6, p. 15: *"Value cache has ~4x lower MSE, driving the optimal K/V split (2.85/2.15 at 2.5 bits)"*). That is a **strong** asymmetry at a low budget, and it is **consistent with** the project's result that intra-pair key/value asymmetry wins at its budgets, not evidence against it. The correction is recorded here rather than silently dropped.

#### 3.8.4 What the review changes

| Project claim | Prior-art status after the full-text review |
| :--- | :--- |
| The **magnitude statistic** `max_abs/qmax`, read from one forward pass with no labels and no evaluation, identifies the most KV-sensitive layer | **Not found in prior work.** Nearest: ARKV (per-layer, single-pass, no labels, but an attention-shape statistic and a tri-state token budget) and Kitty (magnitude, single-pass, no labels, but channel-granular). **Claimable, with both citations and the axis distinction stated.** |
| The mechanism is **signal magnitude, not outlier structure** | **Not stated by any work at the layer axis.** Magnitude theory exists (Quantize What Counts) on the K/V axis; Massive Activations and KVSink supply sink/outlier structure but never connect it to layer-wise quantization sensitivity. **This is the strongest remaining novelty**, and it must be presented as *mechanism*, with the counter-evidence above attached. |
| The **last layer is highly sensitive on Qwen2.5-7B** | **Already published** - KVTuner Appendix F, PDF p. 31, for the same model family. **Re-scoped to confirmation + model-dependence.** |
| **Intra-pair (K/V) splitting beats across-layer splitting at identical bytes** | **Not directly tested in any reviewed work.** RateQuant's shrinking K/V asymmetry at moderate budgets is the closest and is a genuine tension. **Claimable, but must be stated as measured at this project's budgets.** |
| The **"protect first and last"** heuristic is not generally valid | **Supported, and stronger than expected**: the heuristic is shipping-code folklore, and ICML 2025 explicitly declines to endorse it. **The project's best publishable angle.** |

**The literature review also corrects the project's own record of what was known.** §3.7 reported the KVTuner contradicting result (TurboAngle on phi-1.5) as "UNVERIFIED". It is now verified that **KVTuner itself** reports the last layer as highly sensitive on Qwen2.5-7B and simultaneously warns that depth heuristics do not generalize - so the project's model-dependence result **sits between two of KVTuner's own observations** rather than contradicting them.

## 4. Dynamic Eviction and Retention Policies

- **H2O — Heavy-Hitter Oracle** [zhang2023h2o]: observes that a small fraction of tokens contributes most attention value (“heavy hitters”) and retains a balance of recent and heavy-hitter tokens, formulated as dynamic submodular eviction. It establishes the importance-based eviction baseline that later work improves.
- **Scissorhands** [liu2023scissorhands]: hypothesizes “persistence of importance” — tokens that mattered at one step tend to matter later — and keeps a fixed KV budget by retaining pivotal tokens with higher probability; reports up to **5x** KV reduction without fine-tuning and compatibility with 4-bit quantization for up to **20x** compression.
- **StreamingLLM / attention sinks** [xiao2024streamingllm]: shows that keeping a few initial “attention sink” tokens plus a sliding window enables stable streaming over very long sequences. This motivates preserving sink/window tokens in eviction policies; Mnemosyne’s SnapKV cache protects sink and observation-window tokens.
- **SnapKV** [li2024snapkv]: uses an observation window at the end of the prompt to estimate which prompt KV positions each head attends to, then selects clustered important positions per head. The paper reports **3.6x generation speedup** and **8.2x memory efficiency** at 16K tokens with comparable accuracy across 16 long-sequence datasets, and states it can process up to **380K** context tokens on a single A100-80GB with negligible needle-in-a-haystack degradation. SnapKV is a prefill-time compression policy; it is not a runtime ceiling controller.
- **PyramidKV** [cai2024pyramidkv]: observes pyramidal information funneling and allocates more cache to lower layers and less to higher layers. It reports matching full-cache LongBench performance with **12%** KV retention and up to **20.5 absolute accuracy improvement** on TREC in memory-efficient settings. Mnemosyne’s `Pyramid { edge, interior }` schedule is a simplified precision analogue (not a layer-by-layer token-budget schedule) and should be evaluated separately.
- **Ada-KV** [feng2025adakv]: derives a theoretical upper bound on attention-output loss before and after eviction and proposes head-wise adaptive budget allocation, showing it can be plugged into prior eviction methods; evaluations cover 13 RULER and 16 LongBench datasets. This is a strong reason to treat **budget granularity** (per model, per layer, per head, per token, per channel) as a core experimental variable rather than assuming uniform budgets.

## 5. Heterogeneous Execution, Tiered Memory, and On-Device Memory Pressure

- **PagedAttention / vLLM** [kwon2023pagedattention]: borrows virtual-memory paging for KV cache, reducing fragmentation and enabling sharing across requests; reports **2x–4x throughput** improvements over prior serving systems at comparable latency. Mnemosyne’s paged KV implementation follows this line of systems work, adding ledger-tracked blocks, copy-on-write forks, and reference counting.
- **FlexGen** [sheng2023flexgen]: aggregates GPU, CPU, and disk memory and solves a linear program to schedule tensor placement, with 4-bit weight/KV compression; reports 1 token/s generation for OPT-175B on a 16GB GPU. FlexGen demonstrates that heterogeneous placement and compression must be co-scheduled, not chosen independently.
- **LLM in a flash** [alizadeh2024llminflash]: stores model weights in flash and uses windowing and row-column bundling to reduce and coalesce transfers; reports running models up to twice DRAM size with large speedups over naive loading. It is about weight streaming rather than KV-cache policy, but it reinforces that “available memory” and “memory bandwidth” are distinct constraints.
- **CacheGen** [liu2024cachegen]: encodes KV cache into compact bitstreams and adapts compression to available network bandwidth; reports 3.5x–4.3x KV size reduction and 3.2x–3.7x lower fetch+process delay. It shows that adaptive compression decisions can be driven by an exogenous resource budget (here network bandwidth).
- **TierKV** [shu2026tierkv]: targets mobile on-device LLM inference. Its Predictive Multi-Tier Cache Optimization (PMCO) predicts future cache demand from prefill hidden states **before decoding** and jointly assigns tokens to exact, low-rank, and flash-offloaded tiers under device memory and accuracy budgets, using a closed-form solver for tier boundaries and per-layer ranks. The paper reports up to **17.6x prefill throughput**, **12.5%–34%** lower RAM-resident KV, and only minor accuracy degradation across eight text/vision/audio models and three mobile SoCs. TierKV is the closest recent work to *predictive* multi-tier KV budgeting; it does not describe a closed-loop controller that reacts to live memory pressure and live precision transcoding events, which is the distinction Mnemosyne intends to test.
- **mzCache** [yu2026mzcache]: addresses highly dynamic mobile multitasking, where the OS evicts LLM weights/KV and restoration from storage or recomputation hurts responsiveness. It partition LLM memory into fine-grained shared buffers for partial eviction/restoration, uses hybrid swap and backward-out eviction policies, and leverages unified memory for concurrent CPU restoration while GPU inference runs; reports **2.1x–5.5x lower time-to-first-token** than storage-backed partial offload on an Android deployment. mzCache is an existence proof that OS-level pressure and recovery policies can matter more than static compression ratios.

## 6. Reviews, Benchmarks, and Reproducibility

- **Comprehensive KV compression benchmark** [yuan2024kvbench]: benchmarks 10+ state-of-the-art approaches across seven categories of long-context tasks in an aligned environment and provides a taxonomy. This work warns against cross-paper comparisons under incompatible settings — exactly the issue Mnemosyne’s benchmark protocol tries to control.
- **KV Cache Compression for Inference Efficiency in LLMs: A Review** [liu2025kvreview]: surveys selective-token, quantization, and attention-compression strategies; identifies compatibility across models/tasks as a limitation and highlights hybrid optimization, adaptive dynamic strategies, and software–hardware co-design as future directions. Our research direction sits at the intersection of these three stated directions, but that alone does not establish novelty.
- **Benchmark caveats:** Many reported speedups are relative to different baselines and on different hardware (A100/H100 GPUs or mobile SoCs). They are not directly comparable to Mnemosyne’s Windows CPU results. We therefore treat published numbers as context and motive, not as baselines we can quote as if we had run them.

## 7. Method Comparison (As Reported in Abstracts)

| Method | Primary mechanism | Granularity / timing | Hardware focus in paper | Reported outcome (from abstract) | Limitation relative to our budget-control question |
| :--- | :--- | :--- | :--- | :--- | :--- |
| KIVI [liu2024kivi] | Asymmetric 2-bit KV quantization (K per-channel, V per-token) | Quantization, tuning-free | GPU kernels | 2.6x less peak memory; up to 4x batch; 2.35x–3.47x throughput | No runtime hard-ceiling controller; static precision |
| KVQuant [hooper2024kvquant] | Per-channel K, pre-RoPE K, non-uniform, dense+sparse | Quantization | GPU serving | <0.1 PPL degradation at 3-bit; supports very long context claims | Calibration/non-uniform types not implemented in Mnemosyne yet |
| KVTuner [li2025kvtuner] | Offline sensitivity-aware layer-wise mixed precision | Layer-wise KV precision pairs | GPU | 3.25-bit Llama-3.1-8B / 4.0-bit Qwen2.5-7B near-lossless; up to 21.25% faster than KIVI-KV8 | Offline per-model search; not live budget control |
| MiKV [yang2024mikv] | Retain evicted KV at low precision; important at high precision | Importance-aware mixed precision | GPU | Recovers quality lost by pure eviction (abstract) | Not a memory ceiling controller; isolates eviction+precision as one axis |
| Kitty [xia2025kitty] | Dynamic channel-wise precision boost + page kernels | Channel-wise mixed precision | GPU pages/Triton | ~8x KV reduction; 2.1x–4.1x throughput | GPU-centric layout; no hard-budget controller |
| RDKV [zhang2026rdkv] | Rate-distortion joint eviction+quantization, reverse water-filling | Token/channel bit allocation after prefill | GPU (HBM analysis) | 9.1% avg improvement; 97.81% LongBench at 2.48% retention; 4.5x decode speedup | Post-prefill allocation, not live loop; preprint |
| SnapKV [li2024snapkv] | Observation-window importance selection per head | Prefill-time token selection | GPU | 3.6x generation speedup, 8.2x memory efficiency at 16K | No online precision/live budget adaptation |
| PyramidKV [cai2024pyramidkv] | Layer-wise pyramidal KV budget | Layer-wise token budget | GPU | Full LongBench quality at 12% KV retention (reported) | Layer budget, not precision; fixed truncation |
| Ada-KV [feng2025adakv] | Head-wise adaptive budget allocation | Head-wise eviction budget | GPU | Quality gains over prior eviction on Ruler/LongBench (abstract) | Eviction only; not closed-loop precision selection |
| TierKV [shu2026tierkv] | Predictive multi-tier (exact/low-rank/flash) KV | Pre-decode prediction; tier + rank solver | Mobile SoCs | Up to 17.6x prefill throughput; 12.5–34% lower RAM KV | Predictive, not reactive live-pressure controller; preprint |
| mzCache [yu2026mzcache] | Restoration-oriented on-device memory management | OS/app-level eviction and restoration | Android/mobile | 2.1x–5.5x lower TTFT vs storage offload | System memory management, not KV precision ladder |

## 8. Synthesis: What Is Established, What Is Contested, and Candidate Gaps

### Established by prior work
1. **Asymmetry matters.** Keys are more sensitive to quantization than values, and per-channel/per-token treatment differs [liu2024kivi, hooper2024kvquant, li2025kvtuner].
2. **Importance allocation matters.** Uniform per-layer/per-head budgets are not optimal; sensitivity-aware layer/head/token/channel budgets can improve quality at equal memory [cai2024pyramidkv, feng2025adakv, li2025kvtuner, xia2025kitty].
3. **Eviction and quantization can be unified.** Retaining low-precision information about important/evicted tokens can outperform hard eviction [yang2024mikv, zhang2026rdkv].
4. **Memory management is a systems problem.** Paging, sharing, offload tiers, and restoration policies strongly affect effective capacity/throughput [kwon2023pagedattention, sheng2023flexgen, shu2026tierkv, yu2026mzcache].

### Not established by the reviewed abstracts (candidate research gaps)
1. **Closed-loop, externally imposed hard budget control across the whole managed memory stack.** Most KV compression methods report a configured compression ratio or a quality result. They do not report whether an agent can start from arbitrary weights, a fixed memory ceiling, an unknown sequence length, and an unknown quality requirement, and then guarantee *no budget violation* by only lossless means or explicit opt-in lossy transitions while logging every decision. Our controller targets this gap; whether it is a *scientific* contribution depends on experiments showing measurable benefits over simpler static plans, not merely on code existence.
2. **Online layer-by-layer transcoding as a first-class action.** RDKV/TierKV choose allocations before or at prefill; KVTuner searches offline. Re-encoding a populated cache layer-by-layer under a hard ledger ceiling has a transient peak and a latency cost that need quantification, especially on CPU. We could not find a reviewed abstract that reports transient double-buffer peaks and per-layer loss under live budget-pressure transitions.
3. **Budget semantics when weights dominate.** In our pilot runs, when model weights occupy >90% of the hard ceiling, a watermark defined as a fraction of the *total* ceiling labels almost every state Critical from token 0, causing aggressive compression even with ample absolute headroom relative to future KV growth. Literature on serving systems normally starts from large GPU memory where weights may not dominate KV decisions in the same way. A headroom- or rate-based pressure metric for commodity-client budgets is a concrete gap suggested by our own negative pilot observation.
4. **Cross-architecture evidence on commodity CPU/unified memory.** Most reviewed KV methods are evaluated on CUDA GPUs or mobile SoCs with custom kernels. There is little controlled evidence comparing the same KV precision/eviction policies across x86-64 AVX2 and ARM64 NEON/Metal under identical managed-memory and quality protocols. Portability claims require measurements on both, which we do not yet have.
5. **Measurement and reporting practice.** The reviewed papers emphasize averages/selected benchmarks. Our project needs budget-compliance rates, peak managed vs OS memory, variance across repeats, negative results, and failure-case analysis. Whether these reporting choices change conclusions is itself an empirical question we can partially answer with our artifact.

## 9. What This Review Does Not Claim

- It does **not** claim that Mnemosyne is the first adaptive KV runtime, the first mixed-precision KV system, or the first Rust implementation. KIVI, MiKV, KVTuner, Ada-KV, Kitty, RDKV, TierKV, mzCache and others already explore these mechanisms.
- It does **not** claim that any published result has been reproduced by us. Our local measurements are separate and must be reported with their own hardware/software context.
- It does **not** treat the use of Rust as a scientific contribution. Rust is an engineering choice; its value must be demonstrated through measurable properties (memory safety, portability, performance), not asserted.
- It does **not** claim that the candidate gaps above are novel gaps in the strongest sense; a full-text review and a broader search of systems venues are required before a novelty claim could be made.

## 10. Immediate Implications for Mnemosyne Experiments

1. Re-run hard-budget survival with multiple seeds/repetitions and report **all** outcomes, including pressure states and over-compression, not just success/failure.
2. Compare uniform and heterogeneous precision at **matched managed KV bytes** rather than matched nominal bit-widths; include `Int8KInt4V`, `Pyramid`, `Int4`, and `Kivi2Bit`.
3. Measure the transient peak and latency of live transcoding against a preconfigured static solution; treat a negative result (preconfiguration wins) as a valid finding.
4. Add a quality-constraint enforcement experiment; currently `QualityConstraints.max_relative_ppl_delta` is an interface field that the controller does not yet use.
5. Keep all raw outputs, commands, model hashes, and failures; do not replace anomalous runs with “clean” ones.

## References

See [`references.bib`](references.bib) for full BibTeX entries and URLs. In-text identifiers match BibTeX keys: `liu2024kivi`, `li2024snapkv`, `yang2024mikv`, `li2025kvtuner`, `feng2025adakv`, `cai2024pyramidkv`, `hooper2024kvquant`, `zhang2023h2o`, `liu2023scissorhands`, `xiao2024streamingllm`, `kwon2023pagedattention`, `sheng2023flexgen`, `liu2024cachegen`, `alizadeh2024llminflash`, `zhang2026rdkv`, `shu2026tierkv`, `yu2026mzcache`, `xia2025kitty`, `liu2025kvreview`, `yuan2024kvbench`.
