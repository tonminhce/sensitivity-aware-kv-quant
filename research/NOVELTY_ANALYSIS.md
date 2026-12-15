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
**Claim under test:** On commodity CPU inference with weight-quantized models, a closed-loop controller that combines zero-loss mitigations and opt-in layer-wise KV transcoding can complete workloads under hard managed-memory ceilings where static lossless configurations fail, while maintaining traceable guardrails. **Novelty condition:** prior work on adaptive KV compression/paging/offloading (RDKV, TierKV, mzCache, KVTuner) does not already report this specific combination and its failure modes; a full-text search is required. **Evidence needed:** repeated survival runs (H1), comparison to static oracle (H8), quality/latency cost, negative results. **Current status:** exploratory single runs only; not a paper claim.

### C2 (Empirical/Analysis): Pressure signals under weight-dominated budgets
**Claim under test:** Fraction-of-total-budget watermarks misclassify pressure when weights dominate the ceiling, causing avoidable lossy compression; a headroom-relative or growth-rate-relative signal improves the quality–memory frontier at equal compliance. **Novelty condition:** not found in reviewed abstracts, but requires broader search (resource-management/serving literature). **Evidence needed:** controlled comparison of pressure metrics (H7/E8). **Current status:** measured in three runs of the identical protocol (H7 supported for retained precision, compliance, and adaptation count; the throughput component did **not** replicate for the 1.5B and 7B scenarios, and the quality component was **refuted** — see `research/RESULTS.md` §§2.4-2.7). The claim must be narrowed accordingly.

### C3 (Empirical): Iso-byte quality of asymmetric and layer-wise mixed-precision KV on small Qwen2.5 models
**Claim under test:** At matched managed KV bytes, heterogeneous schedules yield better PPL/KL/needle performance than uniform precisions on the tested models, or reveal where they fail. **Novelty condition:** KIVI/KVTuner/Kitty/MiKV/RDKV already study mixed precision; a simple replication/extension on a new setting is incremental unless it reveals a new trade-off or falsifies a common assumption (e.g., “keys always dominate” on small GQA models). **Evidence needed:** matched-byte grid, repeated passages, model sizes, failure analysis. **Current status:** partial M4 metrics; not matched-byte; synthetic diagnostics only.

### C4 (Empirical/Systems): Transient cost and bounded peak of live layer-by-layer KV transcoding
**Claim under test:** Layer-by-layer transcoding of a populated cache can stay within a documented $O(1/L)$ transient bound and complete inside a tight ceiling, with a measurable latency overhead; when preconfiguration beats it, that is also a finding. **Novelty condition:** online retuning/transcoding cost is not prominently reported in the reviewed abstracts; must check systems papers and KIVI/KVQuant implementation sections. **Evidence needed:** transient ledger telemetry, microbenchmarks, static oracle comparison. **Current status:** analytical design + unit tests; real-model analysis pending.

### C5 (Protocol/Reproducibility): A transparent hard-budget benchmark and artifact
**Claim under test:** Existing KV compression evaluations rarely report managed-ledger vs OS-RSS simultaneously, repeated-trial variance, explicit rejection behavior, and full adaptation traces. **Novelty condition:** benchmark papers [yuan2024kvbench] and reviews already call for standardized evaluation; our addition is a specific protocol and artifact, not the idea of benchmarking. **Evidence needed:** artifact usability, independent reproduction, documented negative results. **Current status:** protocol drafted; artifact partially built; ARM64/Metal pending.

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

