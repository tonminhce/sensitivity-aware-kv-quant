# Venues, evidence level and AI rules (agent: venue, 2026-12-25)

How the evidence was read: official pages fetched today (text copies in `official/`). Papers: arXiv HTML or PDF text in `pages/`, searched by keyword, abstracts and passages read, not whole papers. `evidence.txt` holds raw excerpts. A GPU name in the table means the name occurs in the paper's text.

## 1. Recommendation
1. **Main target: COLM 2027.** Its 2026 call names "Compute efficient LMs: distillation, compression, quantization". COLM 2025 accepted SQuat and KVSink. The 2027 dates are **not announced**; 2026 had abstract 26 March, paper 31 March. Plan for the end of March.
2. **Fallback: TMLR (rolling)**, after a COLM rejection or if the results are not ready. It judges whether claims are supported and whether some readers care, and it has accepted a small-model analysis very close to ours (section 3). **Condition:** its FAQ expects "ideas, claims and results" to be human-sourced (section 5). If the owner cannot say that honestly, use ACL Rolling Review for EMNLP 2027 (5 April 2027) instead.
3. Not ICML 2027: abstract due in 20 days, paper in 28, and the locked confirmation has not been run.
4. Not two at once: COLM forbids parallel review, so COLM in March excludes ARR in April and NeurIPS in May.

## 2. Dates
| Venue | Date | Official source |
|---|---|---|
| ACL 2027 through ARR January | submission 4 Jan 2027, commitment 15 Mar 2027 | https://2027.aclweb.org/ , https://github.com/acl-org/aclrollingreview/blob/main/dates.md |
| ICML 2027 | abstract 14 Jan, paper 22 Jan 2027 (AoE), decisions 3 May; USD 20 fee, unpaid by 28 Jan = desk reject; 8 pages | https://icml.cc/Conferences/2027/CallForPapers |
| COLM 2027 | **not announced**. 2026: abstract 26 Mar, paper 31 Mar, 9 pages | https://colm.cc/Conferences/2026/CallForPapers |
| EMNLP 2027 through ARR | submission 5 Apr 2027; commitment TBA; conference 2-7 Nov | https://2027.emnlp.org/ |
| NeurIPS 2027, main and Evaluations & Datasets | **not announced** (2027 page: 404; only "2027 -- Europe"). 2026: abstract 4 May, paper 6 May, both tracks | https://neurips.cc/Conferences/FutureMeetings , https://neurips.cc/Conferences/2026/CallForPapers , https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets |
| MLSys 2028 | **not announced**. MLSys 2027 closed on 30 Oct 2026 according to trackers; the official page did not give me its text. Date strings in its source: 2026-09-24, 2026-12-15, October 30, 2026 | https://mlsys.org/2027/calls/papers |
| TMLR | rolling; decision "approximately 9 weeks after submission", longer above 12 pages | https://jmlr.org/tmlr/faq.html |
| Other journals | JMLR takes extended versions of published work (TMLR FAQ). TACL: page fetched, no usable dates. ACM TECS: page refused (403) | https://jmlr.org/tmlr/faq.html |

NeurIPS Evaluations & Datasets (2026 call) explicitly takes "negative results, critical analyses" and audits, and says submissions need not outperform prior work. It is the best second conference if COLM is missed.
ICML: an author without an eligible reciprocal reviewer may appear on at most one such paper, so a first paper is allowed.

## 3. What accepted papers showed
| Paper, venue (source of venue) | Type | Models | GPU names in text | Tasks, context | Code |
|---|---|---|---|---|---|
| KIVI 2402.02750, ICML 2024 (arXiv) | method | Llama-2 7B/13B, Falcon-7B, Mistral-7B | A100 | CoQA, TruthfulQA, GSM8K, LongBench | yes |
| KVQuant 2401.18079, NeurIPS 2024 (arXiv) | method | 7B to 70B | A100, A6000 | perplexity, passkey, LongBench, RULER to 32K | yes |
| RotateKV 2501.16383, IJCAI 2025 (proceedings) | method | Llama-2 7B/13B, Llama-3-8B, Mistral-7B | 4090, 4090D | perplexity, GSM8K, LongBench, needle 40K | yes |
| SQuat 2503.24358, COLM 2025 (accepted list) | method | 7B-8B | H100 | LongBench, GSM8K, MMLU-Pro, GPQA, BBH, IFEval | yes |
| PM-KVQ 2505.18610, ICLR 2026 (list) | mixed precision | 7B to 70B | 4090, A100 | AIME, LiveCodeBench, IFEval | yes |
| TurboQuant 2504.19874, ICLR 2026 (list) | method | Llama-3.1-8B, Ministral-7B | A100 | needle, LongBench | no official code found |
| TailorKV 2505.19586, ACL Findings 2025 (Anthology) | method | 6B-9B | 3090, A100 | LongBench, InfiniteBench, RULER | yes |
| Rethinking KV compression 2503.24000, MLSys 2025 (arXiv) | **analysis** | 7B to 70B | A6000 | LongBench, serving speed | not checked |
| SCBench 2412.10319, ICLR 2025 (arXiv) | **analysis** | 8B to 72B | A100, H100 | shared contexts, inputs to 64K | not checked |
| Pitfalls of KV compression 2510.00231, ACL 2026 (arXiv) | **negative** | Llama-3.1-8B, Qwen2.5-14B | none found | instruction following, prompt leakage | uses kvpress |
| Semantic Integrity Matters 2502.01941, ICML 2026 (list) | **analysis + method** | 7B-8B, also Qwen3-4B | none found | GSM8K variants, LongBench | yes |
| Alignment Collapse 2606.09864, NeurIPS 2026 (PDF footer, list) | **diagnosis** | eleven, 3.8B to 72B | 3090, A100, L4 | five safety benchmarks, 1,894 prompts | not checked |
| Regularize or Localize 2607.17019, TMLR (TMLR list) | **analysis** | 110M, trained by the authors | A100 | see below | not checked |
| Don't Waste Bits 2604.04722, CVPR 2026 **workshop** (CVF site) | method | SmolLM 135M to 1.7B | 4090 | HellaSwag, ARC and similar | yes |

- **Only models up to 4B:** found twice, the TMLR paper (110M) and the CVPR workshop paper (1.7B). No main-conference paper I opened stops at 4B; all go to 7B or more. This is a sample from a few searches, not a census.
- **Consumer GPUs:** RotateKV (RTX 4090), TailorKV (RTX 3090), PM-KVQ (4090 next to A100). I found no accepted paper measured on Apple hardware.
- **Closest accepted paper: "Regularize or Localize".** Search summary, abstract level: its training-time change helps only while the quantizer's scales are coarse, and the advantage disappears with finer grouping and zero-points. That is the logic of our claim, for another intervention. Cite it; do not present the logic as new.
- The field is crowded: the NeurIPS 2026 list alone has over a dozen KV quantization titles, among them KV-COBRA, AdaKVQ, OSCAR, TriAxialKV and InQuant (titles only, not opened).
- Quantize What Counts (2502.15075) states its own limit of 2,000 tokens. I could not verify a venue for it.

## 4. Shortest list of additions
1. **One 8B model, Qwen3-8B.** This is the main gap against section 3, and RateQuant and WUSH-KV report on it.
   Calculated from its config (36 layers, 8 KV heads of 128, 8.19B parameters): 73,728 cached values per token.
   | | 4K | 8K | 32K |
   |---|---|---|---|
   | FP16 cache | 0.60 GB | 1.21 GB | 4.83 GB |
   | 4.25 bits | 0.16 GB | 0.32 GB | 1.28 GB |
   | 3.25 bits | 0.12 GB | 0.25 GB | 0.98 GB |
   Weights: 4.6 GB as packed Q4_0 (4.5 bits). The harness keeps int8 codes (`explore_kv_transforms.py:118`), about 9.2 GB, which is too tight on 16 GB. Keep the 4-bit codes packed and unpack a few rows at a time. Packed weights plus an FP16 cache at 8K are 5.8 GB before activations. Not run.
   **The download (about 4.6 GB) needs the owner's approval. The approval for GSM8K does not cover it.** Second choice: Llama-3.1-8B, the most common model in the table; it needs acceptance of a licence by the owner.
2. **Context 4K and 8K for all main arms, one cell at 16K or 32K.** The token axis is the new headline and 512 tokens cannot carry it.
3. **Tasks:** the synthetic long-context tasks (`eval-design/long_tasks.py`, no download) with an allocated arm, and GSM8K (download approved). LongBench (114 MB) only with a new approval.
4. **One published method at true stored bytes**, KIVI first (`baselines/explore_allocation.patch`), at 4K or longer.
5. **The locked confirmation**, scored as KL and as share of the loss removed, with intervals (`reviewer/report.md`, E0-E8), and an anonymized code archive.
Not needed for COLM or TMLR: GPU serving speed, 70B models, AIME. For MLSys a speed study would be needed.

**Time on the Mac (calculated, not measured):** the harness ran Qwen3-4B at 149 tokens/s; half of that for 8B gives about 75 tokens/s, so 24 articles cost 2.7 minutes per arm at 512 tokens and about 22 minutes at 4K, plus 10-15% for attention.
**Rental (https://www.runpod.io/pricing, read today, per hour):** RTX A5000 24 GB USD 0.27, RTX 3090 0.50, L4 0.69, RTX 4090 0.89, A100 80 GB PCIe 2.09. USD 10 buys 37, 20, 14, 11 or 4.8 hours. Qwen3-8B in FP16 is 16.4 GB and fits 24 GB with an 8K cache; 14B in FP16 (about 29 GB) needs the A100. Hours needed on such cards: not known, nothing was measured. Account and payment are the owner's to do; storage cost not checked.

## 5. Rules on AI use
| Venue | Rule | Source |
|---|---|---|
| TMLR | Must be stated in a footnote on the first page. "our expectation is that the ideas, claims and results found in submissions are human-sourced, not produced by such tools" | https://jmlr.org/tmlr/faq.html |
| COLM 2026 (2027 open) | Must disclose: ideas originated by an LLM, original text or references written by it, data or plots, evaluation. Minor writing or coding help is exempt. The home page on detectors: "COLM gratefully acknowledges support from Pangram and GPTZero to check for hallucinated references, AI-generated papers, and AI-generated reviews." | https://colm.cc/Conferences/2026/CallForPapers , https://colm.cc/ |
| ICML 2027 | AI Disclosure Statement required in every paper: ideas, experiment design, code, analysis, drafting, and how outputs were verified. Use alone must not count for or against. Hiding it can mean desk rejection | https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors |
| ARR (ACL, EMNLP) | Disclose writing and coding use in the Responsible NLP Checklist, details in the acknowledgements; new ideas from a model must be disclosed; no AI authors | https://aclrollingreview.org/cfp |
| NeurIPS 2026 (2027 open) | Describe LLM use if it is an important or non-standard part of the method; authors answer for everything, invented citations violate the code of conduct | https://neurips.cc/Conferences/2026/MainTrackHandbook |

What the project must do: keep `research/AI_USAGE_DISCLOSURE.md` per task (idea, design, code, analysis, text, check); the owner writes the paper text and can defend every claim; open every citation by hand; no AI author.

## 6. Not verified
Official MLSys dates; COLM and NeurIPS 2027 dates; the full text of any paper; the TMLR papers on OpenReview (403), so 2607.17019 only through arXiv; venues of 2502.15075 and 2501.19392; Llama-3.1-8B memory; anything on 8B weights in the harness.
