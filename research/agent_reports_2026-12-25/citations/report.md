# Citation check: `paper/journal_draft.tex` and `research/references.bib`

Checked against commit `fd7efb3`. Nothing in the repository was changed.
Line numbers (L…) refer to `paper/journal_draft.tex`.

Files in this folder (`/private/tmp/claude-501/s/395372284326/scratchpad/swarm/citations/`):
- `corrected_references.bib`: 18 replacement entries, same keys
- `new_references.bib`: 16 new entries (14 from the brief, plus OSCAR and WUSH)
- `related_work_draft.tex`: related work, about 700 words, evidence in `%` notes

"Read" below means the paper's HTML or PDF text, unless it says abstract only.

## 1. Published results that overlap with the planned claims

These matter more than the bibliography errors, because they limit what can be called new.

| Work | What it already reports | Where |
|---|---|---|
| AutoQuant KV (NVIDIA, Oct 8, 2026) | Per-layer KL plus an integer program. On Qwen3-8B both reported maps keep ALL Values in NVFP4 and raise only Keys: 17 of 36 layers at 5.33 bits, 26 of 36 at 5.76 bits. This is close to "raise only Keys, in more layers". | "Mixed-precision results", https://nvidia.github.io/Model-Optimizer/announcements/20261008-autoquant-kv.html |
| KV-COBRA | "At ≥2 bpd the choice of allocator barely matters" (Key-only results, comparing compressors). | Sec. 6, https://arxiv.org/abs/2609.24298 |
| KV-COBRA | Replacing its solver with an exact DP lowers the summed distortion by about 12–16% but worsens perplexity by about 0.5. It blames the surrogate, not the solver. Sec. 3.3 of the same paper says the DP reaches the same perplexity "within noise", so the paper is not consistent here. | Sec. 7 and App. D |
| SemKV | Above a quality cliff (2.322 bits on Llama-3.1-8B, affine quantizer), eight token-importance scores give the same outcome. Mixtures that cross the cliff do not recover. "Better quantizers lower the cliff." On Mistral-7B, random selection was not safe. | Sec. 1, 4.2–4.3 and discussion, https://arxiv.org/abs/2608.28911 |
| NOVA-KV | Transforms that flatten variances remove the spread "that bit allocation exploits". | Sec. 1, https://arxiv.org/abs/2608.04074 |
| QServe | Diagonal Key scaling with the inverse on Queries, λ_i = max\|K_i\|^0.5. Prior art for a diagonal map without Hadamard. | Sec. 4.2, Eq. 7–8, https://arxiv.org/abs/2405.04532 |
| RateQuant | One allocator on three quantizers (numbers below). | Table 3, https://arxiv.org/abs/2605.06675 |

Evidence AGAINST "a good quantizer makes allocation unnecessary":
- **Block-GTQ, Table 4a** (allocation inside the Key vector, on top of TurboQuant, needle retrieval). At 3 bits: Llama-3.1-8B 97.73 → 98.40, but Qwen2.5-7B **0.00 → 72.25** (full precision 72.22). At 2 bits: 70.62 → 97.36 and 0.00 → 61.70. https://arxiv.org/abs/2606.24033
- **DEFECT, Table 3** (Qwen3-8B, Keys at 2 bits, rotary-pair codebooks), GPQA / LiveCodeBench / RULER: fixed 34.34 / 20.00 / 49.59; per layer 55.55 / 46.29 / 63.39; whole model 58.08 / 46.29 / 64.15. https://arxiv.org/abs/2612.22714
- **RateQuant, Table 3** (Qwen3-8B, WikiText-2 perplexity, uniform → allocated). 2.5 bits: KIVI 49.32 → 14.86, QuaRot 34.88 → 28.33, TurboQuant 11.79 → 10.57. 4 bits: 9.65 → 9.58, 9.71 → 9.62, 9.94 → 9.59. At 4 bits the largest relative gain is on TurboQuant (3.5%), so "better quantizer, smaller gain" does not hold across its rows.
- **RateQuant, Table 7** (TurboQuant, 3.5 bits): uniform 10.00, per layer 9.85, per head 9.72.

One more useful row: in **WUSH-KV Table 1** (Qwen3-8B, 2 bits) a random orthogonal map gives 14.22 where a plain Hadamard gives 258.29 and no transform 38.08. At 4 and 3 bits the two rotations are close (9.77/9.77 and 10.18/10.06). A 2-bit conclusion drawn from plain Hadamard alone would say little about rotation in general. https://arxiv.org/abs/2609.38121

## 2. Errors in the reference list

Fix these in `research/references.bib`, then regenerate `paper/generated_journal_references.tex`.

### Wrong facts
| Key | Problem | Correct | Source |
|---|---|---|---|
| `liu2023intactkv` | Three listed people (Zhihui Lin, Zhenjia Li, Jianxin Gao) are not authors; seven authors are missing; title and venue differ | Liu, Bai, Lin (Haokun), Li (Yuening), Gao (Han), Xu, Hou, Yao, Yuan. "Improving Large Language Model Quantization…". Findings of ACL 2024, 7716–7741 | https://aclanthology.org/2024.findings-acl.460/ |
| `sun2024massive` | Venue given as ICML 2024 | COLM 2024 | arXiv comment on 2402.17762; https://openreview.net/forum?id=F7aAhfitX6 |
| `tao2025asymkv` | "27th" COLING | 31st, pp. 2316–2328 | https://aclanthology.org/2025.coling-main.158/ |
| `barbero2025firsttoken` | "9th Conference on Language Modeling" | COLM 2025. The first COLM was in 2024 | https://openreview.net/forum?id=tu4dFUsW5z |
| `liu2024minicache` | Note says Findings of ACL 2024 | NeurIPS 2024 | https://papers.nips.cc/paper_files/paper/2024/hash/fd0705710bf01b88a60a3d479ea341d9-Abstract-Conference.html |
| `patel2026turboangle` | Note says the earliest layers are the LEAST sensitive on phi-1.5 | Table 4 says the opposite: layers 0–3 help most (perplexity increase 0.0245 → 0.0122) | https://arxiv.org/abs/2603.27467 |

### Printed with no venue and no identifier
`liu2024minicache` and `shao2026flagrot`. The generator never prints `note`, and their arXiv ids sit only there.

### Published versions exist
| Key | Published as |
|---|---|
| `yuan2024kvbench` | Findings of EMNLP 2024, 4623–4648, doi 10.18653/v1/2024.findings-emnlp.266 |
| `su2025kvsink` | COLM 2025 (openreview gIqb6zWZoO) |
| `cai2024pyramidkv` | COLM 2025 (openreview ayi7qezU87) |
| `xia2025kitty` | MLSys 2026, PMLSys 8, 511–525. The proceedings list "Tsai-chuan Wu" where arXiv has "Robert Wu" |
| `tang2026lukv` | ICML 2026 poster list (icml.cc/virtual/2026/poster/65241); no page numbers found |
| `yang2024qfem` | Future Internet 17(4):185, 2025, doi 10.3390/fi17040185. Fourth author (Junyung Ji), changed title |
| `liu2025kvreview` | Proc. 4th Int. Conf. on AI and Intelligent Information Processing, 207–212, doi 10.1145/3778534.3778567. Six authors; You Fu is only on arXiv |
| `lv2026luwu` | Add pp. 3467–3478 and doi 10.1145/3799682.3840901 |

### Smaller points
- `gu2025sink`: the "unverified" arXiv id is 2410.10781.
- `li2025kvtuner`: PMLR 267:36451–36485 puts Yiwu Yao before Wulong Liu.
- `sheng2023flexgen`: PMLR 202:31094–31116 lists 10 authors. The entry pairs arXiv's 14 with the ICML venue.
- `alizadeh2024llminflash`: the Anthology has "Seyed Iman Mirzadeh" and "S. Khatamifard"; Volume 1, 12562–12584.
- `kang2025turboattention`: "Rühle", not "Ruhle".
- `microsoft2025phi4mini`: arXiv lists "Microsoft", not "Microsoft Research".

These last three have no entry in `corrected_references.bib`; each is a one-word edit.

### Correct as given
Metadata matched for: KIVI, SnapKV, KVQuant, H2O, Scissorhands, AdaKV, StreamingLLM, FlashAttention-2, PagedAttention, CacheGen, mzCache, ARKV, KVmix, Cormack, Hariri, MixKVQ, Henry, FlattenQuant, Wolf, SmolLM3 blog, AutoQuant KV page, Qwen2.5, Qwen3, Gemma 4.

### Venue unverified (arXiv only, no published venue found)
MiKV, RDKV, TierKV, TurboAngle, RateQuant, MultiAlloc, "Spend bytes" (`li2026spendbytes`), FlagRot.
`merity2017wikitext`: arXiv metadata matches; I did not find an ICLR 2017 page to confirm the venue.

## 3. Citations that do not support their sentence

### Should be fixed
- **A. L251, L1321–1323: FlagRot** is cited as a static depth or network-boundary rule. It decides per 32-channel Key piece whether to rotate (abstract, Sec. 1). Its only remark on boundaries is that vLLM's TurboQuant setting keeps the first and last two layers in BF16. Remove it from both places.
- **B. L243–244, L1315–1317, table row L1347: MultiAlloc** is described as gradient-free forward sweeps. Its layer score uses loss gradients (Sec. 4.2, Eq. 7–8: one forward-backward pass per sample). Move it to the gradient group. **KVTuner** is not an O(L) sweep either: it prunes by attention-output error, clusters layers, then searches on end accuracy (Sec. 5.3, appendix). AutoQuant KV does fit the sentence.
- **C. L235–236: KIVI and KVQuant** are cited for giving Keys more bits. I found no such allocation in either; they differ in the quantization axis. Better support: Hariri et al. Theorem 2, KVTuner Table 3, QuaRot Table 6.
- **D. L1322–1324: TurboAngle** is cited to show that early-layer rules misrank. On phi-1.5 its Table 4 finds the earliest group the most useful one, and early boost is lossless on 4 of 7 models. It supports only this: the lossless set there (layers 0–7 and 16–23) is not contiguous.
- **E. L1359–1363: MiKV and RDKV.** MiKV is mixed precision offered instead of eviction, not eviction or merging. RDKV sets widths per Value token and per Key channel together with eviction, so it is not "orthogonal" to bit allocation.
- **F. L247–249, L1319, table row L1349: LuWu** (abstract only read) calibrates attention-output error offline, clusters and searches, then uses an online Layer Activity Score. That is not a one-pass probe. I could not check "unnormalized".

### Wording to tighten
- **G. L1155–1156:** RateQuant's score is E‖∇_K L‖² per head times a fitted distortion curve (Sec. 3.1–3.2), not Σ(g·ΔK)². Call yours a variant.
- **H. L237–239:** RateQuant allocates per head, not per layer.
- **I. L1286–1289:** Xiao, Barbero and Gu study attention sinks. They do not propose quantization formats.
- **J. L250–251:** PyramidKV gives lower layers larger token budgets. That is not a boundary rule and not a bit rule.
- **K. L1325, table row L1350:** QFeM exempts linear modules from activation quantization; it is not a KV-cache method. TurboAttention's priority is range × standard deviation (Eq. 11), not std/median.
- **L. L1282–1284:** "at 2-bit precision" fits KIVI. KVQuant's headline result is 3-bit.
- **M. L915:** Sun et al. see massive activations first appear in layer 2 (LLaMA2-7B) and layer 4 (13B). Xiao et al. is about initial tokens. Neither directly supports "Layer-0 sink protection".
- **N. L872:** the draft says 620 articles in WikiText-2 train; Merity et al. Table 1 says 600. The project counted 620 titles itself (`research/RESULTS.md:2676`), so say how.
- **O. L528:** the Qwen3 report cites Dehghani et al. 2023 (arXiv 2302.05442) for QK-Norm. Henry et al. use ℓ2 normalization with one learned scale. Consider adding Dehghani et al.
- **P. L1364–1367:** CacheGen (compress and stream the cache) and "LLM in a flash" (weights from flash) fit "paged and multi-tier offloading" loosely.

### Supported
L206 (KV benchmark); L253 and L535 (SmolLM3, no rotary embedding every 4th layer); L562 (Phi-4-mini, 25% of the head dimension without rotary); L574 (Gemma 4: sharing 20 of 35 layers, 4:1 local/global); L606 and L1304 (`li2026spendbytes`, Sec. 3 and 5.3); L658 (MixKVQ: 0.16 in layer 0, and the 0.21 mean, which is only in Table 5 of the ACL version's appendix, not arXiv v1); L1154 (KVmix); L1285 and L1299 (Hariri, but Theorem 2 needs E‖K‖² > E‖V‖²); L1288 (Kitty, IntactKV, KVSink); L1292 (llama.cpp, `ggml-common.h`: block of 32 with a half-precision scale); L1319 (ARKV); L1320 (FlattenQuant); L1321 (AsymKV); L1326 (TurboAttention per head); L1411 (AIME).
For Gemma 4, I did not find head dimensions, MQA or Value RMSNorm in the report, so those rest on the checkpoint.

## 4. Notes on the new entries
- **NOVA**: the brief gave only the name. I took it to be NOVA-KV, "Spend Bits Where Queries Look" (arXiv 2608.04074), found by search. Please confirm.
- **KV-COBRA**: on the NeurIPS 2026 poster list, proceedings record not seen. The entry prints as arXiv.
- **DEFECT**: the authors state acceptance at AAAI 2027; no proceedings yet. The entry prints as arXiv.
- **QServe**: MLSys 2025 confirmed from the paper footer and mlsys.org/virtual/2025/3310. Pages not verified.
- **WUSH-KV, CoMixKV, SemKV, Block-GTQ, OSCAR**: arXiv only, venue unverified.
- **OSCAR** (2605.17757) is not **OScaR** (2605.19660).
- KVQuant, KVTuner and "Quantize What Counts" were in the brief but are already in `references.bib`.

## 5. What I could not check
- LuWu full text (abstract through Semantic Scholar, plus the Crossref record).
- OSCAR full text (abstract only; the arXiv HTML was not available).
- Text of Cormack, FlashAttention-2, Wolf, H2O, Scissorhands, SnapKV, FlexGen, PagedAttention, TierKV and mzCache. Only their metadata was checked, so the sentences citing them are not confirmed.
- DBLP: it showed a bot check, so I did not use it.

## 6. Checks run on the files
The repository's own `parse_bib` read both `.bib` files: every entry has author, title, year and a printable venue or id. Every key cited in the related-work draft exists in `references.bib` or `new_references.bib`. I did not compile the LaTeX.
