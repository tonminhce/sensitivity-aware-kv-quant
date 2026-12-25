# prior-art-4: what of "shared code + codes per layer" is still new
25 Dec 2026, 20:28 to 20:50. Text only, no computing.
Marks: **R** = I read the relevant passages in the paper's own text (not every page). **A** = abstract only. **T** = title / publisher record only. **M** = content from memory, not checked today. "Not found" means not found by the searches in section 9. It is not proof of absence.

## 1. Verdicts
| # | Question | Verdict | Who must be credited |
|---|---|---|---|
| 1 | Code shared by many layers PLUS a code per layer of what is left | **Published as an idea.** Our exact form was not found | GALA (closest), ResidualQuant, DepthWeave-KV, KVPath, BellowsKV (its "whisper"), PrismCache / AQUA-KV / XQuant-CL (chains) |
| 2 | How a fixed byte budget is split between shared and private | **Theory is old** (Gray-Wyner). For KV caches: ablations of width against bits INSIDE one shared code, and single base/residual settings. **No sweep of shared against private at equal bytes found** | Gray & Wyner, Viswanatha et al., Sula & Gastpar; BellowsKV, PiedPiperKV, KVBits, MOB-KV, KVTC |
| 3 | The best place for bits flips with the quantizer | **Published** for Keys against Values and for the order of heads. Not found for shared against private | 2611.20565 (sign change with intervals), RateQuant |
| 4 | Query-weighted trellis or vector search, weight in the encoder only | Weighted vector search **published** (A2ATS). Weighted greedy rounding **published** (SQuat). Trellis with the full Query matrix: **still not found** for KV caches | see also S/swarm/prior-art-3/report.md |
| 5 | White map, whole weight left to the encoder | White(ning) maps for KV **published** (Dual-QK, KVBits). NOVA-KV does the **opposite** of us. The combination was not found | NOVA-KV, Dual-QK, KVBits, WUSH-KV |
| 6 | PiedPiperKV | No code per layer. One latent per 16 layers, trained maps, Keys rebuilt | |

## 2. Question 1: the close papers
**GALA** 2612.10105, 6 Dec 2026, preprint only. **R**. https://arxiv.org/html/2612.10105
- What: one 512-number base per token, plus 192 numbers for each of 8 full-attention visits. Both are stored in FP8 (Eq. 4 to 6: each residual is computed against the already quantized base). Keys and Values are coded together. The decoders are folded into attention, so nothing is rebuilt.
- It also reports a zero-training version with SVD start (KL 0.0196 at 2.25 KiB per token) and compares it with a "loop-local" variant (512 per physical layer + 128 per loop).
- Differences: the base is computed from the FIRST visit only, ours from all layers; its residual is a low-rank FP8 vector, ours a full-width trellis code of 0 to 3 bits; a looped MoE model whose adapters are then trained by distillation, ours an ordinary frozen model with closed-form maps; it shares Keys and Values, we share Values only; no Query weight found; it names the missing equal-memory comparison (8x MLA) as a limitation.
- Consequence: "a shared code plus a code per layer" is NOT ours as an idea.

**ResidualQuant** 2610.10381, 7 Oct 2026 (v2 29 Oct), preprint only. **R**. Looped transformers: the last loop's Keys and Values in INT4 are the anchor, the other loops store INT2 residuals after a least-squares scale; bits [2,2,2,4]. Difference: the anchor is one loop's own cache, not a fitted shared code; loops share weights, our layers do not.

**DepthWeave-KV** 2607.06523, 7 Jul 2026, preprint only. **R**. Neighbouring layers share BASIS vectors; every layer and token stores its own 8-bit coefficients plus a gated 4-bit residual (Eq. 1). Difference: the basis is shared, no code is shared. Caution: the base model is not named and the text contradicts its Eq. 2, so do not lean on its numbers.

**BellowsKV** 2610.35023, 26 Oct 2026, preprint only. **R**. One latent per 2 to 4 layers, closed form. App. B.6 "whisper": 32 FP16 coefficients per token and block that repair the Key residual, with a basis fitted per text. Difference: the correction is shared by the block, not per layer; Keys only; it found the same for Values unreliable. Its Values stay in the latent and are folded into the output projection: credit this for our reader.

**KVPath** 2611.16072, 11 Nov 2026, preprint only. **A**. Full base at layer 1 plus small deltas in later layers. A trained architecture, not a codec for a frozen model.

**PrismCache** 2612.18227, 11 Dec 2026, preprint only. **R** (parts). Predicts each layer from the layer before with a map taken from the weights, a cheap correction per block of tokens, and a 2-bit code of what is left. **AQUA-KV** (ICML 2025, **R** parts) does this with trained linear predictors; **CORAL-KV** 2610.12514 (7 Oct 2026, **R** parts) for video; **XQuant-CL** 2508.10395 (Aug 2025, **R** parts) for the layer inputs, with an accumulator. Difference: chains. Layer l needs layer l-1 rebuilt; ours reads each layer on its own from z.

**XQuant** 2510.11236 (EMNLP 2025, **R** parts): adjacent layers share the quantized Values and keep their own scales. No residual code.

**KVBits** 2612.40502, 24 Dec 2026, preprint only. **R**. One 2 KB code for all layers, nothing per layer. Its limitations and future work, as far as I read them, do not mention a code per layer.
**KVTC** (ICLR 2026, **R** parts): one PCA over layers and heads, bits by dynamic programming, entropy coding, storage only. **EmbedKV** 2612.30841 (18 Dec 2026, **R** parts): the same transform over all layers, bit planes in rate-distortion order.
**xKV** (ICML 2026, **A**): shared subspace per layer group and per prompt.
**CLLA** 2410.15252 (**R** parts): layers trained to reuse one INT4 latent.
**MOB-KV** (EMNLP 2026, **R** parts): inside ONE layer, Keys = low-rank part + quantized rest, Values = direct quantization. It reports that Values gain nothing from low rank plus residual. Our result (Values gain a lot when the low-rank part is shared by all layers) must be set against this.

## 3. Question 2: the split
- Theory: a common description plus private descriptions of correlated sources is the **Gray-Wyner network** (1974). Sula & Gastpar (CISS 2020, abstract-level reading of 2002.01348) give the trade-off between the private sum rate and the common rate for Gaussian sources. Viswanatha, Akyol & Rose (IEEE Trans. IT 2014) and Xu, Liu & Chen (IEEE Trans. IT 2016) treat the lossy common information. "Quantizer Design to Exploit Common Information in Layered and Scalable Coding" (IEEE Trans. Signal Processing 2021; I read the abstract of its preprint 1802.02702) designs common and individual streams together. That is our split in another field.
- KV caches, width against bits inside ONE shared code: BellowsKV Sec. 4.2 (cutting the width costs more than cutting bits), PiedPiperKV Table 15 (4 bits best at high compression), KVBits Sec. 4.1 (4 bits best).
- KV caches, other splits: MOB-KV (rank against bits, one layer), RAPID 2612.32443 (19 Dec 2026, **R** parts: Lagrangian split over layers, tokens and coordinates, but the latents are per layer), KV-COBRA (NeurIPS 2026, **A**: rank against bits per head), RDKV 2605.08317 (excerpt only), KVTC B.10 (number of layers joined).
- **Expected objection (my reasoning, not from a paper):** for Gaussian data and squared error, one joint transform over all layers with reverse water-filling is at least as good as shared + private. Our reason for the split is the READER: each layer must read few bytes and rebuild nothing. So KVTC's transform at equal bytes must be in the table as the bound, and the paper must say what the split loses against it.

## 4. Question 3: flips
- **2611.20565** (Nov 2026, preprint only, **R**), Table 4, one pair of Qwen2.5 models: only the Key quantizer changes. K4V2 minus K2V4 goes from +15.05 [13.58, 16.65] to -3.66 [-5.80, -1.56] points. Its words in Sec. 5.1: "keys do not universally demand more precision". This is the flip, published with a controlled test.
- **RateQuant** 2605.06675v2 (**R** parts): using one quantizer's error curve for another puts the bits on the wrong heads and ends up worse than uniform bits. K/V split 2.85/2.15 for KIVI at 2.5 bits, moving to 4.1/3.9 at 4 bits.
- Against a general flip: MiSTiQ (trellis) still prefers more bits for Keys (Sec. 5.3, **R**); "Quantize What Counts" (Findings ACL 2026, **A**) claims Keys first at any budget.
- Our own numbers in the brief do not show a flip: at 2.55 bits with R = 4096, K3V1 gives 19 and K2V2 gives 22, one text. That is Keys first.

## 5. Questions 4 and 5: weight and map
**NOVA-KV** 2608.04074 (Aug 2026, preprint only, **R**, two long passes):
- Key map R_K = M_q^(1/2) E, with E from the eigenvectors of M_q^(1/2) S_k M_q^(1/2). R_K R_K' = M_q, so plain distance after the map equals the Query-weighted distance before it (Prop. 1).
- It is not white: the spread of the variances is kept on purpose, and groups of 4 are then balanced so that each gets the same bits (Thm. 2).
- The weight is used offline, in the map. The search is ordinary nearest neighbour, 256 entries per 4 numbers. Values: orthogonal map, INT2.
- So: NOVA puts everything into the map and nothing into the search. We put nothing into the map and everything into the search. It states that Keys and Values are not optimized jointly.
White maps: **Dual-QK** 2610.09827 (7 Oct 2026, **R** parts) multiplies Keys by (C_K + eps I)^(-a/2) and Queries by the inverse, then INT2 rounding. **KVBits** Sec. 2.1 (**R** parts) removes the pre-RoPE mean and whitens per layer before a shared code with plain rounding. In neither did I find a weight in the encoder. **WUSH-KV** (**R** parts): general invertible map, plain rounding.
Weighted search: **A2ATS** (Findings ACL 2025) picks codewords under the Query matrix; **GSRQ** (ICML 2026) weights the codebook learning; **SQuat** weights greedy rounding; CurveTQ and XOR-Trellis (weights, diagonal only). The new search (section 9) added no Query-weighted trellis for KV caches.

## 6. Keys: news for the next step
- **GaugeRoPE** 2611.20524 (16 Nov 2026, preprint only, **R** parts), Theorem 1: a latent can be scored directly under RoPE if and only if its decoder is complex-linear inside each rotary frequency. It builds exactly the "one complex PCA per frequency", per layer, 8-bit carrier plus a 4-bit residual code for Keys and Values. Our complex PCA in shared/spectrum.py is therefore **published for one layer**; I found no version over all layers.
- **CommVQ** (ICML 2025, **A**) and **RankVQ** (NeurIPS 2026, **A**): codebooks that commute with RoPE.
- **PRO-KV** 2612.19709 (12 Dec 2026, **A** and parts): subtract the mean Key before RoPE. With CarrierKV, SealKV and KVBits, mean removal is published at least four times (CarrierKV as described in BRIEF4, SealKV as read in prior-art-3; not reopened today).
- PiedPiperKV appendix (**R**): before RoPE the Keys of 16 layers need only 35 to 38 directions and all layers together 38 to 44 by its count, while Values need 730 to 890. After RoPE this is lost. Fits our finding that Keys are now the bottleneck.

## 7. Question 6: PiedPiperKV 2612.15818 (9 Dec 2026, v1, preprint only)
**R**: the PDF text, main passages and tables, through pdftotext on the copy the fetch tool kept. One latent per 16 consecutive layers, separate for Keys and Values; width C/8 to C/32; 8 or 4 bits; PCA start, then 2,000 Adam steps on logits and hidden states. Keys are rebuilt before RoPE, so generation is 1.6 to 2.3 times slower. Scores kept: 97.7% at 27x, 96.9% at 47x. A search for "residual", "per-layer", "private", "allocat" found no code per layer. It says that BellowsKV's released code does not accept Qwen models. Semantic Scholar lists one citing paper: KVBits.

## 8. The 15 strongest papers to build on or compare with
Venue check: "listed" = I found the title in the publisher's own proceedings page today; "record" = publisher's metadata through Crossref.
| Paper | Venue | Why | Baseline? |
|---|---|---|---|
| KVTC, KV Cache Transform Coding | ICLR 2026 (listed, proceedings.iclr.cc) | PCA over all layers with optimal bits: the bound for our split | **must** |
| AQUA-KV, Cache Me If You Must | ICML 2025, PMLR 267 (listed) | best-known cross-layer prediction + residual code | **must** |
| xKV | ICML 2026, PMLR 306:12758 (listed) | shared subspace over layers | **must** |
| TurboQuant | ICLR 2026 (listed) | standard low-bit code, in vLLM | **must** |
| KIVI | ICML 2024, PMLR 235 (listed) | the common reference | **must** |
| OSCAR | NeurIPS 2026 (listed, neurips.cc) | Query-aware rotation at 2 bits | **must** |
| SealKV 2612.02036 / MiSTiQ 2611.21216 | preprint only | plain trellis at equal bytes | **must** (one of them) |
| BellowsKV 2610.35023 | preprint only | closest closed-form shared code, same Value reader | **must** |
| KVBits 2612.40502, PiedPiperKV 2612.15818 | preprint only | trained shared codes at very low rates | compare; run if code exists |
| GALA 2612.10105 | preprint only | base + residual: run "base from the first layer" and "low-rank residual" as ablations | **must, as ablation** |
| KV-COBRA | NeurIPS 2026 (listed) | rank against bits under one budget | compare |
| QTIP | NeurIPS 2024 (listed) | the trellis code we use | build on |
| CommVQ | ICML 2025, PMLR 267:36831 (listed) | codes that commute with RoPE, for shared Keys | build on |
| MOB-KV | EMNLP 2026, p. 45939 (listed) | low rank + residual inside a layer; says the opposite about Values | discuss |
| CacheGen; Oaken | SIGCOMM 2024 (record, 10.1145/3651890.3672274); ISCA 2025 (record, 10.1145/3695053.3731019) | systems view: what a cache codec must cost | discuss |

Also listed today: QuaRot, KVQuant, MiniCache, Cross-Layer Attention (NeurIPS 2024); NSNQuant (NeurIPS 2025); KVTuner, QuantSpec (ICML 2025); GSRQ (ICML 2026, 306:58743), Proteus trellis codes (ICML 2026); PM-KVQ (ICLR 2026); XQuant (EMNLP 2025); A2ATS (Findings ACL 2025); Quantize What Counts (Findings ACL 2026); VecInfer, MixKVQ (ACL 2026); RankVQ, EchoKV, ResKV (NeurIPS 2026); ScaNN paper (ICML 2020, PMLR 119). Record: RotateKV (IJCAI 2025). Titles only, not opened: HACK (SIGCOMM 2025), KVServe (SIGCOMM 2026), Omni-LUT (ISCA 2026).
**Venue not verified:** SQuat, YAQA, GEAR, CLLA, XQuant-CL. **I found no published version of** RateQuant, NOVA-KV, WUSH-KV, GaugeRoPE, RAPID, EmbedKV, DepthWeave-KV, ResidualQuant.

Theory, journal versions (all through Crossref records; contents **M** unless section 3 says otherwise; IEEE pages were not opened):
| Topic | Reference |
|---|---|
| Transform coding | Goyal, IEEE Signal Processing Magazine 18(5):9-21, 2001, 10.1109/79.952802; Huang & Schultheiss, IEEE Trans. Communications 11(3):289-296, 1963 |
| Reverse water-filling | Kolmogorov, IRE Trans. Information Theory 2(4):102-108, 1956 |
| Bit allocation | Shoham & Gersho, IEEE Trans. ASSP 36(9):1445-1453, 1988 |
| Shared + private | Gray & Wyner, Bell System Tech. J. 53(9):1681-1721, 1974; Wyner, IEEE Trans. IT 21(2):163-179, 1975; Viswanatha, Akyol & Rose, IEEE Trans. IT 60(6):3238-3253, 2014; Xu, Liu & Chen, IEEE Trans. IT 62(2):754-768, 2016; Sula & Gastpar, CISS 2020, 10.1109/ciss48834.2020.1570617017; Quantizer Design to Exploit Common Information, IEEE Trans. Signal Processing 69:1787-1796, 2021 |
| Successive refinement | Equitz & Cover, IEEE Trans. IT 37(2):269-275, 1991 |
| Side information | Wyner & Ziv, IEEE Trans. IT 22(1):1-10, 1976 |
| Trellis codes | Marcellin & Fischer, IEEE Trans. Communications 38(1):82-93, 1990; Trellis-coded vector quantization, IEEE Trans. IT 37(6):1551-1566, 1991; Entropy-constrained trellis-coded quantization, IEEE Trans. IT 38(2):415-426, 1992 |
| Noise feedback | Adaptive noise spectral shaping, IEEE Trans. ASSP 27(1):63-73, 1979 |
| Coarse code + residual code | Jegou, Douze & Schmid, IEEE TPAMI 33(1):117-128, 2011; Babenko & Lempitsky, CVPR 2014:931-938; Advances in residual vector quantization, IEEE Trans. Image Processing 5(2):226-262, 1996; Juang & Gray, ICASSP 1982:597-600 |

## 9. What I searched
18 web searches: shared latent + per-layer residual (3 wordings); Gray-Wyner with KV caches; shared/private rate allocation with KV caches; K/V split flips (3 wordings); Query-weighted search; OpenReview (2); systems venues (2); AQUA-KV; CommVQ; Gaussian Gray-Wyner; NeurIPS 2025; NeurIPS 2026.
Nine arXiv listing queries (KV cache with: cross-layer, across layers, residual + shared, rate-distortion, trellis, Wyner, successive refinement, whitening, layer-specific) and all KV compression titles of 8 to 24 Dec 2026. "Successive refinement" gave no hit; "Wyner" gave one, older than June 2026, which I did not open.
Title scans of the proceedings of NeurIPS 2024, 2025, ICML 2024 to 2026, ICLR 2025, 2026, ACL 2025, 2026, EMNLP 2025, 2026, NAACL 2025, and the NeurIPS 2026 program. A title scan misses papers whose title does not say "KV cache", "cross-layer" or similar.

## 10. Not checked
- **OpenReview reviews: none read.** The site shows a browser check to automated readers; I did not go around it. I cannot say what reviewers objected to.
- MLSys 2026 (list came back empty), COLM, TMLR, ICLR 2027 submissions, OSDI, SOSP, ASPLOS, MICRO, EuroSys, VLDB lists. Systems venues only through Crossref title queries.
- Citing papers of KVTC and GALA (rate limit). RDKV, TaSQ, FibQuant, E8 lattice Keys 2610.15384, RQ-style video codecs: not opened.
- Whether code exists for GALA, KVBits, BellowsKV, SealKV.

## 11. Claims I believe are safe (wording for the paper)
1. Construction: "Prior work stores one code per token for several layers [KVTC, BellowsKV, PiedPiperKV, KVBits], or a base latent with low-rank residual latents in looped models [GALA]. We combine a 4-bit code shared by the Values of all layers with a low-bit trellis code, for each layer, of the part the shared code does not predict. All maps are closed form and the model is frozen."
2. Split: "We measure how a fixed number of stored bytes should be divided between the shared and the layer-wise codes. This is a Gray-Wyner type problem [Gray & Wyner]. In the KV-cache papers we examined we found ablations of width against precision inside a shared code [BellowsKV, PiedPiperKV, KVBits], but not this comparison." Only after the equal-byte grid on all texts and more than one model.
3. Encoder: "Query-aware KV quantizers place the Query statistics in the transform [NOVA-KV, OSCAR, WUSH-KV], in codeword choice [A2ATS], or in greedy rounding [SQuat]. We whiten the vectors and use the full Query second moment only in the trellis search; the decoder does not depend on it."
4. Reader: "As in BellowsKV and KVBits, Values are summed in the code space and mapped once." This is a credit, not a claim.
5. Flip, only if our equal-byte data show it: "Changing the Key quantizer can reverse the preferred Key/Value split [2611.20565]. We find that adding a shared Value code also changes it."

## 12. Sentences we must NOT write
- "We are the first to combine a shared cross-layer code with codes per layer." (GALA; also ResidualQuant)
- "No prior work shares one code across all layers." (KVBits, KVTC)
- "We are the first to show that the best bit split depends on the quantizer" or "that it reverses." (2611.20565, RateQuant)
- "We introduce attention on compressed Values without rebuilding them." (BellowsKV, KVBits, GALA)
- "We introduce mean removal / whitening for KV caches." (PRO-KV, CarrierKV, SealKV; Dual-QK, KVBits)
- "We introduce a shared Key code that commutes with RoPE." (GaugeRoPE for one layer; CommVQ)
- "The first trellis" or "the first Query-aware encoder for KV caches." (MiSTiQ, SealKV; A2ATS, SQuat)
- "Shared plus private codes are optimal." (squared-error theory favours the joint transform; ours is a reader constraint)
- "NOVA-KV whitens the Keys." (it does not)
- "Nobody has published ..." in any form. Write "we did not find", with the search date.
