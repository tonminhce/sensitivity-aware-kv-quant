# Novelty check: "layer-wise KV bit allocation mostly repairs a weak quantizer"
Date 2026-12-25. 43 search queries (list at the end). "Read" = I read that section/table in the arXiv HTML text. Figures were not inspected, only their captions and the text about them. Everything below is paraphrased.

## 1. Verdict
The general idea is NOT new. The controlled layer-wise and K/V-wise experiment was not found with my queries. Our 4-bit null result, taken alone, is already predicted by RateQuant Sec. 4.5 (see 1b).

Not new (do not claim):
1. "Allocation gains are large on a weak quantizer and small on a good one." RateQuant already contains the numbers (2.1).
2. "A rotation and a bit allocation replace each other." Stated for weights and, in words, for the KV cache (2.2).
3. "A suitable transform makes equal bits optimal." Classic result (2010), and a 2026 KV theorem (2.3).
4. "Uniform bits are enough for the KV cache once the quantizer is good." Several 2026 papers say this in a narrower setting (2.4).
5. "With query-weighted costs, an equal budget per layer is close to a global optimum." DEFECT Table A3 (2.5).

Not found (still open to us):
- A crossed experiment, quantizer ladder (none / Hadamard / diagonal+Hadamard) x allocation (uniform / measured-KL dynamic program), over layers and K/V, at equal bytes, same calibration data, several models, with intervals.
- The measurement that a transform acting INSIDE one tensor removes the spread BETWEEN tensors (0.5 log2 AM/GM of measured KL: 2.74 -> 1.20 -> 0.24 on Qwen3-1.7B). Theory in 2.2 and 2.3 is about coordinates inside one vector or matrix. It does not predict the between-layer effect.
- That Hadamard alone is not enough on one model (Qwen3-1.7B, -15.3 [-18.7,-12.0]) and the query-aware diagonal closes the rest.

Safe wording:
"On four small models at 4 bits per value, the benefit of measured layer-wise and K/V-wise allocation over the best layer-uniform setting is at most 0.4 (100 x NLL; small, but its interval excludes zero on SmolLM3) once Keys and Values are conditioned, against 739 and 626 on the two Qwen3 models with the unconditioned quantizer. Earlier work reports parts of this effect per head [RateQuant], per token [SemKV], or for weights [Ordentlich & Polyanskiy]; we isolate it across layers and between Keys and Values with one fixed protocol."

Wording to avoid: "we show for the first time that allocation compensates for a weak quantizer", "uniform is optimal", "optimal allocation" without "for an additive per-tensor KL cost", and any claim below 3.5 bits. (3.5 bits: the brief gives conditioned results only, at most 0.4 gain, and no weak-quantizer number.)

## 1b. How much do RateQuant App. M.4 / Table 16 and Sec. 4.5 already cover?
Covered (we must credit it):
- Data pattern. Table 16 + Table 3 (Qwen3-8B, 4 bits): gain 55.0 on RTN, 0.7 / 0.9 / 3.6 on KIVI / QuaRot / TurboQuant (100 x ln ratio). App. M.4 itself calls RTN the weakest quantizer and ties the large gain to large error.
- Our 4-bit null. Sec. 4.5 condition 2: little gain unless uniform minus FP16 is at least about 0.2 PPL. Our conditioned uniform 4-bit loss is +0.5 / +0.7 / -0.3 / +1.3 (100 x NLL, brief), which I convert to about 0.08 / 0.07 / <0 / 0.13 PPL. All are below that threshold, so "no gain at 4 bits" follows from their checklist: nothing is left to recover.
- Partly the layer level. Table 7 (App. E): layer-level rules on KIVI at 2.5 bits 49.32 -> 38.41 (KVmix rule) / 35.73 (KVTuner rule); per-layer allocation on TurboQuant at 3.5 bits 10.00 -> 9.85. In 100 x ln: 25.0 / 32.2 against 1.5. The bit widths differ (2.5 and 3.5), so this is not a crossed test.
Not covered:
- Why the gain shrinks. RateQuant explains it by headroom. Theorem 3 sets the relative gain to AM/GM of gradient sensitivities, computed "without quantization" and reused across quantizers (Sec. 3.1-3.2); Sec. 3.1 calls head heterogeneity a general property of modern LLMs. In that theory a better quantizer lowers the error but not the spread. We measure the spread itself falling with the quantizer (2.74 -> 0.24, 3.40 -> 0.17 on the two Qwen3 models; only 0.54 -> 0.26 on SmolLM3). This is the part that goes beyond them and tests their assumption.
  Caveats: their weights are per head and gradient-based, ours are measured KL per layer tensor. Large KL values with the weak quantizer may not be additive.
- Same bits, same calibration, layers x K/V, exact DP, paired intervals, four models, query-aware diagonal.
Consequence: lead with the SPREAD result and with low-bit cells where headroom exists. Do not lead with the 4-bit null.

Our own low-bit cells (I recomputed these from ex6_*.json, 24 dev articles, conditioned, 100 x NLL, 95% paired t interval):
| | Qwen3-1.7B | SmolLM3 | Qwen3-4B | Phi-4-mini |
|---|---|---|---|---|
| dp4 - K4V4 | -0.12 [-0.86,+0.61] | -0.36 [-0.64,-0.07] | +0.17 [-0.21,+0.55] | -0.02 [-0.59,+0.54] |
| dp3 - K3V3 | -2.94 [-4.62,-1.26] | -0.67 [-1.37,+0.04] | -3.67 [-4.71,-2.63] | +0.45 [-0.49,+1.39] |
| K4V2 - K3V3 | +2.02 [+0.15,+3.89] | +0.56 [-0.25,+1.38] | -4.04 [-5.73,-2.36] | +3.99 [+3.07,+4.92] |
| K4V3 - K3V4 | -2.76 [-4.35,-1.17] | -0.86 [-1.78,+0.06] | -4.98 [-5.95,-4.01] | -1.46 [-2.26,-0.66] |
So the "and key/value-wise" part of the claim holds only at 4 bits. At 3 and 3.5 bits the K/V split still matters after conditioning, and the brief's "best layer-uniform split" baseline already contains that split. At 3 bits, layer allocation still helps Qwen3-1.7B.

## 2. Close works
### 2.1 RateQuant, arXiv 2605.06675v2, https://arxiv.org/html/2605.06675v2 (read: Tables 1, 3, 6, 7, 16, 17, 23-25, Sec. 3.1-3.4, 4.3-4.5, 5, App. E, M.4)
Table 16 (App. M.4), per-token symmetric rounding, Qwen3-8B, perplexity uniform -> allocated: 4.0 bits 18.76 -> 10.82; 3.5 bits 38.42 -> 14.85. The authors call it the weakest quantizer they tested and link the large gain to its large error.
Table 3, same model, 4.0 bits: KIVI 9.65 -> 9.58, QuaRot 9.71 -> 9.62, TurboQuant 9.94 -> 9.59.
My arithmetic, 100 x ln(uniform/allocated):
| bits | RTN | KIVI | QuaRot | TurboQuant |
|---|---|---|---|---|
| 4.0 | 55.0 | 0.7 | 0.9 | 3.6 |
| 3.5 | 95.1 | 1.7 | 1.3 | 2.8 |
| 3.0 | - | 2.7 | 11.8 | 10.0 |
| 2.5 | - | 120.0 | 20.8 | 10.9 |
This is our main pattern at 3.5-4 bits. It also cuts the other way: on rotated quantizers a gain remains (2.7-3.6 at 4 bits with TurboQuant, 10-12 at 3 bits). Sec. 4.5 lists when allocation helps (heterogeneity, headroom, matched distortion model) and says uniform is a strong baseline otherwise.
Column detail (Table 3): the 4-bit gains for KIVI and QuaRot appear only with separate K/V budgets ("Cal+Sep"). Head allocation alone ("Cal") is worse than uniform there (KIVI 9.72 against 9.65, QuaRot 9.74 against 9.71). At 3 bits head allocation alone does help QuaRot (10.84 against 11.90) and TurboQuant (9.96 against 10.92).
Leaves open: per head, one seed in these tables, no query-aware conditioning; the authors conclude that allocation is useful and never state the weak-quantizer reading as a finding.

### 2.2 Rotation and allocation as substitutes
- Ordentlich & Polyanskiy, High-Rate Quantized Matrix Multiplication II, 2605.13768, https://arxiv.org/html/2605.13768 (read: abstract, Sec. III-E). Weights, Llama-3-8B covariances: the rate advantage of water-filled spacings over plain GPTQ is half the log of AM/GM of the squared Cholesky pivots; it is much smaller after a random rotation, and rotated GPTQ is within about 0.1 bit of WaterSIC. Same AM/GM quantity as our spread. Leaves open: weights, Gaussian weights, high rate, coordinates inside one matrix, no layers.
- Survey "Transforms for LLM Quantization: The Great Inversion", 2608.25188, https://arxiv.org/html/2608.25188 (read: Sec. 7.2, parts of 2-4 and 13). Sec. 7.2 calls rotation a near-substitute for per-coordinate allocation at high rate, says using both adds little, and warns the overlap shrinks at 2-4 bits. The start of Sec. 7 also warns that a reported gain may come from a weak rounder. Leaves open: no KV experiment, no layers.
- Attention-Aware Transform Coding, 2608.14191, https://arxiv.org/html/2608.14191 (read: Sec. V, App. -C3, Table VI). App. -C3 says query-awareness through the rotation and through the allocation do the same job, and doing both counts it twice. Table VI (2 bits, Llama-3.1-8B): LongBench 0.568 standard, 0.553 "per-layer allocation", 0.483 "global allocation". The labels are not fully defined, so do not over-read them. Leaves open: argument only, not tested with a fixed allocation study.
- AWQ, 2306.00978 (read: abstract, Sec. 3.1-3.2, Fig. 2 caption). Per-channel scaling was introduced as a replacement for keeping salient channels in FP16. This is "diagonal scaling instead of mixed precision", inside a layer, for weights, in 2023.

### 2.3 Classic transform coding
- Weng, Chen, Vaidyanathan, "Generalized Triangular Decomposition in Transform Coding", IEEE TSP 58(2), 2010, https://authors.library.caltech.edu/17409 (abstract only). The GMD coder reaches the KLT coding gain, and its optimal bit allocation is uniform because all coefficients have the same variance.
- NOVA-KV, 2608.04074, https://arxiv.org/html/2608.04074 (read: Sec. 2, Theorem 2 text, Table 4 text). Theorem 2: for equal-volume groups the optimal allocation is already equal-width. Sec. 2 also says flattening transforms remove the variance spread that allocation would use. Leaves open: inside one head's vector, not across layers.
- "Ablation, Statistical Inference, and Validation for KV-Cache Compression", 2607.09683, https://arxiv.org/html/2607.09683 (read: Sec. 6). Water-filling gives almost nothing over uniform bits in a calibrated eigenbasis; Proposition 1: equal bits whenever the variance ratio is at most 4. Synthetic regimes only and weak presentation, but the section title is close to our message.
- Huang & Schultheiss 1963 and Goyal 2001: seen only as citations, not opened.

### 2.4 KV papers that report "allocation adds little" with a good quantizer
- KV-COBRA, 2609.24298, https://arxiv.org/html/2609.24298, listed as a NeurIPS 2026 poster in search results (read: Sec. 3.4, 5, 6, Tables 3-5). Sec. 6: at 2 bits per dimension and above, "the choice of allocator barely matters". Values get uniform head budgets because their spectrum is flat (App. F). Leaves open: Keys-only comparison, compares whole methods (rank + bits), heads not layers, no weak-quantizer arm; it argues for allocation below 2 bits.
- SemKV, 2608.28911, https://arxiv.org/html/2608.28911 (read: Sec. 1, 4.1-4.3, 4.9). With a Hadamard-rotated quantizer, allocation has little measurable effect above a quality cliff; a better quantizer moves the cliff lower (2.0 bits fails with affine, delta -0.0448, and is not significant with TurboQuant-MSE, -0.0069). It says the cliff belongs to the model-quantizer pair. Leaves open: allocation over tokens, not layers.
- HQMQ, 2605.27646, https://arxiv.org/html/2605.27646 (read: App. R, Table 17). Layer-wise, sensitivity-driven allocation LOSES to uniform on Mistral-7B: PPL 6.256 at 3.54 bits uniform, 6.553 at 3.50 bits mixed, FP16 6.081. Leaves open: one model, greedy, the bit menu includes a broken level (the authors say so), no weak-quantizer arm.
- SAW-INT4, 2604.19157, https://arxiv.org/html/2604.19157 (read: Sec. 3.1). Plain INT4 collapses on Qwen3-4B, block Hadamard restores 73.11 against 75.64, and more complex quantizers then give little more. Leaves open: does not test layer allocation.
- KVarN, 2606.03458 (read: Table 1). Normalization + Hadamard at uniform 2 bits (60.0) is above Kitty's mixed channels (53.3) on AIME24, Qwen3-4B, with large error bars.
- KVTuner, 2502.04420, Sec. 4.2 (read). The best K/V precision pairs change with the quantization mode, so "sensitivity depends on the quantizer" is known.
- Local Affine Quantization, 2612.03029 (read: abstract, Table 2). Same bits, only the grid or group changes: Qwen3-1.7B PPL 19.6 to 1.3e4 at 4 bits (FP16 17.10). The authors say this table alone does not isolate the cause. It shows that the same bits can work or fail depending on the grid.

### 2.5 Closest number to our result: DEFECT, 2612.22714 (14 Dec 2026), https://arxiv.org/html/2612.22714 (read: Tables 3, 4, A3)
Table A3 (Qwen3-8B, Keys, 2 bits, equal budget), held-out score error relative to the model-wide dynamic program: equal budget in every layer 1.008; MSE-only 1.611; uniform bits 3.194. Table 3: Layer 55.55 / 46.29 / 63.39 against Model 58.08 / 46.29 / 64.15 (GPQA / LCB / RULER). So moving bits BETWEEN layers is worth about 1% of score error (2.5 points on GPQA, 0 on LCB, 0.8 on RULER), and most of the gain is INSIDE the layer.
Leaves open: bits still vary across Key pairs inside each layer, Values are fixed, one model, and the authors do not discuss the consequence for layer-wise methods.

### 2.6 Weights (HAWQ-style allocation against better quantizers)
- Q-Palette, 2509.20214, https://arxiv.org/html/2509.20214 (read: Tables 3, 10). Llama-3.1-8B. Without rotation: 3.25 bits 8063.91 uniform -> 7.33 allocated; 4.25 bits 6.10 -> 5.90. With rotation (HIGGS rows): 3.25 bits 6.64 -> 6.39; about 4 bits 5.98 -> 5.91; Q-Palette TCQ: 3.25 bits 6.48 -> 6.10, 4 bits 5.92 -> 5.81. Same pattern as ours, but quantizers and groups differ between the tables, and the authors read it as support FOR allocation.
- HIGGS, 2411.17525 (read: Sec. 5-6): allocation after Hadamard still gives consistent gains on weights.
- Equal-byte search on small models, 2611.28318 (PDF read, pp. 1-8; Sec. 7.2, 11). Qwen3.5-2B at 4 bits: GPTQ alone lowers NLL 3.62258 -> 3.57643, more than any search (3.62119), and search on top of GPTQ picks uniform 4 bits. The author says this is not evidence of synergy. Exploratory, one model.
- ScaleBITS, 2602.17698 (read: Sec. 1, Table 2 text): claims the opposite for weights at 2-3 bits, that allocation matters more than a finer quantizer.
- QuaRot and SpinQuant: no layer-wise allocation ablation found. HAWQ papers were not opened.

## 3. Evidence against us that a reviewer can use
- RateQuant Table 3: gains stay on rotated quantizers (above).
- Block-GTQ, 2606.24033 (read: abstract, Sec. 4 text): beats uniform TurboQuant-MSE in all 367 layers at 2 and 3 bits. This is allocation inside a head, so it does not contradict a layer-uniform claim, but it must be separated clearly.
- CoMixKV, 2611.10096, Table 8: uniform 36.67, online allocation 40.00 on AIME25 at 4 bits; its FIXED layer sensitivity allocation gives 36.67, the same as uniform. If the set has 30 questions, that is one question.
- TurboAngle, 2603.27467, Table 2: early-layer boost on a rotated coder, but the boosted arms use MORE bits than the baseline (3.28-3.67 against 3.25), so it is not an equal-byte test.
- Our own numbers (from the brief, not re-run): the weak-quantizer gain at 4 bits exists on the two Qwen3 models only (-739, -626) and is absent on SmolLM3 (-0.2) and Phi-4-mini (+1.1). At 3 bits it exists on all four. The conditioned arm still gains at 3 bits on Qwen3-1.7B (-2.9 [-4.6,-1.3]) and at 2.5 bits on Phi-4-mini (-1.9 [-3.3,-0.5]).
- "Your diagonal map IS an allocation." By 2.2, scaling a channel before a shared grid gives it more effective resolution. Say this ourselves: the finding is that the allocation belongs inside the tensor, not across layers.

## 4. Three papers most likely to be cited against us
1. RateQuant (2605.06675): Table 16 against Table 3 already shows our pattern, Sec. 4.5 predicts our 4-bit null, and Table 3 shows leftover gains after rotation.
2. KV-COBRA (2609.24298): already says the allocator hardly matters at 2 bits and above.
3. The transforms survey (2608.25188, Sec. 7.2) with its source 2605.13768: already names rotation and allocation as substitutes, with the same AM/GM quantity.
DEFECT (2612.22714) is technically closest but 11 days old. Cite it ourselves.

## 5. What to add to the paper
- A small table that puts RateQuant's four quantizers beside our ladder, credited to them.
- One arm with allocation per head on the conditioned cache (ex8), because RateQuant's leftover gain is per head.
- Gain as a share of the loss to FP16 as well as the absolute gain, so the headroom explanation can be told apart from the spread explanation.
- A pre-stated equivalence margin, since "as good as" needs a bound and not a non-significant difference.

## 6. Not verified
OpenReview and Google Scholar were not searched directly, only through web search. OSCAR v2 and "Alignment Collapse" (2606.09864) had no HTML; for OSCAR I read parts of v1. HeadQ (2605.03562) is withdrawn. BitDecoding-FP4 (2611.09825): its key smoothing is mean subtraction, not diagonal scaling. No absence claim here is a proof; it means "not found with these queries".

## 7. Queries (43)
KV mixed precision after rotation; rotation equalizes sensitivity; layer allocation unnecessary; TurboQuant uniform vs mixed; HAWQ vs QuaRot/SpinQuant; similar sensitivity after rotation; reverse water-filling LLM; mixed precision on top of SpinQuant/QuaRot; query second moment + Hadamard; is mixed precision necessary; per-layer gain disappears; OptR; SAW-INT4; Kitty/ChanMix; incoherence + mixed bits; linearity theorem; selective rotation; mixed precision and rotation surveys; channel equalization KV; OSCAR + TurboQuant boundary layers; CNN mixed vs uniform; Banner bit allocation; transform coding equal variances; W4A4 after rotation; sensitivity as artifact; GMD transform coder; confounding tradeoffs; equal layer budget; TurboQuant allocation barely helps; variance normalization KV; layer-uniform matches optimal; K8V4 vs K4V4 after rotation; ViT/diffusion mixed precision; KVTC; AWQ + mixed precision; k-bit scaling laws; OpenReview uniform allocation; per-layer variance after whitening; GGUF imatrix mixed quant; critique of weak baselines; December 2026 KV; 2x2 rotation x allocation; HAWQ trace on rotated models.
