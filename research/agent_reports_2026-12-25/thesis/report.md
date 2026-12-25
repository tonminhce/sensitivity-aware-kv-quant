# Are published KV-quantization findings properties of the quantizer?
2026-12-25. Exploratory. No model was run; stored results only (`effects.py/.txt`, `matched.py/.txt`, `kv_swap.py/.txt` in this folder).
Bits = ln(KL ratio)/(2 ln 2) at equal mean bits, 95% t interval over articles (12; SmolLM3 6). For published perplexities I use the excess ln(PPL/PPL_fp16) in place of KL.
**R** = I read the table or passage myself this round. **F** = taken from another agent's report.

## 0. Verdict
**Do not make this the thesis. Use it as one outcome-neutral replication figure inside "Where should KV-cache bits go? It depends on the quantizer".**
"They shrink or vanish together" is already contradicted by our own data in four places:

1. **Error accumulation does not vanish.** A second text has landed in `ex17/long/qwen3-1.7b/arms_4096.json`. `stack`, 3.125 bits, last 512 of 4,096 positions, KL x 1000:

| Arm | Text 0 | Text 1 |
|---|---|---|
| uniform: quantized writes / clean writes | 29.9 / 29.0 = 0.02 bits | 51.8 / 45.0 = **0.10 bits** |
| age rule: quantized / clean writes | 6.5 / 4.4 = **0.27 bits** | 15.1 / 10.0 = **0.30 bits** |
| age rule: cut early / cut late | 6.5 / 6.4 = 0.01 | 15.1 / 11.7 = **0.18 bits** |
| the same at 2.125 bits | 49.8 / 43.3 = 0.10 | 159.9 / 116.1 = **0.23 bits** |
| recent window: uniform / age rule | 29.9 / 6.5 = 1.10 | 51.8 / 15.1 = 0.89 bits |

   The brief's (c) and (d) are text 0, uniform arm only. Two texts give no interval. **No weak quantizer was run here**, so there is no weak-against-strong contrast for (c), (d) or the recent window.
2. **The first token gains MORE with the strong quantizer on Qwen3-1.7B.** First token exact, 3 / 4 bits: `paper` -0.16 / -0.03, `diag` +0.08 / +0.13, `stack` codes (`tdiag_shape`) +0.15 / +0.17. Phi-4-mini 0.06 / 0.09 against 0.05 / 0.06. SmolLM3 0.06 / 0.10 against 0.05 / 0.10. (One exact token costs about 0.025 bits at 512 tokens, not subtracted.)
3. **Which layers get the bits still matters.** Measured schedule against ONE shuffled copy, 3 bits, `rot` then `diag`: Qwen3-1.7B 1.78 -> 0.32, Phi-4-mini 0.36 -> 0.37, SmolLM3 0.44 -> 0.58. The strong quantizer makes uniform nearly optimal. It does not make layers interchangeable.
4. **Effects do not fall steadily with quantizer strength.** K4V2 instead of K3V3, `paper` / `mid` / `rot` / `diag`: Qwen3-1.7B +0.35 / +0.04 / **+1.51** / -0.33; Phi-4-mini -0.34 / +0.61 / -0.19 / -0.38; SmolLM3 -0.33 / -0.09 / -0.04 / -0.42. Qwen3-4B still prefers K4V2 with `diag` (axis-novelty report).
   Keys-heavy against Values-heavy at the same mean bits (`kv_swap.txt`, ex6, 24 articles, 100 x NLL): with `diag` K3V2 still beats K2V3 on all four models (-15.4, -7.1, -6.5, -6.9) and K4V3 beats K3V4 on three (SmolLM3 -0.86 [-1.78,+0.06]). Under `rot` the same contrasts are -270, -16, -20, -419 and -244, -4.0, -3.4, -9.1. So the preference for Keys shrinks in NLL but keeps its sign. NLL differences shrink for any method that gets closer to FP16, so this alone does not prove the thesis.

## 1. The control that is missing, and that also threatens framing E
"Weak against strong at equal bits" mixes two things: the quantizer, and how broken the cache is. On Qwen3-1.7B the best uniform `paper` cache has KL 5.5 to 9.8 nats per token at 2.5-4 bits: the model is destroyed. The 1.02 bits are measured there.
Gain of the layer x K/V schedule against the best uniform split, at about the SAME uniform KL (x 1000 in brackets):

| Model | `paper` | `rot` | `diag` |
|---|---|---|---|
| Phi-4-mini | 3.5 bits (288) +0.07 [+0.02,+0.11]; 4 bits (137) -0.13 | 2.5 bits (203) +0.15 | 2.5 bits (161) +0.15 [+0.11,+0.19] |
| SmolLM3-3B | 3.5 bits (171) +0.03 [-0.06,+0.12] | 2.5 bits (178) +0.14 | 2.5 bits (157) +0.23 [+0.18,+0.28] |
| Qwen3-1.7B | never below 5,471 | 3.5 bits (197) +0.30 [+0.24,+0.35] | 2.5 bits (195) +0.14 [+0.09,+0.20] |

**At matched loss the weak quantizer gains no more from layers than the strong one on two of three models.** So a sceptic can say: the gain belongs to a broken cache, not to a weak quantizer. Limits: `kl` is a second-order allocator, which explains negative gains; the uniform split is chosen in hindsight; bit widths, and with them the room for a schedule, differ between columns.
Equal bits is still the right question for a user. But "property of the quantizer" needs both comparisons. KVQuant (App. K, R) already says the sink gain is larger at lower bits; MiKV Tables 2 and 6 (R): outlier handling changes nothing at INT3 (100.0 / 99.8 / 99.4) and rescues INT2 (64.0 / 92.6 / 99.2).

## 2. Findings
"Absorbed" = our strong quantizer contains the remedy, so its disappearance is true by construction and may not be counted.

| # | Finding | Source, quantizer | Thesis predicts | What is known | Cheapest test |
|---|---|---|---|---|---|
| 1 | Some MODELS are sensitive | [KVTuner](https://arxiv.org/abs/2502.04420) Sec. 4.3, Table 2 (R): Qwen2.5-7B, KIVI with HQQ | shrink | [PRO-KV](https://arxiv.org/abs/2612.19709) Table 19 (R): Qwen2.5-7B, vLLM k3v4: 0 without, 81 with the Key mean removed, FP16 83. Ours: largest over smallest uniform KL of three models at 4 bits: `paper` 2.97 bits, `rot` 0.83, `diag` 0.38; at 3 bits 1.54 / 0.98 / 0.35 | **0 h**, stored |
| 2 | Layer sensitivity is an "inherent model property" | KVTuner Sec. 5 (R), KIVI and per-token affine; KVmix Table 1 (R text), KIVI-like | shrink at equal bits | 1.02 -> 0.11, 0.29 -> 0.10; not at matched KL (Sec. 1) | `layer` against best split |
| 3 | Keys need more bits than Values | [Quantize What Counts](https://arxiv.org/abs/2502.15075) Table 2 (R), Quanto per token, Llama-3.1-8B 1-shot: K2V4 .547, K4V2 .752; KVTuner Table 2 (R): perplexity K4V2 10.11, K2V4 31.48; [QuaRot](https://arxiv.org/abs/2404.00456) Table 6 (R) | shrink | [2611.20565](https://arxiv.org/abs/2611.20565) (R) shows it: +28.70 -> -0.33 pp. **Against:** Quantize What Counts Table 11 (R): with rotation of K and V still 55.80 against 76.50. QuaRot: K4V3 5.54 beats K3V4 5.65, but K3V3 5.68 beats K4V2 5.75 | K4V2 against K2V4, K4V3 against K3V4 |
| 4 | Keys before the rotary embedding | [KVQuant](https://arxiv.org/abs/2401.18079) Tables 10, 20 (R), int3, LLaMA-7B | shrink or flip | **Flips inside the source paper:** +0.61 bits with per-channel Keys (7.05 -> 6.23), -0.27 per token (10.87 -> 14.68), -0.14 per token in groups of 128 | new arm; `rotatekv` in `published_arms.py` already works before the rotary embedding |
| 5 | Error accumulates over steps | [KVarN](https://arxiv.org/abs/2606.03458) Fig. 4, 5, 10 (R text; values only in figures), KIVI against KVarN, 2 bits, Qwen3-4B | shrink | KVarN itself claims a better quantizer accumulates less, so this row is theirs. Ours: 0.02 to 0.30 bits remain | `one`, `age`, each with `_late`, 4,096 tokens |
| 6 | First token or sinks must stay exact | KVQuant Table 13 (R), k-means codes | stay | Published excess: nuq3 0.43 bits, with 1% outliers 0.19 (Llama-3-8B); 0.78 / 0.40 (Llama-3-70B); 0.14 / 0.13 (Llama-2-7B). Two-decimal perplexities, so rough. Ours: flat or rising | `first` |
| 7 | Recent tokens deserve more bits | [SKVQ](https://arxiv.org/abs/2405.06219) Sec. 4, Table 3 (R text), RTN 2 bits; KVmix Table 4 (R text): loss 2.67% without, 0.86% with, at more memory | stay | KIVI Table 5 (R text) sees "no consistent pattern" between window lengths 32 to 128. Ours: 0.9-1.1 bits, strong quantizer only | `recent`, `age` |
| 8 | Heads differ | [RateQuant](https://arxiv.org/abs/2605.06675) Table 7 (F): KIVI 49.32 -> 14.86, TurboQuant 10.00 -> 9.72 | shrink, not vanish | `diag` 0.16-0.25 bits | `head` |
| 9 | Old needle tokens need precision | MiKV Table 1 (caption and text R), affine | stay | SemKV (F): above a quality cliff, importance scores do not differ | long tasks; not a KL test |
| 10 | Keys per channel, Values per token | [KIVI](https://arxiv.org/abs/2402.02750) Table 1 (R): 2 bits, CoQA 52.93 -> 63.53; KVQuant Table 9 (R): 10.87 -> 7.05 = 0.79 bits | **absorbed** | 2611.20565 | `kivi128` |
| 11 | Outlier channels or values kept apart | KVQuant Table 12 (R): 5.94 -> 5.75 with 1%, 13.3 instead of 12.0 GB; MiKV Tables 2, 6 (R) | **absorbed** by channel scaling | also vanishes with one more bit (MiKV) | - |
| 12 | A better linear map helps | WUSH-KV, RotateKV, Quantize What Counts Table 15 (R): GSM8K 32.7 -> 43.8 | shrink | 7-14% -> 0-2%, single-layer proxy, two articles | `tdiag`, `wush_pos_mid`, `tcqw`, `wush_pos_tcqw` |
| 13 | Instruct models are more sensitive than base models | **No source found** (one extended search). Leave out | - | - | - |

## 3. Does anyone state the general thesis?
I did not find it for KV caches, weights or activations (7 extended searches; absence is not proof). But most rows have an owner:
1. **[2611.20565](https://arxiv.org/abs/2611.20565)**, the closest (R). It asks whether the need for higher Key precision is "intrinsic to attention" or caused by quantizer geometry, and answers with a controlled experiment. That is our thesis for one finding.
2. **[PRO-KV](https://arxiv.org/abs/2612.19709)** (R): one missing mean explains both the layer skip and the collapse of whole models.
3. **[KVarN](https://arxiv.org/abs/2606.03458)** (R): accumulation comes from wrong token scales, and a better quantizer reduces it.
4. **[RateQuant](https://arxiv.org/abs/2605.06675)** (R in part; Table 25 F): distortion curves must be fitted per quantizer, but sensitivities are called reusable across quantizers (Sec. 3.2). That sentence is our best target, with KVTuner's.
5. **KVQuant App. K** (R): the sink gain shrinks once outliers are stored apart.
Weights: Q-Palette 2509.20214 (F) shows allocation gain falling after rotation; survey 2608.25188 Sec. 7 (F) says it for coordinates. [2609.34866](https://arxiv.org/abs/2609.34866) and [ScaleBITS](https://arxiv.org/abs/2602.17698) (abstracts only) do not make the claim. For activations, search summaries point the other way: some layers stay sensitive after rotation (2506.01967, 2606.12487; not opened).

## 4. The figure
**Set, five rows:** 1 models, 2 layers, 3 Keys against Values, 6 first token, 7 recent window. Two are predicted to shrink clearly, one is contested, two are predicted to stay. Row 5 (accumulation) goes into its own panel, because it needs 4,096 tokens and four arms. Rows 10-12 stay out: absorbed, or a comparison of quantizers. Row 4 is the best addition if the arm is cheap.

**Unit:** bits per value saved by acting on the finding, against the best arm that ignores it, at equal stored bytes including side information. For row 1: half log2 of the KL ratio between the most and the least sensitive model. Signed, never absolute.
x = weak, y = strong, diagonal = "property of the model", horizontal axis = "property of the quantizer". Draw each point twice: filled at equal bytes, hollow at equal uniform KL (interpolate the weak arm in log KL). Points with uniform KL above 1 nat are grey and do not count.

**Weak and strong, fixed beforehand:** two of each, ranked by uniform KL at equal bytes on tuning articles. Weak: causal KIVI-style and `rot`. Strong: `tdiag` with shaped rounding and `tcqw`. The first token must NOT be exact inside "strong", or row 6 is absorbed. `paper` and `mid` go to the appendix: nobody uses them, and they destroy Qwen3-1.7B.

**Selection rule, committed with a date before any run:**
1. Frame: every KV-quantization paper cited in the survey 2608.25188 plus the novelty list, up to a fixed date.
2. A finding enters if (a) the abstract, contribution list or a numbered observation states it as general, (b) a table compares arms at equal or computable memory, (c) it can be tested without training on models up to 4B, (d) no strong quantizer contains its remedy. Borderline: row 3, because channel scaling removes the outlier channels of Keys. Report it with a flag.
3. One row per finding, represented by the earliest paper. **All** that enter are run and shown. Exclusions are listed with the letter that failed.
4. The owner and a second person apply the rule separately; report disagreements.
5. Reproduce first: with the weak quantizer the effect must reach 0.10 bits in the published direction, otherwise "not reproduced here", never "shrunk".
6. **Regression to the mean:** findings were published because they were large with a weak quantizer, so they shrink under ANY change. Control: weak 1 against weak 2. Shrinkage counts only beyond that.

## 5. Pre-registration table
D = effect in bits, averaged over 2.5, 3 and 4 bits; I = D(weak) - D(strong), paired by article, 60 sealed articles, each model reported, Holm over rows. "Shrinks" = lower limit of I above 0.10 at equal bytes. "Property of the quantizer" = the same also at matched KL. "Gone" = whole 90% interval of D(strong) inside +-0.10. "Stays" = lower limit of D(strong) above 0.10 and I not above 0.10. Anything else is "undecided". (0.10 bits is 13% of KL. The margins are my proposal.)

| Finding | Predicted | Margin | Refuted if | My guess |
|---|---|---|---|---|
| 1 Model sensitivity | shrinks on both comparisons | I > 0.50, strong range < 0.50 | strong range above 0.50 | holds; four models, so descriptive only |
| 2 Layers | shrinks at equal bytes; at matched KL open | I > 0.10; D(strong) < 0.15 | I below 0.10 on 2 of 4 models | equal bytes holds, matched KL fails on 2 models |
| 3 Keys over Values: K4V2 - K2V4, K4V3 - K3V4 | shrinks, sign stays | I > 0.10 | D(strong) not smaller on 2 of 4 models | shrinks, sign stays (ex6); the channel scaling in `diag` partly contains the remedy, so say so |
| 5 Accumulation: quantized - clean writes, 4,096 tokens | shrinks, not gone | I > 0.10 | D(strong) as large as D(weak) | open |
| 6 First token | stays | D(strong) > 0.10 | D(strong) < 0.05 on 3 of 4 models | true on Qwen, false on Phi-4-mini |
| 7 Recent window | stays | D(strong) > 0.30 | below 0.30 on 2 of 4 models | holds at 4 bits, fails at 2.5 on SmolLM3 |
| Whole thesis | rows 1, 2, 3, 5 shrink AND 6, 7 stay | - | two or more rows on the wrong side | **refuted as worded** |

Cost, from the framing panel's 2.3 min per arm for four models and 12 articles: 7 arms x 4 quantizers x 3 budgets = 84 arms, 3 to 4 h at 512 tokens; row 5 at 4,096 tokens 8-16 arms x 21 min, 3 to 6 h. Sealed articles come on top (12 min per arm by the panel's estimate, 17 h for all 84, so use one budget or fewer arms). `stack2/explore_axes.py` already has `layer`, `head`, `first`, `recent`, `age` and `_late` for `paper`, `mid`, `rot`, `diag`, `shape`; KIVI-style and `tcqw` must be added.

## 6. Is it the stronger paper?
No, not as a thesis. It is broader and easier to remember, but it promises a joint disappearance that our data already break, four of its rows have been published one by one, and its main contrast is partly measured on destroyed models. "It depends on the quantizer" survives every one of these results, also a row that flips sign. What is worth taking is the design: a list of findings fixed in advance, re-measured with two weak and two strong quantizers, at equal bytes and at equal loss. I did not find that anywhere, and it is publishable whichever way the rows fall. Put it into E as the opening figure. It becomes the title ("Which KV-cache quantization findings survive a better quantizer?") only if at least six findings pass the rule and the matched-loss points agree with the equal-byte points. E itself must add the matched-loss control, or a reviewer will add it.

## 7. Not checked
- Nothing was run. SmolLM3 has 6 articles, ex17 has 2 texts and one model. Qwen3-4B has no ex9 results.
- Development articles only, reused by every study. The shuffled schedule is one permutation.
- KVarN values exist only in figures. KVmix and SKVQ: text, not all cells. Papers marked F were not opened by me. No figure was looked at.
- Papers were read as saved arXiv text or through a page-reading tool; check cells by eye before citing.
- Quantizer details of KVTuner's HQQ backend and of Quanto (grouping) were not checked.
- 7 extended searches. OpenReview and Scholar were reached only through them.
