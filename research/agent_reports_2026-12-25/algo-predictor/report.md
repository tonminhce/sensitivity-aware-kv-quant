# Can one tell before any quantized run whether KV bit allocation is worth doing?

## Verdict
1. **Tensor sensitivities: yes, usefully.** Leave-one-model-out, one gradient pass on 128 tokens. Spearman against measured KL within a model and quantizer: 0.84 for all tensors together, 0.75 for Keys, 0.57 for Values. Median ratio predicted/measured 1.2; 80 % of tensors within a factor 3.
2. **Size of the gain: order of magnitude only.** 64 cells (4 models x 4 quantizers x 2.5/3/3.5/4 bits): Spearman 0.80. Where the gain is worth it, the median prediction is 0.47 of the realised one, and 48 % are within a factor 3.
3. **Binary advice at 0.02 nats: safe but too eager.** 20 of 64 wrong, all of them needless "allocate"; no worthwhile gain was missed. In the `rot` and `diag` cells 14 of 32 are wrong. It is not better by count than a lookup of the other three models (17 wrong, but those misses lose 40 nats summed over cells).
4. **It can rarely certify "uniform is enough".** With the 80 % interval: 15 cells "allocate" (14 right), 2 "uniform" (both right), 47 "measure first".
5. **Four models are too few.** The 64 cells are not independent, two models are of one family, and I chose the form of the formula after seeing the KL tables of all four. Leave-one-model-out covers the fitted coefficients, not that choice.
6. **There is no untouched-quantizer test yet.** ex9 holds no KIVI arm (see below).

## The rule (`kv_alloc_diagnostic.py`)
- Gamma_l = d ||dL/dK_l||^2 / tr(Sq): gradient energy per attention score.
- eta = sum_i q_i E[dk_i^2] / d for Keys; nsr = E||dv||_w^2 / E||v||_w^2 for Values, w = diag(W_O^T W_O).
- KL_K = kappa T Gamma/2 * eta/(1 + eta/eta_sat), KL_V = kappa T Gamma/2 * nsr. Both errors reach the head output through the same attention weights, so the Key gradient also serves the Values. This step is an approximation, not a proof.
- Loss = A S^p / (1 + A S^p/N_max), S = summed KL. Gain = loss(best uniform split) - loss(exact dynamic program).
- The interval draws an unknown factor per tensor, per model and for the loss map.
- Rounding is simulated on tokens drawn from channel moments. Against real Qwen3-1.7B tokens the noise agrees within 10 % (median) for the four per-token quantizers. For KIVI Keys it is 2.4 times too high (`step2.txt`), so channel moments are not enough there.
- Fitted on all four models: kappa = 0.57 (1 would be the ideal second-order value), eta_sat = 12.6, p = 1.50, ln A = 0.83, N_max = 12.

## Comparison (leave-one-model-out, `lomo.txt`)
Tensor ranking, Keys, mean Spearman: this rule 0.75; gradient x plain MSE 0.73; gradient norm (weight of RateQuant) 0.66; Key scale 0.45; crest factor 0.33; largest-channel share 0.33.
Weighting the error by Query channels therefore adds almost nothing to the ranking. The gradient does the work.

| Gain predictor | Spearman, 64 cells | rot+diag, 32 | wrong decisions (missed / needless) | nats lost by misses |
|---|---|---|---|---|
| this rule | 0.80 | 0.67 | 20 (0 / 20) | 0 |
| this rule, quantizer also held out | 0.77 | 0.66 | 21 (0 / 21) | 0 |
| predicted uniform loss alone | 0.83 | 0.67 | - | - |
| RateQuant AM/GM of gradient weights | 0.24 | 0.22 | 23 (20 / 3) | 34.5 |
| Key scale / crest / channel share | 0.14 / 0.10 / 0.10 | 0.07 / -0.03 / -0.03 | 31 each (24 / 7) | 71.9 |
| lookup: median of the other models | 0.31 | 0.04 | 17 (10 / 7) | 40.0 |
| always allocate | - | - | 31 (0 / 31) | 0 |
| *needs quantized runs:* RateQuant formula on measured KL | 0.87 | 0.60 | 15 (0 / 15) | 0 |
| *needs quantized runs:* dynamic program on measured KL | 0.86 | 0.54 | 10 (1 / 9) | 0.03 |

RateQuant (arXiv 2605.06675v2, HTML read: Theorem 3, Sections 3.2 and 4) computes the ratio "from sensitivities alone without quantization", so it is the same for every quantizer. My version of it is handicapped: per layer, Keys only, 128 tokens; theirs is per head, Keys and Values, 16 x 512 tokens. Their text also asks for enough loss at uniform bits (Uniform - FP16 >= about 0.2 PPL), so "spread alone is not enough" is not a new point.
At a threshold of 0.05 nats this rule makes 9 errors, the lookup 19, measured KL 5. At 0.01: 16, 14, 14.
Interval coverage (nominal 80 %): 78 % overall, 66 % paper+mid, 81 % rot, 100 % diag.
Using the predicted table to allocate keeps an estimated 81 % of the gain for rot+diag, 48 % for paper+mid and none for diag alone (additive KL through the loss map, not a measured NLL).

## The reviewer's Spearman of 0.00
Partly confirmed. Spread = 0.5 log2(AM/GM) of measured KL at 4 bits.
- Against bits saved, cells below 4 bits: rot+diag 0.26, diag -0.22, rot 0.73 (12 + 12 cells, my interpolation, not the reviewer's).
- Against nats, 32 cells: rot+diag 0.50, diag -0.06, rot 0.62.
- For `diag` there is little to rank: the 95 % interval excludes zero in 4 of 16 cells, one gain exceeds 0.02 nats (Qwen3-1.7B, 3 bits, 0.029 +- 0.017), and even measured KL reaches only 0.16.
- What replaces it: the loss left at uniform bits. The predicted uniform loss alone ranks as well as the full rule, so the spread adds little.

## Frozen rule and ex9
Frozen 2026-12-25 09:52:15 (+0700), `frozen_params.json` with SHA-256 of code and tables; ex9 opened 09:52:56. The predictions use coefficients fitted without the model in question.
ex9 held 1 article of Qwen3-1.7B and no KIVI arm (groups: paper, mid, rot, diag). These are single-article anecdotes on a development model: 2 of 12 decisions wrong, both needless "allocate" for diag; 8 of 12 inside the interval; `rot` at 3 to 4 bits predicted 6 to 9 times too high.
KIVI predictions are stored for all four models. For the three models without real tokens they use a correction taken from Qwen3-1.7B and deserve little trust. Rerun `evaluate.py test9` when ex9 is complete.

## Limits
- Key moments exist only for Qwen3-1.7B. For the others I rebuilt them from the exported diag maps (q/k per channel) and the token crest factor. On Qwen3-1.7B this gives the Query-Key overlap with rank correlation 0.95 and a bias of 1.37 (`chk5.py`).
- Values use the Key gradient; no Value gradient was stored. Heads were not tested: no `measured_heads` file existed.
- 5-bit cells are in the CSV but not in the scores, because K5V5 was never run in ex6.
- An early check in `evaluate.py` gave a factor 16 for KIVI Keys. It grouped channels instead of tokens; I removed it before the freeze. The correct factor is 2.4.

## Files
`kv_alloc_diagnostic.py` (function and self-check), `evaluate.py` (index, lomo, more, real, freeze, test9), `fig_predicted_vs_realised.csv` (80 cells with intervals), `lomo.txt`, `step2.txt`, `freeze.txt`, `test9.txt`, `frozen_params.json`.
