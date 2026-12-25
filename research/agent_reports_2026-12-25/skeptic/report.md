# Skeptic: is layer-wise bit allocation really useless after conditioning?

Source: `benchmarks/exploratory/ex4,ex5,ex6_*.json` (ex2 and ex3 read, not needed). Scripts here: `a1.py`..`a10.py`, `make_tables.py`; run with the repo `.venv/bin/python`. No model was loaded and nothing was run on the GPU. The sealed file was not opened.
Units: 100 x nats per token. "diag" = `diag,diag:mid+clip`. Models in the order Qwen3-1.7B / SmolLM3-3B / Qwen3-4B / Phi-4-mini. Intervals are 95% t over 24 articles unless stated. Everything is exploratory.

## Verdict
"Useless" is too strong. What the data support: **after diag, the choice of layers is worth about 0 to 0.14 bit per value on three models by their own sensitivity tables, and at 3.5-4 bits that is too small to matter or to measure.** Four alternative explanations survive, on some models or budgets; a fifth matters only at exactly 4 bits.

| Explanation | Status |
|---|---|
| Floor effect at 4 bits | **Survives.** The 4-bit null says little about allocation |
| Gain comes back at lower budget | **Survives in part.** At 3 and 2.5 bits a small gain remains |
| Allocator weak: wrong Key/Value exchange rate | **Survives on both Qwen3 models**; on Qwen3-4B fixing it leads back to a uniform split |
| Allocator weak: noisy table | **Survives on Phi-4-mini**; no sign of it on SmolLM3 |
| Only bits 2/3/4/8 | True at exactly 4 bits, small in nats; ruled out at 2.5 and 3 bits |
| KLs do not add up | Ranking of arms is fine, level and K/V weight are not |
| 24 articles too few | True for finding the predicted gain, false for bounding it |
| Mean hides articles or tails | Ruled out per article; per token not testable |
| Longer context or harder task | Not testable: every stored loss is on 512 tokens |

## 1. Floor effect (a10, a4)
At 4 bits with diag, one whole extra bit per value buys almost nothing:
- dp5 - (4,4): -0.14 [-0.90,+0.62] / -0.48 [-0.90,-0.07] / +0.19 [-0.24,+0.62] / -0.92 [-1.37,-0.48].
- Half the layers K8V4 - (4,4), mean of 4 constants: +0.17 / -0.58 / +0.22 / -0.22; only SmolLM3 excludes zero.

If 25% more bytes give no visible gain on the Qwen3 models, moving the same bytes between layers cannot. The article SD of dp4 - (4,4) is 1.74 / 0.68 / 0.90 / 1.34; two reruns of one arm that differ only in a neutral constant (ex5) give 1.48 / 0.70 / 0.83 / 0.82.

The floor is not the whole story. At similar uniform loss, rot on Qwen3 still gains: Qwen3-1.7B rot 4 bits, loss 15.4, dp removes 100% [92,109]; Qwen3-4B rot 3.5 bits, loss 3.3, dp removes 58% [38,82]. diag at 2.5 bits, losses 5.9 and 4.3, removes -8% [-52,+16] and 17% [-6,+37].
On SmolLM3 and Phi-4-mini the 4-bit gain is absent already with the paper quantizer (-0.2, +1.1). So at 4 bits the before/after contrast rests on the two Qwen3 models.

## 2. Lower budget (a7, a4)
dp minus uniform with diag, mean over the 4 fixed models (+- 95%):
| bits | against the best split seen on the same 24 articles | against the split the KL table picks |
|---|---|---|
| 4 | -0.08 +- 0.25 | same |
| 3.5 | +0.05 +- 0.45 | same |
| 3 | **-0.70 +- 0.56** | **-1.71 +- 0.54** |
| 2.5 | **-0.78 +- 0.63** | same |

- Qwen3-4B at 3 bits: the reported +0.4 is against (4,2), chosen after seeing the losses. Against (3,3), which the table picks, dp gains -3.67 +- 1.04. The other three models prefer (3,3). A "uniform" baseline therefore still needs a Key/Value split per model.
- Qwen3-1.7B at 3 bits: -2.94, Holm p = 0.04 over 32 rot and diag contrasts. Probably too large: the table predicts 0.5 to 1.4, the first 8 articles give -5.2 and the last 16 give -1.8 +- 2.2, and dp3 (-0.08 above FP16) beats dp3.5, dp4 and dp5 (+0.34, +0.42, +0.41), which cannot be the true order.

## 3. What would an ideal allocator reach? (a6)
Exact optimum on the measured tables. 5-7 bits are interpolated log-linearly between 4 and 8, so those figures are estimates.
- "Layer part" = dp with bits 2..8 against the best fractional K/V split shared by all layers, in bits per value: 0.06-0.11 / 0.11-0.14 / 0.00-0.04 / 0.20-0.31.
- Bits 2/3/4/8 at 4 bits: dp can cut the summed KL by 8 / 7 / 0 / 21%. With 5-7 allowed: 22 / 25 / 15 / 35%. Upgrading a tensor from 4 currently costs 4 bits, so the 4-bit null is partly built in. In summed KL the extra is 0.16 to 0.34, and about half of that in NLL.
- At 3 and 2.5 bits, 5-7 change the cut by about 2 points at most. 1-bit codes (extrapolated) add at most 3 points at 2.5 bits.

## 4. Do the KLs predict the loss? (a4, a5)
- Rank correlation over 13 arms, diag: 0.81 / 0.99 / 0.76 / 0.96.
- Level, diag: realised dNLL is 0.47 / 0.56 / 0.59 / 0.52 of the summed KL. Paper quantizer: 0.90 to 2.30.
- Key and Value KL convert at different rates. Value rate / Key rate, fitted on the 8 uniform arms: diag 0.30 / 0.77 / below 0.1 / 0.95; rot 0.22 / 0.47 / 0.10 / 0.89. The sum over-weights Values on both Qwen3 models with both maps.
- With corrected rates, Qwen3-4B at 3 bits moves from K 3.39 / V 2.61 to 3.97 / 2.03 mean bits: uniform (4,2). Expected loss 1.22 against 1.23 for (4,2). No layer-wise gain is left to find there. On Qwen3-1.7B: 2.59 against 3.10. The rates are fitted in-sample, on the scoring articles.

## 5. Is the table noisy? (a3, a8)
- Each entry comes from 3 articles x 124 positions = 372 tokens. Per-article KLs were not stored, so **article noise cannot be measured from the files.** ex4 and ex6 give identical tables, but from the same articles: that shows determinism, not stability.
- Per-cell scatter around a smooth law: 0.14 / 0.17 / 0.15 / 0.29 in log units. Phi-4-mini has jumps, e.g. layer 3 Value KL 0.91 / 0.83 / 0.03 at 2 / 3 / 4 bits.
- Phi-4-mini at 3 bits: the table promises 42% less loss, the articles give -13% [-49,+11]. In NLL: expected -1.96, realised +0.45 +- 0.94. At 3.5 bits dp is worse than (4,3): +0.54 [+0.07,+1.01].
- SmolLM3: promised 16 / 25%, realised 17 / 22% at 2.5 / 3 bits. The allocator works there.
- Simulation: per-cell scatter alone would leave Phi-4-mini a 23% gain at 3 bits. Losing all of it needs article noise with an SD near 1 log unit, or errors in the early layers that do not add up. The files cannot separate the two.

## 6. Number of articles and the metric (a4, a9, a10)
- Articles needed for 80% power on the predicted gain: at 4 bits 7,052 / 1,129 / no gain predicted / 306; at 3.5 bits 3,281 / 440 / 8,560 / 25; at 3 bits 579 / 37 / 343 / 11.
- The bound is useful all the same: at 4 bits the 95% intervals exclude gains above 0.86 / 0.65 / 0.21 / 0.59.
- The article SD of dp - uniform with diag is 0.6 to 2.1 times (median about 1) what token sampling alone gives, sqrt(2(KLa+KLb)/511). NLL is the noisy part. KL to FP16 on the same articles does not contain this term.
- Stage 7 (not locked): the equivalence test at 3.5 bits on Qwen3-1.7B has about 30% power with one constant and about 75-80% with four, if rounding has the same share of the variance as at 4 bits. All other cells are at 84% or more for a true difference up to 0.4.

## 7. Tails and hard articles (a7, a9)
- Medians and trimmed means agree with the means (Qwen3-4B at 3 bits: mean +0.38, median -0.32, trimmed -0.03).
- Mean of the 3 worst articles, dp - uniform, diag: the interval excludes zero in 3 of 16 cells, all in favour of dp, by 0.4 to 2.6.
- Hard half minus easy half: -0.48 +- 1.27, -0.85 +- 1.10, -0.28 +- 0.89, +0.30 +- 0.50 at 2.5 / 3 / 3.5 / 4 bits. No trend, but a difference of 1 to 2 at 2.5-3 bits is not excluded.

## Experiments that decide
Table files are ready: `tables_<model>.json`. They need no measuring. `allocate` of explore_v8.py was run on every case and hits the budgets; the full script was not run. explore_v8.py must sit in `research/` (ex8.sh copies it there). Let `D=diag,diag:mid+clip`.

    .venv/bin/python -u research/explore_kv_transforms.py --model $m --articles 24 --tables <folder>/tables_$m.json --out <new file> --arms ...

**E1. Does it matter which layers get the bits?** About 8 min per model.
`dp3:$D:sh0 dp3:$D:sh1 dp3:$D:sh2 dp3:$D:anti dp2.5:$D:sh0 dp2.5:$D:sh1 dp2.5:$D:sh2 dp2.5:$D:anti`
sh = same table with layers shuffled within Keys and within Values; anti = most and least sensitive layers swapped. Compare with dp3 and dp2.5 of ex6. If dp does not beat sh, the layer ranking carries no information. If anti is no worse than dp, the test cannot see allocation at all. Expected on Phi-4-mini at 3 bits if the table is right: dp 3.1, sh 6.1 to 7.0, anti 7.8.

**E2. Better allocator, fair baseline at 4 bits.** About 8 min per model.
`5,3:$D 6,2:$D 5,2:$D dp3:$D:rate dp3.5:$D:rate dp4:$D:rate dp3.5:$D:fine dp4:$D:fine`
fine = bits 1..8; rate = bits 2..8 with the Value column rescaled. If dp4:rate and dp4:fine do not beat the best of (4,4), (5,3), (6,2), both the "too few bits" and the "wrong rate" explanations are dead.

**E3. Room to gain.** About 3 min per model.
`2,2:$D 3,1:$D dp2:$D:fine`
Expected losses with the fitted rates, best uniform against dp2: 12.7 / 12.9, 13.1 / 9.4, 5.1 / 8.6, 17.7 / 11.9. The 1-bit column is extrapolated.

**E4. Table noise on Phi-4-mini.** About 1 h, estimated from the ex6 file times. No `--tables`.
`--measure 10 --arms 16,16:none,none dp2.5:$D dp3:$D dp3.5:$D dp4:$D`
(10 T10 - 3 T3) / 7 is an independent 7-article table; its log ratio to T3 is the missing noise. If dp3 now beats (3,3) by about 2, the 3-article table was the problem. If not, the KLs do not add up there.

**E5. KL instead of NLL as readout.** Needs a small change in `nll`: second FP16 pass per article, about 2x time. Apply it to (4,4), dp4, (4,3), dp3.5, (3,3), (4,2), dp3: about 14 min per model.

**E6. Longer context.** Needs a data change: the 24 articles joined into 6 documents of 2,048 tokens. Arms 16,16 / 4,4 / dp4 / 3,3 / 4,2 / dp3; same token count, so roughly 6-10 min per model.

Order: E1 and E2 on Phi-4-mini and Qwen3-1.7B first (about 32 min), then E3 on all, then E4.

## Suggested wording
Replace "layer-wise allocation is not needed after conditioning" by "after conditioning, layer-wise allocation is worth about 0.1 bit per value or less on three of four models by their measured sensitivities; at 3.5 bits and above we cannot distinguish it from a uniform Key/Value split, and at 3 bits and below a small gain remains".

## Not checked
Per-head allocation (ex8) and the KIVI ladder (ex7) had not finished. No experiment above was run. The rates sK and sV, the interpolated bits and the noise simulation are models, not measurements.
