# Precision per token after `diag` conditioning

Data: dump of Qwen3-1.7B, tune0 and tune1 (512 tokens each), all 28 layers, CPU. Maps fitted on `moments.npz` (other articles).
Score: relative squared error of the attention output after W_O, mean over positions, layers and articles. It is a proxy. No NLL or KL was computed; nothing ran on MPS.

## Result
The unevenness that is left after `diag` is across tokens, and most of the reachable part depends on position only: token 0 and age.
A rule without scores (token 0 at 8 bits, current 64-token block about 5, the block before it and the rest 3, oldest 2) at a mean of 3 bits has 0.0236 error against 0.0531 for uniform 3 bits.
The parts are published (see Prior work). It needs a length correction of the Keys, otherwise most of the gain is lost.

## 1. Spread, 0.5 log2(AM/GM) of predicted damage (gain1.txt)
| across | bits |
|---|---|
| layers x K/V | 0.18 |
| KV heads within a tensor | 0.14 |
| tokens, heads summed | Keys 0.93 (0.10-1.69 over layers), Values 0.33 (0.06-0.76) |
| tokens within a head | Keys 1.68, Values 1.24 |

Predicted damage is first order with isotropic error: p^2 |M^-T q|^2 |Mk|^2 |W_O(v - o)|^2 for Keys, p^2 |Wv|^2 for Values.
Usable gain with whole bits 1..8, tags counted, oracle per 64-query block, mean 3 bits: layers x K/V +0.15, token 0 at 8 bits +0.51, one width per token and layer +2.07, per token x K/V x head +3.03.
These predicted gains are too large. In the real simulation the oracle reaches about +1.0 bit (section 3). Do not quote the predicted ones as achieved.

## 2. What predicts later damage (pred.txt, pred2.txt, stats1.txt)
- Age in blocks of 64, relative to the current block: 1, 0.103, 0.042, 0.027, 0.028, 0.030, 0.025, 0.027.
- Token 0: 38-79% of the predicted Key damage in layers 3-27, about 48-54% of all predicted damage. Layers 0-2: 0-10%.
- Rank correlation with later damage, without token 0: Key norm -0.09, Value norm +0.18, position +0.11, past attention +0.41, past damage +0.37. Qwen3 normalizes Keys (QK-norm), so the Key-norm result may not carry over.
- Predicted gain at 3 bits: Key norm +0.14, Value norm -0.72, position +1.19, position x past attention at most +1.27.
- Delimiters were NOT measured separately (no token ids in the dump).

## 3. Real simulation (sim.py; simA, simC, simD2, simE .txt)
Causal; widths set again every 64 tokens; a stored token can only be cut. All arms carry one 16-bit scale per vector (0.125 bit per value).
Position rules need no tags; `att` pays 11 bits per token and layer (0.005 bit per value). `+u` = Key length correction, written into the stored scale (0 bytes).
"Last" = positions 448-511. Gain in bits uses the measured factor 4.0 between uniform 3 and 4 bits.

| arm, mean 3 bits | error | last | gain mean / last |
|---|---|---|---|
| uniform, harness code | 0.0587 | 0.0579 | -0.07 / -0.06 |
| uniform +u | 0.0531 | 0.0531 | reference |
| uniform, cuttable code +u | 0.0546 | 0.0544 | -0.02 / -0.02 |
| token 0 at 8 bits +u | 0.0357 | 0.0366 | +0.28 / +0.27 |
| **position (tk3-pos) +u** | **0.0236** | **0.0127** | **+0.58 / +1.04** |
| tk3-pos without +u | 0.0433 | 0.0245 | |
| flatter ladder (pos0.5) +u | 0.0236 | 0.0166 | +0.58 / +0.85 |
| position x past attention +u | 0.0271 | 0.0142 | +0.48 / +0.96 |
| same, square roots +u | 0.0233 | 0.0159 | +0.59 / +0.88 |
| oracle (future damage) +u | 0.0150 | 0.0087 | |
| oracle, square root +u | 0.0136 | 0.0054 | +0.97 / +1.67 |
| uniform 4 bits +u | 0.0132 | 0.0135 | |

tk3-pos+u beats uniform 3-bit +u in 56 of 56 layer-article pairs (worst ratio 0.79); articles 0.0240 and 0.0231.

Other budgets (+u unless noted): 
| mean bits | uniform | token 0 | position | last block uniform / position |
|---|---|---|---|---|
| 4 | 0.0132 (0.0150 without u) | 0.0093 | 0.0054 | 0.0135 / 0.0031 |
| 2.5 | 0.0914 (K3V2) | - | 0.0448 (pos0.5) | 0.0904 / 0.0225 |
| 2 | 0.2191 (0.2049 without u) | 0.1404 | 0.1068 | 0.2167 / 0.0645 |

At 2 bits the correction alone makes the uniform arm worse. No K4V2 arm was simulated.

Fixed total bytes (cache holds 8 bits until full, then is cut; at 512 tokens it holds the mean below):
| fixed size | last block: uniform width from the start | whole cache cut | position | position x attention |
|---|---|---|---|---|
| 3 bits x 512 | 0.0531 | 0.0544 | 0.0107 | 0.0092 |
| 2 bits x 512 | 0.2167 | 0.2369 | 0.0567 | not run with the final code |

Error rises smoothly by block for tc3-pos: 0.0006 0.0006 0.0005 0.0008 0.0014 0.0040 0.0071 0.0107. Compare only the last block at equal bytes; earlier blocks hold more bits than uniform.

## 4. Cuttable code (embed.txt)
Sign and 7 magnitude bits, one scale 0.9 x max-abs; a cut drops low bits; decoding uses cell means computed from Gaussian vectors (no model data).
Relative MSE at 2/3/4 bits: 0.133 / 0.0363 / 0.0095 against 0.116 / 0.0351 / 0.0100 for `mid+clip`. A chain of requantizations is worse (0.141 / 0.0469 / 0.0132).

## 5. Failures
- First version (simA): constant length factor per width, oldest tokens cut first: tk3-pos 0.0464, tk2-pos 0.252, worse than uniform 2 bits (0.219). The final version uses a factor per vector and cuts tokens 1, 2, ... last. The two changes were made together; their shares are not separated. The effect of having any correction is separated: 0.0433 without, 0.0236 with.
- The linear damage model fails when many tokens go to 1-2 bits: in simA its oracle (0.0478) was worse than the position rule.
- Key norm and Value norm are useless or harmful here. Attention history changes the mean by -15% to +1%: not worth its tags.
- Block 1 (positions 64-127) at fixed rate is weak (0.0455 against 0.0552 uniform): old tokens entered at 3 bits and pay for the new block.

## 6. Limits
- AGE and the tie order were set on the same two articles that are scored here. One model. The GPU run on the validation articles is the first clean test.
- 512 tokens only. How the gain changes with length is unknown: the window gets cheaper, the old tail gets heavier.
- Old tokens end at 2-3 bits whatever they contain. Retrieval of an old fact may get worse; it must be tested before any claim.
- At 4 bits the NLL loss of uniform `diag` is already only +0.5 / +0.7 / -0.3 / +1.3 (brief), so a gain can show only at 2-3 bits.

## 7. Prior work (pages read through a fetch tool that summarizes; TalkMosaic pages 2-5 read as page images)
| work | what it already has |
|---|---|
| TalkMosaic, arXiv 2409.13941, sec. 3.3.2 | Staircase: precision halves every S tokens of age. Section 4 has no measurement of it |
| PM-KVQ, 2505.18610v2, sec. 3.1, 4.1.2 | Cache starts at 16 bits, shrinks 8/4/2 in place when memory is full; first and last 128 tokens INT16 |
| SKVQ, 2405.06219, sec. 3.2, 4.2 | First 5 tokens and a window of 128 at full precision; heavy hitters considered, gain "not significant" |
| InnerQ, 2602.23200v2, sec. 4.2, 5.1, table 3 | FP16 sink window 32 + recent 96; the reported widths do not appear to count the windows |
| Harmonia, 2602.04595, sec. III-B, V-D | First 32 and last 64 tokens 8-bit mantissa, others 4-bit |
| KVSink, 2508.04257v1 | Sinks also at other positions, kept exact |
| SpectrumKV, 2606.08635v1, sec. 4.3-4.4 | Sinks pinned, attention x exp(-decay x distance), 16/8/4 bits under a budget; decided once after prefill |
| ZipCache 2405.14256, MiKV 2402.18096, QAQ 2403.04643, ARKV 2603.08727 | Width per token from attention scores |
| SemKV 2608.28911, H2O 2306.14048, WKVQuant 2402.12065 | Abstracts only: SemKV ranks tokens by a score and gives two adjacent precisions; H2O keeps recent + heavy tokens; WKVQuant shows no width per token |
| GEAR, 2403.05527 | One width for all tokens, plus low rank and sparse parts |
| BitNest, 2610.02800 | Nested 4/8-bit planes for the KV cache; both planes stay stored |
| KVQuant 2401.18079, RotateKV 2501.16383, KIVI, KVmix 2506.08018, LeanKV 2412.03131, TRACE 2509.03377 | Search summaries only: first token FP16 (KVQuant, RotateKV), recent window (KIVI, KVmix), width by importance (LeanKV), bit-plane layout (TRACE) |
| KVTuner 2502.04420, TurboQuant | NOT checked here |

What I did not find published: (a) the measurement that after conditioning the spread sits in tokens and not in layers, with one statistic and equal bytes; (b) that mixing widths needs a Key length correction at each cut, because a shorter Key loses score next to uncut Keys; (c) an age ladder made only by dropping bits of one stored code under a fixed byte budget, with measurements. Not finding it in a few searches is not proof. Age ladders, exact sinks and cutting a full cache are NOT new.

## 8. Files
- `explore_tokens.patch`: against explore_v8.py (`patch -p1`; checked: applies and gives explore_v9.py). Arms `tk3-pos:diag,diag:mid+clip+unb`, `tc3-pos:...`; `unb` also works on uniform arms.
- `run_tokens.py`: KL from the unquantized cache, same definition as `score` in research/explore_allocation.py, plus NLL and KL per 64 positions. 24 arms, can be resumed.
  `python run_tokens.py --repo REPO --model qwen3-1.7b --out DIR --articles 12`
  `--check` runs on the CPU without a model: budget kept at every step, widths never grow, future tokens do not change earlier outputs. Passed.
- Allocation runs on the CPU (small tensors), tensors stay float32 on the device. MPS was not tried.
- sim.py + sim*.json (every layer), gain1.py, pred*.py, embed.py, bias.py.
