# Values: how low can they go?

Offline study on real tensors of ONE model (Qwen3-1.7B), all 28 layers, 2 development articles (tune0, tune1, 512 tokens). No NLL or KL was run with the new code: that is the GPU step. Exploratory.

## Setup
- Score per layer: squared error of the causal attention output after W_O, relative to the output (positions >= 16). `geo` = geometric mean over 28 layers of the ratio to `diag` Values at 2 bits.
- `predKL` = sum over layers of error x (measured KL / error of `diag` 2 bits in that layer, from ex6), x100. Fitted on Values at 2 bits only. Check against measured KL it was not fitted on (t1): diag 3 bits 3.01 vs 2.69, diag 4 bits 0.83 vs 0.73, rot 2/3/4 bits 12.1/3.36/0.93 vs 11.7/2.82/0.75. So it is 3 to 23% too high. It ranks options; it is not a loss. Raw error alone correlates only 0.39 to 0.52 (log) with KL across layers. For Keys it was not validated as a sum (t1 log correlation of raw K3 error and KL: -0.05).
- Maps are fitted on `moments.npz` (other articles). All rows below keep token 0 exact unless marked: costs (16 - b) / tokens, 0.014 bit per value at 1024 tokens, not included in the columns.
- Stored bits include one byte of gain per vector (0.0625). The Rust engine and the present `diag` store an f32 scale = 0.25 bit per value (`crates/mnemosyne-nn/src/kv/quantized/storage.rs:125`). I credit `diag` with a one-byte scale without charging rounding error, which favours the baseline.

## Main result: `evq`
Eigenbasis of the Value covariance weighted by W_O^T W_O; every stored byte indexes 256 code words of a standard normal codebook and covers 1 to 32 channels (exact dynamic program, same layout for all heads of a layer); one-byte gain. Codebooks are data-free and shared (about 126 KB in total). Rate is any multiple of 1/16 bit.

| Values, Keys exact | stored bits | predKL | geo | layers better than diag 2 |
|---|---|---|---|---|
| diag 1 | 1.0625 | 42.1 | 4.01 | 0 |
| evq 1 | 1.0625 | 27.3 | 2.66 | 0 |
| evq 1.25 | 1.3125 | 19.9 | 1.91 | 0 |
| evq 1.5 | 1.5625 | 14.4 | 1.36 | 0 |
| evq 1.75 | 1.8125 | 10.4 | 0.97 | 20 |
| **diag 2** | 2.0625 | 10.7 | 1 | |
| **evq 2** | 2.0625 | **7.5** | **0.69** | **28** |
| evq 2.5 | 2.5625 | 3.96 | 0.36 | 28 |
| diag 3 | 3.0625 | 2.95 | 0.27 | 28 |
| evq 3 | 3.0625 | 2.14 | 0.19 | 28 |

- evq 2 / diag 2: 0.69, 95% bootstrap over layers [0.67, 0.72]; per article 0.76 and 0.63. Two articles say nothing about article variation.
- evq reaches the error of diag 2 bits at 1.73 bits and of diag 3 bits at 2.74 bits: about 0.26 bit saved per Value, 0.13 bit per cached number.
- Values do NOT go to 1 bit cheaply: 2.7 x the error. 1.5 bits costs +36% error over today's 2 bits.

### Where the gain comes from (2 bits)
- 4-channel byte codes on the unchanged `diag` map, no allocation: 0.785, 28/28 layers. Simplest variant, most of the gain.
- Eigenbasis with unequal channels: a further 0.695 / 0.785 = 0.89.
- W_O weight: 0.705 without, 0.695 with. Nearly nothing.

### Two traps
1. Token 0 must stay exact. Coded, evq 2 has geo 0.99 (up to 2.1 x in one layer, only 16/28 better): its Value points where the other tokens have no variance. With my earlier scalar per-channel code, token 0 held 15 to 35% of the error in layers 15 to 27 (`diag`: 3 to 8%).
2. My first version clipped heavy tails (channels up to 8.6 sigma): error floor 0.064 at 8 bits in layer 13. The self-check caught it; wider gains fixed it (7e-5). Tables t3/t4 used codes with the narrow gains and are superseded for vq rows. The 0.695 is after the fix (0.724 before).

## With quantized Keys (total output error, predKL)
| | V diag 2 | V evq 1.5 | V evq 2 | V evq 2.5 | V diag 3 | V exact |
|---|---|---|---|---|---|---|
| Keys diag 3 | 14.9 | 18.1 | 11.3 | 7.7 | 6.8 | 3.7 |
| Keys diag 4 | 11.8 | 15.3 | 8.5 | 4.9 | 3.9 | 0.93 |

Key and Value errors add (3.69 + 7.52 = 11.21 vs 11.29).

## Recommended split
| mean stored bits | today | best with evq | predKL |
|---|---|---|---|
| 2.56 | 3,2 | 3,2 | 14.4 -> 11.2 |
| 2.44 | - | 3,1.75 | 14.1 (as today's 3,2) |
| 2.81 | - | **3,2.5** | 7.7 |
| 3.06 | 3,3 | 3,3 | 6.6 -> 5.8 |
| 3.56 | 4,3 | 4,3 | 3.9 -> 3.1 |

Rule: Values about half a bit below Keys, once token 0 is exact. The larger Key/Value gap in ex6 was measured with token 0 coded, and token 0 costs Keys more. 4,2 loses to 3,3 at equal bytes with either code (11.6 vs 6.6; 8.5 vs 5.8). 4,1 loses badly.

## What failed or is too small
Rows marked * come from t3 with token 0 coded, ratio to diag 2 bits there.
| idea | number |
|---|---|
| Averaging argument for unbiased rounding | Errors already add almost independently: independent prediction / actual error 0.76 to 1.06 over layers. Little bias left to remove |
| Stochastic (unbiased) rounding * | 4.25 x at 2 bits, 12.6 vs 3.99 at 1 bit |
| Subtractive dither * | 1.09 x at 2 bits, 5.09 vs 3.99 at 1 bit |
| Unbiased gain * | 0.99 at 2 bits, worse at 1 bit (4.41 vs 3.99). Half the correction: 0.93, 28/28 layers, zero bytes, but exponent picked after the fact |
| Ternary, optimal scale * | 1.6 bits + scale: 1.76 x; at equal bytes 1.01, no gain |
| Wiener decoder on diag * | 1.22 x with the full noise model, 1.05 with half; on `full` 0.99 / 0.94 |
| Map `full` instead of diag * | 0.998 |
| Error feedback between tokens | beta 0.25: 0.93, 27/28 layers; beta 0.5: 0.95, 21/28. Lag-1 correlation of attention weights 0.21 to 0.43. Costs no bytes but makes encoding sequential |
| Static mean removal (bound) | median 3% of the energy |
| Prediction from the previous token (bound) | median R2 0.10 |
| Bits by Value norm (bound) | 7 x worse (median): sink tokens have small Values |
| Static or norm split among heads (bound) | 1.15 / 0.97 |
| Covariance weighted by attention energy | 1.51 vs 0.70 for the plain moments, but fitted on 768 tokens only, so not a fair test (unweighted on the same tokens: 1.03) |
| Precision by attention sharpness | Oracle bound 0.30 (median), top 5% of tokens hold 41% of the error, but this needs future attention. No causal rule tested here; see ../algo-tokens |

Participation ratio of the attention weights (median over heads and queries): 13 in layer 1, 10 in layer 2, 2 to 6 in layers 3 to 19, 1.3 to 2.1 in layers 20 to 27. Attention is sharp on the sink in most layers (mean weight on token 0 up to 0.77), so there is little averaging to exploit. Measured per layer, pooled over heads; I did not tabulate each head.

Layer 0 holds 28 / 11 / 8 / 16% of the summed Value KL at 2 bits (Qwen3-1.7B / SmolLM3 / Qwen3-4B / Phi-4-mini, ex6 tables; an equal share is about 3%).

## Published work (read through a page reader; HTML unless noted; long pages in parts)
- arXiv 2608.14191: W_O-weighted Value channels, reverse water-filling, scalar codes, plain inverse; same bits for Keys and Values except +1 Key bit in the first three layers (App. A-A). Dropping the W_O term costs 0.8 points, called not significant. Same finding as mine. **So eigenbasis allocation is not new.**
- KVTC 2511.01815 (search summary only), SPECTRA 2608.07915 (Sec. 3): transform coding with bits per component.
- WUSH-KV 2609.38121: Value map folded into W_V and W_O, equal bits per channel, exact inverse, sink kept exact. So keeping the sink exact and free Value maps are not new.
- NOVA-KV 2608.04074: Table 6, vector codes for Values "barely" change accuracy (76.4 vs 77.8 at 64K). **A warning: a lower Value error may not show in task scores.**
- VecInfer 2510.06175: fixed-size byte codes; Values below Keys and below 2 bits (Table 2: Keys 1.5, Values 1; Table 6: 2,1 beats 1,2). So Values under 2 bits is not new.
- AsymKV 2410.13212 (search summary only): 1-bit cache in most layers. HeadQ 2605.03562 (abstract): attention-squared weight for Values; withdrawn by its author.
- Not found in 4 searches: bytes covering a variable number of channels chosen by eigenvalues, for a KV cache. The idea is old in nearest-neighbour search (optimized product quantization; from memory, not verified). I would not claim it.

## Files (this folder)
- `values_evq.patch`: against explore_v8.py. `patch research/explore_kv_transforms.py values_evq.patch` (that file was identical to explore_v8.py at 09:32).
- `selfcheck_values.py <patched file>`: passed. `check_allocation.py`: patched file inside a copy of `explore_allocation.py`, passed.
- Arms for explore_v8: `"3,2:evq,evq:mid+clip:skip1"`, `"3,2.5:evq,evq:mid+clip:skip1"`, against `"3,2:diag,diag:mid+clip:skip1"`, `"3,3:diag,diag:mid+clip:skip1"`. `evq` leaves Keys on `diag`.
- For explore_allocation.py: append `"evq": ("evq", "mid+clip")` to QUANTIZERS and add arms as tuples, e.g. `("evq", [(3, 2.5)] * n, 1)`; its split parser takes integers only. An existing fisher_*.npz has the old number of quantizers: use a new output folder.
- MPS: only float32 tensors reach the device; no MPS run was made, and speed there is unknown. `--export` does not support evq (no Rust decoder).
- Numbers: t1.py to t6.py, t4.txt, t5.txt (error feedback; narrow gains), t5b.txt (final), split.py. t1, t2 and t3 printed to the console; t1.npy, t2.npy and t3.pkl hold their numbers.

## Not checked
NLL or KL with evq; the other three models; long contexts; decode speed; head dimensions other than 128.
