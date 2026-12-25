# enc-adaptive: which weight W should the trellis encoder of the Keys use?

**Verdict.** W should be built from (reader, Key) pairs, not from Queries alone. Bytes and decoder do not change. Error of the layer output against `tcqw`, Keys and Values at the same bits, 28 layers, fold 0 / fold 1: x0.706 / 0.699 at 2 bits, x0.764 / 0.750 at 3 bits, better in 28 of 28 layers everywhere. Keys only: x0.40 at 2 bits, x0.43-0.45 at 3 bits.
Part of this comes from the yardstick reading the newest token from its codes. If every arm reads the newest token exact, the ratios are x0.743 / 0.738 and x0.796 / 0.783 (Keys only x0.53, x0.56-0.58).
Offline proxy on one model, texts of 512 tokens. No NLL or KL was measured.

**Side finding.** Reading the newest token exact costs no stored byte (its Key and Value are still in hand) and alone lowers `tcqw` K+V from 57.1 / 56.6 to 39.3 / 39.3 at 2 bits and from 12.5 / 12.3 to 8.6 / 8.5 at 3 bits.

## What the weight is
Error of the Key s seen by its later reader t: a_ts (q_t.e_s)(v_s - o_t) Wo. So W_s = sum_t a_ts^2 |(v_s - o_t) Wo|^2 q_t q_t'. The future is unknown, but in the frame of the Key (rotary embedding of position s undone) the readers of all Keys look alike:
- `rel`: W_s = R_s C R_s', C = sum over calibration pairs of w_ts (R_s'q_t)(R_s'q_t)'. This contains the distance profile of every head. No per-text work.
- `own`: plus the Query of the token itself with its known weight w_ss (it reads its own Key first).
- `reg`: C split into a part explained by the Key (readers have mean B k_s, B from a ridge regression on the same pairs) and the rest.
- `on128`: the sums of the text itself are added, calibration counts as 128 tokens, update every 32 tokens, never the block being written.
- `Vw`: Values searched in the metric Wo'Wo. Static, not part of the question, but free.
`oracle`: true future readers of the scored text. `oraclex`: the same without the own Query.

## Results: output error x 1000, geometric mean over 28 layers, fold 0 / fold 1 (ratio to tcqw; layers improved)
fold 0 28 layers; largest difference of tcqw K+V from the harness: 0.00011686002361444014
fold 1 28 layers; largest difference of tcqw K+V from the harness: 0.0006469979984468077

**newest token read from the codes (yardstick)**

| arm | K 2b | K 3b | KV 2b | KV 3b |
|---|---|---|---|---|
| tcqw | 24.53 / 24.57 (x1.000 / 1.000; 0 / 0) | 5.07 / 5.09 (x1.000 / 1.000; 0 / 0) | 57.14 / 56.55 (x1.000 / 1.000; 0 / 0) | 12.52 / 12.30 (x1.000 / 1.000; 0 / 0) |
| tcqw+Vw | 24.53 / 24.57 (x1.000 / 1.000; 0 / 0) | 5.07 / 5.09 (x1.000 / 1.000; 0 / 0) | 53.82 / 53.15 (x0.942 / 0.940; 28 / 28) | 11.99 / 11.79 (x0.957 / 0.959; 28 / 28) |
| rel | 18.36 / 18.26 (x0.748 / 0.743; 28 / 28) | 3.90 / 3.88 (x0.769 / 0.762; 28 / 28) | 49.82 / 49.05 (x0.872 / 0.867; 28 / 28) | 11.26 / 10.97 (x0.899 / 0.892; 28 / 28) |
| own | 12.03 / 11.58 (x0.490 / 0.471; 28 / 28) | 2.69 / 2.57 (x0.531 / 0.505; 28 / 28) | 43.43 / 42.23 (x0.760 / 0.747; 28 / 28) | 10.08 / 9.68 (x0.805 / 0.787; 28 / 28) |
| own+reg | 11.08 / 11.02 (x0.452 / 0.448; 28 / 28) | 2.54 / 2.48 (x0.501 / 0.488; 28 / 28) | 41.85 / 41.08 (x0.732 / 0.726; 28 / 28) | 9.85 / 9.54 (x0.787 / 0.775; 28 / 28) |
| own+on128+reg | 9.88 / 9.85 (x0.403 / 0.401; 28 / 28) | 2.26 / 2.20 (x0.446 / 0.432; 28 / 28) | 40.32 / 39.53 (x0.706 / 0.699; 28 / 28) | 9.57 / 9.23 (x0.764 / 0.750; 28 / 28) |
| own+on128+reg+Vw | 9.88 / 9.85 (x0.403 / 0.401; 28 / 28) | 2.26 / 2.20 (x0.446 / 0.432; 28 / 28) | 37.76 / 36.92 (x0.661 / 0.653; 28 / 28) | 9.09 / 8.78 (x0.726 / 0.714; 28 / 28) |
| oracle | 1.59 / 1.40 (x0.065 / 0.057; 28 / 28) | 0.29 / 0.26 (x0.057 / 0.050; 28 / 28) | 31.34 / 30.30 (x0.548 / 0.536; 28 / 28) | 7.41 / 7.10 (x0.592 / 0.577; 28 / 28) |
| oraclex | 5.37 / 4.85 (x0.219 / 0.197; 28 / 28) | 1.08 / 0.96 (x0.214 / 0.189; 28 / 28) | 35.15 / 33.79 (x0.615 / 0.597; 28 / 28) | 8.22 / 7.82 (x0.656 / 0.635; 28 / 28) |

**newest token read exact (all arms)**

| arm | K 2b | K 3b | KV 2b | KV 3b |
|---|---|---|---|---|
| tcqw | 18.45 / 18.56 (x1.000 / 1.000; 0 / 0) | 3.89 / 3.90 (x1.000 / 1.000; 0 / 0) | 39.26 / 39.31 (x1.000 / 1.000; 0 / 0) | 8.58 / 8.51 (x1.000 / 1.000; 0 / 0) |
| tcqw+Vw | 18.45 / 18.56 (x1.000 / 1.000; 0 / 0) | 3.89 / 3.90 (x1.000 / 1.000; 0 / 0) | 37.05 / 37.04 (x0.944 / 0.942; 28 / 27) | 8.25 / 8.19 (x0.961 / 0.962; 28 / 28) |
| rel | 13.31 / 13.36 (x0.721 / 0.720; 28 / 28) | 2.90 / 2.92 (x0.746 / 0.749; 28 / 28) | 33.58 / 33.57 (x0.855 / 0.854; 28 / 28) | 7.55 / 7.48 (x0.880 / 0.879; 28 / 28) |
| own | 11.89 / 11.45 (x0.644 / 0.617; 28 / 28) | 2.67 / 2.54 (x0.687 / 0.652; 28 / 28) | 31.92 / 31.35 (x0.813 / 0.798; 28 / 28) | 7.30 / 7.09 (x0.851 / 0.832; 28 / 28) |
| own+reg | 10.97 / 10.90 (x0.595 / 0.587; 28 / 28) | 2.52 / 2.46 (x0.647 / 0.631; 28 / 28) | 30.56 / 30.39 (x0.778 / 0.773; 28 / 28) | 7.10 / 6.96 (x0.828 / 0.818; 28 / 28) |
| own+on128+reg | 9.78 / 9.74 (x0.530 / 0.525; 28 / 28) | 2.24 / 2.18 (x0.577 / 0.558; 28 / 28) | 29.17 / 29.00 (x0.743 / 0.738; 28 / 28) | 6.83 / 6.67 (x0.796 / 0.783; 28 / 28) |
| own+on128+reg+Vw | 9.78 / 9.74 (x0.530 / 0.525; 28 / 28) | 2.24 / 2.18 (x0.577 / 0.558; 28 / 28) | 27.42 / 27.23 (x0.698 / 0.693; 28 / 28) | 6.53 / 6.38 (x0.761 / 0.750; 28 / 28) |
| oracle | 1.52 / 1.34 (x0.083 / 0.072; 28 / 28) | 0.27 / 0.24 (x0.070 / 0.062; 28 / 28) | 20.95 / 20.48 (x0.533 / 0.521; 28 / 28) | 4.84 / 4.69 (x0.564 / 0.552; 28 / 28) |
| oraclex | 1.35 / 1.19 (x0.073 / 0.064; 28 / 28) | 0.25 / 0.22 (x0.063 / 0.057; 28 / 28) | 20.82 / 20.35 (x0.530 / 0.518; 28 / 28) | 4.81 / 4.67 (x0.561 / 0.549; 28 / 28) |

V only, 2 bits: 29.84 / 28.92 ; newest exact 19.58 / 19.22

V only, 3 bits: 7.09 / 6.82 ; newest exact 4.55 / 4.45

(c) Values only: this work leaves Values as in `tcqw` (ratio 1), see the two lines above. With `Vw`, on 4 layers of fold 1 only: 2 bits 0.92, 0.87, 0.88, 0.86 and 3 bits 0.97, 0.88, 0.88, 0.90 for layers 3, 9, 14, 20 (t5a.log). The K+V effect of `Vw` is on all 28 layers in the table.

## Share of the oracle's gain that causal encoders reach (K+V, 1 - ratio, fold 0 / fold 1)
| | 2 bits | 3 bits |
|---|---|---|
| rel (static) | 28% / 29% | 25% / 26% |
| own | 53% / 55% | 48% / 50% |
| own+reg | 59% / 59% | 52% / 53% |
| own+on128+reg | 65% / 65% | 58% / 59% |
| same, newest token exact, against oraclex | 55% / 54% | 46% / 48% |

The oracle is probably too good: Keys near the end of a 512-token text have few readers, so their W has low rank. I did not measure by how much.

## The four ideas one at a time (first look, layers 3, 9, 14, 20 of fold 1, Keys only, ratio to tcqw at 2 / 3 bits)
1. Unweighted moment of the text's own Queries, unrotated, averaged over all distances: last 64: 0.928 / 0.933; last 256: 0.898 / 0.903; all: 0.923 / 0.899; almost without calibration: 0.914 / 0.943. Small. (Last 128 not run.) SQuat and QuantWM already use the text's own Queries.
2. Weighted pairs: `rel` 0.775 / 0.785. Weight a(1-a) and a^2|v-o|^2 are about equal (t1, layers 14, 5, 20 of fold 0: 0.682 / 0.719 and 0.676 / 0.715). Unweighted pairs in the frame of the Key gain nothing (1.025 / 0.980), so the attention weight does the work.
3. Condition on the token: own Query 0.534 / 0.559 with it, 0.775 / 0.785 without. Regression of the readers without own term: on the Key 0.687 / 0.728, on the token's Queries 0.705 / 0.710, on both 0.673 / 0.706. A closed-form Gaussian tilt instead of the regression was worse than leaving it out (t2).
4. Re-encoding from the stored version cannot help: the stored vector is itself a codeword at distance 0 under every W, and the readers say nothing about the lost Key. Argument, not run. Coding when the block closes, with the exact Key still there (open block of 64 exact in all arms, so more bytes): own+on128+reg 0.729 / 0.731; weight from known first readers, best setting 0.706 / 0.722. Not worth it.
All together: own+on128+reg 0.449 / 0.485.

## Checks
- `tcqw` repeats the harness: largest relative difference per layer 0.00012 (fold 0), 0.00065 (fold 1).
- Causality: all tokens after 300 replaced by noise, codes of tokens 1-300 bit-identical (t6.log, layer 9).
- Statistics from the 2- or 3-bit cache instead of the exact one: same result (0.448 / 0.480 against 0.449 / 0.485, 4 layers).
- No calibration text for C (identity as prior; only its scale and the map stay calibrated): 0.515 / 0.552, 4 layers. So calibration mismatch should matter little; other domains not tested.
- `rel_arms.py` (torch, written separately) gives the numbers of the numpy/C code on layers 0 and 9 to 0.1 (x1000) or better (`tcqov` against `own+on128+reg+Vw`: 33.81 / 33.80 and 42.69 / 42.71).

## What was tuned where
Weight type: first seen on 3 layers of fold 0. Ridge 0.3, prior 128, block 32: chosen on 4-5 layers of fold 1, so fold 1 is not clean for these; fold 0 is. Diagonal share 0.1 kept from tcqw (0.03 is about the same).

## Cost
- Stored bytes: 0. Decoder: unchanged.
- Static tables, encoder only, per KV head: C (8 K values, symmetric) + B (16 K) + 1 weight; Wo'Wo per Query head (8 K). tcqw has R (8 K).
- Encoder, multiplications per Key, d = 128, counted by hand: search 131 K as in tcqw; new: Cholesky factor per Key 350 K, rotation and map about 100 K if the Hadamard step is a fast transform (my code uses dense products, 4 M), own Query and its weight about 50 K, regression 24 K. Total about 0.65 M against 0.13 M, 5 times tcqw.
- `on128` in addition: about 4 M per KV head and token with 64 pairs per Query. This is the expensive part and brings the last 3-4% of K+V. Fewer pairs not tested.
- Measured, C, one thread at low priority on a busy machine: search 20-50 us per Key, search + factor 68-111 us, without building W.

## Not checked
KL / NLL; other models; texts over 512 tokens; MPS; 4 bits. The gain depends on the maps only through `tdiag`; `wush_pos` not tried.
My processes peaked at 570-675 MB, above the 450 MB of the brief; free memory stayed at 38% or more.

## Literature
From `prior-art-3/report.md`: running E[qq'] from the text is published (SQuat 2503.24358, QuantWM), E[qq'] in the choice of the codes too (A2ATS 2502.12665), output Fisher as rounding metric for weights (YAQA 2505.22988). One web search of mine found nothing with pairs weighted by attention in the frame of the Key, the own Query, or the regression on the Key; it listed "Read What Matters" 2610.11245 (query-weighted key error, used to allocate bits) and SAW-INT4 2604.19157 (rotation from Query statistics), seen only as search summaries. Not found is not the same as new.

## Files
tw.c (search), lib.py, t1-t6.py, t4_0_final.json, t4_1_final.json, table.py, rel_arms.py (arms for the GPU harness).
