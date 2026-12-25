# enc-search: search quality, theoretical floor, and what actually limits `tcqw`
Offline proxy (output error of single layers, Qwen3-1.7B, error x 1000, geometric mean over 28 layers). No model was run end to end. All codes store the same bytes (36 / 52 per vector) and use the same trellis decoder.
Control: my C search gives the same numbers as `tcqw` of baseline-port: 57.14 / 12.52 (tune1), 56.55 / 12.30 (tune0).

## 1. Main result
A better search on today's map wins little. The floor calculation shows why: the map puts the limit. With the weight W inside the search, the right map is not the balanced one (tdiag, WUSH) but one that makes the stored Keys WHITE and leaves nearly all colour to W: M = H L^0.05 U' C_k^-1/2 (C_k: Key moment, U L U' = C_k^1/2 C_q C_k^1/2).
"The map no longer matters" was true only among balanced maps with ridge 0.1.

| arm (ratio to tcqw, layers better) | tune1 2 bits | tune1 3 bits | tune0 2 bits | tune0 3 bits | search multiplications |
|---|---|---|---|---|---|
| (a) both sides: diag_white Keys (no table) | 0.885 (28) | 0.896 (28) | 0.876 (28) | 0.882 (28) | 1x |
| (a) white Keys, search cut in 2 blocks of 64 | 0.816 (28) | 0.819 (28) | 0.824 (28) | 0.820 (28) | about 0.65x |
| (a) white Keys | 0.803 (28) | 0.802 (28) | 0.804 (28) | 0.801 (28) | about 1.1x |
| (a) white Keys + free scale rule | 0.770 (28) | 0.800 (28) | 0.764 (28) | 0.797 (28) | about 1.1x |
| (a) the same + white Values searched in W | **0.615 (28)** | **0.654 (28)** | **0.648 (28)** | **0.692 (28)** | 1.1x per Key, and the same per Value (Values use a plain search today) |
| (b) Keys only: white Keys / + free scale rule | 0.558 / 0.504 | 0.524 / 0.526 | 0.569 / 0.506 | 0.543 / 0.536 | |
| (c) Values only: white Values / `tcq` Values | 0.727 (28) | 0.748 (28) | 0.797 (28) | 0.816 (28) | |
Absolute, final recipe (a): 35.16 / 8.19 (tune1), 36.66 / 8.51 (tune0). Values only 21.71 / 5.30 against 29.84 / 7.09, and 23.05 / 5.57 against 28.92 / 6.82.
WUSH map (Keys only on it, Values on tdiag) with the same search: 0.954 / 0.944 (tune1), 0.957 / 0.938 (tune0); with ridge 0.01: 0.944 / 0.935, 0.950 / 0.935. So the gain is not "a dense map", it is the white one.
Files: conf1.json, conf0.json, unb1.json, final1.json, final0.json, val1.json, val0.json.
Free scale rule: start scale 1.05 x rms, final scale with <y, x>_W = <x, x>_W instead of least squares.

## 2. Controls asked by the coordinator (28 layers, both folds; `python controls.py table`)
Share of the gain of `tcqw` over `tcq` that each control reaches (log ratio). tune1 / tune0. "both" = Keys and Values quantized, "K" = Keys only.
| control | 2 bits both | 2 bits K | 3 bits both | 3 bits K |
|---|---|---|---|---|
| diagonal of W, mapped space, everything diagonal | 12 / 10 % | 10 / 8 % | 6 / 7 % | 5 / 5 % |
| the same, final scale refitted in the full W | 55 / 50 | 38 / 31 | -5 / -12 | -10 / -17 |
| plain `tcq`, only the final scale refitted in the full W | 52 / 48 | 33 / 27 | -8 / -26 | -14 / -29 |
| diagonal of W in the unmapped channels (needs the full search, since the map mixes channels) | 67 / 71 | 62 / 67 | 61 / 64 | 55 / 60 |
| the same, final scale in the full W | 84 / 84 | 74 / 73 | 49 / 49 | 41 / 40 |
| plain Viterbi in blocks of 8, error fed forward | 38 / 34 | 30 / 26 | 19 / 12 | 16 / 9 |
| blocks of 16 | 67 / 64 | 59 / 56 | 50 / 46 | 46 / 42 |
| blocks of 32 | 77 / 73 | 68 / 63 | 47 / 40 | 41 / 35 |
| blocks of 64 | 63 / 56 | 50 / 42 | 17 / 8 | 9 / 3 |
| W search inside blocks of 16, one path between blocks | 69 / 64 | 64 / 59 | 62 / 59 | 58 / 55 |
| the same, blocks of 32 | 88 / 85 | 85 / 82 | 83 / 82 | 80 / 79 |
| the same, blocks of 64 | 98 / 96 | 97 / 95 | 95 / 96 | 95 / 96 |
- Blocks of 8 or 16 with a plain Viterbi do NOT match the full search: 1.34-1.38 and 1.17-1.22 times its error (both sides), `tcqw` better in 28 of 28 layers.
- Two blocks of 64, each with the full search, DO match it (1.01-1.02) at half the search cost. The claim "every survivor must carry its residual over the whole vector" would be too strong.
- A diagonal weight in the channel space reaches 61-71% of the gain on tdiag with everything diagonal, and 84% at 2 bits if the final scale uses the full W (Keys only: 55-67% and 74%). A reviewer who says "mostly a diagonal weight" is right by about two thirds for tdiag. It still needs the per-survivor feedback. The diagonal in the mapped space is nearly useless.
- The blocks use the best shift by the finished blocks (block Cholesky), decide state and codes at the border, and refit the scale in the full W. With a plain least-squares refit they are worse at 2 bits (below `tcq`) and mixed at 3 bits (blocks of 32: 17 / 10%, blocks of 64: 13 / 11%).
- "Final scale in the full W" lowers the weighted error but raises the output error at 3 bits: the expected weighted error is not a perfect stand-in for the output error.

## 3. The floor (floor.py, place.py, place.txt)
dB of e'We above F1 at the stored rate, mean over 28 layers, and the bits per value lost against F1.
| | tune1 2.25 | tune1 3.25 | tune0 2.25 | tune0 3.25 |
|---|---|---|---|---|
| F1: Gaussian rate-distortion bound, reverse water-filling | 0 | 0 | 0 | 0 |
| F2 on tdiag: ideal search, codebook white in the mapped space | 4.65 (0.74 bit) | 4.69 | 4.63 | 4.67 |
| `tcq` | 11.19 (1.64) | 10.57 (1.71) | 11.39 (1.66) | 10.82 (1.75) |
| `tcqw` | 6.67 (1.05) | 6.69 (1.09) | 6.87 (1.08) | 6.90 (1.12) |
| diag_white | 5.48 (0.87) | 5.54 (0.90) | 5.73 (0.91) | 5.80 (0.95) |
| white Keys | 3.97 (0.64) | 4.00 (0.65) | 4.43 (0.71) | 4.47 (0.73) |
| white Keys, 3 scales | 3.72 (0.60) | 3.76 (0.61) | 4.17 (0.67) | 4.22 (0.69) |
- On tdiag at most 2.0-2.2 dB (about 0.33 bit) are left for ANY search. White Keys with today's search are already below that floor.
- F2 depends on the map (4 layers of tune0): beta 0 (white) 1.5 dB, 0.1 1.8 dB, 0.18 2.7 dB, 0.25 (balanced) 4.0 dB above F1. The large gap on tdiag is why I tried white Keys; the values per map were computed in the same run as the first measurement, so they explain the result, they did not predict it. White Keys are still roughly 2.3 to 2.8 dB above their own F2.
- F1 is a bound for independent Gaussian vectors with this covariance. Real Keys are not Gaussian, so a code could in principle go below it. F2 is what a random white Gaussian codebook gives on average, not a strict bound for this one trellis; I did not compute a strict one. Covariance from 1022 tokens per head; its log-determinant is biased low by about 0.3 dB.

## 4. Search on tdiag (tune0, layers 0, 6, 12, 18, 24, for speed; exploratory; s2b.json, s3.json; M-algorithm from layers 0 and 3 only, s1.json)
Weighted error in dB against `tcqw` at 2 / 3 bits, and cost in multiplications.
| change | dB | cost |
|---|---|---|
| list Viterbi, 2 paths per state (with order below) | -0.24 / -0.23 | 2x |
| M-algorithm 16 / 32 / 128 / 512 paths | +0.06 / -0.14 / -0.35 / -0.46 (2 bits) | 1x / 2x / 8x / 32x |
| 3 start scales, 1/16 or 1/8 octave apart (with order) | -0.27 / -0.30 | 3x |
| 5 start scales | -0.36 / -0.39 | 5x |
| search again from the refitted scale | -0.01 / 0 (2 layers) | 2x |
| order by Cholesky pivots: smallest last (V-BLAST rule) / largest last | +0.46 / +0.38; -0.08 / -0.09 | 1x |
| rotation with equal pivots | +0.64 / +0.65 (bad: spoils the white spread of the Keys) | 1x |
| conditional moves after the trellis | -0.01 / 0 | 1.1x |
| second pass over segments of 32, neighbours fixed | -0.05 / -0.03 | 1.7x |
| ridge 0.05 / 0.2 instead of 0.1 (with order) | -0.11 / -0.14; +0.05 / +0.04 | 1x |
| 64 states, synthetic levels / levels fitted in W | -0.28 / -0.24; -0.29 / -0.26 | 4x, and a decoder table of 256 instead of 64 entries at 2 bits |
| levels fitted on real Keys in the W metric (16 states) | -0.02 / 0 | 1x |
| fixed start state, 4 bits moved to 4 channels | +0.03 / +0.05 | 1x |
| tail-biting (two passes), 4 bits moved | +0.16 / +0.19 | 2x |
| free scale rule (with order): output error of both sides x0.92 at 2 bits, x0.97 at 3 bits | -0.06 / -0.06 | 1x |
Best value per operation: the scale rule (free), then 3 start scales, then 2 paths per state. Levels, tail-biting, orders, local moves and second passes are dead. 256 states were not run (the controls had priority).
Tail-biting cannot win in principle: the number of codewords stays 2^280.

## 5. Recommended
- fast: white Keys (beta 0.05, ridge 0.01, shrink 0.003) + free scale rule. To stay strictly below today's cost cut the search in 2 blocks of 64 (about 0.65x with the dense map included; measured without the scale rule).
- best (9 times the search): white Keys + 3 start scales x 3 paths per state, without the scale rule. Both sides, ratio to `tcqw`: 0.763 / 0.775 (tune1), 0.770 / 0.773 (tune0), 28 of 28; Keys only 0.473 / 0.464 and 0.497 / 0.483. The free scale rule alone already gives 0.770 / 0.800 and 0.764 / 0.797, so I would not spend 9x. The two together were not run.
- Values: the same map family (beta 0.1, ridge 0.03) with W = W_O' W_O.

## 6. Cost and state
- Stored bytes per token: unchanged. Decoder of the codes: unchanged.
- Keys: a dense 128 x 128 matrix per KV head for the Query (as WUSH-KV): 16,384 multiplications per Query head and token, 7.3 M per token for the model; tables 14.7 MB as f32 for M^-T of all heads, the same again for M at write time, 7.4 MB for the search matrix (computed, not measured). It cannot be folded into the Query projection because RoPE lies between.
- Values: M folds into W_V and M^-1 into W_O (no RoPE between), so there is no extra read cost (algebra, not coded).
- diag_white needs no table beyond tdiag and changes only the per-channel numbers.

## 7. Files
- `white.patch`: against baseline-port (published_arms.py, trellis.py, offline_real.py). New arms `white_k` (Keys), `white_v` (Keys and Values), `dwhite` (diagonal). The PyTorch version agrees with the C numbers on layers 0, 9, 18 of tune1 (white_offline_real.json).
- enc.c, encb.c, enc3.c (search, blocks, tail-biting), lib.py, adv.py, controls.py, maps4.py, confirm.py, values.py, floor.py, place.py, train.py. Self-checks: `adv.py`, `controls.py check`, `floor.py check`.

## 8. Limits and own errors
- One model, two articles of 512 tokens, maps fitted on 768 tokens, no error propagation, no KL or NLL. Map family, beta and ridge were chosen on 3-5 layers of tune0; tune1 played no part in that choice, tune0 did. Value moments come from moments.npz (other articles).
- A dense white map trusts the calibration more than tdiag does. Transfer to other domains and to positions beyond 512 is not tested.
- Two of my jobs wrote conf1.json at the same time and lost one set of results; I ran that set again into unb1.json. For a few minutes short checks ran beside my queue (two processes).
- Prior art: only one web search. NOVA-KV (arXiv 2608.04074) derives closed-form maps for Keys and Values, but with a Euclidean search as far as I know; I did not read its text for a white-Key variant. Weighted search with noise feedback after whitening is an old idea in speech coding (from memory).

## 9. State of the PyTorch port
`published_arms.py --check` with the patch did not finish: my time limit of 585 s stopped it (exit 142). The parts for qwen3 and smollm3 ran without a failed assertion; the phi3 part did not run and "all checks passed" was never printed (check.log). Run `--check` once without a limit before GPU time.
