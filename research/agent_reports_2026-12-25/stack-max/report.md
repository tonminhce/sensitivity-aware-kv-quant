# stack-max: what still helps on top of `tcqw`, and the full recipe

Yardstick of `offline_real.py`: output error x 1000 of single layers, geometric mean over the 28 layers of Qwen3-1.7B, rows 256..511, first token exact.
Fold "tune1" is scored on tune1 and fitted without it, fold "tune0" the other way round. Every arm stores b + 0.25 bits per value unless other bytes are given.
Brackets: 95% t interval over layers (one article per fold, so nothing about articles). n/28: layers improved. My `tcqw` gives 57.14 / 12.61 / 3.10 (table: 57.1 / 12.5 / 3.1).
The encoder is a C version of `best_path_weighted` (`enc.c`), equal to the torch code in every symbol on random data at 2, 3 and 4 bits (`check.py`), 15 us per vector instead of about a second per tensor.
It is a proxy: exact inputs in every layer, no KL, no NLL, one model, 512 tokens.

## 1. Query weight on a published codec (SealKV, arXiv 2612.02036)
`seal` = Hadamard without channel scaling, mean of 16 tokens subtracted (INT4, charged 4.5 bits per channel), 16-bit scale, trellis with plain squared error: b + 0.40625 bits per value.
`sealW` = the same bytes and the same decoder; only the search and the scale fit use W = Query second moment in the rotated space.
See t1.txt for all arms. Output error, Keys and Values at the same bits:

| arm | bits stored | tune1 2b | 3b | tune0 2b | 3b |
|---|---|---|---|---|---|
| seal | b + 0.406 | 86.25 | 20.63 | 83.26 | 19.72 |
| **sealW (Keys only weighted)** | b + 0.406 | 47.60 | 11.38 | 46.66 | 10.88 |
| sealW, Values weighted too | b + 0.406 | 46.43 | 11.14 | 45.53 | 10.62 |
| tcqw at the bytes of seal | b + 0.406 | 48.15 | 10.74 | 47.49 | 10.47 |
| tcqw | b + 0.25 | 57.14 | 12.61 | 56.28 | 12.25 |

- **sealW / seal = 0.552 [0.48, 0.63], 0.551 [0.50, 0.61] on tune1 and 0.560, 0.552 on tune0 (2, 3 bits), 28/28 layers in all four cells.** Keys only: 0.36-0.38.
- With the newest incomplete block exact in both arms: 17.60 against 35.49 (2 bits), 4.05 against 7.64 (3 bits), tune1.
- `tcqw` on `tdiag` at the same bytes against `seal`: 0.56 / 0.52, 0.57 / 0.53 (26 to 28 layers). Against `sealW`: 1.01 / 0.94, 1.02 / 0.96, not distinguishable. So once the search is weighted, block means and channel scaling are worth about the same.
- Block mean on `tdiag` at equal bytes (+0.281 bit for both arms): Keys 0.53 / 0.55 (28/28), Values 1.0. Useful for Keys only, and only without a chain or gtd.
My reference differs from SealKV: 16 states with 4 state bits not charged, not 1,024 table entries and tail-biting (their trellis is a little better); scale fitted by least squares, not set by the standard deviation (favours the reference);
1 exact first token, not 128, and no 256-token exact window. I read the page through a summarizing fetch (Sections 3.2, 3.3, Appendix H); it mentions no Query statistics in the encoder.

## 2. Forward selection (3 bits, 7 layers, one fold only; `greedy2.log`)
Key and Value errors add (sum / joint 0.99 to 1.01), so each tensor was selected alone. Both folds chose the same parts in the same order.

| step | tune0 | tune1 |
|---|---|---|
| Keys, any read cost: + previous token per channel, restart 32 | 0.435 | 0.453 |
| + gtd | 0.761 | 0.727 |
| + mean before RoPE | 0.921 | 0.892 |
| + scale correction | 0.989 | not chosen (1.04) |
| Keys, cheap reads: + previous token, one factor per head | 0.506 (restart 16) | 0.511 (restart 32) |
| + gtd | 0.779 | 0.750 |
| + mean, 8 rotary pairs before RoPE, rest static | 0.866 | 0.835 |
| + scale correction | 0.941 | 0.967 |
| Values: + weighted gtd | 0.836 | 0.762 |
| + previous token | 0.872 (one factor: 0.877) | 0.918 (0.918) |

First step alone, Keys: mean before RoPE 0.51 / 0.48, after RoPE 0.84 / 0.80, block mean at equal bytes 0.60 / 0.58, scale correction 1.00 / 1.00, 8 rotary pairs 0.60 / 0.60.
Values: weighted search 0.93, eigenbasis with bits per channel 0.98 / 0.85, mean 0.99 / 0.96, block mean 1.12 / 1.13. The one-byte scale is already inside `tcq` and `tcqw`.

## 3. Final recipes, all 28 layers
`lean` below is the arm in the split table: restart 16 for Keys, 32 for Values, separate maps for restart tokens. The version to build, "lean one map N=32", is in section 5.
```
## scored tune1; references: tcqw 2 bits 57.14, tcqw 3 bits 12.52, tcqw 4 bits 3.09, shape 3 bits 27.66, tdiag 4 bits 10.50
tcqw  same bits 2: K+V 57.14 K 24.55 V 29.83  3: K+V 12.61 K 5.13 V 7.10  4: K+V 3.10 K 1.24 V 1.79
best  same bits 2: K+V 26.83 K 6.89 V 19.42 | ratio 0.470 [0.438, 0.503] 28/28  3: K+V 6.63 K 1.51 V 4.98 | ratio 0.526 [0.486, 0.568] 28/28  4: K+V 1.68 K 0.37 V 1.27 | ratio 0.541 [0.502, 0.582] 27/28
lean  same bits 2: K+V 26.92 K 7.10 V 19.46 | ratio 0.471 [0.441, 0.503] 28/28  3: K+V 6.94 K 1.79 V 4.96 | ratio 0.551 [0.507, 0.598] 28/28  4: K+V 1.72 K 0.42 V 1.26 | ratio 0.555 [0.519, 0.594] 28/28
tcqw  splits  2.0: (2,2) 57.14  2.5: (3,2) 35.73  2.5: (2,3) 32.64  3.0: (3,3) 12.61  3.0: (4,2) 31.25  3.0: (2,4) 26.62  3.5: (4,3) 8.45  3.5: (3,4) 7.08  4.0: (4,4) 3.10
      mean payload bits to reach shape@3: 2.59, tdiag@4: 3.16; best V minus K bits by equal slopes (6 dB per bit) at 2/3/4: [0.14 0.23 0.27]; additivity at 3 bits 1.009
best  splits  2.0: (2,2) 26.83  2.5: (3,2) 21.09  2.5: (2,3) 12.22  3.0: (3,3) 6.63  3.0: (4,2) 19.82  3.0: (2,4) 8.30  3.5: (4,3) 5.39  3.5: (3,4) 2.88  4.0: (4,4) 1.68
      mean payload bits to reach shape@3: nan, tdiag@4: 2.62; best V minus K bits by equal slopes (6 dB per bit) at 2/3/4: [0.75 0.86 0.89]; additivity at 3 bits 0.999
lean  splits  2.0: (2,2) 26.92  2.5: (3,2) 21.47  2.5: (2,3) 12.38  3.0: (3,3) 6.94  3.0: (4,2) 19.92  3.0: (2,4) 8.51  3.5: (4,3) 5.43  3.5: (3,4) 3.16  4.0: (4,4) 1.72
      mean payload bits to reach shape@3: nan, tdiag@4: 2.64; best V minus K bits by equal slopes (6 dB per bit) at 2/3/4: [0.73 0.74 0.79]; additivity at 3 bits 0.999

## scored tune0; references: tcqw 2 bits 56.55, tcqw 3 bits 12.30, tcqw 4 bits 3.00, shape 3 bits 27.53, tdiag 4 bits 10.03
tcqw  same bits 2: K+V 56.28 K 24.44 V 28.85  3: K+V 12.25 K 5.04 V 6.83  4: K+V 3.00 K 1.22 V 1.72
best  same bits 2: K+V 27.99 K 7.30 V 20.00 | ratio 0.497 [0.462, 0.535] 28/28  3: K+V 6.68 K 1.56 V 4.99 | ratio 0.545 [0.506, 0.588] 28/28  4: K+V 1.71 K 0.37 V 1.31 | ratio 0.572 [0.524, 0.625] 27/28
lean  same bits 2: K+V 28.16 K 7.55 V 20.08 | ratio 0.500 [0.463, 0.541] 28/28  3: K+V 6.88 K 1.71 V 5.03 | ratio 0.561 [0.521, 0.605] 27/28  4: K+V 1.76 K 0.42 V 1.30 | ratio 0.587 [0.540, 0.639] 27/28
tcqw  splits  2.0: (2,2) 56.28  2.5: (3,2) 34.67  2.5: (2,3) 32.33  3.0: (3,3) 12.25  3.0: (4,2) 30.22  3.0: (2,4) 26.44  3.5: (4,3) 8.14  3.5: (3,4) 6.92  4.0: (4,4) 3.00
      mean payload bits to reach shape@3: 2.58, tdiag@4: 3.18; best V minus K bits by equal slopes (6 dB per bit) at 2/3/4: [0.12 0.22 0.25]; additivity at 3 bits 1.012
best  splits  2.0: (2,2) 27.99  2.5: (3,2) 21.74  2.5: (2,3) 12.66  3.0: (3,3) 6.68  3.0: (4,2) 20.41  3.0: (2,4) 8.79  3.5: (4,3) 5.40  3.5: (3,4) 2.96  4.0: (4,4) 1.71
      mean payload bits to reach shape@3: 2.01, tdiag@4: 2.68; best V minus K bits by equal slopes (6 dB per bit) at 2/3/4: [0.73 0.84 0.91]; additivity at 3 bits 1.001
lean  splits  2.0: (2,2) 28.16  2.5: (3,2) 21.96  2.5: (2,3) 12.96  3.0: (3,3) 6.88  3.0: (4,2) 20.54  3.0: (2,4) 9.05  3.5: (4,3) 5.49  3.5: (3,4) 3.10  4.0: (4,4) 1.76
      mean payload bits to reach shape@3: 2.01, tdiag@4: 2.70; best V minus K bits by equal slopes (6 dB per bit) at 2/3/4: [0.71 0.78 0.81]; additivity at 3 bits 1.002

## leave one out, 3 bits: error x 1000 and ratio to the full recipe (above 1: the part helps)
  best full                   tune1    6.63  1.000 [1.000, 1.000] 0/28   tune0    6.68  1.000 [1.000, 1.000] 0/28  vs best
  best K -prev                tune1    7.06  1.066 [1.048, 1.084] 2/28   tune0    7.26  1.086 [1.061, 1.112] 2/28  vs best
  best K -gtd                 tune1    7.07  1.067 [1.051, 1.083] 2/28   tune0    7.01  1.049 [1.036, 1.061] 1/28  vs best
  best K -mean                tune1    6.84  1.033 [1.023, 1.043] 3/28   tune0    6.84  1.024 [1.015, 1.034] 6/28  vs best
  best K scale flipped        tune1    6.64  1.002 [0.995, 1.009] 14/28   tune0    6.61  0.990 [0.982, 0.997] 21/28  vs best
  best V -prev                tune1    7.03  1.061 [1.033, 1.091] 1/28   tune0    7.46  1.117 [1.094, 1.140] 0/28  vs best
  best V -gtd                 tune1    7.37  1.112 [1.066, 1.160] 4/28   tune0    7.14  1.069 [1.040, 1.098] 3/28  vs best
  best V plain search         tune1    8.32  1.255 [1.180, 1.335] 0/28   tune0    8.57  1.282 [1.190, 1.381] 0/28  vs best
  best tok0 8 bits K          tune1    6.63  1.000 [0.999, 1.001] 11/28   tune0    6.69  1.001 [1.000, 1.002] 11/28  vs best
  best tok0 8 bits V          tune1    6.63  1.000 [1.000, 1.000] 13/28   tune0    6.68  1.000 [1.000, 1.000] 4/28  vs best
  best tok0 8 bits            tune1    6.63  1.000 [0.999, 1.001] 13/28   tune0    6.69  1.001 [1.000, 1.002] 11/28  vs best
  lean full                   tune1    6.94  1.000 [1.000, 1.000] 0/28   tune0    6.88  1.000 [1.000, 1.000] 0/28  vs lean
  lean K -prev                tune1    7.33  1.055 [0.999, 1.115] 1/28   tune0    7.64  1.111 [1.084, 1.138] 1/28  vs lean
  lean K -gtd                 tune1    7.38  1.063 [1.006, 1.123] 1/28   tune0    7.39  1.074 [1.059, 1.090] 1/28  vs lean
  lean K -mean                tune1    7.20  1.036 [0.980, 1.095] 1/28   tune0    7.21  1.048 [1.034, 1.062] 2/28  vs lean
  lean K scale flipped        tune1    7.11  1.025 [0.983, 1.068] 11/28   tune0    6.88  1.000 [0.991, 1.010] 14/28  vs lean
  lean V -prev                tune1    7.35  1.059 [1.034, 1.084] 4/28   tune0    7.62  1.108 [1.084, 1.132] 1/28  vs lean
  lean V -gtd                 tune1    7.77  1.119 [1.079, 1.160] 2/28   tune0    7.35  1.069 [1.037, 1.101] 4/28  vs lean
  lean V plain search         tune1    8.64  1.244 [1.173, 1.320] 0/28   tune0    8.80  1.279 [1.183, 1.382] 0/28  vs lean
  lean tok0 8 bits K          tune1    6.95  1.000 [0.999, 1.002] 13/28   tune0    6.89  1.001 [1.000, 1.002] 9/28  vs lean
  lean tok0 8 bits V          tune1    6.94  1.000 [1.000, 1.000] 11/28   tune0    6.88  1.000 [1.000, 1.000] 8/28  vs lean
  lean tok0 8 bits            tune1    6.95  1.001 [0.999, 1.002] 13/28   tune0    6.89  1.001 [1.000, 1.002] 10/28  vs lean
  tcqw tok0 8 bits            tune1   12.60  1.000 [0.998, 1.001] 13/28   tune0   12.25  1.000 [0.998, 1.001] 17/28  vs tcqw
  no chain: gtd, mean pre     tune1    7.46  1.125 [1.087, 1.166] 1/28   tune0    8.05  1.205 [1.162, 1.250] 0/28  vs best
  no chain: gtd, mean pre8    tune1    7.75  1.169 [1.128, 1.211] 1/28   tune0    8.41  1.259 [1.212, 1.309] 0/28  vs best
  no chain: gtd, mean post    tune1    8.09  1.221 [1.180, 1.263] 1/28   tune0    8.81  1.318 [1.274, 1.364] 0/28  vs best
  no chain: gtd, block mean   tune1    7.97  1.203 [1.166, 1.241] 1/28   tune0    8.35  1.249 [1.221, 1.279] 0/28  vs best

## leave one out, 2 bits: error x 1000 and ratio to the full recipe (above 1: the part helps)
  best full                   tune1   26.83  1.000 [1.000, 1.000] 0/28   tune0   27.99  1.000 [1.000, 1.000] 0/28  vs best
  best K -prev                tune1   28.93  1.078 [1.057, 1.099] 1/28   tune0   31.12  1.112 [1.082, 1.142] 0/28  vs best
  best K -gtd                 tune1   29.06  1.083 [1.064, 1.102] 1/28   tune0   29.81  1.065 [1.045, 1.084] 1/28  vs best
  best K -mean                tune1   27.63  1.030 [1.020, 1.039] 1/28   tune0   28.52  1.019 [1.006, 1.032] 9/28  vs best
  best K scale flipped        tune1   25.98  0.968 [0.960, 0.976] 27/28   tune0   26.88  0.960 [0.952, 0.968] 28/28  vs best
  best V -prev                tune1   28.97  1.079 [1.060, 1.099] 0/28   tune0   31.21  1.115 [1.091, 1.139] 0/28  vs best
  best V -gtd                 tune1   30.92  1.152 [1.124, 1.182] 1/28   tune0   30.47  1.089 [1.061, 1.117] 4/28  vs best
  best V plain search         tune1   32.02  1.193 [1.140, 1.249] 0/28   tune0   33.44  1.194 [1.134, 1.258] 0/28  vs best
  best tok0 8 bits K          tune1   26.82  1.000 [0.999, 1.001] 14/28   tune0   27.99  1.000 [0.999, 1.000] 17/28  vs best
  best tok0 8 bits V          tune1   26.83  1.000 [1.000, 1.000] 14/28   tune0   27.99  1.000 [1.000, 1.000] 14/28  vs best
  best tok0 8 bits            tune1   26.82  1.000 [0.999, 1.001] 14/28   tune0   27.99  1.000 [0.999, 1.000] 18/28  vs best
  lean full                   tune1   26.92  1.000 [1.000, 1.000] 0/28   tune0   28.16  1.000 [1.000, 1.000] 0/28  vs lean
  lean K -prev                tune1   29.00  1.077 [1.062, 1.093] 0/28   tune0   31.66  1.124 [1.059, 1.194] 1/28  vs lean
  lean K -gtd                 tune1   29.04  1.079 [1.064, 1.094] 2/28   tune0   29.46  1.046 [1.014, 1.079] 2/28  vs lean
  lean K -mean                tune1   28.51  1.059 [1.041, 1.077] 3/28   tune0   30.54  1.084 [0.980, 1.200] 8/28  vs lean
  lean K scale flipped        tune1   27.84  1.034 [1.021, 1.048] 5/28   tune0   29.13  1.034 [1.009, 1.060] 3/28  vs lean
  lean V -prev                tune1   28.92  1.074 [1.055, 1.094] 1/28   tune0   31.16  1.107 [1.084, 1.130] 0/28  vs lean
  lean V -gtd                 tune1   31.14  1.157 [1.130, 1.184] 1/28   tune0   30.76  1.092 [1.062, 1.123] 3/28  vs lean
  lean V plain search         tune1   32.44  1.205 [1.148, 1.265] 0/28   tune0   33.80  1.200 [1.136, 1.267] 0/28  vs lean
  lean tok0 8 bits K          tune1   26.92  1.000 [0.999, 1.000] 13/28   tune0   28.16  1.000 [1.000, 1.001] 16/28  vs lean
  lean tok0 8 bits V          tune1   26.92  1.000 [1.000, 1.000] 12/28   tune0   28.16  1.000 [1.000, 1.000] 16/28  vs lean
  lean tok0 8 bits            tune1   26.92  1.000 [0.999, 1.000] 13/28   tune0   28.16  1.000 [1.000, 1.001] 16/28  vs lean
  tcqw tok0 8 bits            tune1   57.10  0.999 [0.998, 1.000] 16/28   tune0   56.23  0.999 [0.998, 1.000] 19/28  vs tcqw
  no chain: gtd, mean pre     tune1   31.08  1.158 [1.122, 1.195] 0/28   tune0   34.35  1.227 [1.179, 1.277] 0/28  vs best
  no chain: gtd, mean pre8    tune1   32.73  1.220 [1.183, 1.258] 0/28   tune0   36.03  1.287 [1.235, 1.341] 0/28  vs best
  no chain: gtd, mean post    tune1   35.12  1.309 [1.262, 1.357] 0/28   tune0   38.73  1.383 [1.320, 1.449] 0/28  vs best

## extras, 3 bits: error x 1000 and ratio to the full recipe (above 1: the part helps)
  lean one map                tune1    7.21  1.039 [0.966, 1.117] 12/28   tune0    6.88  1.000 [0.990, 1.010] 14/28  vs lean
  best one map                tune1    6.64  1.002 [0.994, 1.010] 13/28   tune0    6.68  0.999 [0.993, 1.006] 16/28  vs best
  lean one map N=16           tune1    7.22  1.040 [0.970, 1.115] 11/28   tune0    6.90  1.003 [0.992, 1.013] 13/28  vs lean
  lean one map N=32           tune1    6.76  0.973 [0.925, 1.025] 15/28   tune0    6.84  0.995 [0.984, 1.006] 15/28  vs lean
  best N=16                   tune1    6.65  1.003 [0.998, 1.008] 10/28   tune0    6.71  1.005 [0.999, 1.010] 10/28  vs best
  prev scalar only            tune1    9.12  0.723 [0.694, 0.753] 28/28   tune0    8.67  0.708 [0.673, 0.744] 28/28  vs tcqw
  best V-K=.75 mean 2.5       tune1   11.86  1.789 [1.707, 1.875] 0/28   tune0   12.32  1.844 [1.766, 1.925] 0/28  vs best
  lean V-K=.75 mean 2.5       tune1   12.09  1.741 [1.620, 1.871] 1/28   tune0   12.26  1.782 [1.711, 1.856] 0/28  vs lean
  best V-K=.75 mean 3         tune1    5.88  0.887 [0.849, 0.927] 24/28   tune0    6.11  0.915 [0.880, 0.951] 24/28  vs best
  lean V-K=.75 mean 3         tune1    6.15  0.886 [0.823, 0.953] 25/28   tune0    6.43  0.935 [0.898, 0.974] 22/28  vs lean
  best V-K=.75 mean 3.5       tune1    2.91  0.439 [0.420, 0.459] 28/28   tune0    2.89  0.433 [0.418, 0.448] 28/28  vs best
  lean V-K=.75 mean 3.5       tune1    3.07  0.443 [0.412, 0.476] 28/28   tune0    3.04  0.442 [0.425, 0.460] 28/28  vs lean
  tcqw V-K=.25 mean 3         tune1   12.72  1.009 [0.995, 1.023] 8/28   tune0   12.33  1.007 [0.996, 1.017] 9/28  vs tcqw

## extras, 2 bits: error x 1000 and ratio to the full recipe (above 1: the part helps)
  lean one map                tune1   26.92  1.000 [0.992, 1.008] 15/28   tune0   28.32  1.006 [0.993, 1.019] 14/28  vs lean
  best one map                tune1   26.81  0.999 [0.993, 1.006] 14/28   tune0   27.94  0.998 [0.990, 1.007] 15/28  vs best
  lean one map N=16           tune1   27.01  1.003 [0.995, 1.012] 12/28   tune0   28.38  1.008 [0.995, 1.021] 14/28  vs lean
  lean one map N=32           tune1   26.87  0.998 [0.991, 1.006] 18/28   tune0   28.07  0.997 [0.989, 1.005] 14/28  vs lean
  best N=16                   tune1   26.99  1.006 [1.001, 1.011] 11/28   tune0   28.09  1.004 [0.998, 1.009] 12/28  vs best
  prev scalar only            tune1   38.95  0.682 [0.651, 0.713] 28/28   tune0   37.03  0.658 [0.625, 0.692] 28/28  vs tcqw

## Keys only, 3 bits, statistics averaged over 512 or 32768 positions
  tune1 {'tcqw 32K': 5.15, 'tcqw 512': 5.13, 'lean 32K': 1.96, 'lean 512': 1.79, 'prev s16 32K': 2.75, 'prev s16 512': 2.76}
  tune0 {'tcqw 32K': 5.16, 'tcqw 512': 5.04, 'lean 32K': 1.89, 'lean 512': 1.71, 'prev s16 32K': 2.63, 'prev s16 512': 2.53}
```

## 4. Reading the tables
- Rate: `best` and `lean` reach plain 4-bit `tdiag` (10.5 / 10.0) at a mean payload of 2.62 to 2.70 bits instead of 4, and `shape` at 3 bits (27.7 / 27.5) at 2.0. `tcqw` needs 3.16 / 3.18 and 2.59 / 2.58. Add 0.25 for the stored rate of each. Interpolated between measured splits.
- Split: with the recipes the Values are 70 to 75% of the error, so they want about 0.75 bit more than the Keys. Mean 2.5: (2,3), not (3,2): 12.4 against 21.5. Mean 3: (2.625, 3.375) is 6 to 11% better than (3,3); (2,4) and (4,2) are worse. Mean 3.5: (3,4), not (4,3).
  For `tcqw` the optimum is nearly equal bits. This is a per-layer proxy: end to end, published ablations (SealKV Appendix E.1) find K3V2 better than K2V3, so the split must be tested on the GPU before any claim.
- Every part of the final recipe helps in both folds, but each is worth only 2 to 16% there; the first one alone gives most of the gain. The Query or output weight inside the gtd search of the Values is worth 19 to 28%.
- First token at 8 bits instead of exact: changes nothing (at most 0.1%), saves 8 / T bits per value.
- One failure: with restart 16 on the Keys, layer 11 of tune1 doubles its error (15.8 against 7.8 for `best`; 41 with one map), with restart 32 it does not (7.9). A few tokens decide a layer error, so a rare bad token is a real risk of the chain. Restart 32 was preferred after seeing this; on tune1 it was also the choice of the selection, on tune0 it was not.
- Position: Key moments averaged over 32,768 positions instead of 512 cost the Keys of `lean` 10% (1.96 against 1.79) and `tcqw` 0 to 2%. The Query weight and the static mean still came from positions 0..511, so this is only half a test for long texts.

## 5. Recipes
**lean** (`LEAN` in `lean.py`): Keys: 8 rotary pairs of the mean before RoPE + static mean, scalar previous-token prediction with restart every 32, gtd map, Query-weighted trellis, unbiased scale. Values: scalar previous-token prediction (32), gtd map, W_O-weighted trellis. One map for all tokens of a tensor.
**open** (`OPEN`): static mean + gtd on Keys, gtd on Values. No chain: any token can be read, cut or evicted alone.
**best**: per-channel prediction and the full mean before RoPE. At most 2.4% better than `lean`, and its Keys can be scored only after a dense 128 x 128 product per cached token. Not worth building.

Ratios to `tcqw` at the same bytes, and to `seal`, which stores 0.156 bit more:
```
recipe against tcqw and seal at the same nominal bits; K+V, K only, V only
tune1 2 lean | K+V  26.87 0.470 [0.44, 0.50] 28/28 worst 0.80 | K   7.03 0.287 [0.27, 0.31] 28/28 worst 0.46 | V  19.45 0.652 [0.61, 0.69] 28/28 worst 0.86 | K+V / seal  26.87 0.312 [0.26, 0.37] 28/28 worst 0.56
tune1 2 open | K+V  35.12 0.615 [0.59, 0.65] 28/28 worst 0.83 | K  12.59 0.513 [0.48, 0.55] 28/28 worst 0.74 | V  21.47 0.720 [0.69, 0.75] 28/28 worst 0.91 | K+V / seal  35.12 0.407 [0.34, 0.49] 28/28 worst 0.72
tune1 3 lean | K+V   6.76 0.536 [0.50, 0.57] 28/28 worst 0.91 | K   1.67 0.325 [0.31, 0.34] 28/28 worst 0.43 | V   4.95 0.698 [0.65, 0.75] 27/28 worst 1.08 | K+V / seal   6.76 0.328 [0.28, 0.38] 28/28 worst 0.59
tune1 3 open | K+V   8.09 0.642 [0.61, 0.68] 27/28 worst 1.02 | K   2.52 0.492 [0.46, 0.52] 28/28 worst 0.74 | V   5.38 0.758 [0.72, 0.79] 27/28 worst 1.06 | K+V / seal   8.09 0.392 [0.33, 0.46] 28/28 worst 0.72
tune1 lean (2,3) (3,4), open (2,3): [12.32, 3.02, 18.52]
tune0 2 lean | K+V  28.07 0.499 [0.46, 0.54] 28/28 worst 0.86 | K   7.51 0.307 [0.28, 0.34] 28/28 worst 0.76 | V  20.11 0.697 [0.66, 0.74] 28/28 worst 0.93 | K+V / seal  28.07 0.337 [0.28, 0.41] 28/28 worst 0.59
tune0 2 open | K+V  38.73 0.688 [0.66, 0.72] 28/28 worst 0.91 | K  14.20 0.581 [0.55, 0.62] 28/28 worst 0.90 | V  23.05 0.799 [0.76, 0.84] 26/28 worst 1.01 | K+V / seal  38.73 0.465 [0.38, 0.57] 28/28 worst 0.90
tune0 3 lean | K+V   6.84 0.559 [0.52, 0.60] 27/28 worst 1.09 | K   1.70 0.338 [0.32, 0.36] 28/28 worst 0.54 | V   5.02 0.736 [0.69, 0.78] 27/28 worst 1.17 | K+V / seal   6.84 0.347 [0.30, 0.41] 28/28 worst 0.62
tune0 3 open | K+V   8.81 0.719 [0.68, 0.76] 27/28 worst 1.19 | K   2.82 0.559 [0.52, 0.60] 28/28 worst 0.98 | V   5.77 0.844 [0.80, 0.89] 25/28 worst 1.21 | K+V / seal   8.81 0.447 [0.38, 0.53] 28/28 worst 0.80
tune0 lean (2,3) (3,4), open (2,3): [12.89, 3.09, 20.69]
```

Costs (counted, not timed); extra bytes per token: 0 for all three.
| | tcqw | open | lean |
|---|---|---|---|
| read, multiplications per cached token and Query head | 256 | 256 | 256 + 16 (8 pairs) + 2 (recursions) = +7.0% |
| read, once per step and Query head | Hadamard | one 128 x 128 map for the Query; the Value map goes into W_O | same |
| the once-per-step map in % of the reading of T tokens | | 6400 / T | 6400 / T: total below 10% from about 2,100 tokens |
| decoder tables, FP16 | 0.1 MB | 7.3 MB (Keys); Values replace W_O | same |
| encoder tables, FP16 | 3.7 MB | 7.3 + 3.7 MB per tensor | same |
| write, multiplications per vector | about 130,000 (Keys) | about 146,000, Keys and Values | about 163,000, Keys and Values |
Largest single table 7.3 MB, all together 29 MB. A map belongs to one bit width. Scores: s_j = q.r_j + m_j + beta (s_(j-1) - m_(j-1)); Values: carry the attention weights backwards, w_j = p_j + beta w_(j+1), inside a segment.

## 6. Limits and what is not new
Trellis (QTIP, MiSTiQ), mean removal (CarrierKV, FlagRot, SealKV), unbiased scale (RaBitQ), token prediction (CacheGen and others) are published; equal-variance triangular prediction is known in transform coding. I found no Query-weighted trellis search in the SealKV page; I did not search further.
gtd uses `moments.npz` (more articles than the maps of `tcqw`, never tune0 or tune1), so part of its gain could be more data. The lam values 0.01 and 0.03 were picked on the fold that was not scored. Layers of one article are not independent replications.
Self-checks: `check.py` (search, gtd), `lean.py` (causal, segments independent). Raw errors of all arms and layers: `db.json`.
