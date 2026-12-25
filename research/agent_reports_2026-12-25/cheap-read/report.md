# Cheap reading of the shared Value code (Qwen3-1.7B, offline, CPU)
Metric: x = (v - mean)(Wo'Wo)^(1/2) per Value head (moments of its two Query heads added), every layer scaled to equal energy. Axes fitted on 32 x 511 tokens, scored on ten other articles, token 0 left out.
"Left" = held-out share of the weighted Value energy after the shared code. Reads = shared numbers summed per cached token by ONE Query head (x 448 for the model; Keys and the codes per layer cost 128 each on top).
Bits include 4 bits per 128 numbers for the trellis start state. Scales and bit counts of "new codes" come from five articles and are scored on the other five (two folds). Tables per number are not in the bits.
In split_arm.py the channels are weighted by a diagonal, which gives a higher number for the same basis (R = 1,024: 0.285 instead of 0.256).

## Table: real codes
| code | bits per token | reads | left, exact numbers | left, coded |
|---|---|---|---|---|
| PCA 256, 4 bits as now | 1,024 | 256 | 0.411 | 0.458 |
| PCA 1,024, 4 bits as now | 4,096 | 1,024 | 0.256 | 0.304 |
| PCA 4,096, 4 bits as now | 16,384 | 4,096 | 0.122 | 0.172 |
| same three, best step per number | same | same | same | 0.429 / 0.275 / 0.143 |
| PCA, bits by variance + trellis | 2,092 | 1,350 | 0.122 at 4,096 | 0.277 |
| | 4,184 | 2,760 | | 0.206 |
| | 8,320 | 4,096 | | 0.145 |
| | 12,416 | 4,096 | | 0.128 |
| 2,048 numbers, layer reads 488 (128 global + 3 of 16 blocks of 120) | 2,104 / 4,160 | 488 | 0.230 | 0.353 / 0.266 |
| 2,048 numbers, layer reads 768 (256 global + 4 of 14 blocks of 128) | 2,100 / 4,160 / 6,208 | 768 | 0.209 | 0.324 / 0.242 / 0.218 |
| 4,096 numbers, layer reads 1,024 (512 global + 2 of 14 blocks of 256) | 4,196 / 8,320 / 16,384 (4 bits) | 1,024 | 0.146 | 0.251 / 0.177 / 0.168 |
| 4,096 numbers, layer reads 1,536 (512 global + 4 of 14 blocks of 256) | 4,200 / 8,320 / 16,384 (4 bits) | 1,536 | 0.130 | 0.249 / 0.165 / 0.153 |
Exact numbers only: 1,024 numbers, layer reads 384 (128 global + 4 of 14 blocks of 64): 0.295. Plain PCA read in full: 512 0.328, 2,048 0.187.
Pareto front, coded, reads / bits / left: 256 / 1,024 / 0.429; 488 / 4,160 / 0.266; 768 / 4,160 / 0.242; 768 / 6,208 / 0.218; 1,024 / 8,320 / 0.177; 1,024 / 16,384 / 0.168; 1,536 / 8,320 / 0.165; 1,536 / 16,384 / 0.153; 4,096 / 8,320 / 0.145; 4,096 / 12,416 / 0.128. (Also 1,350 / 2,092 / 0.277 and 2,760 / 4,184 / 0.206.)
Every banded fit had 4 to 6 rounds of alternating least squares; more rounds were not tried.

## Reading only the tokens that matter (not in the task; the largest gain)
Shared code read only at cached tokens with p >= theta; the others get (their total weight) x (running mean of z). Codes per layer are still read everywhere.
Output error in % of the output energy with 2-bit codes of what is left (their error MODELLED as 0.077 x p^2 x energy left; shared numbers exact). Layers 2, 7, 12, 17, 22, 27; 158 to 510 cached tokens; sparse2.py.
| shared code | all tokens | p >= 0.001 (17% of tokens) | p >= 0.002 (10%) | p >= 0.005 (5%) |
|---|---|---|---|---|
| PCA 256 | 1.41 | 1.46 | 1.61 | 2.19 |
| PCA 1,024 | 0.88 | 0.94 | 1.10 | 1.75 |
| PCA 4,096 | 0.41 | 0.47 (692 mult.) | 0.64 (430) | 1.34 |
| 4,096 numbers, layer reads 1,024 | 0.50 | 0.56 (173) | 0.73 (108) | 1.42 |
| 2,048 numbers, layer reads 768 | 0.72 | 0.78 (130) | 0.95 (81) | 1.61 |
Tokens read at p >= 0.001: 49 of 158, 68 of 510. Longer contexts were not measured (no longer tensors on disk).
This is SparQ (2312.04985, Section 4: top-k tokens + running mean Value) applied to the shared part only.

## Answers
(a) Slices of the PCA axes per layer, or even per head, by energy: nothing (1,024 of 4,096: 0.2552 / 0.2544, plain 0.2555). All layers need the same leading axes. The basis has to be fitted for the slices.
(b) Works: see the banded rows.
(c) No exact sharing: heads have different weights p. 16 heads rebuilt from 8 mixed patterns add 1.05 x the error of the 2-bit codes, from 12 patterns 0.10 x, for only 25% fewer reads (R = 1,024, sparse.py). Not worth it.
(d) The present 4-bit code (step 0.3352 x rms of the fitting tokens) loses 0.05: heavy tails are clipped (correcting only the rms, 1.3 x too small for the last axes, gives 0.171). Step per number from unseen text: -0.03 for free. By variance + trellis: half the bits at the same error.
(e) Rule holds (split.py; Gaussian noise table of the trellis, white map, so error = eps(b) x energy left). 4 bits for all: the rule stops at R = 3,712; best R on test 3,968 (0.75 to 1.5 bits per Value in all), 3,648 (2), 3,456 (2.5 and 3). At 4,096 one number holds 5.0 x the average left, limit 5.5.
By variance the rule becomes: noise of every shared number = average energy left per coordinate. It gives 8,353 bits; best on test 8,424 to 8,984 for 0.5 bits per Value in all and more. At 2 bits per Value in all: error 0.0207 (4 bits, best R) -> 0.0163.
At 1 bit a number pays above 2.0 x, and the ratio at 4,096 is 5.0, so more than 4,096 short numbers should pay; not tested (needs more fitting text).

## Costs
Decoder table in float16: PCA 4,096 235 MB; layer reads 1,024 59 MB; layer reads 768 44 MB. Fixed cost per Query head and new token: 128 x s multiplications (s = 4,096: 524k, 1,024: 131k), equal to 128 fully read cached tokens.

## Limits
No KL, no GPU run. Test articles were also used to compare the few banded shapes. RAM went over the 600 MB limit in several runs (peak 1.16 GB); the trellis noise check ran on six threads for some seconds.
Files: lib.py (als, encode, left), band.py (mask, fit), quant.py (rotate), quant2.py (curves, codes), plain4.py, split.py, sparse.py, sparse2.py; logs run2.log to run5.log; bases in tmp/.
