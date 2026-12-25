# algo-correction: less damage from the same KV quantization error

Test: real K, Q, V of Qwen3-1.7B, all 28 layers x articles tune0 and tune1 = 56 cells, 128 query positions per article.
Maps and query metric fitted on `moments.npz` (other articles). Base arm `diag`: diag map, Hadamard, mid+clip, one scale per token.
"Ratio" = geometric mean over the 56 cells relative to `diag` at the same bits. "Better" = cells below `diag`.
Every layer gets its unquantized input, so error build-up over layers is NOT tested. NLL was not measured.

## 1. What works: shaped rounding of the Keys (0 extra bytes per token, reader unchanged)

Mapped Key x = M k, stored y, error e = y - x. The mean squared score error is e' W e with W = M^-T E[q q'] M^-1.
Nearest rounding minimizes e'e, which is the same thing only if W is a multiple of I. After the diag map it is not: the top direction of W
holds 22 to 35% of the query energy (even share: 0.8%), and AM/GM of its eigenvalues is 1.9 to 3.2 (`t1.py`).
In the high-resolution limit the best code of a given density has error proportional to det(W)^(1/d), so AM/GM is about the most that rounding can gain.

Encoder: round as before, then repeatedly move the one code by one step that lowers e' W e most, until none does.
Changing coordinate c by D changes the cost by 2 D (We)_c + D^2 W_cc. Stops after 8.7 / 9.8 / 12.2 moves per Key at 4 / 3 / 2 bits (`t2.py`).
Cost: d^2 + moves * d multiplications per Key at write time, about 18,000 per KV head, 144,000 per layer and token for 8 heads.
The weight matrices of one Qwen3-1.7B layer do about 50 million, so about 0.3%. Reader: nothing. Fixed table: W, 128 x 128 per KV head
(14.7 MB in FP32 for the whole model; it does not grow with tokens).

| arm (Values: diag, same bits) | KL 4b | KL 3b | KL 2b | output err 4b | 3b | 2b |
|---|---|---|---|---|---|---|
| shaped Keys | 0.466 | 0.461 | 0.475 | 0.666 | 0.670 | 0.774 |
| centred Keys (FlagRot) | 0.804 | 0.721 | 0.726 | 0.930 | 0.855 | 0.915 |
| centred + shaped | 0.384 | 0.362 | 0.364 | 0.632 | 0.614 | 0.714 |
| first token KV exact | 0.733 | 0.704 | 0.784 | 0.774 | 0.818 | 1.094 |
| shaped + first token KV exact | 0.341 | 0.319 | 0.332 | 0.534 | 0.534 | 0.670 |
| 1 / 4 / 8 exact side scalars per Key | 0.699 / 0.573 / 0.488 | 0.692 / 0.559 / 0.469 | 0.684 / 0.535 / 0.429 | 0.836 / 0.747 / 0.683 | 0.852 / 0.751 / 0.678 | 0.968 / 0.842 / 0.742 |

Shaped rounding lowers the KL in 56 of 56 cells at each of 2, 3 and 4 bits. One more Key bit gives 0.248 at 4 bits (`t5.py`), so 0.466 is worth log(0.466)/log(0.248) = 0.55 Key bit.
Eight unquantized side scalars per Key are needed to match it, and those cost bytes (8 x 8 bits / 128 = 0.5 bit per Key value if stored in 8 bits, not tested at 8 bits).
Wrong-W control (W of the neighbouring head, 4 bits): ratio 1.070, so the gain comes from the right query metric.
Rank-limited W (4 bits): rank 1 / 4 / 8 / 16 give 0.731 / 0.641 / 0.596 / 0.545; the full matrix is worth its table.

Compared with better maps at 4 bits (t4): `full` (dense, WUSH-KV form) 0.960, `full` + shaped 0.504, `rot` 4.489, `rot` + shaped 1.479.
So on these tensors the cheap diag map with shaped rounding has half the KL of the dense map, without a dense multiplication for the Query.
Diag + centred + shaped + first token exact: KL 0.251, output error 0.489 (4 bits), the same as 5-bit Keys (0.248, 0.493).

Risk: W must be estimated well. With only calibration0/1 (256 tokens) for maps and W, layer 5 gained nothing at 2 bits (0.1570 to 0.1626) and little at 4 bits (0.0123 to 0.0106);
with the full moments it went 0.1285 to 0.0571 and 0.0097 to 0.0045 (`check_patch.py`, tune0; run with `small` for the first case).

## 2. What does not work

**Softmax bias correction.** For independent score errors with variance v_i, to second order
E[p^_i] - p_i = p_i [ v_i/2 - sum_j p_j v_j/2 - p_i v_i + sum_j p_j^2 v_j ].
The published correction (-v_i/2) removes only the first two terms, and these cancel when all tokens have the same v, which is nearly so here because every Key is quantized.
It was made for video models where quantized and unquantized Keys compete. The complete correction is -v_i (1/2 - p_i).
Score error is 0.15 to 0.24 at 4 bits, so v/2 is 0.01 to 0.03: nothing to correct. Measured KL ratios 4 / 3 / 2 bits:
-v/2: 1.005 / 1.016 / 1.048; complete form: 1.005 / 1.011 / 1.017; opposite sign +v/2: 0.997 / 0.989 / 0.969.
The sign is wrong at low bits because the clip search makes the error orthogonal to the STORED Key, not to the true one
(k.k^/k^.k^ = 1.000, k.k^/k.k = 0.990 / 0.965 / 0.885 at 4 / 3 / 2 bits). Scores are shrunk, not inflated.

**Temperature.** Scores x 1.02: 1.044 / 0.991 / 0.977; x 1.05: 1.353 / 1.038 / 0.958.

**Unbiased scale (RaBitQ style, factor k.k / k.k^ put into the stored scale, 0 bytes).** Alone: 0.818 / 0.863 / 0.987, so useful at 3 and 4 bits.
On top of shaped rounding it hurts: 0.532 / 0.581 / 0.838 against 0.466 / 0.461 / 0.475. Refitting the scale in the metric W instead gives 0.454 / 0.451 / 0.463: 1 to 3%, not worth the code.

**One exact scalar with its direction removed before quantization.** 0.867 / 0.833 / 0.869, worse than keeping the direction in (0.699 / 0.692 / 0.684).

**Values.** W_O'W_O after the diag map is almost flat (AM/GM 1.03 to 1.13), so there is little to protect: shaped rounding of the Values with that metric lowers the output error from 0.666 to 0.638 at 4 bits, not in the patch. Unbiased Value scale: output error 1.000 / 1.017 / 1.105.
Mean Value error per 64 tokens removed (+0.25 bit): 1.043 / 1.058 / 1.127. Both dropped. (Better quantization of Values is another agent's topic.)

**First token exact** costs 12 bits x 1 token (0.023 bit per value at 512 tokens, 0.003 at 4096) and helps KL, but alone at 2 bits it makes the output worse (1.094): the exact sink score then competes with shrunk scores. Together with shaped rounding it helps at all bits.

**Encoder variants, 4 bits (`t5.py`), KL / output error.** Moves 0.466 / 0.666. Sequential error feedback over all 128 coordinates (the element-wise limit of SQuat's update, with our W): 0.504 / 0.691.
Feedback, then moves: 0.454 / 0.657. Clip chosen after the moves: 0.461 / 0.665. First token at 8 bits instead of exact: the same as exact, 0.341 / 0.534 (cost 4 bits x 1 token, 0.008 bit per value at 512 tokens).
Most of the gain thus comes from the metric W and the principle SQuat already states; the moves are the simpler and slightly better encoder.

**Synthetic check** (Gaussian Keys, d = 128, 512 tokens). KL ratio of shaped rounding at 2 / 3 / 4 bits against the bound GM/AM of W: flat W 1.000 / 1.000 / 1.000 (bound 1.000);
one direction with 30% of the energy 0.734 / 0.770 / 0.795 (bound 0.728); power law 0.413 / 0.451 / 0.465 (bound 0.487; the KL is not exactly the squared error, so it can fall below). The -v/2 correction gives 1.000 to 1.018 in all nine cases.

## 3. Published?

| idea | status | read |
|---|---|---|
| -v/2 on the scores | published: "Quantized Keys Steal Attention" arXiv 2605.26266 (Eq. 10-15, Table 1; video, plus a small LLM check in 5.4); ZenAttention 2611.35314 (Table 5) | HTML, through a summarizing fetch tool |
| side scalars along query directions | published: HeadQ 2605.03562, v3 withdrawn by its author | abstract page only |
| error orthogonal to the query subspace | published principle: SQuat 2503.24358 (COLM 2025) | HTML, same tool |
| first tokens exact | published: KVQuant 2401.18079, SKVQ 2405.06219, RotateKV 2501.16383, KVSink 2508.04257 | search excerpts only |
| centred Keys | published: FlagRot 2611.03992, PRO-KV 2612.19709, 2612.03029 | HTML (FlagRot, 2612.03029), excerpt (PRO-KV) |
| unbiased scale | published: RaBitQCache 2606.31519; ZenAttention stores such a factor | excerpt / HTML |
| query covariance in the map | published: WUSH-KV, OSCAR 2605.17757, NOVA-KV 2608.04074 | HTML (OSCAR, NOVA-KV) |

Shaped rounding is therefore an extension of SQuat, not a new principle. Differences seen in the SQuat HTML: it updates the REMAINING elements of a Key in blocks
(g = 64, two steps for d = 128), on KIVI's per-channel codes after a 32-token buffer, with 5 to 40 directions from an SVD of the prompt, at 2 bits, without rotation.
Here: single-code moves on already rounded per-token codes, after a map, with the full calibrated second moment, token by token, at 2 to 4 bits.
Four searches found no paper with this encoder for KV caches. That is not proof of novelty. SQuat must be cited and should be a baseline.

## 4. Files
- `shaped_rounding.patch`: against `research/explore_allocation.py` of 09:43. Apply to a copy, or in the repo root, with `patch -p1`. New step, needs no `fisher` tables and writes its own file `shaped.json`:
  `python research/explore_allocation.py shaped --model qwen3-1.7b --out DIR --articles 12`. 54 arms: `diag`, `rot`, `diag_shape`, `diag_center`, `diag_center_shape`, `rot_shape` at uniform 2,2 3,2 3,3 4,3 4,4 5,4,
  and `_skip1` (first token exact) for three of them. The steps `fisher` and `arms` keep their arms. No float64 on the device. Dynamic-program arms for shaped codes would need new `fisher` tables: not done.
- `python research/explore_allocation.py check` covers it (passed on CPU). `check_patch.py` runs the patched `all_maps`, `use` and `attention` on layers 5 and 20 without a model. Not run on MPS.
- `bench.py`, `methods.py`, `t1.py` to `t5.py`; raw per-cell numbers in `t*_{bits}.json`; tables in `t3.out`, `t45.out`. The map and encoder comparisons (t4, t5) are complete at 4 bits only, unless `t45.out` shows more.
