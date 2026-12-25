# Published KV quantizers against ours at equal bytes: GPU-ready script

Status: exploratory. `published_arms.py` has **not** been run on a GPU or on a real model. It passed CPU checks (section 4) on synthetic data and
tiny random models. The only numbers from real tensors are the single-layer errors of section 5.

## 1. Commands
Folder: `/private/tmp/claude-501/s/395372284326/scratchpad/swarm/baseline-port/`. It holds unchanged copies of the stack2 harness and of
`baselines/patched/published_quantizers.py`; run it from there or copy the folder.

    cd /private/tmp/claude-501/s/395372284326/scratchpad/swarm/baseline-port
    PY=/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/.venv/bin/python
    CORE=(wush wush_pos flagrot turbo rotatekv kivi128 squat tdiag shape tcqw tcq wush_pos_mid wush_pos_tcqw)
    # first: one text, a few arms; look at the field `s` (seconds) before queueing the rest
    $PY published_arms.py --model qwen3-1.7b --out OUT --lengths 2048 --texts 1 --bits 2 --arms $CORE
    # stage 1, then stage 2, per model (qwen3-1.7b smollm3-3b phi4-mini qwen3-4b)
    $PY published_arms.py --model MODEL --out OUT --lengths 2048 --texts 12 --arms $CORE
    $PY published_arms.py --model MODEL --out OUT --lengths 4096 --texts 6 --arms $CORE
    # everything, curve points included
    $PY published_arms.py --model MODEL --out OUT
    $PY published_arms.py --report --out OUT

- One JSON per model (`OUT/MODEL.json`), written atomically after every arm. A restart goes on with the next arm. It refuses a file that was written
  by another version of the code or with other constants; more texts, arms, bits or lengths can be added later to the same file.
- Texts: validation articles joined, 2,048 = 4 and 4,096 = 8 articles. Text m ends with article m, so the last 512 positions are 12 different
  articles. The earlier articles of the texts overlap: the "all positions" averages of two texts are not independent. Use the last 512 for intervals.
- Fitting: calibration + tune articles joined (5,760 tokens), cut into windows of 2,048, 2,048 and 1,664 tokens. All arms use the same windows.
- Scores: KL and NLL per block of 512 positions, plus the seconds of every arm.
- Memory: attention 512 queries at a time, logits 256 positions at a time, output attentions dropped, only the last hidden state kept.

## 2. Equal bytes
Every arm of a regime protects the same tokens, so equal bits per quantized value are equal bytes. Exact tokens count as 16 bits.
- `s1w0`: first token exact, everything else read from the codes, the current token too.
- `s4w128`: first 4 tokens exact, plus KIVI's window: Keys leave it in blocks of 128, Values one by one. KIVI and SQuat exist only here.

| Arm | Side information per 128 values | Bits per quantized value |
|---|---|---|
| wush, wush_avg, wush_pos, turbo | one FP16 scale; the other 16 bits give 16 channels one more bit | b + 0.25 |
| flagrot | groups of 64: two FP16 words (scale, zero point), 3 flags in their sign bits | b + 0.25 |
| rotatekv | groups of 64: FP8 scale + INT8 zero point | b + 0.25 |
| kivi128, squat | FP16 scale + minimum per 128 tokens (Keys) or channels (Values) | b + 0.25 |
| diag, tdiag, shape | FP32 scale, as in the Rust engine | b + 0.25 |
| tcqw | FP8 scale, 4 bits of start state, 20 elements with one more bit | b + 0.25 |
| kivi64 (the groups you asked for), flagrot32 (the paper's groups) | | b + 0.5 |
| kivi32 (the paper's groups) | | b + 1 |
| rotatekv20 | rotatekv plus the tokens that the method keeps by itself, counted in every run, plus one flag per token and layer | varies |

Stored bits per value over the caches that the scored queries read, last 512 / all positions:

| | 2,048 tokens: 2, 3, 4 bits | 4,096 tokens: 2, 3, 4 bits |
|---|---|---|
| s1w0, all matched arms | 2.258/2.263, 3.257/3.262, 4.257/4.261 | 2.254/2.257, 3.253/3.256, 4.253/4.256 |
| s4w128, all matched arms | 3.023/3.572, 3.967/4.476, 4.910/5.379 | 2.611/2.919, 3.584/3.870, 4.558/4.821 |
| s4w128, kivi64 | 3.259/3.798, 4.203/4.702, 5.146/5.605 | 2.854/3.156, 3.828/4.108, 4.802/5.059 |
| s4w128, kivi32 | 3.731/4.250, 4.674/5.154, 5.618/6.057 | 3.341/3.632, 4.315/4.584, 5.289/5.535 |

Matched arms are equal exactly, not within 1%. Groups of 64 cannot be matched with b + 0.25 unless scale and minimum shrink to FP8, so `kivi128`
is the matched KIVI and `kivi64`, `kivi32` are points on a curve. A window of 128 still costs 0.3 to 0.8 bits at these lengths.
Not in these numbers: tables that a model needs once (field `tables` of the JSON). Per KV head and layer, in FP32: WUSH-KV 2 x 128 x 128 (map for
Keys, map for Queries), `shape`/`tcqw` 128 x 128 for the encoder + 256, FlagRot 128 x 128 for the encoder + 128, `diag`/`tdiag` 256. For Qwen3-1.7B the WUSH-KV
tables are 29.4 MB; a cache of 4,096 tokens at 2.25 bits is 66 MB. A paper must state this for WUSH-KV and for our own encoder.

## 3. What each arm does, and every deviation
Read by me: saved arXiv text of all methods (`../citations/txt`, `../baselines/pages`; FlagRot sections 2, 3, A.2 to A.5 and C.1, WUSH-KV sections 3 to 5,
SQuat 3, A.2, C, D.2); web summaries of SQuat's README and `llama_squat.py` and of FlagRot's README and `formats.py`, not the code itself.

**All arms.** Streaming reads: every query reads the codes from its first position on. KIVI and SQuat use exact attention in the prefill, so they are treated
more harshly than in their papers. Weights are Q4_0. Calibration is 5,760 tokens (WUSH-KV: 128 sequences of 32,768; FlagRot: 4 windows of 2,048).

- **WUSH-KV** (2609.38121): eq. 1 (Cholesky, eigenvectors, plain Hadamard, damping 0.01) and the QuEST quantizer of eq. 5; Hessians from the Queries and from
  W_O. Deviations: 16 channels with one more bit (in its favour), S1W0 or S4W128 instead of S16W128. Not included: its second quantizer with
  percentile clipping (eq. 7), used for the downstream tasks. The map `full` of our harness has the same M'M but another orthogonal factor, so it is not
  the published map: eq. 1 gives all channels the same variance and the same sensitivity, `full` does not.
  - `wush_avg` = FlagRot App. A.4: half the moments, half their mean over shifts of j x 4,096 tokens, j = 1..7. Made for contexts of 32K.
  - `wush_pos` (my addition) = averaged over positions 0..T-1, like our `tdiag`. **Compare ours with the better of the three.**
- **FlagRot-auto** (2611.03992): as sections 3.1 and 3.2: per Key and piece the identity or Hadamard, then Hadamard of the whole head, by query-weighted
  error; mean removal with a mask per group; model switch by KL on the fitting windows, decided per bit width and regime; Values plain.
  Deviations: groups and pieces of 64 instead of 32 (its rule "pieces = groups" kept); scale and zero point in 16 bits taken as if lossless,
  as its simulator does; the mask uses the query-weighted error and the mean leaves out the first token (the paper does not say).
- **TurboQuant** (2504.19874): algorithm 1. Deviations: 16 channels with one more bit; no 1-bit sketch (algorithm 2) and no outlier channels (4.3), because the
  paper does not say how it finds them.
- **RotateKV** (2501.16383): Keys before the rotary embedding, 4 heads rotated together, channels sorted by calibration mean, range x 0.8 at 2 bits.
  Deviations: groups of 64 instead of 128; "FP8" = steps of 2^(1/16). `rotatekv` uses the protection of the regime, as FlagRot's comparison did. `rotatekv20` keeps
  tokens whose layer input exceeds the 20th largest entry of the fitting windows: its code ranks the whole text, which sees the future.
- **KIVI** (2402.02750): asymmetric, FP16 scale and minimum, window 128. Deviation: the first 4 tokens are exact and outside the groups.
- **SQuat** (2503.24358): algorithm 1 with two blocks of 64 channels on top of `kivi128`; lambda 0.001, subspace 60 (README commands for long texts; the paper
  uses 5 for its short tasks). The subspace comes from the Queries before the last 512 positions = the prompt. Only the last 512
  positions are scored; the others would see the future and are stored as null. Deviations: groups 128 instead of 32, window 128 instead of 32.
- **Ours**: `diag`, `tdiag`, `shape`, `tcqw` call the functions of the stack2 harness. Maps are fitted on joined texts at positions 0..2047, not on
  articles of 128 and 512 tokens, so `diag` is not the `diag` of ex9 to ex13.

### Not reproduced faithfully
1. **SQuat**: the internals of its quantizer (`squat_lagrangian`, `generate_At_inv`) are in a file I did not read. I follow the paper's algorithm.
   lambda acts on unnormalized singular values, which grow with prompt length, so the published constant need not suit our models. It is not tuned.
2. **TurboQuant's KV setting**: outlier rule, algorithm and norm width are not stated in the paper. `turbo` is the published code book, not the
   published KV system.
3. **FlagRot-auto**: its rotation, mask and switch code were not read (two pages answered 503; `formats.py` has only the plain codes).
4. **WUSH-KV** at its own calibration size: impossible here (128 x 32K tokens, another corpus).
5. **KVQuant** is still missing (Fisher-weighted k-means, outlier lists).

## 4. Checks (`published_arms.py --check`, output `check_output.txt`)
CPU, 1 thread, 6 min 56 s, exit 0, of the file as delivered (120 arms; causality now at 3 bits only, the old arms passed at all widths before). 2, 3 and 4 bits unless stated.

| Check | Result |
|---|---|
| wush, turbo, flagrot (32), rotatekv against loops written a second time in numpy (complex-number rotary embedding, Kronecker Hadamard) | no vector takes another code; largest difference 1.2e-3 of the vector's rms (flagrot32 Values, 3 bits), 3.5e-5 elsewhere |
| WUSH map | variance and sensitivity equal over channels; M'M equals the harness's geometric mean; QuEST steps equal Max's Gaussian steps |
| TurboQuant error on Gaussian vectors | 0.1059 / 0.0309 / 0.0085, expected 0.1071 / 0.0314 / 0.0086 (with the 16 wider channels) |
| kivi32, kivi64, kivi128, squat: attention outputs against a cache written token by token; SQuat there by its propositions 1 and 2 | largest difference 1.2e-4 (tested at 2 bits; kivi64 at 3; squat at 2 and 4) |
| tdiag, shape, tcq, tcqw against `explore_codes.coded` | identical |
| Search weight on `tdiag`, `wush`, `wush_pos`: mapped back it gives the Query moment, and the search lowers the Query-weighted Key error on each map | passes on all three tiny models |
| Causality: other tokens from 900 on, all arms, tiny Qwen3 (78 arms), SmolLM3 and Phi-3 (26 arms each, 3 bits) | earlier states change by exactly 0 |
| Positive control: SQuat inside its prompt | changes by 4e-2, 5e-4, 2e-2, so the test can fail |
| Bytes against a count token by token, all arms and regimes | equal to 1e-9; matched arms exactly equal |
| Chunked KL against the plain formula; stop and restart | equal; finished arms untouched |

Two of these were wrong in an earlier run and were repaired: the tiny SmolLM3 had tied embeddings, so its KL was 0 whatever the codes did, and the
moment check of section 7 divided by the wrong number of windows. The run above is the repaired one. FlagRot's model switch and the
kept tokens of `rotatekv20` ran in the tiny models but have no second implementation.

## 5. Real tensors, single layers (`offline_real.py`, output `offline_real.txt`)
Qwen3-1.7B, all 28 layers, output error of one layer relative to the output, x 1000, geometric mean over layers. **A proxy**: no error propagation, one
article (tune1, rows 256..511), maps fitted on 768 tokens. So few tokens hurt the dense maps of WUSH-KV most. No KL, no intervals.

| Arm | s1w0, 2 bits | 3 bits | 4 bits | s4w128, 2 bits |
|---|---|---|---|---|
| tcqw | 57.14 | 12.52 | 3.09 | 5.32 |
| shape | 120.35 | 27.66 | 7.17 | 13.10 |
| wush_pos | 155.08 | 35.73 | 9.90 | 19.03 |
| wush | 163.18 | 38.50 | 10.77 | 20.38 |
| wush_avg | 178.15 | 42.91 | 12.12 | 22.56 |
| tdiag | 192.87 | 42.52 | 10.50 | 28.84 |
| diag | 195.53 | 43.63 | 11.07 | 29.12 |
| rotatekv | 225.82 | 57.45 | 12.09 | 30.78 |
| flagrot | 321.92 | 54.91 | 11.57 | 39.32 |
| turbo | 495.26 | 169.78 | 50.32 | 166.23 |
| kivi32 |  |  |  | 21.92 |
| kivi64 |  |  |  | 35.10 |
| kivi128 |  |  |  | 51.50 |
| squat |  |  |  | 41.84 |

- `wush_pos` beats `tdiag` here, but this mixes map and codes (QuEST against `mid`). Section 5b separates them and replaces the first version of this
  bullet, which gave the whole difference to the map.
- kivi32 and kivi64 store more bytes than the others in the last column.
- TurboQuant's mean is driven by single layers (up to 56 times `tcqw` at 2 bits): a random rotation spreads the spikes of the Keys.
- FlagRot without mean removal is 2.0 times worse at 2 bits; the switch must be allowed to work.

## 5b. Map against encoder (added on request; `offline_real.py table`, output `offline_grid.txt`)
New arms, same bytes: `wush[_pos]_mid`, `_shape`, `_tcqw` = our codes on the WUSH-KV maps, search weight W = M^-T E[qq'] M^-1 in the coordinates of that map
(position-averaged for `wush_pos`, as it is for `wush`); `tcq` = `tdiag` with the trellis but without the Query weight. `_mid` is my addition: without it map and codes cannot be told apart.
Same proxy, two folds: scored on tune1 (fitted on tune0) and on tune0 (fitted on tune1). Two articles, no intervals.

```
offline_real.json, 28 layers. Output error x 1000, geometric mean, 2 / 3 / 4 bits
  tdiag              192.87     42.52     10.50
  shape              120.35     27.66      7.17
  tcq                 91.10     18.72      4.58
  tcqw                57.14     12.52      3.09
  wush_pos           155.08     35.73      9.90
  wush_pos_mid       176.16     37.38      9.01
  wush_pos_shape     129.89     27.28      6.92
  wush_pos_tcqw       55.75     12.27      3.05
  wush               163.18     38.50     10.77
  wush_mid           183.39     40.06      9.95
  wush_shape         137.28     29.91      7.58
  wush_tcqw           60.60     13.40      3.36
  ratio of two arms: geometric mean, layers where the first is better
  shape / tdiag                    0.624 (28)   0.651 (28)   0.683 (28)
  wush_pos_shape / wush_pos_mid    0.737 (28)   0.730 (28)   0.768 (28)
  wush_shape / wush_mid            0.749 (28)   0.747 (28)   0.762 (28)
  tcq / tdiag                      0.472 (28)   0.440 (28)   0.437 (28)
  tcqw / tcq                       0.627 (28)   0.669 (28)   0.675 (28)
  tcqw / tdiag                     0.296 (28)   0.295 (28)   0.295 (28)
  wush_pos_tcqw / wush_pos_mid     0.316 (28)   0.328 (28)   0.339 (28)
  wush_tcqw / wush_mid             0.330 (28)   0.334 (28)   0.338 (28)
  wush_pos_mid / wush_pos          1.136 ( 3)   1.046 ( 7)   0.910 (28)
  wush_pos_mid / tdiag             0.913 (25)   0.879 (26)   0.858 (28)
  wush_pos_shape / shape           1.079 ( 1)   0.986 (17)   0.965 (20)
  wush_pos_tcqw / tcqw             0.976 (20)   0.979 (20)   0.986 (16)
  wush_tcqw / tcqw                 1.061 ( 4)   1.070 ( 1)   1.087 ( 1)
offline_swap.json, 28 layers. Output error x 1000, geometric mean, 2 / 3 / 4 bits
  tdiag              189.13     41.07     10.03
  shape              122.92     27.53      7.04
  tcq                 88.91     17.70      4.31
  tcqw                56.55     12.30      3.00
  wush_pos           156.58     35.99      9.82
  wush_pos_mid       176.89     37.18      8.98
  wush_pos_shape     132.94     27.92      7.00
  wush_pos_tcqw       56.56     12.30      3.01
  wush               162.69     38.52     10.58
  wush_mid           181.94     39.15      9.80
  wush_shape         139.24     29.46      7.56
  wush_tcqw           60.85     13.33      3.31
  ratio of two arms: geometric mean, layers where the first is better
  shape / tdiag                    0.650 (28)   0.670 (28)   0.702 (28)
  wush_pos_shape / wush_pos_mid    0.752 (28)   0.751 (28)   0.779 (28)
  wush_shape / wush_mid            0.765 (28)   0.752 (28)   0.772 (28)
  tcq / tdiag                      0.470 (28)   0.431 (28)   0.430 (28)
  tcqw / tcq                       0.636 (28)   0.695 (28)   0.696 (28)
  tcqw / tdiag                     0.299 (28)   0.300 (28)   0.299 (28)
  wush_pos_tcqw / wush_pos_mid     0.320 (28)   0.331 (28)   0.336 (28)
  wush_tcqw / wush_mid             0.334 (28)   0.341 (28)   0.337 (28)
  wush_pos_mid / wush_pos          1.130 ( 2)   1.033 ( 9)   0.914 (27)
  wush_pos_mid / tdiag             0.935 (24)   0.905 (27)   0.895 (26)
  wush_pos_shape / shape           1.081 ( 2)   1.014 (11)   0.993 (15)
  wush_pos_tcqw / tcqw             1.000 (14)   1.000 (14)   1.005 (15)
  wush_tcqw / tcqw                 1.076 ( 1)   1.084 ( 1)   1.102 ( 0)
```

- The gain of the trellis with Query weight is nearly the same on every map: 0.29 to 0.30 on `tdiag`, 0.32 to 0.34 on the WUSH-KV maps. Shaped rounding gains more on `tdiag` (0.62 to 0.70) than on WUSH-KV (0.73 to 0.78).
- With plain codes the averaged WUSH-KV map is better by about 7 to 14%. Under `tcqw` nothing of this is left that both folds agree on. Not averaged, the WUSH-KV map is 6 to 10% worse than `tdiag` under `tcqw`.
- The dense maps were fitted on 768 tokens only, which is to their disadvantage. The GPU run has 5,760 tokens and must decide.

## 6. GPU time
**Not measured for this script.** Basis: `explore_stack.py` on Qwen3-1.7B took 51 to 54 s for 28 arms on 512 tokens, 1.9 s per pass. I scale linearly with tokens and with
parameters (3.1, 3.8, 4.0 against 1.7 billion). The trellis search of `tcqw` on MPS is a guess of 15 s per 2,048 tokens. Expect errors up to a factor of 2.

| Hours | stage 1: 2,048 tokens, 12 texts, core arms | stage 2: 4,096 tokens, 6 texts, core arms | the first 78 arms, both lengths, 12 texts |
|---|---|---|---|
| qwen3-1.7b | 1.7 | 1.7 | 6.8 |
| smollm3-3b | 3.0 | 3.0 | 12.4 |
| phi4-mini | 3.7 | 3.7 | 15.2 |
| qwen3-4b | 3.9 | 3.9 | 16.0 |
| sum | 12 | 12 | 50 |

With `tcq`, `wush_pos_mid`, `wush_pos_tcqw` in stage 1 and 2 (72 arms, 18 with a trellis): 2.7 + 2.7 h for Qwen3-1.7B instead of 1.7 + 1.7. All arms are now 120.

Plus fitting, about 10 minutes for Qwen3-1.7B on the first start (FlagRot's switch) and less on a restart. Texts are finished one after the other, so a run can be stopped after any of them.

## 7. Found on the way
1. **Fixed since.** The corrected stack2 file is now the copy in this folder; on a tiny Phi-3 with scaled, partial rotary embedding it agrees with my moment to 8e-7
   (relative; before: 0.498 on the unrotated channels), on Qwen3 and SmolLM3 to 2e-7. What follows describes the old file. **`explore_stack.py`, line 44, was wrong for Phi-4-mini.** It undoes the scaling of the rotary embedding on all channels, also on those without rotary embedding.
   With the real Phi-4-mini configuration cos^2 + sin^2 = 1.417 and only 96 of 128 channels are rotated, so the Query moment of the other 32 channels is too small by a factor
   0.498 (measured on a tiny Phi-3: 0.498). This is the weight of shaped rounding and of the trellis search in `tdiag_shape`, `stack` and `tcqw`, so those Phi-4-mini results (ex13) were
   searched with a wrong weight. The maps `diag` and `tdiag` are not affected, nor are the other three models. The size of the effect is not measured.
   `published_arms.py` uses a correct moment. I did not touch the original.
2. **The harness's `full` is not the published WUSH-KV map.** On random matrices the largest over the smallest channel variance is 1.46 and sensitivity 1.46; eq. 1 gives 1.00 and 1.00.
   Old results of `full` should not be called WUSH-KV.

## 8. Not verified
- MPS: not run. Every step on the device is FP32; eigenvectors, Cholesky factors and averages are FP64 on the CPU.
- Memory at 4,096 tokens on a 4B model: estimated, not measured. The fitting pass goes through the harness's own attention, which builds full
  2,048 x 2,048 matrices for all heads (about 0.5 GB each at 32 heads).
- The ranking on a real model: section 5 is a single-layer proxy.
- KVQuant: no arm.
- My work went over the limit of 35 tool calls by 4, because two checks had to be repaired and rerun.
