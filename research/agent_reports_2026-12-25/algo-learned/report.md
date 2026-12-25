# Learned conditioning maps against the closed form (algo-learned)

Exploratory. Development articles only. Nothing here was run on the GPU, so there is no NLL result yet.

## 0. Verdict
At equal bytes, learned maps are **not worth it as the main method on this evidence**. They win on the offline proxy, by about 0.1 bit per value, but NLL is untested and learned scales with a Hadamard matrix are published (OSTQuant).
Keep closed-form `diag`. Use one end-to-end learned run as an upper bound, to show how little the closed form leaves.

## 1. Result
Learning the diagonal by gradient descent lowers the attention-output error by 11 to 15 % against closed-form `diag`.
That is worth 0.09 to 0.13 bit per value. The step from Hadamard only (`rot`) to closed-form `diag` is worth 0.84 to 0.95 bit.
So the closed form already gets most of what this family of maps can give, on this proxy and this model.

Relative squared attention-output error on the unseen article, as a ratio to `diag`. Geometric mean over all 28 layers of Qwen3-1.7B.
Brackets: 95 % t interval over layers. Layers share the same two articles, so read it as spread, not as a confidence statement about new text.

| arm | numbers learned per layer | 2 bits | 3 bits | 4 bits |
|---|---|---|---|---|
| rot | 0 | 2.96 [2.23, 3.93] | 3.23 [2.35, 4.44] | 3.39 [2.55, 4.52] |
| diag (closed form) | 0 | 1 (error 0.178) | 1 (error 0.0518) | 1 (error 0.0135) |
| full (closed form, dense) | 0 | 0.915 [0.884, 0.946] | 0.930 [0.876, 0.986] | 1.056 [0.982, 1.135] |
| bal (balanced diagonal, section 4) | 0 | 0.910 [0.857, 0.966] | 0.897 [0.831, 0.968] | 0.968 [0.915, 1.024] |
| c: clip factor per head | 16 | 0.996 [0.975, 1.017] | 0.996 [0.963, 1.031] | 0.999 [0.954, 1.045] |
| d: diagonal | 2,048 | 0.887 [0.850, 0.925] | 0.850 [0.799, 0.905] | 0.892 [0.863, 0.923] |
| dcr: diagonal, clip, 448 angles per head and side | 9,232 | 0.838 [0.798, 0.880] | 0.824 [0.779, 0.871] | 0.860 [0.831, 0.891] |

Layers better than `diag`, of 28 (2 / 3 / 4 bits): full 25 / 21 / 12, bal 21 / 21 / 18, c 15 / 16 / 14, d 24 / 26 / 28, dcr 27 / 27 / 28.
KL of the attention weights, ratio to `diag`: full 0.80 / 0.84 / 0.95, d 0.81 / 0.84 / 0.89, dcr 0.82 / 0.80 / 0.84, bal 0.87 / 0.96 / 1.06.

## 2. Over-fitting
| arm | fit ratio 2 / 3 / 4 bits | test ratio 2 / 3 / 4 bits |
|---|---|---|
| d | 0.834 / 0.810 / 0.837 | 0.887 / 0.850 / 0.892 |
| dcr | 0.714 / 0.727 / 0.743 | 0.838 / 0.824 / 0.860 |
| d, fitted on 256 tokens instead of 768 | - / 0.818 / - | - / 0.892 / - |

Of the gain on the fitting articles, 21 to 34 % does not carry over for `d`, and 36 to 46 % for `dcr`.
Going from 256 to 768 tokens moved the test ratio of `d` from 0.892 to 0.850, so more articles should still help.

### Later token positions
3 bits, every third layer (10 layers), test error by query position, ratio to `diag` in the same positions (positions.py, positions.json):

| arm | 16-127 | 128-255 | 256-383 | 384-511 |
|---|---|---|---|---|
| full | 0.935 | 0.934 | 0.937 | 0.886 |
| bal | 0.811 | 0.889 | 0.853 | 0.862 |
| d | 0.792 | 0.823 | 0.819 | 0.823 |
| dcr | 0.788 | 0.848 | 0.814 | 0.810 |
| d, fitted only on positions below 128 | 0.842 | 0.900 | 0.877 | 0.886 |

The gain does not fade up to position 511. A diagonal fitted on positions below 128 keeps most of its gain later (0.88 to 0.90 against 0.84).
Positions after 511 were not tested: the available tensors end there.

## 3. Setup
- Quantizer: `mid+clip` of the harness, same bits for Keys and Values. Bytes per value are unchanged: one scale per vector as before, and the maps are fixed per model (57,344 numbers for the diagonal of Qwen3-1.7B).
- Fit on calibration0, calibration1 and one tune article (768 tokens); test on the other tune article. Even layers test on tune1, odd layers on tune0: one fold per layer, to save time.
- `diag` and `full` come from moments.npz (13 other articles). The learned arms start at that `diag`, so they use those 13 articles plus the 768 tokens.
- Loss: output error after W_O, through a fixed random projection to 256 numbers in training and exact in the scores. Query positions from 16 on. Adam, 40 steps, rate 0.02, cosine decay. Rate and steps were not tuned; I cut 60 steps to 40 for time after seeing layers 3 and 14.
- Straight-through estimator in units of the step (LSQ style), so the step carries gradient. With a plain estimator, the loss would reward making the whole diagonal larger, which changes nothing in reality.
- Time: each process had 1 thread, nice 15, and stopped itself before 10 minutes. The 3-bit run needed a second process for layers 19 to 27; the three bit widths together ran for about 27 minutes.

## 4. Balanced diagonal, an idea without gradient steps
Every stored vector has its own step, which grows with |Dx|. With g the loss gradient at x, the expected loss is
sum over l, i of A[l,i] d_l^2 / d_i^2, with A[l,i] = sum over tokens of x_l^2 g_i^2.
It is convex in log d, and its minimum balances the matrix A (equal row and column sums, Osborne's algorithm).
If A has rank one, it is exactly our closed form. `balance()` in learn_maps.py solves it; the check tests both statements.
- It takes about 1 s per layer and beats the dense `full` map at 4 bits (0.968 against 1.056); at 2 and 3 bits the two are close.
- It fails in the first layers: at 3 bits it is 14 to 28 % worse than `diag` in layers 0, 1, 2 and 5. The error on the fitting articles is worse there too (seen at 3 bits), so this is not over-fitting. A wrong noise model is my guess; I did not test it.
- End to end, g comes from labels drawn from the model, as in `sweep` of research/explore_allocation.py. `--start fisher` does this. It is the cheap way to use the second-order KL objective without a gradient through the quantizers.

## 5. What failed
- Learning only the clip factor gives nothing: 0.996 / 0.996 / 0.999. The search per token in the harness is enough.
- Adding the clip factor to the diagonal did not help on the two layers tried (3 and 14, 3 bits): 0.744 against 0.737 for `d`. I dropped that arm.
- `full` is not better than `diag` at 4 bits. It is worse in layers 20 to 27, up to 1.87 times in layer 20.
- The first version of the CPU check failed: with rotations, the KL of the tiny random model went up (0.00259 to 0.00299), because the start was already good and 8 positions per article are noise. The check now uses longer inputs, a disturbed start and a rate of 0.1. It shows that learning works, not that it helps on real models.

## 6. End-to-end script: learn_maps.py
Loss: KL(unquantized || quantized) on the top 1,024 classes plus one class for the rest. Fit on calibration + tune[:8], choose the epoch on tune[8:10], score 24 validation articles with `ex.nll` and with KL. It also scores `diag` and `full` with the untouched harness.

    P=/private/tmp/claude-501/s/395372284326/scratchpad/swarm/algo-learned; cd $P
    PY=/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/.venv/bin/python
    $PY learn_maps.py --model qwen3-1.7b --bits 3,3 --start fisher --epochs 0 --out $P/bal_qwen3-1.7b_33.pt
    $PY learn_maps.py --model qwen3-1.7b --bits 3,3 --learn d --out $P/d_qwen3-1.7b_33.pt

Checks on the CPU (`--check`, output in check.txt): quantizer equal to the harness; factored maps equal to matrix maps; gradients equal finite differences when the rounding residual and the clip choice are held fixed (the true loss is a step function, so they cannot match it directly); packed backward pass and checkpointing leave the gradients unchanged; training KL falls 0.00687 to 0.00311 (d) and 0.00268 (dcr). main_check.py runs the whole `main` with a tiny random model (main_check.txt).

Memory, computed from the configs by memory.py, not measured: 2.9 GB (Qwen3-1.7B), 5.8 (Qwen3-4B), 5.7 (Phi-4-mini), 4.5 (SmolLM3). Two things make this possible: weights are decoded again in the backward pass, and every layer is checkpointed. Plain autograd would add 11 to 25 GB.
Time: not measured on the GPU.
Parameters against data: 36,864 to 73,728 numbers for `d` and only about 1,100 scored positions, so held-out KL must decide.
Not done: export of learned clip factors or rotations to the Rust engine. A learned diagonal alone is still H times D and fits the present format.

## 7. Published work (pages read as arXiv HTML text, by keyword search, not in full)
| Paper | What it already has |
|---|---|
| OSTQuant, https://arxiv.org/abs/2501.13987 | **Learned diagonal on Query and Key after RoPE, followed by a Hadamard matrix**; learned rotation and scaling per head for Values; KL on the top classes; frozen equivalence. This is our learned `diag`. Table 4 (LLaMA-2 7B, 4-bit weights, activations and KV): adding the Query-Key scaling leaves perplexity at 5.92 and moves zero-shot accuracy from 62.35 to 62.56. |
| FlatQuant, https://arxiv.org/abs/2410.09426 | Learned transforms per head for Keys and Values, learned clip thresholds, trained block by block. Table 13: KV-only at 2 to 4 bits. |
| RoLaQ, https://arxiv.org/abs/2610.20686 | Frozen weights, learned rotation and threshold per layer, KL plus attention-output loss, straight-through estimator, 1.43M tokens. Only for multi-head latent attention. |
| SpinQuant, https://arxiv.org/abs/2405.16406 | Learned rotations for the residual stream and Values; the online matrix for Keys stays a fixed Hadamard. |
| DuQuant, https://arxiv.org/abs/2406.01721 | Rotations and permutations for weights and activations. I found no KV-cache method in the text. |
| WUSH-KV, https://arxiv.org/abs/2609.38121 | Closed-form dense map. It names an empirical-Fisher variant with loss gradients and does not evaluate it, calling the backward pass too expensive. |

LSQ itself: not opened, known from memory. I found no LSQ-type scale for KV caches besides the learned thresholds above; two searches only.

**Do not claim learned scales, learned clip factors or learned rotations as new.** Possibly new, after one search without a hit: the balanced diagonal with a step per token and Fisher gradients. Also usable: the measurement that a closed form from a few thousand tokens is within about 0.15 bit of the learned maps.

## 8. Limits
One model, two test articles, one fold per layer. The proxy scores each layer alone with exact inputs, so errors that build up over layers are not seen. Whether 0.1 bit shows up in NLL is open.

## 9. Per layer
Test error of `diag`, then ratios to it. Fit errors and attention KL are in b2.jsonl, b3.jsonl and b4.jsonl.

| layer | 2b diag | full | bal | c | d | dcr | 3b diag | full | bal | c | d | dcr | 4b diag | full | bal | c | d | dcr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0826 | 0.93 | 1.26 | 0.98 | 0.98 | 0.93 | 0.0228 | 0.93 | 1.20 | 1.01 | 1.00 | 0.96 | 0.0065 | 0.91 | 1.17 | 1.00 | 0.99 | 0.92 |
| 1 | 0.1406 | 0.90 | 1.14 | 0.97 | 1.02 | 0.98 | 0.0399 | 0.92 | 1.14 | 0.99 | 1.02 | 0.99 | 0.0120 | 0.86 | 1.11 | 0.99 | 0.95 | 0.93 |
| 2 | 0.1347 | 0.94 | 1.15 | 0.98 | 1.00 | 0.96 | 0.0381 | 0.88 | 1.14 | 0.99 | 1.01 | 0.94 | 0.0106 | 0.90 | 1.21 | 0.97 | 0.99 | 0.96 |
| 3 | 0.2320 | 0.89 | 0.85 | 1.02 | 0.79 | 0.92 | 0.0936 | 0.56 | 0.62 | 0.78 | 0.52 | 0.61 | 0.0186 | 0.85 | 0.87 | 0.84 | 0.80 | 0.77 |
| 4 | 0.2654 | 0.83 | 0.98 | 1.00 | 0.83 | 0.89 | 0.0839 | 0.81 | 1.05 | 0.97 | 0.93 | 0.85 | 0.0222 | 0.94 | 1.16 | 1.05 | 1.00 | 0.92 |
| 5 | 0.2139 | 0.92 | 1.26 | 0.99 | 0.93 | 0.94 | 0.0701 | 1.00 | 1.28 | 0.98 | 0.97 | 0.91 | 0.0209 | 0.88 | 1.32 | 1.03 | 0.88 | 0.94 |
| 6 | 0.1725 | 0.94 | 1.01 | 1.01 | 0.87 | 0.84 | 0.0489 | 1.05 | 0.97 | 1.08 | 0.92 | 0.92 | 0.0152 | 1.10 | 0.93 | 0.96 | 0.85 | 0.81 |
| 7 | 0.2267 | 0.93 | 1.07 | 0.94 | 0.91 | 0.84 | 0.0698 | 0.95 | 1.03 | 1.04 | 0.98 | 0.91 | 0.0202 | 0.92 | 1.02 | 1.03 | 0.97 | 0.86 |
| 8 | 0.1760 | 0.91 | 0.75 | 0.99 | 0.89 | 0.80 | 0.0464 | 1.13 | 0.85 | 1.20 | 0.90 | 0.84 | 0.0130 | 1.09 | 0.88 | 1.02 | 0.84 | 0.86 |
| 9 | 0.1982 | 0.96 | 0.92 | 0.87 | 0.83 | 0.76 | 0.0545 | 0.94 | 0.90 | 0.98 | 0.85 | 0.83 | 0.0145 | 1.03 | 1.04 | 0.90 | 0.94 | 0.84 |
| 10 | 0.1588 | 0.88 | 1.05 | 0.97 | 1.01 | 0.90 | 0.0478 | 0.86 | 1.11 | 0.97 | 0.98 | 0.95 | 0.0142 | 0.97 | 1.18 | 1.02 | 0.97 | 0.88 |
| 11 | 0.1887 | 0.77 | 0.82 | 1.00 | 0.86 | 0.78 | 0.0527 | 0.83 | 0.94 | 0.98 | 0.86 | 0.86 | 0.0131 | 1.04 | 0.99 | 1.03 | 1.00 | 0.95 |
| 12 | 0.1697 | 0.85 | 0.92 | 1.01 | 0.97 | 0.88 | 0.0503 | 0.90 | 0.95 | 0.97 | 0.91 | 0.92 | 0.0140 | 0.96 | 0.97 | 0.99 | 0.93 | 0.87 |
| 13 | 0.1914 | 0.87 | 0.87 | 1.07 | 0.86 | 1.03 | 0.0564 | 0.87 | 0.87 | 1.07 | 0.95 | 0.83 | 0.0158 | 0.89 | 0.85 | 0.96 | 0.91 | 0.79 |
| 14 | 0.1616 | 0.94 | 0.96 | 0.98 | 0.91 | 0.89 | 0.0485 | 0.95 | 0.99 | 1.02 | 0.90 | 0.89 | 0.0144 | 1.03 | 0.86 | 1.00 | 0.85 | 0.87 |
| 15 | 0.1695 | 1.11 | 0.92 | 1.08 | 0.91 | 0.92 | 0.0495 | 0.93 | 0.94 | 1.03 | 0.99 | 0.86 | 0.0166 | 0.81 | 0.83 | 0.88 | 0.74 | 0.71 |
| 16 | 0.2009 | 0.79 | 0.79 | 0.99 | 0.76 | 0.69 | 0.0561 | 0.86 | 0.70 | 0.91 | 0.75 | 0.69 | 0.0116 | 1.22 | 1.07 | 0.95 | 0.96 | 0.96 |
| 17 | 0.1595 | 0.90 | 0.95 | 0.99 | 1.04 | 0.85 | 0.0503 | 0.85 | 0.78 | 0.94 | 0.74 | 0.76 | 0.0125 | 1.23 | 0.93 | 0.97 | 0.83 | 0.91 |
| 18 | 0.1341 | 1.03 | 0.86 | 1.09 | 1.16 | 1.00 | 0.0416 | 0.96 | 0.84 | 1.07 | 0.84 | 0.82 | 0.0122 | 1.00 | 0.88 | 0.93 | 0.82 | 0.78 |
| 19 | 0.1809 | 0.88 | 0.89 | 1.01 | 0.85 | 0.87 | 0.0576 | 0.89 | 0.85 | 0.98 | 0.84 | 0.77 | 0.0137 | 1.07 | 0.98 | 1.06 | 0.92 | 0.92 |
| 20 | 0.1518 | 1.10 | 0.86 | 0.97 | 0.82 | 0.71 | 0.0411 | 1.08 | 0.91 | 1.07 | 0.77 | 0.72 | 0.0091 | 1.87 | 1.01 | 1.54 | 0.92 | 0.99 |
| 21 | 0.2114 | 0.81 | 0.78 | 0.91 | 0.70 | 0.70 | 0.0553 | 0.95 | 0.75 | 0.92 | 0.76 | 0.75 | 0.0132 | 1.12 | 0.85 | 0.93 | 0.86 | 0.85 |
| 22 | 0.1595 | 0.86 | 0.77 | 1.03 | 0.86 | 0.78 | 0.0473 | 0.85 | 0.80 | 0.91 | 0.75 | 0.76 | 0.0103 | 1.12 | 0.95 | 1.03 | 0.99 | 0.90 |
| 23 | 0.3102 | 0.94 | 0.72 | 0.90 | 0.80 | 0.69 | 0.0787 | 1.08 | 1.00 | 1.00 | 0.78 | 0.77 | 0.0168 | 1.50 | 0.98 | 1.11 | 0.93 | 0.87 |
| 24 | 0.2029 | 0.99 | 0.83 | 0.96 | 0.82 | 0.67 | 0.0633 | 0.83 | 0.58 | 1.06 | 0.58 | 0.57 | 0.0119 | 1.43 | 0.87 | 1.19 | 0.82 | 0.78 |
| 25 | 0.2303 | 0.84 | 0.71 | 1.08 | 0.83 | 0.68 | 0.0561 | 1.11 | 0.74 | 0.86 | 0.88 | 0.90 | 0.0158 | 1.09 | 0.65 | 0.81 | 0.77 | 0.70 |
| 26 | 0.1376 | 1.00 | 0.84 | 1.06 | 0.97 | 0.85 | 0.0415 | 1.00 | 0.67 | 1.11 | 0.77 | 0.67 | 0.0095 | 1.13 | 0.90 | 1.03 | 0.79 | 0.78 |
| 27 | 0.1710 | 0.98 | 0.85 | 1.07 | 0.80 | 0.90 | 0.0427 | 1.35 | 0.98 | 1.13 | 0.95 | 1.03 | 0.0133 | 1.16 | 0.94 | 0.93 | 0.87 | 0.88 |
