# algo-maps: linear maps before the KV quantizer

Scope: Qwen3-1.7B only, offline. Attention output error of each of the 28 layers, code `mid+clip`, same code bytes and one scale per vector for every arm.
Test articles tune0 and tune1. Weighted maps are fitted on the 3 other articles (768 tokens); `diag`, `full` on `moments.npz`.
This is a one-layer proxy, not NLL or model KL. No GPU run was made. Everything here is exploratory.

## 1. Is the proxy usable?
Against the single-tensor KL measured in ex6/ex4 (maps rot, diag, full; 2-4 bits): log-log correlation 0.875 for Keys, 0.876 for Values;
with one constant per layer the residual is 0.19 (Keys) and 0.12 (Values) in ln units (`show_base.py`).
The proxy has not been checked against measured KL for the new maps. They are fitted to minimize nearly this same error, so part of their lead may not carry over.

## 2. Results
Error divided by the error of `diag`, at 2 / 3 / 4 bits. First triple: geometric mean over layers. Second: mean weighted by the measured KL of the layer.
Columns with "layers": layers better than diag, of 28. Full tables: `table2.txt`, `table1.txt`.

| Map | Key error, geometric mean | KL-weighted | layers |
|---|---|---|---|
| full (WUSH-KV) | 0.87 / 0.90 / 1.08 | 0.87 / 0.87 / 1.03 | 26 / 21 / 12 |
| diag, softmax-weighted moments (`w1`) | 0.78 / 0.79 / 0.89 | 0.81 / 0.82 / 0.91 | 27 / 27 / 23 |
| the same, centred (`cw1`) = **wdiag** | 0.54 / 0.52 / 0.58 | 0.57 / 0.54 / 0.60 | 28 / 28 / 28 |
| wdiag, 4 channel groups with own widths (`cwg4`) = **wgroup** | 0.38 / 0.36 / 0.36 | 0.41 / 0.38 / 0.37 | 28 / 28 / 28 |
| wdiag, moments averaged over positions (`cw1s`) = **wdiagr** | 0.70 / 0.71 / 0.80 | 0.81 / 0.84 / 0.91 | 22 / 22 / 23 |
| wgroup, averaged over positions (`cwg4s`) = **wgroupr** | 0.47 / 0.45 / 0.43 | 0.52 / 0.49 / 0.45 | 27 / 28 / 28 |

Keys and Values together (KL-weighted): full 0.92 / 0.91 / 1.01; wdiag 0.73 / 0.71 / 0.74; wgroup Keys + wdiag Values 0.65 / 0.61 / 0.61.
Values alone gain only 3% (0.97 at all widths).

## 3. Maps fitted on short texts drift with position (affects the current `diag`)
Rotating q and k by a common offset leaves exact attention unchanged, so it tests a map at later positions.
Key error relative to `diag` at offset 0, geometric mean, 2 / 3 / 4 bits:

| Map | offset 8192 | offset 32768 |
|---|---|---|
| diag | 3.1 / 3.4 / 3.5 | 8.4 / 12.9 / 17.0 |
| full | 2.6 / 3.1 / 3.5 | 7.0 / 10.0 / 13.1 |
| wdiag | 2.1 / 2.3 / 2.5 | 6.8 / 9.9 / 11.5 |
| wgroup | 1.6 / 1.4 / 1.3 | 5.1 / 5.5 / 5.0 |
| wdiagr | 0.87 / 0.87 / 0.97 | 1.65 / 1.64 / 1.76 |
| wgroupr | 0.49 / 0.48 / 0.45 | 0.76 / 0.67 / 0.60 |

For scale, `rot` at offset 0 is 3.8 / 4.2 / 4.5 (`base.json`). So `diag` fitted on short texts would lose its lead over `rot` somewhere past 8k positions.
Offsets below 8192 were not tested. `research/run_stage8_retrieval.py:35,50` uses `diag` maps at 2048 and 4096 tokens, so its result may include some of this drift. The test shifts short texts; it is not a real long context.

## 4. The maps
Score error weight a_ij = p_ij^2 |W(v_j - o_i)|^2. Key moments weighted by w_j = sum_i a_ij q_i'P^-1 q_i, Query moments by w_i = sum_j a_ij k_j'P k_j,
P = plain diag of the article (one step; with the plain mean, 12 steps give 0.58 / 0.60 / 0.68 and one step 0.59 / 0.61 / 0.69, so one is enough).
Key mean (weighted) is subtracted before the map; q.mean is equal for all tokens and cancels in the softmax, so nothing is stored or added when reading. For Values the mean is a constant of the output.
wgroup: channels sorted by Key moment x Query moment, 4 groups of 32, Hadamard of 32 in each, unit variance per group, one scale per token, integer widths with mean b (for example 5,3,2,2 at 3 bits).

Cost per vector, d = 128: diag 128 multiplications + 896 additions. wdiag: 128 subtractions more, on write only. wgroup: 640 additions instead of 896, a fixed permutation, and 4 integer dot products of different widths per token (kernel not written, speed unknown). full: 16384 multiply-adds.
Bytes per token: identical to diag (same code bits, one scale). Static per head: mean 128 values; wgroup also an order and 4 widths.

## 5. What did not work (Keys, geometric mean, 2 / 3 / 4 bits, diag = 1)
- 2x2 blocks on rotary pairs: 1.05 / 0.95 / 1.00. The formula promised only 0.04 bit (`theory.txt`).
- Diagonal plus low rank from plain moments: rank 1 0.93 / 0.90 / 1.02, rank 4 0.90 / 0.93 / 1.08, rank 8 0.89 / 0.94 / 1.07. This stands in for the Householder idea; reflections as such were not run.
- With softmax-weighted moments: rank 4 0.70 / 0.71 / 0.80, dense 0.69 / 0.68 / 0.81, dense averaged with plain dense (geometric mean) 0.66 / 0.67 / 0.77. All worse than wdiag; none was tested with centring.
- DCT for Hadamard: 0.94 / 1.01 / 1.11. Best of 8 sign patterns per head: 0.91 / 0.86 / 0.96, cheap but small; not combined with wdiag.
- Centring without weighting: 0.83 / 0.85 / 0.90. Channel groups without weighting or centring (4 groups): 0.93 / 0.92 / 0.81.
- Centring Values with the plain mean: 1.52 / 1.57 / 1.60, harmful. The attention-weighted mean is needed.
- Pair-tied diag (position-proof by construction): 1.74 / 1.80 / 1.98.
- 2 or 8 groups instead of 4: 0.38 / 0.40 / 0.40 and 0.39 / 0.37 / 0.35, about the same. Width 0 allowed: no gain.
- KL weight p(1-p) instead of the output weight: 0.52 / 0.52 / 0.57, equal within what this test can tell.
- Few tokens: plain diag from 3 articles against `moments.npz` 0.99 / 0.99 / 1.02, so no fit/test gap for diag.
- Not done: Fisher information of the model output (needs a backward pass), maps trained by gradient through the clipped quantizer.

The high-resolution formula predicts 0.27 bit for full over diag on Keys; the real error shows none at 4 bits. Weighting the moments by the attention is what matters more than the shape of the map.

## 6. Already published (what I read)
- Attention-aware Hessian for the dense map: WUSH-A, Appendix C of https://arxiv.org/html/2609.38121 (HTML). It weights the Query side, the Key moments stay plain; "modest gain".
- Static Key mean that cancels in the softmax, and calibration averaged over rotary shifts: FlagRot, https://arxiv.org/html/2611.03992 (HTML and PDF text, "RoPE-Shifted Calibration"). Centring also in https://arxiv.org/html/2611.30027 (HTML, first part).
- Bits per channel or block from query and key statistics: Block-GTQ https://arxiv.org/html/2606.24033v2 (first part), AATC https://arxiv.org/html/2608.14191 (first part). Kitty 2511.18643, MixKVQ 2512.19206 and ChanMix: search snippets only.
- Query covariance rotation, softmax-weighted Value covariance: OSCAR https://arxiv.org/html/2605.17757v1 (first part).
- Not found in my searches: the diagonal closed form with both moments softmax-weighted, and its combination with groups of different widths under one scale. The searches were few; this is not proof of novelty. Every ingredient has a close precedent.

These pages were read through a summarizing fetch tool, not line by line, except the FlagRot passages.

## 7. Files
- `maps.patch`: against explore_v8.py (`patch -p1`). Kinds wdiag, wdiagr, wgroup, wgroupr. Needs `S.weighted = True` while statistics are collected (main() sets it). `export` to Rust does not support them.
- `explore_kv_transforms.py`: the patched file. `score_maps.py`: queues KL scoring through research/explore_allocation.py without changing the repo.
- `check_patch.py [layer]`: real tensors, CPU; passed on layers 14 and 24. `check_e2e.py`: tiny random Qwen3 and SmolLM3 models through all_maps and score; passed.
- Not run on MPS. Device tensors are float32 by construction (asserted for the maps). Phi-4-mini was not checked; its rotary frequencies change with length, which the averaging ignores.
