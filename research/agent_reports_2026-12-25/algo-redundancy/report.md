# algo-redundancy: redundancy left in the KV cache after conditioning, and what a simple codec can use

Data: real tensors of Qwen3-1.7B, all 28 layers x articles tune0 and tune1 (512 tokens each) = 56 cells. Each article is tested with predictors fitted on the other
tune article plus calibration0/1 (766 tokens). Baseline maps: `moments.npz`. Code: harness `mid+clip`, one FP16 scale per vector (0.125 bit per value) in every arm.
**Everything is a proxy**: one model, short texts, exact input for every layer, no NLL and no end-to-end KL. Nothing ran on the GPU.
Units: "bit" = bits per stored value that plain `diag` would need more to reach the same error, side information already subtracted
(`diag` measured at 2..7 bits in the same cell, log error interpolated). "Ratio" = geometric mean over the 56 cells.

## 1. Answer
1. **Removing the mean Key before the rotary embedding (RoPE) is the one simple step that pays.** With the first token at 8 bits, at equal bytes, it is worth
   +0.51 bit on the attention output error with Keys and Values at 3 bits (+0.44 at 2, +0.50 at 4), +0.96 bit on the Keys alone. Better than `diag` in all 28 layers. Values gain 0.04 bit.
2. **It adds to shaped rounding.** On top of shaped Keys + first token at 8 bits: attention KL x0.47 / 0.48 / 0.48 and output error x0.74 / 0.78 / 0.79 at 2 / 3 / 4 bits, all 56 cells better.
3. **It is published**: CarrierKV (arXiv 2611.26857) does this before RoPE, FlagRot (2611.03992) after RoPE. Use it as a component with a citation, not as a contribution.
4. **Without the protected first token no simple predictor beat `diag` on average** (`run1`): the mean before RoPE gives -0.06 bit at 3 bits, because token 0 is an outlier and moves away from the mean.
5. The largest redundancy is between layers (+1.0 bit in total, +0.5 beyond the mean), but it needs a dense map per layer. That is a storage codec, not something to compute attention on.

## 2. What to add on the GPU, bytes and run time
Ratios to `diag` + first token at 8 bits, Values `diag` at the same bits (`run4.json`, `sum4.py`); number of better cells is 56 of 56 unless given:

| arm | KL 2b | KL 3b | KL 4b | output err 2b | 3b | 4b |
|---|---|---|---|---|---|---|
| shaped Keys | 0.42 | 0.45 | 0.46 | 0.62 | 0.65 | 0.69 |
| mean before RoPE | 0.37 | 0.41 | 0.42 | 0.56 | 0.62 | 0.65 |
| mean before RoPE + shaped | **0.20** | **0.22** | **0.22** | **0.45** | **0.51** | **0.54** |
| mean after RoPE + shaped | 0.30 | 0.31 | 0.31 | 0.55 | 0.58 | 0.61 |
| step "mean before RoPE" on top of shaped | 0.47 | 0.48 | 0.48 | 0.74 | 0.78 | 0.79 |
| step "mean after RoPE" on top of shaped | 0.71 | 0.68 | 0.67 | 0.89 (54) | 0.89 (55) | 0.88 |

The output error moves less than the KL because the Values are now most of the error. So the best uniform split should move bits to the Values: the script includes 2,3 and 3,4.
These ratios are per layer with exact inputs. They must not be multiplied with the end-to-end 0.48-0.67 seen on the GPU.

**Bytes.** Per token: none. Per model: 28 x 8 x 128 values, 57 kB in FP16. First token at 8 bits: (8 - b) / T bits per value, 0.0098 at b = 3 and T = 512; it goes to 0 with length.

**Run time (counted, not timed), per layer:**
- Write: rotate the mean to position j and subtract, about 256 multiplications per KV head, 2,000 per layer and token. Shaped rounding costs about 144,000 (algo-correction).
- Read, before RoPE: the part q . (R_j c) is a sum over 64 rotary pairs of a_f cos(j t_f) - b_f sin(j t_f), with a, b computed once per Query head. That is 128 multiply-adds per
  Query head and cached Key, as many as the score itself. For Keys plus Values it is +50% arithmetic per cached token (2,048 on 4,096) and **no extra cache bytes read**; the cos/sin table is shared by all heads and layers.
- Only the 16 strongest rotary pairs per head: +12.5% arithmetic, and 0.45 of the 0.51 bit remain (KL: 0.75 of 0.90). 8 pairs: 0.36. 4 pairs: 0.27 (`run3`, 3 bits).
- Read, after RoPE: nothing. The softmax does not see a constant added to all scores of a Query. It gives 0.34 of the 0.51 bit here. CarrierKV reports that this version gets worse with cache length
  (Qwen3-4B: loss 0.48 to 0.85 over the 32K cache), and 512 tokens cannot show that.

## 3. Explained variance on held-out tokens, as bits: 0.5 log2(variance ratio in the refitted conditioned metric)
Mean over layers, token 0 left out (`explain.py`, `show.py explain.json` prints all layers). These numbers contain no quantization noise; side information is subtracted only in section 4.

| predictor | Keys | Values | remark |
|---|---|---|---|
| mean per head, after / before RoPE | 0.33 / 0.39 | 0.02 / 0.02 | understated for Keys before RoPE: scales tied within rotary pairs here, not in section 4 |
| 4 / 16 / 64 centroids per head | 0.53 / 0.60 / 0.65 | 0.08 / 0.10 / 0.13 | index: 0.016 / 0.031 / 0.047 bit per value |
| mean + previous token, one factor per channel | 0.61 | 0.12 | dense 128 x 128 map per head: 0.63 / 0.08, no better |
| mean + anchor every 16 / 64 tokens | 0.45 / 0.41 | 0.03 / 0.02 | |
| mean + last occurrence of the same token id | 0.57 | 0.16 | 51% of the tokens had one |
| token id, oracle (unbiased within-id variance, repeated tokens) | 0.99 | 0.62 | limit of any static table per token id; layer 0 left out |
| previous layer, linear map from all K and V, 766 fitting tokens | 1.13 | 0.40 | 255 fitting tokens: 0.88 / 0.24, so still limited by data |

- Undoing RoPE matters: without it a neighbour or an anchor is rotated away. But the channel scales must be applied after RoPE: scales tied within rotary pairs lose 0.47 bit on the Keys.
- **Layer 0 is a function of the token id alone** (it must be: no attention before it). Measured variance between equal ids: Values 0, Keys before RoPE 1.4e-7 of the total. One entry per distinct id
  would save about half of layer 0 at 512 tokens, 1.8% of the cache.
- A static table for a deeper layer: 151,936 ids x 2,048 values at 3 bits = 117 MB per layer. The cache itself needs 800 bytes per token and layer. Never pays.

## 4. Closed loop at equal bytes
Prediction uses stored (quantized) data only. First token at 8 bits. Gain in bits against `diag`, mean over layers [min, max], 3 bits; 2 and 4 bits agree within 0.1 except where stated (`run2`, `run3`, `sum1.py`).

| codec | output error, K+V | Keys only | Values only | layers better |
|---|---|---|---|---|
| first token at 8 bits only | +0.13 [-0.01, 0.34] (2 bits: -0.07) | +0.24 | +0.02 | 24 |
| `full` (dense map, WUSH-KV form) | +0.21 [0.05, 0.39] (2 bits: -0.04) | +0.37 | +0.05 | 28 |
| mean after RoPE | +0.34 [0.11, 0.58] | +0.56 | +0.04 | 28 |
| **mean before RoPE** | **+0.51 [0.18, 0.78]** | +0.96 | +0.04 | 28 |
| mean before RoPE, dense map on the residual | +0.51 [0.15, 0.77] | +1.04 | -0.01 | 28 |
| 16 centroids | +0.61 [0.24, 0.88] | +1.15 | +0.08 | 28 |
| mean + previous token | +0.67 [0.18, 0.89] | +1.17 | +0.15 | 28 |
| mean + last same token id | +0.66 [0.48, 0.88] | +1.10 | +0.18 | 28 |
| mean + anchors every 16 / 64 at 8 bits | +0.29 / +0.46 | +0.75 / +0.91 | -0.20 / -0.02 | 27 / 28 |
| 32 strong directions at b+3, 96 at b-1, two scales | +0.11 [-0.39, 0.38] | +0.70 | -0.47 | 22 |
| the same after removing the mean | +0.09 | +0.93 | -0.58 | 21 |
| previous layer, linear map | +1.00 [0.18, 1.41] | +1.72 | +0.39 | 28 |

- Anchors at 8 bits cost more than they return: worse than the mean alone. Low rank plus residual gives nothing beyond the mean and hurts the Values.
- Previous token and same token id add about 0.15 bit to the mean. The price: a Key can only be decoded after its predecessor, so no random access and no eviction. Not worth it.
- Subtracting the mean Value gives 0.04 bit; not worth the code.

**Error build-up.** Prediction from stored vectors does not accumulate rounding error by itself: the previous-token chain runs over 511 tokens and stays ahead of the mean.
The cross-layer map is fragile: fitted on unquantized inputs it amplified the noise and lost 6.9 to 11 bits on average (`run2`, arm xlayer). Fitted on quantized inputs it is stable through all 28 layers (`run3`; layers 20-26: +1.03 to +1.41).

**Cost of the cross-layer map.** 2,048 x 2,048 per layer, 226 MB in FP16 for 27 layers. It saves 0.49 bit x 57,344 values = 3.5 kB per token beyond the mean, so it pays back after about 65,000 tokens. Reading needs
4.2 million multiply-adds per cached token and layer against 4,096 for attention. Only for storage or transfer, where XQuant-CL, KVTC, xKV and AlignPred already are.

Per layer, output error K+V, 3 bits:

| layer | first token | mean after RoPE | mean before RoPE | + previous token | + token id | previous layer |
|---|---|---|---|---|---|---|
| 0 | -0.00 | +0.11 | +0.18 | +0.18 | +0.57 | +0.18 |
| 1 | -0.00 | +0.23 | +0.41 | +0.42 | +0.71 | +0.83 |
| 2 | -0.01 | +0.17 | +0.36 | +0.39 | +0.58 | +0.89 |
| 3 | +0.30 | +0.55 | +0.78 | +0.81 | +0.88 | +1.16 |
| 4 | +0.16 | +0.39 | +0.65 | +0.68 | +0.81 | +1.05 |
| 5 | +0.09 | +0.31 | +0.70 | +0.75 | +0.88 | +1.14 |
| 6 | -0.01 | +0.32 | +0.47 | +0.65 | +0.59 | +0.92 |
| 7 | +0.11 | +0.33 | +0.66 | +0.77 | +0.81 | +1.03 |
| 8 | +0.15 | +0.34 | +0.46 | +0.63 | +0.57 | +0.82 |
| 9 | +0.07 | +0.28 | +0.43 | +0.58 | +0.54 | +0.68 |
| 10 | +0.06 | +0.27 | +0.52 | +0.67 | +0.64 | +0.96 |
| 11 | +0.05 | +0.28 | +0.37 | +0.52 | +0.48 | +0.58 |
| 12 | +0.09 | +0.31 | +0.45 | +0.66 | +0.53 | +1.10 |
| 13 | +0.09 | +0.35 | +0.49 | +0.72 | +0.56 | +1.19 |
| 14 | +0.09 | +0.15 | +0.40 | +0.60 | +0.48 | +1.10 |
| 15 | +0.11 | +0.34 | +0.63 | +0.86 | +0.73 | +1.20 |
| 16 | +0.20 | +0.43 | +0.52 | +0.81 | +0.58 | +1.07 |
| 17 | +0.18 | +0.43 | +0.55 | +0.87 | +0.64 | +1.16 |
| 18 | +0.15 | +0.43 | +0.63 | +0.89 | +0.73 | +1.17 |
| 19 | +0.15 | +0.31 | +0.54 | +0.69 | +0.66 | +1.06 |
| 20 | +0.20 | +0.32 | +0.51 | +0.76 | +0.63 | +1.03 |
| 21 | +0.17 | +0.33 | +0.43 | +0.57 | +0.56 | +1.11 |
| 22 | +0.20 | +0.37 | +0.48 | +0.65 | +0.64 | +1.08 |
| 23 | +0.19 | +0.39 | +0.58 | +0.72 | +0.72 | +1.10 |
| 24 | +0.34 | +0.55 | +0.65 | +0.79 | +0.78 | +1.31 |
| 25 | +0.23 | +0.58 | +0.65 | +0.82 | +0.81 | +1.41 |
| 26 | +0.26 | +0.42 | +0.50 | +0.63 | +0.65 | +1.33 |
| 27 | +0.08 | +0.15 | +0.40 | +0.56 | +0.57 | +0.46 |

## 5. Patch
`explore_redundancy.patch` adds one new file, `research/explore_redundancy.py`. It changes no existing file; it imports `explore_allocation.py` and uses its `score` (KL from the unquantized cache, NLL next to it).

    git apply explore_redundancy.patch
    .venv/bin/python research/explore_redundancy.py check
    .venv/bin/python research/explore_redundancy.py run --model qwen3-1.7b --out DIR --articles 12

Arms: `diag`, `diag+1`, `mean+1`, `shape+1`, `mean+shape+1`, `meanfull+1` (`+1` = first token at 8 bits) x Key,Value bits 2,2 3,2 2,3 3,3 4,3 3,4 4,4. 42 arms per article.
Differences from section 4: the first token's Value also uses the `diag` map (same as there), Values are never centred, mean and maps come from all calibration + tune articles.
Checked on the CPU (`check`, tiny random Qwen3, SmolLM3, Phi-3 class models): RoPE is undone exactly, also for layers without RoPE (SmolLM3) and partial RoPE (Phi); 16 bits change nothing; a planted mean is removed;
shaped rounding never raises the weighted error and stays on the 2^b levels. Its shaped rounding matches the offline codec on layer 12 (weighted error relative to nearest rounding 0.375 / 0.470 / 0.516).
Not checked: it never ran on MPS or with a real model. It uses no float64 and no operation I know to be missing on MPS. The calibration makes two passes over the articles.
If your GPU maps are averaged over token positions, note that `ex.fit` here uses the averaging of `explore_kv_transforms.py` as it is in the repo.

## 6. Published work
"Summary" = I read a machine summary of the arXiv HTML page, not the text itself. Table numbers are as reported there; check them before citing.

| paper | what it covers here | read |
|---|---|---|
| CarrierKV https://arxiv.org/abs/2611.26857 | **mean Key per head before RoPE**, taken from the prompt, removed, rest rotated by RoPE then Hadamard; its score part regenerated from position. Table II, 32K, Qwen3-4B, PPL increase: 0.917 plain, 0.688 static mean, 0.204 before RoPE. Llama-3.2-3B: 0.667 / 0.831 / 0.564, so the gain depends on the model. No Query statistics | summary |
| FlagRot https://arxiv.org/abs/2611.03992 | mean Key per head after RoPE, softmax invariance, plus a choice of rotation per piece. Table 13 | summary |
| Local Affine Quantization https://arxiv.org/abs/2612.03029 | constant Key offsets, positional tracking of the bias | summary |
| TaDA https://arxiv.org/abs/2506.04642 | mean-centring along the head dimension | search result only |
| KVTC https://arxiv.org/abs/2511.01815 | RoPE removed, mean removed, PCA over layers and heads, bits by dynamic program, DEFLATE; first 4 and last 128 tokens not compressed | summary |
| AATC https://arxiv.org/abs/2608.14191 | transform coding with Query weights and reverse water-filling (covers "low rank + residual") | summary |
| CacheGen https://arxiv.org/abs/2310.07240 | anchor token per group of ten at 8 bits, deltas, arithmetic coding; delta variance 2.4-2.9 times lower | text of the PDF, passages |
| DeltaKV / ResidualKV https://arxiv.org/abs/2602.08005 | residuals to retrieved reference tokens before RoPE | summary |
| AnchorKV https://arxiv.org/abs/2608.02901 | anchor index + one coefficient, 2-bit Hadamard residuals for some tokens, Keys before RoPE | text of the PDF, passages |
| XQuant-CL https://arxiv.org/abs/2508.10395 | delta between layers of the layer input, from the reconstructed predecessor | summary |
| AlignPred https://arxiv.org/abs/2610.17970 | prediction from neighbour tokens and from other heads or layers after alignment, error-bounded, entropy coded | summary of the abstract |
| xKV https://arxiv.org/abs/2503.18893, MiniCache https://arxiv.org/abs/2405.14366 | shared singular vectors over layers; merged directions of neighbouring layers | summary |
| KVSharer https://arxiv.org/abs/2410.18517, Palu https://arxiv.org/abs/2407.21118 | sharing between dissimilar layers; low-rank projection + quantization | search result only |

Not found in the pages above: the mean before RoPE combined with a Query-weighted diagonal map or with shaped rounding. I did not search for that combination in particular, so this is not a novelty claim.

## 7. Limits
- One model. CarrierKV's numbers suggest that the gain differs a lot between models. 512 tokens only.
- The first-token effect may depend on the text starting at position 0 without a system prompt.
- Codecs were compared on the same two articles that were used to pick them; the gains are large and hold in every cell, but the ranking of codecs within 0.1 bit is not settled.
- Arms with a chain (previous token, token id) were not tested with evicted tokens.
