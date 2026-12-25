# wild-3: a different idea that could win 0.5 bit
Data: real tensors of Qwen3-1.7B, exact input for every layer, no NLL or KL. Error = layer output error x 1000, geometric mean over 28 layers, rows 256..511 of the scored article. Fit on the other three texts (765 tokens). Token 0 exact.

## 1. Survivor: one small latent per token, shared by all layers (`latR`)
Each cached token stores R numbers z once for the WHOLE model. Head h of layer l predicts its Value as m + B z and stores only the trellis code of the rest.
Reader: sum_j p_j v_j = sum_j p_j rest_j + B (sum_j p_j z_j) + m. No Value is rebuilt; B is applied once per query head and step.
Encoder: z = B'(v - m) over all layers (principal components of all Values of a token, each layer scaled to equal energy in the W_O metric), quantized, then closed loop.
Keys: only the mean before RoPE is removed (published, CarrierKV 2611.26857), then `tcqw`. A Key latent works too but cannot be read cheaply, because RoPE turns every token differently.
Why it can win: the Values of 28 layers are views of one residual stream, so 28,672 numbers per token share a few hundred strong directions. A code per layer pays for them 28 times.

`tcqw` = my own control; it repeats the table of the brief (57.14 / 12.52). M0 = mean Key removed, no latent. V{R}q{b} = latent of R numbers, b bits each (8 if not stated).

| arm | K+V 2b tune1 / tune0 | K+V 3b tune1 / tune0 | K 2b tune1 / tune0 | K 3b tune1 / tune0 | V 2b tune1 / tune0 | V 3b tune1 / tune0 |
|---|---|---|---|---|---|---|
| tcqw | 57.14 / 56.55 | 12.52 / 12.30 | 24.53 / 24.57 | 5.07 / 5.09 | 29.84 / 28.92 | 7.09 / 6.82 |
| M0 | 41.26 / 41.19 | 9.59 / 9.35 | 11.34 / 11.86 | 2.47 / 2.49 | 28.25 / 27.54 | 6.84 / 6.62 |
| V64 | 34.02 / 34.98 | 7.95 / 7.98 | 11.34 / 11.86 | 2.47 / 2.49 | 21.30 / 21.63 | 5.22 / 5.25 |
| V128 | 31.80 / 33.01 | 7.42 / 7.52 | 11.34 / 11.86 | 2.47 / 2.49 | 19.16 / 19.71 | 4.69 / 4.79 |
| V256q4 | 29.87 / 31.14 | 6.96 / 7.09 | 11.34 / 11.86 | 2.47 / 2.49 | 17.26 / 17.93 | 4.23 / 4.38 |
| V512q4 | 28.11 / 29.46 | 6.52 / 6.67 | 11.34 / 11.86 | 2.47 / 2.49 | 15.50 / 16.22 | 3.81 / 3.95 |

Ratio to `tcqw`, K+V, with the bytes of z charged (factor 4^extra bits), layers improved, and the gain in bits per value:

| arm | 2 bits tune1 | 2 bits tune0 | 3 bits tune1 | 3 bits tune0 | against M0 (2b tune1 / tune0, 3b) |
|---|---|---|---|---|---|
| M0 | 0.722 (28/28), 0.23 bit | 0.728 (28/28), 0.23 bit | 0.765 (28/28), 0.19 bit | 0.760 (28/28), 0.20 bit | 1.000 / 1.000, 1.000 / 1.000 |
| V64 | 0.603 (28/28), 0.37 bit | 0.626 (28/28), 0.34 bit | 0.642 (28/28), 0.32 bit | 0.657 (28/28), 0.30 bit | 0.835 / 0.860, 0.839 / 0.864 |
| V128 | 0.571 (28/28), 0.40 bit | 0.598 (28/28), 0.37 bit | 0.608 (28/28), 0.36 bit | 0.627 (28/28), 0.34 bit | 0.790 / 0.821, 0.794 / 0.825 |
| V256q4 | 0.536 (28/28), 0.45 bit | 0.564 (28/28), 0.41 bit | 0.569 (28/28), 0.41 bit | 0.591 (28/28), 0.38 bit | 0.742 / 0.775, 0.744 / 0.778 |
| V512q4 | 0.517 (28/28), 0.48 bit | 0.547 (28/28), 0.43 bit | 0.547 (28/28), 0.43 bit | 0.569 (28/28), 0.41 bit | 0.716 / 0.751, 0.715 / 0.749 |

Bytes of z: R x bits / 57,344 values = 0.009 (R 64, 8 bits), 0.018 (R 128, 8 bits), 0.018 (R 256, 4 bits), 0.036 (R 512, 4 bits) bit per value. They are not in the first table, but in the ratios of the second; at 2 x 6.02 dB per bit they cost a factor 1.012 / 1.025 / 1.025 / 1.051.

### More calibration text should help (4 layers, main fold, Values only, 2 bits, R 128)
254 / 510 / 765 fitting tokens: 0.830 / 0.804 / 0.743 of `tcqw`. Still falling at 765, so the numbers above are limited by data. Not extrapolated.
Key latent as well (`L64`, 4 layers): Keys only 0.233 (mean alone 0.407); K+V 0.600 against 0.662 for the Value latent with the same R, basis fitted on both.

### Costs (counted, not timed)
| | R 64 | R 256 | R 512 |
|---|---|---|---|
| extra bytes per token, whole model (cache at 2 bits: 16.1 kB) | 64 | 128 | 256 |
| extra bytes READ per layer and token (cache: 576) | +11% | +22% | +44% |
| extra multiplications per query head and token (score + sum: 256) | +25% | +100% | +200% |
| table B + means, FP16 | 3.7 MB | 14.7 MB | 29 MB |
Mean Key before RoPE: a further +128 multiplications per score, no bytes (`algo-redundancy`).
Write: a token can only be coded when its forward pass is over, because z needs all layers. Prefill in blocks of 512 keeps 59 MB of exact cache for the block.

## 2. All candidates
| # | Idea | Bytes, read cost, why it could win | Killing number | Closest work |
|---|---|---|---|---|
| 1 | Keys only, Values predicted from Keys | halves the cache; commutes with the sum | held out, bits of variance removed: own head 0.22, all heads of the layer 0.41. 74% of the Value energy is left; a 2-bit code leaves about 8% | LowRAM 2611.07025, AQUA-KV 2501.19392 (search summary) |
| 2 | Regenerate early layers from token ids | layer 0 is a function of the id | saves 1/28 = 3.6%; W_K, W_V cost 4.2 M multiplications per cached token against 4,096 for the read. Linear prediction of all layers from the embedding: 0.05 bit (V), 0.13 (K) | not found |
| 3 | Quantize the layer input once, re-project | one tensor instead of two | here 2,048 numbers = 1,024 + 1,024: nothing saved, read x 1,000 | XQuant 2508.10395 |
| 4 | Codes shared between heads | heads are linear views of one input | other heads of the layer remove 0.99 bit (K), 0.59 (V), but every head would need the sums of 7 others. Led to #11 | 2603.13314 (search summary) |
| 5 | Score sketches instead of Keys | fewer dimensions | random 64 of 128: -19 dB at 4 bits (`algo-crossfield` #20) | - |
| 6 | Linear denoiser after the read, folded into W_O | 0 bytes, 0 cost; output is low rank, noise is not | 4 layers, fitted on other texts: x1.21 per head, x1.04 full (2 bits), x1.32 / x1.12 (3 bits): worse. Fitted in hindsight on the scored text: 0.67 / 0.76, one common factor 0.91 / 0.98. So it learns the errors of THESE codes and would need a matrix per text | KVLinC 2510.05373 (HTML, summarizing fetch), PatchKV 2609.39329 (search summary) |
| 6b | Query-side regression, attention-weighted | 0 bytes | 0.993 / 1.000 on Keys; `tcqw` has no linear bias left | - |
| 7 | A few exact layers correct the logits | errors add up over layers | one exact layer costs (16 - 2.25)/28 = 0.49 bit per value and removes about 1/28 of the error | - |
| 8 | Speculative reads, verification | cheap reads | the exact cache must exist somewhere: not equal bytes | QuantSpec (from memory) |
| 9 | Codebook from the text itself | repeated content | reference token: 2.2 dB on V minus 0.4 dB index = 0.3 bit (`algo-crossfield` #23) | AnchorKV, PatternKV |
| 10 | Maps that follow the text | statistics drift | refit every block 0.87-0.93 with plain codes (`algo-online`); with `tcqw` even the optimal map gives 55.8 against 57.1 | - |
| 11 | **Latent shared by all layers + trellis rest** | section 1 | survives | below |
| 12 | Encoder weight that looks at the logits, not at the layer output | 0 bytes, reader unchanged | AM/GM of the Value weight: 0.28 dB for the layer output, 1.56 dB [1.34, 1.93] for the direct path to the output head (`fisher.py`): at most about 0.2 bit per Value more, before the paths through later layers. Cannot be tested offline: needs gradients | diagonal Fisher weights: CQ 2405.03917, 2610.03027 (search summary) |

## 3. Literature on the survivor
- xKV 2503.18893 (HTML, first 100k characters, summarizing fetch): shared token basis per window of 4 layers by SVD of the prompt, low rank only, no quantized rest described; rows are rebuilt before use.
- DepthWeave-KV 2607.06523 (abstract by fetch, details from a search summary): low-rank bases shared across neighbouring layers plus token-adaptive residuals in 4-bit groups. **Closest.** I could not read the method section.
- KVTC 2511.01815 (same way): PCA over all layers and heads, fitted offline; storage only, decompressed before attention.
- 2612.15818 (cross-layer, "Healing") could not be read. Multi-head latent attention uses the same "decode after the sum" step inside one layer, trained (from memory).
- Not found in five searches: a calibrated latent shared by ALL layers whose Value part is decoded after the attention sum, with a full-rank low-bit rest. Known parts; claim only the combination.

## 4. The limit it runs into
The Keys are no longer the problem: after mean removal their error is 11.3 of 41.3. The Values carry the rest, their W_O weight is flat, so a better search has nothing to use, and the trellis is within 1.8 dB of the Gaussian bound (`algo-codes`). Only information shared between tensors is left, and that is what z takes.

Verdict on the 0.5 bit asked for: not reached on Keys and Values together once z is paid for (see the second table); mean removal, which is published, is about half of the gain.

## 5. Files
`t3.py` (yardstick, arms `M0` = mean only, `V{R}[q bits][n tokens]`, `L{R}`), `t3c_main.json`, `t3c_swap.json`, `t1.py` (explained variance), `t2.py`, `t2b.py` (denoiser), `fisher.py`, `latent_arm.py` (GPU arms), `selfcheck.log`.
`emb.py` reads about 1,000 rows of the embedding from the GGUF file by memory map (about 1.6 MB); no model was loaded.
