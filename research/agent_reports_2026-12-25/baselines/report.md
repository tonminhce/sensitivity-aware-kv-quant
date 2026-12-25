# Published KV quantizers against our arms

Read by me: arXiv HTML of every paper below (2026-12-25) and, where a repository is named, its source on GitHub.
Text copies of all pages: `pages/`. Venue lines are the arXiv "Comments" field, nothing else.

## 1. What each method does

| | Granularity | Codes and scale | Unquantized part | Metadata | Calibration |
|---|---|---|---|---|---|
| **TurboQuant** 2504.19874 (v1) | vector per token (d = 128 in its KV example, so per head) | random rotation from QR of a Gaussian matrix, unit norm, Lloyd-Max centroids of the Beta density (eq. 4, alg. 1); alg. 2: b-1 bits plus 1-bit QJL sketch of the residual | none, "even during the streaming generation" (4.3) | norm "in floating-point precision", width not stated; second norm in alg. 2 | none for the codes. "Outlier channels" in 4.3: selection rule not given |
| **KIVI** 2402.02750, ICML 2024; code jy-yuan/KIVI | Keys per channel over G = 32 tokens; Values per token over 32 channels (`quant/new_pack.py`) | asymmetric min-max, float offset | newest tokens: Keys leave in blocks of R, Values one by one after R tokens; R = 128 (4.1); `example.py` uses 32, and Tables 5 and 6 vary it; prefill attention is exact | FP16 scale + offset per 32 values = +1 bit | none |
| **KVQuant** 2401.18079, NeurIPS 2024; code SqueezeAILab/KVQuant | Keys per channel **before RoPE**, one static range for the whole sequence; Values per token over all heads | Fisher-weighted k-means signposts per layer, asymmetric range | 1% outliers per vector (value + index, 32 bits each), first token | 4.32 to 4.35 bits for "4-bit-1%" (Table 18) | 16 x 2K tokens of WikiText-2 train, gradients for the Fisher weights |
| **QuaRot (KV part)** 2404.00456; code spcl/QuaRot | per token and head, group 128, after RoPE | plain Walsh-Hadamard, asymmetric, integer zero-point, clipping ratio 0.95 (section 5) | none | scale + zero-point per 128 (storage not stated) | none |
| **RotateKV** 2501.16383; code ZunhaiSu/RotateKV | per token, group 128 | Keys **before RoPE**: Hadamard over 4 heads (512), channels sorted by calibration mean; Values: Hadamard per head; asymmetric, integer zero-point; range x 0.8 at 2 bits (`utils.py`) | 20 largest entries of the layer input, their tokens stay FP16 (`modeling_llama_RotateKV.py`) | FP8 scale, INT8 zero (5.1.2); 2.25 bits average at 2 bits (Table 5) | WikiText-2 |
| **QServe SmoothAttention** 2405.04532; code mit-han-lab/deepcompressor | per token and head (group 128) | Key channels divided by max abs K to the power 0.5, equal for the two channels of a RoPE pair (eq. 8, 9); UINT4 with zero-point; Values unchanged | none | FP16 scale + zero-point per head | 128 x 1024 tokens (`__default__.yaml`: pileval). `qoq-gchn.yaml` searches the exponent on a grid |
| **RateQuant** 2605.06675 (v2, 26 Jun 2026) | allocation per KV head on top of a base quantizer | greedy on w_i alpha beta^-b, w = mean squared gradient; lower bound 2 or 3, upper bound 4, 5 or 6 bits | none | not counted | 16 x 512 tokens of WikiText-2 train, 16 backward passes. No code ("will be released upon acceptance") |

### Things in the sources that a reader should know
- TurboQuant writes (32x3 + 96x2)/128 = 2.5; the sum is **2.25**. Two FP16 norms per vector add exactly 0.25. That this is the reason is my inference, the paper does not say it. Its 3.5-bit split is not specified.
- TurboQuant's Table 1 lists KIVI at **3** and **5** bits, that is 2 or 4 bits plus the FP16 scale and offset per 32 values. So competitors count metadata, and we must too.
- RateQuant contradicts itself on its main baseline: appendix P says "TurboQuant uses per-token asymmetric Lloyd-Max quantization with group size 128", eq. 14 (W.9) gives symmetric **max-abs** codes without a rotation, i.e. the `max` quantizer of our old paper. Its text also calls KIVI Keys symmetric; KIVI's code is asymmetric. It also calls QuaRot's codes symmetric; QuaRot's section 5 says asymmetric for the KV cache.
- RotateKV's code uses `bit**2 - 1` in the scale: right for 2 and 4 bits, 8 instead of 7 for 3 bits. Its calibration script runs over the same WikiText-2 **test** split as its perplexity (`PPL_evaluation.py`, `k_reordering_calibration.py`). Its sink tokens are chosen from the whole sequence, future included.

## 2. Our arms: what a reviewer could call a strawman

**`kivi`** (now causal in `research/explore_allocation.py`, `attention`)
1. Checked: the Key rule is right. A query at t reads quantized Keys j < 64*floor(t/64), which is KIVI's code with R = G = 64. No future token enters a scale that is read.
2. Not KIVI: Values use the same block rule (33 exact tokens on average); KIVI keeps the newest R Values always.
3. Not KIVI: G = 64 instead of 32, and one Value range over 128 channels instead of 32. Both make our version weaker (but smaller: +0.375 instead of +1 bit).
4. Not KIVI: window 64 instead of 128. This also makes ours weaker.
5. The unquantized tokens are not in the reported bits. At 512 tokens they dominate: `kivi_3,3` really stores 4.98 bits per value, not 3.375 (section 4).
6. `sweep` in the same file still builds the KIVI error from **all** tokens (`ex.coded(tensor, ...)`), while `attention` leaves the current group exact. So `kivi_dp*`, `kivi_best*` and `kivi_head*` are fitted to another quantizer than the one scored.

**`rot`** against QuaRot: symmetric half-integer codes with a searched clip instead of asymmetric codes with ratio 0.95. Error on Gaussian vectors (d = 128) is in section 4: ours is better at 2 and 3 bits and 8% worse at 4 bits. Against TurboQuant: no Lloyd-Max codebook, no outlier split.

**`diag`**: not a strawman but a novelty risk. RotateKV Table 1 already has "Smooth + Rotate" (per-channel Key scaling, then Hadamard): perplexity 5.61 / 6.02 / 6.83 at 4 / 3 / 2 bits on LLaMA-2-7B, against 5.62 / 6.16 / 8.05 for rotation alone and 5.63 / 6.07 / 6.33 for rotation + sorting. QServe has the scaling without rotation. What is left for `diag` is the Query statistic and the W_O weight for Values, and WUSH-KV has the general form.

**All arms**: post-RoPE Keys only (KVQuant and RotateKV work before RoPE); no unquantized first or sink tokens; Values and Keys always at 128-channel granularity.

## 3. The patch

`explore_allocation.patch` applies with `patch -p1` to `research/explore_allocation.py` (sha1 0c691122...) and adds `research/published_quantizers.py` (225 lines). `research/explore_kv_transforms.py` is not touched. Patched copies: `patched/`.

    python research/explore_allocation.py fisher --published --model qwen3-1.7b --out DIR
    python research/explore_allocation.py arms   --published --model qwen3-1.7b --out DIR --quantizers kivi_paper turbosplit diag

- New quantizers: `kivi_paper`, `turbo` (alg. 1), `turboprod` (alg. 2), `turbosplit` (section 4.3), `quarot`, `rotatekv`. Results go to `DIR/published/MODEL`.
- `arms.json` gets a field `stored`: bits per value with scales, zero-points and unquantized tokens, averaged over the caches of 1..T tokens.
- `sweep` now uses, for both KIVI arms, only the error that a query really sees (finding 6 of section 2).
- All eight quantizers give 204 arms per article; choose with `--quantizers`.
- **Do not apply it while `ex9.sh` runs**: the script starts Python again for every step, so later steps would load the new file next to old `fisher_*.npz`.

Choices of mine, because the source is silent or I simplified:
- TurboQuant: "outlier channels" = the 32 channels with the largest calibration second moment. Norms in FP16. One fixed rotation for all layers and heads.
- `turbosplit` at "2 bits" is 32 channels at 3 and 96 at 2.
- RotateKV: scale FP16 in the computation, so counted as FP16 + INT8 = 24 bits per 128 (the paper stores FP8 + INT8 = 16); `2^b - 1` as in the paper. Sinks are chosen from the whole sequence as in its code, so this arm sees the future (in its favour). The count of 20 kept tokens is an upper bound.
- KVQuant is **not** implemented: it needs a Fisher-weighted k-means per layer and per-vector outlier lists. RotateKV's Table 4 reports itself level with KVQuant (Llama-3-8B, 4 bits: both 5.79; 2 bits: 6.69 against 6.75).

## 4. Checks (`check_published.py`, output `check_published.txt`, exit 0; CPU, 2 threads, 364 MB, 235 s)

| Check | Result |
|---|---|
| TurboQuant error at 1, 2, 3, 4 bits, Gaussian vectors | 0.3610, 0.1160, 0.0339, 0.0093; published exact values 0.3634, 0.1175, 0.0346, 0.0095 |
| TurboQuant alg. 2 is unbiased | slope of the inner product 1.002 (alg. 1: 0.884) |
| `kivi_paper` against a token-by-token cache written after `llama_kivi.py` | largest difference 1.8e-6 |
| Causality of the repo's `kivi` and of `kivi_paper` | changing tokens from 200 on changes earlier outputs by exactly 0 |
| KIVI-2 at 32K tokens | 3.05 bits, as in KVQuant's Table 2 |
| `turbosplit` | 2.5 bits, as in TurboQuant's Table 1 |
| Sensitivity sweep against finite differences, 4 bits, two label sequences | `kivi_paper` 0.218, -0.272 / 0.212, -0.274; `turbo` 0.262, 0.371 / 0.239, 0.361; `rotatekv` 0.432, -0.612 / 0.470, -0.632. Same sign and size, up to 10% apart; I did not find out why |
| Old arms after the patch | scores identical; sensitivities identical except `kivi`, where the rms falls from 0.283 to 0.235 |
| MPS | no FP64 on the hot path, every operator has an MPS kernel registered. **Not run on MPS** |

Tiny random Qwen3, SmolLM3 and Phi-3 models were used. **No number here says anything about quality on the real models.**

Stored bits per value at 512 / 4096 / 32768 tokens:

| | 2 bits | 3 bits | 4 bits |
|---|---|---|---|
| paper, rot, diag (FP32 scale) | 2.25 | 3.25 | 4.25 |
| kivi (ours, block 64) | 4.10 / 2.59 / 2.40 | 4.98 / 3.58 / 3.40 | 5.85 / 4.56 / 4.40 |
| kivi_paper (R = 128) | 7.50 / 3.61 / 3.08 | 8.15 / 4.56 / 4.07 | 8.80 / 5.51 / 5.07 |
| turbo / turboprod / turbosplit | 2.13 / 2.25 / 2.50 | 3.13 / 3.25 / 3.50 | 4.13 / 4.25 / 4.50 |
| quarot | 2.19 | 3.19 | 4.19 |
| rotatekv (upper bound) | 2.73 / 2.26 / 2.20 | 3.69 / 3.25 / 3.20 | 4.65 / 4.25 / 4.20 |

Consequence: articles of 512 tokens cannot give a byte-fair KIVI comparison. Use at least 4096 tokens, or report the loss only at positions far behind the window together with `stored`.

Relative squared error of the codes on Gaussian vectors, d = 128, at 2 / 3 / 4 bits (earlier check, `check_output.txt`): old `max` 0.588 / 0.075 / 0.0138; ours `mid+clip` 0.117 / 0.0356 / 0.0102; QuaRot 0.230 / 0.0423 / 0.0094; RotateKV 0.172 / 0.0465 / 0.0101; TurboQuant 0.116 / 0.0339 / 0.0093. So `mid+clip` is close to the best scalar code at 2 and 3 bits and 10% behind at 4 bits, while the paper's `max` is five times worse than TurboQuant at 2 bits.

## 5. Main tables, for a sanity check

| Paper | Models | Data and metric of the main table |
|---|---|---|
| KIVI, Table 3 | Llama-2-7B/13B, Falcon-7B, Mistral-7B | CoQA, TruthfulQA, GSM8K accuracy (LongBench in Table 4) |
| KVQuant, Table 1 | LLaMA 7B to 65B, Llama-2, Llama-3 8B/70B, Mistral-7B | WikiText-2 perplexity |
| QuaRot, Table 6 (KV only) | Llama-2 7B/13B/70B | WikiText-2 perplexity at 2048; 7B: FP16 5.47, K4V4 5.51, K3V3 5.68, K2V2 9.23. The main table quantizes weights and activations too |
| TurboQuant, Table 1 | Llama-3.1-8B-Instruct, Ministral-7B-Instruct | LongBench-E |
| RotateKV, Table 4 | Llama-2-7B/13B, Llama-3-8B, Mistral-7B | WikiText-2 perplexity at 4096 |
| QServe, Table 2 | Llama 1/2/3, Mistral, Mixtral, Yi | WikiText-2 perplexity at 2048, W4A8KV4 together, so not usable for KV alone |
| RateQuant, Tables 1, 3 | Qwen3-4B/8B/32B, Llama-3.2-3B, Llama-3.1-8B | WikiText-2 perplexity at 2048, stride 512 |

None of the seven uses our exact models, apart from RateQuant's "Qwen3-4B" (ours is Qwen3-4B-Instruct-2507). Its code is not public and its quantizer is described in two ways, so it is a poor target.

**Recommended target: KVLinC (2510.05373), Table 1.** WikiText perplexity, 2K tokens, 2-bit KV, group 128, newest 128 tokens in full precision:

| | FP16 | KIVI | QuaRot | KVLinC |
|---|---|---|---|---|
| Qwen3-1.7B-Base | 9.4 | 11.2 | 1963.3 | 10.4 |
| Qwen3-4B-Base | 7.9 | 9.1 | 755.3 | 8.6 |

- log(KIVI / FP16) = 0.175 and 0.141. Our models are the post-trained ones with Q4_0 weights, so only this ratio and the collapse of QuaRot can be compared. An exact reproduction needs the Base models: a download that the owner must approve.
- This run needs G = 128 for KIVI Keys and Values, which `kivi_paper` does not offer (G = 32); set `GROUP = 128` in `published_quantizers.py`. For QuaRot it also needs the 128-token window, which my `quarot` arm lacks.
- Its evaluation code: the repository listing returned 404, so not verified.
- SmolLM3-3B and Phi-4-mini: no published KV-quantization number found (one search).

## 6. Not verified
- Anything on MPS or on a real model.
- Whether an official TurboQuant repository exists: one search found only community versions.
- TurboQuant's rule for outlier channels, which of its two algorithms it uses for the KV cache, and its 3.5-bit split: the paper does not say.
- Venues, beyond what the arXiv pages state.

`explore_v8_baselines.*`, `check_baselines.py`: the older version against `explore_v8.py`, superseded.
