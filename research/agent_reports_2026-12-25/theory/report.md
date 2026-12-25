# Theory: why conditioning removes the gain of bit allocation

Folder: `/private/tmp/claude-501/s/395372284326/scratchpad/swarm/theory/`. LaTeX: `theory.tex` (braces, environments and references checked by script; **not compiled**, there is no LaTeX on this machine).
Data: `ex6_*.json` (development articles), real tensors of Qwen3-1.7B in `swarm/realdata` (articles tune0, tune1). No sealed data. All numbers exploratory.

## 1. The explanation in five sentences

1. To second order, the loss caused by one tensor is (network term) x (quantizer term). The network term is a Fisher weight of the *unquantized* run, so no map and no bit width changes it (Prop. 1).
2. The quantizer term is `kappa^2 tr(P Sigma) tr(P^-1 F)`: crest factor times a channel mismatch. A rotation lowers only the crest factor, a scaling lowers only the mismatch (Prop. 2).
3. What is left at the best map, `S* = ||Sigma^1/2 F^1/2||_*^2`, does not change under any change of coordinates. A map is a change of coordinates, so it cannot remove this part.
4. The gain is `G = U (1 - 2^(-2 Delta))` (AM/GM formula: RateQuant Theorem 3, not ours). Conditioning lowers both the uniform loss `U` and the spread `Delta`.
5. **Most of the drop comes from `U`, not from equalized layers.** The text should not say that conditioning works mainly by making layers equal.

## 2. Status of each statement

| Statement | Status | Synthetic check (`synth.py`, all asserts pass) |
|---|---|---|
| Prop. 1: `D = 1/2 E[(s.e)^2]`, network and quantizer separate | proposition (second order; the split needs uncorrelated errors) | 12 random attention layers with outlier channels: actual/predicted KL 0.91-0.98 at 8 bits, 0.96-1.25 at 6 bits for the three maps; without a map 1.11 at 6 bits and 2.58 at 4 bits |
| `S = (n/6d) kappa^2 tr(P Sigma) tr(P^-1 F)`, law `4^-b` | approximation (even error, `F` independent of `x`) | same test |
| `F` ~ `E[q q^T]` (Keys), `W_O^T W_O` (Values) | heuristic | real tensors, section 3 |
| Prop. 2: 1 >= BC^2 (diagonal) >= Fid (any map); `S*` invariant | proposition | 200 random pairs |
| Gain formula and optimal bits | known: RateQuant Thms 2, 3 | 200 random cases |
| `G <= U` at any granularity | proposition for additive KL, needs no rate law | trivial |
| Prop. 3: exact split of the spread | proposition | 200 random cases |
| Prop. 4: uniform integer bits are optimal iff max/min <= 4; on the grid 2,3,4,8 at 4 bits if max/min <= 12 | proposition under `4^-b` | exhaustive search, 3000 cases |
| Low bits: `D = c(1-c)A + c^2 B` | approximation | regression coefficient `1-c` and residual `c(1-c)` confirmed at 2-4 bits |
| Quadratic regime ends at score error `sigma_s` ~ 1 | heuristic | real tensors only |

RateQuant already says in words that uniform loss must be large enough for allocation to pay ("headroom", section after its Table 3) and that the benefit vanishes at 5 bits and above. Cite it for this too. I did not search whether Props. 2-4 appear elsewhere. WUSH-KV: I read only the abstract, so check whether it already has the nuclear-norm value.

## 3. Tests on real tensors (Qwen3-1.7B, 28 layers)

**The Fisher weight does not depend on the map.** Prediction: `KL(q)/KL(diag)` equals the ratio of the attention-output errors. No fitted parameter. Keys, log2 units:

| | mean measured / predicted | correlation over layers | rms error |
|---|---|---|---|
| paper, 8 bits | 5.87 / 5.94 | 0.99 | 0.27 |
| rot, 8 bits | 2.18 / 2.20 | 0.98 | 0.25 |
| paper, 4 bits | 5.22 / 4.81 | 0.95 | 0.91 |
| rot, 4 bits | 2.12 / 2.18 | 0.99 | 0.22 |

From second moments and crest factor alone (no quantization run), 8 bits: paper 5.87 / 5.85 (corr 0.97, rms 0.62), rot 2.18 / 2.47 (0.96, 0.49). The paper quantizer's factor of 2^5.85 on Keys splits into crest 2^2.82 and channel mismatch 2^3.03. Values: only 2^0.81 predicted, 2^1.31 measured.

**Spread predicted from `diag` KL x error ratio**, `Delta` measured/predicted at 8 bits: paper 2.38/2.29, mid 2.27/2.21, rot 1.03/1.08. At 4 bits: rot 1.20/1.10, but paper 2.74/1.43 (fails, see 5).

**Low bits.** `diag` stays close to `4^-b` down to 2 bits: mean deviation from the 8-bit extrapolation at most 0.14 (log2) in all four models, per-tensor sd 0.26-0.60. So the premise "the law fails at 2-3 bits" is wrong for the conditioned quantizer. It fails for the unconditioned one, already at 4 bits: summed KL is 2^3.9 times the extrapolation on Qwen3-4B. For Values the shrinkage formula predicts slopes 3.58 / 3.60 (2 to 3, 3 to 4 bits), measured 3.67 / 3.66, against 3.28 / 3.50 for the plain squared error. For Keys it explains less: 3.34 / 3.53 predicted, 3.53 / 3.81 measured.

**Where the quadratic formula ends** (`sigma.py`): attention-weighted rms score error `sigma_s`, drift of the Fisher weight in log2:

| | `sigma_s` < 1 | 1 to 2 | above 2 |
|---|---|---|---|
| layer 0 | rms 0.27 or less (8 cells) | median +3.9 | median +3.3 |
| layers 1-27 | rms 0.27 or less (284 cells) | rms 0.63 | rms 0.57 |

This explains the new sweep facts. Layer 0 Key at 3 bits: `diag` has `sigma_s` = 0.26 and the formula works (0.00503 against 0.00543); the paper quantizer has 1.54 and it fails (0.19 against 8.4). The threshold was read off the same data, so it needs a test on another model. Why layer 0 is hit 10 times harder than other layers at the same `sigma_s` is **not explained**.

## 4. Predicted against realized gain (64 cells: 4 models x 4 quantizers x 2.5/3/3.5/4 bits; `arms.py`)

Units 100 x nats. "add" = measured single-tensor KL with the DP allocation; "real" = NLL difference, 24 articles.

| Quantizer | Spearman add/real | median real/add | "add" inside the 95% interval of "real" | real gain significantly > 0 |
|---|---|---|---|---|
| paper | 0.84 | 0.95 | 4 of 16 | 12 of 16 |
| mid | 0.94 | 1.66 | 2 of 16 | 15 of 16 |
| rot | 0.70 | 0.77 | 8 of 16 | 9 of 16 |
| diag | 0.16 | 0.35 | 10 of 16 | 3 of 16 |
| all | 0.86 | 0.95 | 24 of 64 | 39 of 64 |

Theory ranks quantizers, models and budgets well over four orders of magnitude. It does not rank the cells inside `diag`, where gains are as small as the noise.

**Level against spread, 4 bits, `4^-b` law from the 4-bit table:**

| Model | G paper -> diag | level factor | spread factor | share of the drop (log) due to level |
|---|---|---|---|---|
| Qwen3-1.7B | 733 -> 0.67 | 319 | 3.4 | 82% |
| SmolLM3-3B | 5.3 -> 0.45 | 6.8 | 1.7 | 78% |
| Qwen3-4B | 621 -> 0.23 | 588 | 4.7 | 80% |
| Phi-4-mini | 13.1 -> 0.93 | 9.0 | 1.6 | 83% |

From rot to diag the level share is 53-67%.

**Crossover for a tolerance of 0.01 nats of KL** (paper / rot / diag): 8.8 / 6.0 / 3.7, 5.2 / 3.9 / 3.4, 8.6 / 4.5 / 2.9, 5.9 / 4.7 / 4.0 bits (Qwen3-1.7B, SmolLM3, Qwen3-4B, Phi-4). With half a nat of NLL per nat of KL, `diag` drops to 3.2 / 2.9 / 2.4 / 3.5. Observed gains above 1 for `diag`: Qwen3-1.7B at 3 bits (2.9), Phi-4 at 2.5 (1.9), SmolLM3 at 2.5 (1.0, interval includes 0). Fits roughly, but Qwen3-1.7B shows none at 2.5 bits, which the theory does not predict.

**Integer dead zone.** Qwen3-4B `diag` has max/min = 12.4 at 4 bits, and the DP gain is 0.00 although the real-valued formula gives 0.23.

**Keys against Values.** After `diag` the optimal offset `b_K - b_V` is 0.80, 0.80, 0.81, 0.81 bits in the four models (standard error about 0.1 each, so the close agreement is partly luck). It predicts the best uniform split in 11 of 12 cases: (3,2) at 2.5, (3,3) at 3, (4,3) at 3.5 bits; exception Qwen3-4B at 3 bits. So conditioning does **not** remove the Key-Value difference; it shrinks it (before: 1.2-2.7 bits). That rotated Keys need more bits is known from QuaRot.

## 5. Where the theory fails

1. Paper and `mid` quantizers on layer 0 Keys of Qwen3 at 4 bits and below: outside the quadratic regime. "Conditioning removes a gain of 7 nats" is a measured fact, not something this theory predicts in size.
2. NLL differences for `diag` are about 0.35 of the summed KL. Identity: `dNLL = KL + E_(data - p)[log p - log p_quant]`. The coordinator reports that joint KL is close to the sum (0.085 against 0.088, one article, not checked by me), so the second term is the likely cause. Use KL as the outcome next to NLL.
3. Inside a layer, Key KL is 2^0.6 = 1.5 times higher than the layer-output error predicts, relative to Values (correlation 0.91-0.99 at 8 bits). Not explained.
4. The proxy `E[q q^T]` predicts that `full` beats `diag` on Keys by 1.5 times (median Fid/BC^2 = 0.67). The actual layer error is 8% *worse* at 4 bits. With attention-weighted queries the formula gives 9% worse, so the proxy is the problem, not the separation. An attention-weighted moment in place of `E[q q^T]` is worth a test as a better map.
5. `S*` is a floor only for linear maps with an evenly spread error. Vector codes, prediction or clipping rules can go below it.
6. The tensor-level tests use one model; for the other three only the KL tables were available.

## 6. Predictions to test in ex7, ex8, ex9

- **KIVI-style, Qwen3-1.7B** (`kivi_pred.npz`, written 07:43 before I saw any KIVI table): summed KL 0.634 / 0.105 / 0.0224 at 2/3/4 bits; `Delta` = 0.17; Values slightly *more* sensitive than Keys (sum ratio K/V 0.65), so allocation should gain little there too. This is for the strict variant in which every token is quantized.
- **Per head, `diag`, 4 bits, Qwen3-1.7B:** spread 0.37 instead of 0.22 bits per layer tensor, gain factor 0.40. In KL the gain cannot exceed the uniform loss, 0.0235.
- **Interactions between tensors:** if they come from the shared shrinkage `-c x`, the relative excess of the joint KL over the sum (19% at 3 bits: 0.105 against 0.088) should fall about 3.5 times per extra bit and grow about 3.3 times at 2 bits. The arrays `z` in `fisher_*.npz` are enough to check it. Independent errors would give no systematic excess.

## 7. Do not put in the paper yet

The inferred Fisher weight alone has AM/GM = 114 for Values, against 1.39 for the true sensitivity, and correlates -0.99 with the Value energy: scale and gradient weight cancel. This suggests that a gradient weight without the tensor's own error size is not a sensitivity. But I inferred the weight from KL and did not compute gradients, and RateQuant reports AM/GM of about 2 per head. Measure it first.

## Files
`theory.tex`, `synth.py` (all synthetic checks, about 1 min), `tables.py`, `law.py`, `arms.py` -> `arms.json`, `real.py` -> `real.npz`, `real_an*.py`, `sigma.py`, `lowrate.py`, `kivi_pred.py`.
