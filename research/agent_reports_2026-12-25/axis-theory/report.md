# Axis theory: what a map removes, and what is left to allocate

All numbers exploratory. Real tensors: Qwen3-1.7B, articles tune0 and tune1, 512 tokens. KL: ex9 and ex11 (12 validation articles), Fisher projections (34 development articles). No sealed data, no GPU.
`axis_theory.tex` is checked for braces, environments and references only; **not compiled** (needs `\newtheorem` for proposition and observation).

## 1. Main result
Gain of an axis = half the relative entropy between storage share and damage share. The chain rule splits it exactly over side > layer > head > token.
Same tensors, same network weights, 4 bits (`decomp2.txt`), in bits:

| quantizer | side | layer | head | Key token, first excluded | Value token, first excluded |
|---|---|---|---|---|---|
| paper | 1.01 | 0.58 | 0.21 | 0.96 | 1.26 |
| mid | 1.66 | 0.86 | 0.24 | 1.00 | 1.26 |
| rot | 0.63 | 0.54 | 0.19 | 0.95 | 1.20 |
| diag | 0.05 | 0.22 | 0.14 | 0.97 | 1.20 |

A map removes side and most of layer, and leaves tokens. With the first token included the Key column is 1.10 / 1.60 / 1.15 / 1.34: that one token does react to the map.
The token columns are potential gains with one width per token AND head. One width per token shared by all heads reaches less (section 4).

## 2. Theory against measured KL gains, no fitted parameter
Schedule from tune articles, scored on validation articles, mean of 2.5/3/3.5/4 bits (`chain.txt`):

| | layers x K/V, predicted / measured | plus heads, predicted / measured |
|---|---|---|
| Qwen3-1.7B diag | 0.12 / 0.11 | 0.27 / 0.23 |
| Phi-4-mini diag | 0.10 / 0.10 | 0.21 / 0.22 |
| Phi-4-mini rot | 0.14 / 0.17 | 0.24 / 0.25 |
| Qwen3-1.7B rot | 0.43 / 0.73 | 0.59 / 0.84 (fails, mostly at 2.5 bits: 0.55 / 1.48) |

Why 0.29 bits of layer x K/V spread give only 0.12: whole bits, and sensitivities estimated on other articles.

**Correction for BRIEF2, item 3.** "KV heads 0.23 / 0.16, 0.25 / 0.21" is the whole per-head schedule, layers included. Heads on top of layers add 0.14 / 0.07 at 3 bits and 0.10 / 0.11 at 4 bits. The token row is measured against the uniform arm WITH length correction.

**Key/Value split.** (b+1, b-1) beats (b, b) only if S_K/S_V > 4. With diag the ratio is 2.1 to 2.4, so whole bits gain nothing, although Keys are still twice as sensitive. The sign is right in 8 of 8 rot and diag cells, 4 of 6 paper and mid cells.

## 3. What the remaining 0.1 bit per layer and 0.2 bit per head are
- Scale is not it: multiplying M by 1/8 to 8 leaves the attention error equal to about 6 digits (3 layers checked).
- Gain = (ln2/4) x variance of log2 S. So 0.1 bit = a standard deviation of a factor 1.7, 0.2 bit = a factor 2.1.
- Between layers it is the network weight (KL per unit of relative output error): covariance share 1.02 for Keys, 0.90 for Values. The relative output error itself does not rank layers for Keys (correlation -0.03).
- Between heads of a layer it is how much the head writes into the layer output: share 0.63 (Keys), 0.88 (Values).
- Neither depends on the map. The network weight is a residual (KL divided by computed damage), not an independent gradient measurement. Rot against diag it agrees with sd 0.43 (Keys) and 0.26 (Values) log2.

## 4. Token axis, causality, length (`tokaxis.txt`)
One width per token for everything, at 3 / 4 bits: real-valued 1.13 / 1.13, whole bits 1.08 / 1.08, only removing bits with the future known 0.95 / 0.96, future unknown 0.78 / 0.72, position only 0.65 / 0.68, harness rule 0.62 / 0.67, **measured 0.40 [0.25, 0.54] / 0.59 [0.49, 0.69]**. Fixed total size at 3 bits: 1.99 predicted, 2.09 measured.
- **Fails at 2 bits:** 0.67 predicted, 0.19 measured. Fixed size at 2 bits is fine (1.85 / 1.79).
- The cut-only oracles are greedy, not proven optimal.
- **Length.** Damage shares per query: first token 0.20, current block 0.70, all older tokens 0.11, from 64 to 448 older tokens.
  Evenly spread attention would make the damage of older tokens fall as 1/t (slope -1), and the gain grow by half a bit per doubling. Measured slope: +0.10 [0.04, 0.16] (bootstrap over layers only; two documents). **So no dilution is seen up to 512 tokens**: the gain should saturate at about 1/2 log2(1/0.11) = 1.6 bits, not grow without limit. Nothing was tested beyond 512 tokens.
- Errors of older tokens add incoherently for Keys (ratio 0.95 to 1.15) and with a coherent excess for Values (about 1.2 at 3 bits, 1.08 at 4), close to the shrinkage formula. That part sets a floor under dilution.

## 5. The channel axis is NOT empty: the headline needs a qualifier
Theory: diag leaves 0.65 bits on Key channels and 0.03 on Value channels, half of what per-channel scales leave (1.32), as for log-normal energies.
Real quantizer, Keys, static whole bits per channel, no side information, 28 layers x 2 documents, error of the attention output (`channel.txt`, `channel0.txt`):

| against diag at equal bits | 3 bits | 4 bits |
|---|---|---|
| all tokens coded | -0.64 (better in 2 of 28 layers) | -0.65 (2 of 28) |
| first token exact in both arms | **+0.53 (28 of 28)** | **+0.49 (28 of 28)** |

The first token has channel energies up to 511 times the average, which static channel bits clip. It is a proxy, Keys only, no KL run; the bytes of the exact first token are not counted (same in both arms).
Allocating bits over Key channel blocks by Query x Key energy is published: Block-GTQ. "Bits belong to tokens, not to layers" holds; "tokens are all that is left" does not.

## 6. Predictions (`predictions.json`, written 2026-12-25 14:56:08 +0700, SHA-256 bcf85178f7a1b8c54135931beacac3653755cc3c2dbf73f3d56e6e99a67cbcd4)
Seen before for these two models: ex6 and ex13. Not seen: ex9, ex11.

| quantity, bits | SmolLM3-3B | Qwen3-4B |
|---|---|---|
| K/V split alone, diag, 3 and 4 bits | 0 (at most 0.02) | 0 (at most 0.02) |
| K/V split alone, rot, 4 bits | 0.05 [0, 0.20] | 0.45 [0.25, 0.75] |
| layers x K/V, diag, mean of 4 budgets | 0.12 [0.04, 0.20] | 0.08 [0, 0.16] |
| heads on top of layers, diag | 0.09 [0.04, 0.14] | 0.115 [0.06, 0.17] |
| error of the parameter-free prediction, both schedules | at most 0.07 | at most 0.07 |
| first token at 8 bits, mean 4 bits | 0.12 [0.02, 0.22] | 0.41 [0.27, 0.55] |
| position rule, mean 4 bits | 0.45 [0.32, 0.60] | 0.73 [0.55, 0.92] |
| position rule, mean 3 bits | 0.26 [0.12, 0.40] | 0.52 [0.33, 0.72] |
| blocks 4-7 minus blocks 0-1, position rule, 4 bits | 0.45 [0.20, 0.70] | same |

Theory proper: zero K/V gain with diag, the parameter-free error, growth above 0, tokens above heads. The other rows extrapolate from two known models, with ranges set by judgement; a miss there hits the extrapolation, not the decomposition.
Score them: `python check_predictions.py MODEL [DIR]` (it reproduces the BRIEF2 numbers for the two known models).

## 7. Standard or possibly ours
| Statement | Status |
|---|---|
| AM/GM gain, reverse water-filling | classical; RateQuant Theorems 2 and 3 |
| log-normal variance formula | RateQuant Corollary 4. Not ours |
| chain rule of relative entropy | textbook |
| channel-block bits from Query x Key energy, Keys | Block-GTQ Eq. 4, Theorem 2 |
| optimal dense map | WUSH-KV (abstract only) |
| nested split of the gain, with which axis a map can and cannot change | possibly ours |
| same token spread under four quantizers | possibly ours |
| K/V threshold of 4 for whole bits | elementary; not found in what I read |
| ceiling, dilution and coherent floor of the token gain with length | possibly ours |
| first token breaks static channel bits | possibly ours |

Read through a fetch tool that summarizes: RateQuant v2 and Block-GTQ (HTML, first 100,000 characters each, rest unread), WUSH-KV (abstract). No systematic novelty search.

## 8. Limits
- Token and channel results: one model, two documents, a proxy metric (W_O norm, network weight equal for all positions).
- For the paper and mid quantizers the second-order law fails at 4 bits and below; their rows describe damage shares, not predicted KL. `mid` uses the network weight of diag.
- `damage.py` peaked at about 810 MB and `expect.py` at 727 MB, above the 700 MB limit, for about a minute and 17 s.

## 9. Files
`axis.py` (measured gains), `ex6add.py`, `damage.py`, `expect.py`, `decomp2.py`, `tokaxis.py`, `chain.py`, `channel.py`, `channel0.py`, `channel_check.py`, `verify.py` (asserts for all propositions, pass), `make_predictions.py`, `check_predictions.py`. `decomp.py` is superseded: its token columns contain noise from a single error draw.
