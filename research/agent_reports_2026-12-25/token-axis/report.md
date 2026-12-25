# The token axis as a main result (token-axis)

Exploratory. Offline data: Qwen3-1.7B, tune0 and tune1 (512 tokens each), 28 layers, CPU, first token exact unless stated.
"Error" = squared error of a layer output after W_O, relative to the output: a proxy, not KL. The only KL numbers are in section 1 (existing GPU files).
The offline maps come from `moments.npz`, which averages over positions 0..511; I take this as `tdiag` for a 512-token context. Nothing ran on MPS.
Bits saved = ln(ratio) / (2 ln 2) with the sign turned, as in the brief.

## Verdict
1. The gain is about the NEWEST tokens. In the proxy 88% of the error of a uniform 3-bit cache comes from the last 64 tokens, 81% from the last 16, 66% from the last 4.
2. The proxy says the gain does not vanish at long context; it grows, because the window gets cheaper and the error from old tokens grows slowly. This is an extrapolation beyond about 1100 tokens. If the old error grew in proportion to length, the gain would be about 0.3 bits at 4K and 0.04 at 32K.
3. At long context the best ladder is just "last 64 tokens at 6-8 bits, everything older at B bits". A recent window at high precision is published (KIVI, SKVQ, InnerQ, KVmix; see algo-tokens/report.md). A baseline that has such a window already holds most of the gain. So the headline survives as a measurement ("equal-byte bits belong to the newest tokens, not to layers"), not as a new method.
4. Never cut old tokens below B. A 3-bit floor is both safer and better in the proxy.

## 1. Measured KL, first token and age separated (read_kl.txt; `diag` maps, Key length correction, 12 articles, 95% t)
SmolLM3-3B comes from scratchpad/ex11 (finished since the brief). Bits saved:

| model, B | first token / uniform, all | age / first token, all | age / first, positions 128-255 | positions 256-511 |
|---|---|---|---|---|
| Qwen3-1.7B, 2 | +0.10 +-0.05 | +0.09 +-0.07 | -0.02 +-0.08 | +0.24 +-0.12 |
| 3 | +0.21 +-0.09 | +0.18 +-0.09 | +0.17 +-0.13 | +0.39 +-0.18 |
| 4 | +0.28 +-0.07 | +0.31 +-0.09 | +0.35 +-0.11 | +0.52 +-0.13 |
| Phi-4-mini, 2 | -0.12 +-0.05 | +0.31 +-0.06 | +0.29 +-0.12 | +0.55 +-0.13 |
| 3 | -0.00 +-0.06 | +0.27 +-0.05 | +0.36 +-0.11 | +0.50 +-0.11 |
| 4 | +0.11 +-0.04 | +0.35 +-0.05 | +0.39 +-0.10 | +0.61 +-0.14 |
| SmolLM3-3B, 2 | -0.08 +-0.04 | +0.11 +-0.05 | +0.02 +-0.11 | +0.27 +-0.10 |
| 3 | +0.01 +-0.05 | +0.13 +-0.05 | +0.18 +-0.11 | +0.28 +-0.12 |
| 4 | +0.15 +-0.11 | +0.20 +-0.06 | +0.21 +-0.13 | +0.37 +-0.12 |

- `stack` already keeps the first token exact, so on top of `stack` only the "age" column can remain. The numbers 0.40 / 0.27 in the brief (3 bits) contain the first token: for Qwen3-1.7B about half is the first token.
- The age gain is larger at 256-511 than at 128-255 in 9 of 9 cases. This is the only KL evidence on length, and it stops at 512.

## 2. Combining with `stack`: what a cut costs (cuts.txt, 56 layer-articles, geometric means)
Ratio of the error after a cut to the error of writing the final width from the original vector:

| path | Keys e'We | Values |
|---|---|---|
| 4>3, 3>2, 5>4 (one bit) | 1.23, 1.19, 1.22 | 1.14, 1.10, 1.12 |
| 5>3, 4>2 (two bits) | 1.07, 1.06 | 1.05, 1.02 |
| 6>3, 5>2 (three) | 1.01, 1.01 | 1.01, 1.01 |
| 8>3, 8>2 | 1.00, 1.00 | 1.00, 1.00 |
| 5>4>3 / 5>4>3>2 | 1.33 / 1.30 | 1.25 / 1.18 |
| nested bit planes at 2 / 3 / 4 bits | 3.83 / 2.62 / 2.17 | 1.16 / 1.04 / 0.95 |
| base 3 + residual 2, read at 5 bits, against direct 5 | 2.35 | 2.10 |

- **Rule: decode the stored vector and run shaped rounding on it again. A cut by d bits costs at most about 1 + 4^-d.** The two errors simply add. This is ordinary high-resolution quantization, not a new result.
- So cut once and by at least two bits: 5>3 costs 0.05 bit, 4>3 costs 0.15 bit.
- Nested planes lose all of the shaping for Keys: the lower plane of a shaped code is not shaped. Base plus residual loses too much at the upper width.
- Shaping before the cut is not needed: plain 8-bit codes, shaped only at the cut to 3, give 1.00. Shaped rounding can thus run when a token leaves the window, not in the token's own step.
- 16-state trellis, 4 layers, 128 tokens: direct 3 bits 1.44e-3 (shaped 2.97e-3); cut from trellis 4 bits 1.25x, from shaped 5 bits 1.15x; to 2 bits from shaped 5 bits 1.03x. The trellis gain survives cuts by two bits or more.
- Do NOT combine the Key length correction with shaped Keys: harmless at one width (1.03x) but the ladder error explodes (44x). Not diagnosed; probably vectors whose x.Q(x) is close to zero. Without the correction the ladder on `stack` works.

## 3. Ladder on `stack`, real tensors, runner code (sim1.log, sim2.log; 28 cells: each layer with one article)
Equal bytes at every moment. Control: uniform with the wider width on evenly spread tokens. Ratio of the error, positions 256-511:

| arm | ratio | cells better |
|---|---|---|
| age ladder without floor, mean 2 / 3 / 4 | 0.53 / 0.60 / 0.55 | 27, 22, 23 of 28 |
| same, mean 3, cut from the original (bound) | 0.54 | 26 |
| only the newest block raised, old tokens alike, mean 3 | 0.53 | 26 |
| **floor B, mean B + 0.25, B = 2 / 3 / 4** | **0.44 / 0.41 / 0.39** | 28, 28, 28 |
| same, mean 3.25, widths set every 16 tokens | 0.28 | 28 |
| floor 3, mean 3.125 / 3.5 | 0.60 / 0.30 | 28, 28 |
| floor 3, mean 3.25, times past attention | 0.42 | 28 |

- The control at 3.25 bits is a mix of 3 and 4, which is slightly worse than an ideal 3.25-bit code. Against the geometric interpolation of uniform 3 and 4 bits the ratios 0.41 and 0.28 become 0.47 and 0.32 (0.55 and 0.82 bits).
- Taken apart (all positions, error against uniform 3 bits = 0.0288): without floor, the cuts of old tokens alone raise the error to 0.0426 (+48%). With floor 3 they raise it to 0.0295 (+2%), and the raised newest block alone brings it to 0.0126.
- **Structural fact:** a stored token can only lose bits. If the newest block is held at the mean, every old token entered at the mean and equal bytes force the uniform cache. An equal-byte arm "newest block uniform" is therefore identical to uniform (checked: same error to 5 digits). To tell the two gains apart the runner has `xnew` and `xold`, which are not at equal bytes.
- Past attention adds nothing on `stack` in the proxy (0.42 against 0.41; 0.59 against 0.60 without floor).

## 4. Long context
**Measured (tail.py, `stack` 3 bits, only one group of tokens quantized, true error of the output):**

| queries 256-511 | old tokens (age >= 64) | attention on them | error from old | error from the last 64 |
|---|---|---|---|---|
| article alone | 320 | 18% | 0.0033 | 0.0245 |
| 765 tokens of other articles put before it (Keys turned to the right positions) | 1086 | 26% | 0.0037 | 0.0231 |

- Growth of the old error with the number n of old tokens: n^0.23 inside an article (128 to 320 tokens), n^0.09 with unrelated text (320 to 1086).
- Why it can be slow: with independent errors the damage of a token goes with attention squared. Spreading the same attention over more tokens lowers the sum. It grows only if there are more sharply attended old tokens.
- Weakness: unrelated text is the easy case. A long document with real long-range links, or a retrieval task, may have a larger exponent.

**Closed form.** If damage per token falls like age^-a, the best real-valued ladder gives (a/2) bits less per doubling of age, and its gain 0.5 log2(AM/GM) tends to 0.5 log2(e^-a / (1 - a)) for a < 1 (0.58 bits at a = 0.8), 0.5 log2(ln n / e) at a = 1, and grows by (a - 1)/2 bits per doubling of n for a > 1. The measured profile is steep (a about 1.5) up to age 64 and then flat. So one step (window, then base) is near optimal, not a staircase.

**Extrapolated (longctx.txt):** sliding window of W tokens at b bits, the rest at B; ratio at equal bytes against geometric interpolation. The result is the same for B = 2, 3, 4 up to a shift of b.

| tokens | g = 0.09 | g = 0.23 | g = 0.5 | g = 1 (worst case) | window for B = 3 | extra bits per value |
|---|---|---|---|---|---|---|
| 512 | 0.22 (1.11 bits) | 0.22 (1.08) | 0.24 (1.04) | 0.26 (0.97) | 32 at 6 bits | 0.19 |
| 4096 | 0.16 (1.31) | 0.22 (1.10) | 0.36 (0.74) | 0.67 (0.29) | 64 at 7 (g = 1: 32 at 6) | 0.06 |
| 32768 | 0.17 (1.26) | 0.29 (0.90) | 0.59 (0.38) | 0.94 (0.04) | 64 at 8 (g = 1: 32 at 6) | 0.01 |

These are ideal proxy numbers. At 512 tokens the block simulation reaches 0.55 (blocks of 64) to 0.82 bits (blocks of 16), not 1.1. KL gains may be lower again: errors also travel through earlier positions and later layers, which the proxy does not see. Do not quote 1 bit as a result.
A finer ladder among old tokens is worth at most about 5% error in the independent-error model (ladder.txt, column "old"), which predicts too much in general.

## 5. Retrieval danger and guards (guards.txt)
With whole bits and no floor, mean 3 at 4096 tokens forces about 8% of old tokens to 2 bits to pay for the window, which is about 4 times their squared error (4.8 with a one-bit cut). At 512 tokens it is far more.

| guard, set once when a block leaves the window | share of later old damage caught at 5% / 9% / 20% of tokens | sharp old reads caught (p > 0.3, age >= 128) |
|---|---|---|
| past attention (sum) | 0.16 / 0.24 / 0.36 | 0.17 / 0.22 / 0.32 |
| past damage | 0.15 / 0.23 / 0.38 | 0.13 / 0.20 / 0.33 |
| first use of a rare token id | 0.07 / 0.13 / 0.30 | 0.06 / 0.12 / 0.27 |
| delimiter | 0.08 / 0.14 / 0.25 | 0.09 / 0.15 / 0.24 |
| digit or capital | 0.04 / 0.08 / 0.19 | 0.04 / 0.08 / 0.20 |
| random | 0.04 / 0.09 / 0.21 | 0.05 / 0.09 / 0.20 |
| oracle | 0.42 / 0.59 / 0.79 | 0.44 / 0.60 / 0.83 |

- A guard at B + 2 bits on a share s that catches a share c multiplies the old error by (1 - 15c/16) 4^(2s) at equal bytes: past attention 0.97 at 5%, 1.01 at 9%, 1.16 at 20%; random 1.10 at 5%; oracle 0.69 at 5%. No cheap signal pays for itself on running text.
- In the simulation (floor 3, mean 3.25) a 5% guard raises the error by 8-10% whatever the signal (0.45 / 0.45 / 0.44 for attention / rare id / random against 0.41).
- **Recommendation: the floor is the guard.** With every old token at B, a needle has at least the precision of a uniform B-bit cache. Against uniform at the same bytes it loses only the window's share: 0.08 bits at 4096 tokens (64 tokens, 5 bits more), 0.01 at 32768.
- Not measured: surprise as a signal (no losses offline; the runner has it), and any retrieval task. Text statistics say little about needles: sharp old reads are rare here (0.11 per query and layer over 16 heads, against 10.1 on token 0). GSM8K and `long_tasks.py` with arms `pos:3`, `pos:3.25:f3`, `u:3.25` are needed before any claim.

## 6. Runner: `run_token_axis.py`
Imports stack2 (path can be changed with STACK2), edits nothing, writes no byte code. Without `--arms` it runs 37 arms at 512 tokens and 12 at longer lengths. Resumable per arm. OFFSET as in explore_stack.py.
```
P=<repo>/.venv/bin/python; R=<this folder>/run_token_axis.py
$P $R --check                                                                    # CPU, passes
OFFSET=0    $P $R --model qwen3-1.7b --out DIR/p0 --articles 12
OFFSET=3584 $P $R --model qwen3-1.7b --out DIR/p3584 --articles 12               # positions only: the cache still holds 512 tokens
$P $R --model qwen3-1.7b --out DIR/profile --length 4096 --articles 6 --profile  # attention^2 by age: gives the exponent g
$P $R --model qwen3-1.7b --out DIR/long --length 4096 --articles 6               # DECIDES question 3
```
- Long texts are articles of wiki.valid.raw. `build_corpus_splits.py` lines 4-5 and 108-118 draw all sealed articles from wiki.train.raw and exclude titles found in valid or test. At least 12 articles have 4096 tokens for Qwen3-1.7B and Phi-4-mini; at least 6 / 4 have 8192.
- For `--length 4096` read KL per 64 positions, `pos:3.125:f3` against `u:3.125`: does the ratio fall or rise with position?
- The self-check (toy layer and tiny random Qwen3) covers: uniform arm equals the harness's `stack` code; bytes equal at every step; no width grows; no look-ahead; guarded tokens keep their bits; `xnew`/`xold`; resuming gives the same file; KL in pieces equals KL in one pass.
- The offline tables of section 3 use the runner's own attention function. Not run: MPS, a real model, run time and memory at 4096.
- The age weights in the runner come from tune0 and tune1 of Qwen3-1.7B; the GPU articles are different ones.

## 7. Suggested experiment order and decision rule
1. 512 tokens, four models: `stack:pos:B.25:fB` against `stack:u:B.25`. If the KL ratio is not below 1 with a clear interval, stop: `stack` has eaten the gain.
2. 4096 tokens: if bits saved at positions 2048-4095 are at least those at 256-511, the headline holds for long texts. If they fall steadily, say it is a short-context effect.
3. Retrieval and GSM8K with and without floor.
4. Give every baseline the same window and exact first token. If nothing is left of the gain then, the claim is about accounting, and the paper should say so.

## 8. Limits
One model offline, two articles, layer-local proxy, block-wise simulation of a streaming cache. Section 3 uses one article per layer. The profile and the simulation use the same two articles. No paper was read for this report: prior work is quoted from BRIEF2.md and algo-tokens/report.md.
`ladder.py` (independent errors) is kept for the shape of the ladder only; it predicts too large gains. Use `longctx.py`.
Files: cuts.py, guards.py, ladder.py, longctx.py, sim.py, tail.py, read_kl.py with their .txt / .log / .json outputs.
