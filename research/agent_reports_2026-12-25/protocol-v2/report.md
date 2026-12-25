# Confirmatory protocol v2: which axis of KV bit allocation is still worth bytes?

Draft, 2026-12-25. **Do not lock yet** (section 9). Sealed data were not opened, nothing ran on the GPU, no model was loaded.
All numbers are exploratory: 12 development articles of 512 tokens. "Bit" means bit-equivalent = ln(KL ratio) / ln 4: 0.10 / 0.25 / 0.5 bit = 13 / 29 / 50% of the KL removed.
Models: Q1.7 = Qwen3-1.7B, S = SmolLM3-3B, P = Phi-4-mini, Q4 = Qwen3-4B.

## 1. What the data say about the two claims
1. **Claim 2 is at risk at 3 bits.** On SmolLM3-3B (`ex11/tokens_smollm3-3b.json` in the scratchpad, finished today, not in the repo) token widths gain only 0.14 [0.05, 0.23] over uniform widths with the same length correction, against 0.40 on Q1.7 and 0.27 on P. A layer gain of 0.1 there leaves nothing. At 4 bits the gain is 0.35 [0.23, 0.46]. The protocol therefore tests 4 bits first.
2. **Claim 1 holds at 3 bits on the two models measured, and cannot hold at 4 bits on Phi-4-mini**: there the old quantizer gains 0.02 from allocation, and its layer schedule is worse than uniform K5V3 (-0.13). A mean over budgets would hide this, so each budget is tested alone.
3. **"Many bits saved" with the old quantizer at 3 bits is broken to less broken.** KL per token of `paper` on Q1.7: 7.0 (K4V2), 2.9 after allocation; `diag` uniform: 0.098. On P: 1.96, 0.72, 0.071. The text must print these.
4. The layer gain with `diag` does not hide behind a noisy allocator. Fitted on the scored articles themselves it is 0.12 / 0.12 (Q1.7, 3 / 4 bits) and 0.11 / 0.10 (P). Tokens still beat that by 0.33 / 0.52 and 0.18 / 0.37 (`crossfit.txt`).
5. The token gain grows along the text: about 0 in the first 128 tokens at 3 bits, 0.4 to 0.6 in the last 64. The size of claim 2 belongs to texts of 512 tokens.

## 2. Design
- **Unit** article; **score** KL from the unquantized cache per token; **every test** is a t test on a contrast of ln KL per article. All contrasts, bounds and sentences are in `protocol.json`; `analysis_v2.py` has no decision of its own.
- **Budgets** 3 and 4 bits. 2.5 and 3.5 have no K=V reference, and at 2 bits a menu that starts at 2 leaves nothing to allocate.
- Each side is measured against the reference that works against the claim. Tests joined by "and":

| Step | A model passes if all hold |
|---|---|
| **A3**, then A4 | many: `paper` layers save > 0.25 bit against *every* uniform split of the budget (control). few: `diag` layers save < 0.25 bit against K=V. less than half: `diag` gain - 0.5 x `paper` gain < 0. The last two for both allocators |
| **B4**, then B3 | tokens beat every uniform split by > 0.10 bit (control), and beat the layer schedule by > 0.10 bit for both allocators, each with its own codes, with the length correction, and with the nested codes of the token arm |
| BH4, after B3 | tokens beat per-head allocation at 4 bits (> 0) |
| **C** (optional) | `stack` beats `diag` and `diag` with exact first token by > 0.20 bit at 3 and 4 bits, near and far |

- **Margins.** 0.25 bit is half of the smallest layer-uniform step (K4V3 against K4V4). 0.10 bit is twice the shift caused by things that are not the axis: choice of tuning articles SD 0.04 to 0.06 (section 4), nested codes 0.01 to 0.05, length correction -0.01 to 0.06. Both were chosen knowing the development data; the lock must say so.
- **Multiplicity.** A claim needs 3 of 4 models. It can be false and still pass only if one of at most two false models passes: at most 2 alpha. Three claims at one-sided alpha = 1/120 per model give at most 5% for the whole study, under any dependence. Steps run in fixed order and need no correction. Simulated on every edge: at most 0.0188 per step against 0.0167 allowed (6,000 studies, standard error 0.0017, largest of 12 edges).
- "Refuted" uses alpha divided by the number of tests, because one wrong side is enough.

## 3. Power (4,000 simulated studies per cell)
Pass rate per model in the order Q1.7 / S / P / Q4, then "at least 3 of 4". Covariance between arms from the 12 articles.
**Stand-ins:** S and Q4 have no layer arms yet. For A, S is like P and Q4 like Q1.7. For B, S has its measured token gain and an assumed layer gain of 0.10. Layer arms with length correction or nested codes were never run; I used the ratio of the uniform arms.

| Step | 40 articles | 60 articles |
|---|---|---|
| A3 | 1.00 on all, **1.00** | 1.00 on all, **1.00** |
| A3, pessimistic | .53/.64/.63/.56, **.46** | .76/.83/.83/.77, **.81** |
| A4 | 1.00/0/0/1.00, **0** | the same: ends as "control failed" |
| B4 | 1.00/.87/1.00/1.00, **1.00** | 1.00/.98/1.00/1.00, **1.00** |
| B4, S layer gain 0.15 and Q4 like S | .39/.40 for S and Q4, **.63** | .62/.64, **.86** |
| B4, pessimistic | .85/.88/.89/.85, **.91** | .96/.98/.98/.96, **.99** |
| B3, Q4 like Q1.7 | .99/0/.76/.99, **.75** | 1.00/0/.93/1.00, **.93** |
| B3, Q4 like P | .99/0/.76/.77, **.58** | 1.00/0/.93/.93, **.87** |
| B3, Q4 like S | **0** | **0** |
| C, measured on all four | 1.00 on all, **1.00** | 1.00 on all, **1.00** |
| C, pessimistic | **.14** | **.50** |

Pessimistic = half of the distance to every bound is real, spread x 1.5, Student t with 5 degrees of freedom.
- **Take all 60.** 40 is enough for A3, B4 and C as measured, but not for B3 or the pessimistic A3.
- Margin of B at 60 articles, Q4 like P: B3 has .87 at 0.10, 1.00 at 0.05, 0 at 0.15. B4 has 1.00 at all of them (`sens.txt`).
- Cap of A at 60: 0.20 gives 1.00 (pessimistic .17), 0.15 gives .51.

## 4. What the intervals do not cover
Choice of the tuning articles. Resampling the 10 tuning articles moves the layer gain with `diag` by SD 0.05 / 0.04 (Q1.7, 3 / 4 bits) and 0.04 / 0.06 (P); with 3 articles 0.05 to 0.08. The standard error over 60 articles is about 0.015. More tuning articles do not clearly raise the gain (second-order KL, 10 against 33 articles: 0.16 / 0.17, 0.19 / 0.19, 0.05 / 0.11, 0.17 / 0.14, all with wide intervals).

## 5. Where ex11 differs from ex9, and one runner for both axes
The uniform `diag` arms agree to the last digit (3,3 and 4,4 on 12 articles), so score, maps and texts are the same. The rest is not:

| | ex9 (layers) | ex11 (tokens) | Measured effect |
|---|---|---|---|
| Codes | made for each width, clip search | nested: sign + 7 bits, cut to b | nested uniform 3 bits against 3,3+u: -0.04 / -0.01 / -0.05 (Q1.7 / P / S) |
| Key length correction | none | in every token arm | uniform gains 0.05 / 0.02 / 0.03 at 3 bits. **Without it tokens lose 0.43 bit on Q1.7** and gain only 0.17 on P and 0.02 on S |
| Scale after a cut | - | computed from the *original* vector, which a real cache no longer has | not measured; favours tokens |
| Menu | 2-6, 8 (`dp`) or 2, 3, 4, 8 (`kl`) | 1-8 | at 3 bits 6 of 512 tokens end at 1 bit, at 4 bits none (`widths.txt`) |
| 8-bit cap | in the menu | in the code | binds for the first token only; for all tokens in the `tc` arms |
| Budget | same at every step by construction | mean bits x tokens present, whole cache, at every step; left over 0.0 | equal. **`tc` arms hold more bits than uniform early on: not equal bytes, excluded** |
| Where the rule comes from | 3 or 10 tuning articles of each model | age ladder set by hand on 2 articles of Q1.7, used for all models | probably costs tokens gain on other models |
| Cost not in the bytes | none | cache rewritten every 64 tokens | must be reported |

**One runner.** One function gets the width of every (layer, side, head, token) at each 64-token step; an arm is only a rule that fills this table.
1. Same maps, menu {2,3,4,5,6,8}, 16-bit scale per vector and first token inside the budget, for all arms.
2. Layer arms are scored in three forms (own codes, + length correction, + nested codes). Tokens must beat all three.
3. A cut may use only what is stored: length factor from the code before the cut.
4. Sensitivities from one procedure (`kl`): KL with one cell quantized, same 3 tuning articles, then the exact optimum. Cells are 2 x layers for the layer axis and 5 ages x K/V for tokens (first token; block age 0, 1, 2, 3 or more). `ex6` has widths 2, 3, 4, 8; **5 and 6 are missing and must be measured**, or the layer axis is held back at 4 bits (skeptic, section 3).
5. The second allocator `dp` (gradients, all 34 development articles) exists only for `diag` layers, where it makes both claims harder. It fails for `paper`, whose errors are too large.
6. The runner writes payload bits per step for each arm. `analysis_v2.py` refuses an arm above its budget.
7. The fixed ladder of ex11 stays as a secondary arm.

## 6. Decision table
| Outcome | What may be said |
|---|---|
| A3 supported | "At 3 bits allocation over layers and K/V removes most of the loss of the old quantizer and less than 0.25 bit with the conditioned one", naming the models, plus what is still saved |
| ... and `diag` gain - 0.5 x `mid` gain below 0 on 3 models | may add "the map is the reason" (`mid` = same codes, no map). On P this is undecided now: -0.04 [-0.11, 0.03] |
| A3 supported, A4 control failed (**expected**) | "At 4 bits the old quantizer gains from allocation on the Qwen3 models only" |
| A3 refuted | The remaining gain is the result; no claim about conditioning |
| A3 control failed | The experiment says nothing about conditioning |
| B4 and B3 supported | "On running text of 512 tokens, bits chosen by token age save more than bits chosen by layer, at 3 and 4 bits and equal bytes" |
| B4 supported, B3 not | The headline names 4 bits only |
| B4 refuted or not shown | The headline "bits belong to tokens, not to layers" is dropped; intervals stay in a table |
| BH4 not supported | "not to layers", never "only to tokens" |
| C supported / not | General sentence / per cell with intervals only |
| A model does not finish | Counts as not passed and is named. No arm is repeated because of its value |

**Never write:** "layer-wise allocation is unnecessary / useless / gives no gain"; "not significant, so equal"; "saves x bits" without the ladder reading (which uniform width reaches the same KL, no 4^-b law needed); "bits belong to tokens" without "on running text of 512 tokens"; a mean over budgets in place of the budget tested; "first" for age ladders, position-averaged moments or "weak quantizers gain more".
Forced sentences in every outcome: `always_write` in `protocol.json`, among them what heads still save (0.16 to 0.25 bit now).

## 7. GPU hours (from file times of ex9, ex11, ex13; the CPU study ran at the same time)
Seconds per arm and article, plain / token / stack: 1.3 / 2.5 / 1.9 (Q1.7), 2.1 / 3.2 / 2.5 (S), 2.7 / 4.1 / 3.5 (P), 3.0 / 4.5 / 3.8 (Q4; token value scaled, not measured).

| Work | Hours |
|---|---|
| Widths 5 and 6 for the `kl` tables, 4 quantizers, 3 articles | 4.1 (`paper` and `diag` only: 2.0) |
| Age tables | 0.7 |
| Rehearsal on 12 development articles | 3.0 |
| **Main run, 60 articles, 90 arms**: 2.3 / 3.4 / 4.4 / 4.8 | **14.9** (only primary tests and the ladder, 54 arms: 8.8) |
| Total | **about 23** (smallest version about 13) |

Not included: writing and checking the runner, and the queued ex9, ex11 and ex14.

## 8. Files and commands
- `protocol.json`: written by `make_protocol.py`, which holds all constants. Nulls are for the lock script: hashes of runner, harness, analysis, data and weights, article ids, schedules, age weights.
- `analysis_v2.py`: `DIR` confirmatory (stops while a null is left, after any change of the script, or if an arm exceeds its budget); `--exploratory REPO [--extra DIR]`; `--self-check`; `--power REPO --extra DIR`.
- Input: `DIR/<model>.json` = {"protocol_sha256", "mean_bits": {arm: x}, "rows": [{arm: [kl, nll]}]}.
- Outputs kept: `selfcheck.txt`, `exploratory.txt`, `power.txt`, `sens.txt`, `crossfit.txt`; scripts `sens.py`, `crossfit.py`, `widths.py`, `explore_dp.py`.
- Self-check passed. It covers supported, refuted, control failed, incomplete and gated outcomes from simulated KL, NaN and zero KL, an open protocol, a locked run on disk and an arm above its budget.
- On the exploratory files (12 articles, tests with unmeasured arms left out): C passes on all four models; A3 and B4 pass on Q1.7 and P; B3 on neither (12 articles are too few: 0.28 [0.10, 0.46] and 0.16 [0.07, 0.25] against 0.10).

## 9. Decisions for the owner
1. **When to lock.** After ex9 on S and Q4 and ex11 on Q4. B3 depends on Q4 alone.
2. **Articles:** all 60 (recommended), or 40 and keep 20 sealed.
3. **Margin of claim 2:** 0.10 (recommended) or 0.05, which makes B3 much safer but is about the size of one SD of the tuning noise.
4. **Order of claim 2:** 4 bits first (recommended), because of S. Then a failure at 3 bits limits the headline and does not kill it.
5. **Cap of claim 1:** 0.25 bit (recommended).
6. **Old quantizer in claim 1:** `paper` (recommended, `mid` secondary), or both required. With both, P is on the edge at 3 bits (section 6).
7. **Token rule:** age only (recommended, no side information), or age x past attention, better in ex11 at 3 bits (KL x1000 48 / 37 / 44 against 54 / 45 / 48 on Q1.7 / S / P) but with 11 bits per token and layer.
8. **Claim C in this lock or later.** Without it alpha per model rises from 1/120 to 1/80. If `stack` becomes the method of the paper, A and B should be asked for `stack` too; ex14 has to come first.
9. **Full or small run** (23 or 13 hours).
10. **Retrieval.** Claim 2 gives old tokens 2 to 3 bits. Without a retrieval or GSM8K test beside it a reviewer will reject the headline. That needs its own lock.

## 10. Not checked
- The runner does not exist. Layer arms with length correction or nested codes, tokens and layers together, per-model age weights and causal cuts were never measured; their power is a guess from stand-ins.
- Layer arms on S and Q4, token arms on Q4, K6V2 for all quantizers. If K6V2 is good for `paper`, "many" at 4 bits shrinks.
- The ladder reading was tested on simulated data only; the exploratory files lack uniform 5, 6 and 8 bits.
- Texts longer than 512 tokens. "Far" is the same 512 tokens moved to position 3584, not a long context.
- Stage 8 used the same 60 articles as retrieval documents. The lock says so.
