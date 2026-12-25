# Protocol statistics: review of the stage 7 draft, and a design for its KL-based replacement

Development data only; the sealed file was not opened; nothing ran on the GPU. All numbers are exploratory.
Files here: `kl_analysis.py` (analysis code for the new design, with self-check and simulation), `s1`..`s9` (scripts and their `.txt` output), `required.patch` (fixes for the old draft, tested end to end with synthetic articles), `test_patch.py`.
Order of models unless stated: Qwen3-1.7B / SmolLM3-3B / Phi-4-mini / Qwen3-4B. "Bit" = ln(KL ratio) / (2 ln 2).

# Part 1. New design

## 1.1 Scale
Per article i, model m, quantizer q, budget b: D = KL from the unquantized cache.

    g_i(q) = mean over b in {2.5, 3, 3.5, 4} of ln(D_uniform,b,i / D_allocated,b,i) / (2 ln 2)     [bits saved]

- **Why logs per article.** Every primary question becomes a linear contrast of ln D, so a paired t test and its interval are enough. Article difficulty cancels. The share of KL removed is 1 - 4^-g: 0.10 bit = 13%, 0.25 bit = 29%, 0.5 bit = 50%.
- **Why the relative scale.** A smaller total loss shrinks every gain in nats even when the layers stay as unequal as before. The old C2_removed (90% of the gain in nats) could pass for that reason alone. The log scale does not have this flaw.
- **The factor 2 ln 2 per bit fits the data.** With diag the summed KL tables of ex6 fall by 1.36 / 1.34 / 1.52 / 1.38 in ln units from 4 to 3 bits (law: 1.386). A fixed factor changes no test. Also report the horizontal reading (which uniform budget reaches the same KL) as a check.
- **Averaging the four budgets gives one number per article and model**, so there is no multiplicity over budgets. Gains per budget are secondary, with Holm over the 4 budgets.
- **Ratio of mean KL** ln(sum D_u / sum D_d) is a sensitivity analysis (delta method). Simulated coverage at n = 60 is 0.942 to 0.949, against 0.949 to 0.956 for the t interval on logs (`s7.txt`). It is driven by hard articles and has no finite target when the log ratios have heavy tails.

## 1.2 Primary tests (per model, one-sided 2.5%)
| | Test | Meaning |
|---|---|---|
| P0 control | lower 95% limit of g(before) > 0 | the allocator gains where it should |
| P1 mostly | g_i(after) - 0.5 g_i(before): upper limit < 0 | the map removes more than half of the bits. "Mostly" = more than half |
| P2 small | upper limit of g(after) < 0.25 bit | what is left is worth less than half a step between two uniform budgets (6 to 10% of the payload) |

- `after` = diag. `before` = **mid** (same codes and clipping, no map).
- The kept fraction g(after)/g(before) gets a Fieller interval: all c for which the t test of g(after) - c g(before) does not reject. Same machinery as P1. Simulated coverage 0.949 to 0.952. It can be unbounded when g(before) is near 0; P0 screens that.
- **Heads are a separate claim**: P0 and P2 with g(per-head allocation).

## 1.3 Multiplicity
- Main claim: P0, P1 and P2 together on **at least 3 of 4 models**. Tests joined by "and" need no correction. With 2.5% per model, a false "at least 3 of 4" has probability at most 5%: at most two false models can tip it. Simulated on the edges: 4.7 to 5.4% (2,000 runs, standard error 0.5 points).
- At 5% per model, as in the old draft, it was 9.4% (`s4.txt`).
- Main claim and heads claim are two claims, each at 5%. State that no joint control is made. Everything else is secondary with intervals only.

## 1.4 Decision table (coded in `verdict`)
| Outcome | What the text may say |
|---|---|
| P0 fails on 2 or more models | No claim about allocation. The control failed |
| P0, P1, P2 on 3 or more | "On these models allocation mostly makes up for missing conditioning; y bits remain" |
| P0, P2 on 3 or more, P1 not | Only "less than 0.25 bit is left with diag". Not that the map is the reason |
| lower limit of g(after) > 0.25 bit on 2 or more | Refuted. The remaining gain is the result |
| anything else | "Not shown", with the intervals. Never "no gain" |
| lower limit of g(after) > 0 on any model | The text must say "x% of the KL is still removed on model M". Expected on most models |
| layers pass, heads do not | The claim is limited to layers |
| budgets disagree (Holm) | The claim names the budgets where the gain is below 0.25 bit |

**Never write "unnecessary" or "no gain".** Development data predict a small positive remainder.

## 1.5 Secondary arms: how to read them
- **Allocation fitted on the scored articles.** It is an upper bound only for the additive second-order model, not for every allocation. Call it "in-sample allocation". If its upper limit is below 0.25 bit, the text may add that a better estimate of the same sensitivities would not help. Fit it only after all other arms are scored, and declare that step in the lock.
- **Shuffled layers.** One permutation is one draw. Use at least 5, the same ones for every quantizer, and average ln D over them. One budget (3 bits) is enough.
  - allocated > uniform > shuffled: the identity of the layers matters.
  - allocated = shuffled > uniform: only the mix of bit widths matters.
  - all equal: nothing to allocate.
- **rot, diag0.25, diag0.5, diag** form a dose series. Test the slope of g against the exponent (0, 0.25, 0.5, 1) per article, one t test per model.
- **NLL in nats** stays as a secondary table, because the practical size of all this is small at 3.5 and 4 bits.

## 1.6 Expected values and power
Bits saved, mean over the budgets, from the KL tables of ex6 (`s8.txt`; 5- and 6-bit entries interpolated, in-sample on 3 tune articles):

| | paper | mid | rot | diag |
|---|---|---|---|---|
| Qwen3-1.7B | 1.74 | 1.63 | 0.88 | 0.14 |
| SmolLM3-3B | 0.30 | 0.50 | 0.21 | 0.17 |
| **Phi-4-mini** | 0.36 | 0.35 | 0.44 | **0.36** |
| Qwen3-4B | 2.35 | 0.69 | 0.34 | 0.08 |

**Phi-4-mini is predicted to fail P1 and P2**, so the claim would need all three other models. In the NLL of 24 articles the gain on Phi-4-mini did shrink (2.5 bits: 0.31 with mid, 0.14 [0.05, 0.25] with diag; 3 bits: 0.36 and -0.09), so the table may mislead there. ex9 will decide; do not lock before it.

Real gradient data (ex9, Qwen3-1.7B, 10 tune articles, allocation fitted on the other articles, second-order KL, `s9.txt`):

| | rot | diag0.25 | diag0.5 | diag | kivi |
|---|---|---|---|---|---|
| layers | 0.48 | 0.29 | 0.23 | **0.14** | 0.24 |
| layers, in-sample | 0.51 | 0.33 | 0.28 | 0.18 | 0.29 |
| shuffled (5 draws) | -0.35 | -0.25 | -0.16 | -0.12 | -0.09 |
| heads | 0.59 | 0.42 | 0.35 | **0.25** | 0.38 |

- SD over articles: 0.02 to 0.09 bit. The 95% half-width at n = 60 would then be about 0.02 bit. The SD of the true forward KL is not known yet and is probably larger.
- The dose series is monotone. Shuffled layers are worse than uniform.
- Heads sit exactly at the 0.25 cap on this model: undecidable there.

Power of the main claim (simulation, 2,000 studies):

| Truth | SD 0.11 bit | SD 0.23 bit |
|---|---|---|
| table values above | 1.00 | 0.61 |
| same, Phi-4-mini as in the NLL | 1.00 | 0.98 |
| before 0.4, after 0.15 everywhere | 0.88 | 0.10 |
| refuting: after 0.40 everywhere (verdict "refuted") | 1.00 | 1.00 |

General rule at n = 60: a one-sided 2.5% test finds a distance of 0.37 SD from the threshold with 80% power (`s7.txt`). **Recompute with the ex9 SDs. If a contrast has an SD above 0.2 bit, add neutral constants for that arm.** 60 articles are enough otherwise.

## 1.7 Changes to `research/explore_allocation.py` before a lock
Required:
1. **No `mid` quantizer** (QUANTIZERS, near line 40). Without it, before and after differ in codes, clipping and map together. Add `"mid": ("none", "mid+clip")`.
2. **Allocator and bit menu differ between before and after.** `dp` uses gradients and bits 2-6, 8; `kl` uses 3 articles and bits 2, 3, 4, 8, and is the only one for `paper`. Measure forward KL tables with 5 and 6 bits for `mid` and `diag`, and use the same allocator on both sides. If two allocators are tried, pick per quantizer on development data and say so.
3. **Line 213: `best` is fitted on all 24 validation articles but scored on the first 12.** It is then not in-sample. Fit on exactly the scored articles: pass the article count to `tables` and use `z[:articles]`.
4. **Line 231: one permutation per arm, drawn from a shared generator**, so it changes with the list of quantizers. Draw 5 permutations once, before the loop.
5. **Resume can mix schedules.** `done["bits"]` is never compared with the new arms. Add `assert done["bits"] == json.loads(json.dumps({k: v[1] for k, v in arms.items()}))`.
6. **Line 268: the result file is overwritten in place.** A crash during the write destroys all finished articles. Write a temporary file, then `replace`.
7. **Reject KL that is zero, negative or not finite** (done in `kl_analysis.interval`).
8. **Measure the floor:** one arm with the diag map and 16 bits, and one repeat of diag 4,4 with constant 1.1. A floor adds to both KLs and pulls every ratio towards 1. If it exceeds 5% of the KL at 4 bits, drop 4 bits from the primary average.

Optional: uniform splits 2,3 / 3,4 / 6,2 (a missing better split overstates the gain, which works against the claim); a second Hadamard seed; a second text source.

Cost: from the ex6 log one arm takes about 32 / 50 / 63 / 70 s for 24 articles, so 60 articles on all four models take about 9 minutes per arm. mid, rot and diag with uniform, layers and (rot, diag) heads at 4 budgets = 32 arms; plus in-sample 4, shuffled 5, kivi 8, paper 8, references 4 = 61 arms, about 9 hours. The KL readout and the gradient sweeps are not timed.

## 1.8 To state in the lock
- Best uniform split, allocations, allocator choice, cap, "half", and the four budgets were fixed on development data.
- The 60 articles serve as text in stage 8. The draft said "no earlier run has used" them, which is no longer true.
- Models are fixed, not sampled: two of four are Qwen3. "At least 3 of 4" is about these models.
- Which arm or model failure counts as "fails". No arm is repeated because of its value.
- Lock only when no queued script will overwrite `research/explore_kv_transforms.py`; the hash check would stop later models.

# Part 2. Why the old draft must not be locked

1. **The 4-bit test can hardly fail.** Uniform 4-bit with diag is +0.54 [-0.35, +1.42], +0.70 [+0.36, +1.05], +1.18 [+0.76, +1.60], -0.34 [-0.86, +0.17] from FP16 (100 x nats, ex5). The margin is 1.0. Moving from 4 to 3.5 bits costs 0.18 / 0.61 / 0.44 / -0.06, so the margin is wider than half a bit.
2. **The margin equals the effect published by others.** RateQuant (arXiv 2605.06675v2, Table 3, https://arxiv.org/html/2605.06675v2) reports for QuaRot at 4 bits 9.71 to 9.62, 10.78 to 10.68, 13.82 to 13.68, i.e. 0.93 / 0.93 / 1.02 in the same unit. Read twice through a machine summary of the HTML, not by eye. The table gives no error bars.
3. **Before and after used different budgets.** The gain was shown at 3 bits, its absence at 3.5 and 4. At 4 bits the paper quantizer has no gain on SmolLM3 and Phi-4-mini either (-0.23, +1.11).
4. **A missing value passed as significant.** With one NaN loss the sign-flip p value is 1e-5, because comparisons with NaN are false (`test_orig.py.txt`, last line).
5. **"At least 3 of 4" at 5% per model has 9.4% error**, not 5%.
6. **"C2 fails, so the remaining gain is the result"** treats an undecided test as a finding. No verdict was computed in code.
7. **Equivalence also failed when allocation was worse than uniform**, which does not contradict the claim.
8. Result file overwritten in place; no environment record.

What was fine:
- **Sign-flip test.** With the skew of the development differences its true size at nominal 5% is 1.6 to 6.4%, the same as the t test (`s2.txt`). Dividing by the standard error changes nothing for one sample.
- **Four constants against one.** No bias: the losses are averaged, not the predictions, and the constant has no main effect in 12 of 12 cells (largest F(3,69) = 1.79, 5% limit about 2.7). It only changes the variance.
- **Best split chosen on development data.** Works against the claim.
- **Superiority power** was 0.97 or more for C1, C2_removed, C3, C4 and C5 at the development means. The weak cell was C2 at 3.5 bits on Qwen3-1.7B (0.22 with one constant).

`required.patch` repairs points 2 to 8 in the old script, for the case that an NLL study is still wanted. It applies to the file with sha256 2bc537ea..., which is unchanged.

# Not checked
- Forward KL per article: no ex9 `arms` output existed. Its SD, the floor and the power figures must be updated from it.
- Gradient data exist for one model and 10 articles only, and are second-order and additive.
- `kl_analysis.py` was run on simulated data only.
- Whether per-head allocation with diag passes the cap on the other three models.
