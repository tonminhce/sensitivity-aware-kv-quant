# error-budget: where the damage sits after `tcqw`, and what is still reachable
Qwen3-1.7B offline tensors, 28 layers, both folds (main = scored on tune1, swap = scored on tune0; everything fitted on the other texts). Exploratory. First token exact.
Control reproduced: `tcqw` 57.14 / 12.52 (main), 56.55 / 12.30 (swap) x1000 at 2 / 3 bits.
Files: kl.txt, kl2.txt (stored KL), analyse.txt, analyse2.txt (splits), T_*.json + sum3.py (two last real tests). Code: kl.py, kl2.py, decomp.py, decomp2.py, decomp3.py, analyse.py, analyse2.py.
Peak memory 350 MB. Two early trials went over the 450 MB limit (0.93 GB for one layer; about 1 minute of the full run at 0.68 GB, which I stopped and rewrote). One stray `cat > /tmp/null` hung; stopped, the empty file removed.

## Verdict
One large reachable gain is left in this proxy: choose the widths of the KV heads from the reads of OLD tokens only, behind an exact window. Everything else that looks large exists only in hindsight.

## 1. Stored KL (end to end)
- Spread over blocks of 64 Query positions: top 1 / 5 / 10% of blocks hold 2-5 / 9-16 / 16-26% of the KL (ex11 three models, ex16). Ideal gain from moving bits between blocks: 0.03-0.10 bit. Killed.
- Single tokens are NOT stored, so the tail over tokens is unknown. Upper bound if tokens in a block were independent and lognormal: top 1 / 5 / 10% hold at most 15-24 / 36-49 / 50-63%. Correlated tokens would break this bound. Store KL per token in the next run.
- The same blocks are bad for all quantizers (Spearman between arms 0.65-0.76): a property of the text, not of the codes.
- NLL moves less than KL: dNLL / KL is 0.22-0.66 for the groups of arms with KL < 0.15 nats at 512 tokens (0.0-0.4 at 4096), 0.75-0.92 for KL above 0.5. At 4 bits the NLL change is often not different from 0. For arms with KL < 0.05 the ranking by NLL repeats between article halves with Spearman 0.23-0.73, by KL with 0.88-0.98. KL is the better instrument, but it overstates the loss about two times in the useful range.
- 4096 tokens (ex17, 6 texts): with the age rule at 3.125 bits KL x1000 falls from 49-84 (positions 0-255) to 14 (2048+); uniform 3.125 stays at 49.
- Fisher sum over the 448 cells 0.087 against 0.064 measured for all together (`shape`, 3 bits): the cells overlap, so formula gains are too large. ex16 confirms: `shape_head3` 55.1 against 63.9 uniform = 0.11 bit where the formula says 0.27-0.36; `shape_layer3` 63.4 = 0.01 bit.

## 2. Split of the `tcqw` error (3 bits, each cell scaled to its Fisher KL; main / swap)
| split | what carries the damage | ideal gain, hindsight | known from other text |
|---|---|---|---|
| Key / Value | 0.52 / 0.48 | - | - |
| layer | layer 0 0.195, next 0.063 | 0.17 | 0.12-0.19 (measured on the GPU: 0.01) |
| layer x K/V x head (448) | top 1/5/10% 11 / 29 / 41% | 0.36 | 0.25-0.33 |
| age of the read token | age 0: 0.35 / 0.34; ages 0-7: 0.78 / 0.79; >= 64: 0.082 / 0.080 | - | 1.25 / 1.30 (published idea) |
| attention of the read token | the 0.5% of reads with p > 0.1 carry 82-83%; p < 0.01 (95% of reads) 1% | - | - |
| Query position | top 10% of positions 14% | 0.01-0.02 | - |
| token, all cells summed | top 1/5/10% 3-5 / 11-13 / 20-22% | 0.08-0.10 | - |
| token type | newline x2.4 / 1.5, first use x1.2, function word x0.6, punctuation x0.8-1.0 | - | at most 0.02 each. Killed |
| stored vector (layer, side, head, token) | top 1/5/10% 23 / 53 / 69% | 1.46 | 0.30-0.35 from the cell |

"Massive norms": log Key norm and log Value norm enter the write-time fit with weight 1.1-1.3; together with the token's own read they add 0.24 bit, but the own read is age 0 and is free (section 3), so this is not a gain. Not separated further.

## 3. Hindsight against halves
| claim | hindsight | halves or other text | verdict |
|---|---|---|---|
| widths per stored vector, all reads | 1.46-1.47 bit | odd reads -> even reads 0.69 / 0.70, static cell 0.42 / 0.37 | mostly illusion |
| same, old reads only (age >= 64) | 2.8 / 2.7 | reads of age 1-63 added to the cell: 0.90 / 0.84 against 0.72 / 0.62 | +0.2 bit ideal |
| Key metric W per token, bound on e'We | x0.10 | odd -> even reads x0.67-0.70 / 0.61-0.64; first 64 reads -> later reads x0.91 / 0.90; old reads x0.95 / 0.88 | the odd/even gain is locality in time, unreachable |
| W of the scored article | x0.74 / 0.71 | first half -> second half x1.00 / 0.97 | killed |
| W weighted by damage, other texts | - | x1.00, mixed half and half x0.98 | killed |
| own Query as extra metric | - | without the own read x0.85 / 0.80, on old reads x0.96 / 0.94 | most of its gain is the own read, which is free anyway |
| Value shifted to cancel the Key error | removes 65-75% of Key damage | odd -> even 34-36% at 2 bits, 22-26% at 3 | reads are not known at write time; not reached |

**The newest token's own read is free.** Its Key and Value are still in registers. Real error x0.685 / 0.692 at 3 bits (28 of 28 layers), 0.684-0.695 at 2 and 4. Give it to every arm, baselines too. Methods tuned with it in the score overstate themselves.

## 4. The one that survives: head widths from old reads (real `tcqw`, window of 64 exact)
Widths 2 / 3 / 4 per KV head and side inside each layer, mean 3, chosen on the other text. Ratio to uniform 3 bits with the same window:
| widths chosen from | main | swap |
|---|---|---|
| all reads (as allocation is done now) | 1.63 (0/28) | 1.73 (0/28) |
| **old reads only** | **0.708 (26/28)** | **0.732 (26/28)** |
| hindsight | 0.626 | 0.670 |

- Without the window (only the newest token exact) it gives 0.97 / 0.98: nothing.
- Over all layers (formula, other text): 0.78 / 0.67 bit, whole bits 2-4 0.54 / 0.46; by all reads -0.09 / -0.08. The formula has overstated GPU gains 2-3 times before.
- It acts on the 8% of damage left behind the window at 512 tokens. It matters only for long contexts, where nearly all bytes are old tokens.
- At mean 2.75 the old-read widths come close to uniform 3 bits (section 5, last lines).

## 5. Two last real tests (sum3.txt)
Rescaling: multiply the decoded codes by one factor per layer and side that undoes the mean shrinkage of the scores (Keys) or of the read Values, factor from the other text. `scaleKV` = both.
```
main 2 bits: control 57.14 {'scaleK': '0.891 (28/28)', 'scaleV': '0.894 (28/28)', 'scaleKV': '0.929 (24/28)'} Keys only 0.914 (24/28)
main 3 bits: control 12.52 {'scaleK': '0.972 (28/28)', 'scaleV': '0.971 (28/28)', 'scaleKV': '0.981 (24/28)'} Keys only 0.979 (25/28)
main window 64 exact, x1000: uniform 2/3/4 [5.449, 1.081, 0.261] old-read head bits at mean 2.5/2.75 against uniform 3: 1.667 (1/28) 1.061 (11/28) at 2.5 against the geometric mean of 2 and 3: 0.742
swap 2 bits: control 56.55 {'scaleK': '0.876 (28/28)', 'scaleV': '0.884 (28/28)', 'scaleKV': '0.892 (26/28)'} Keys only 0.870 (25/28)
swap 3 bits: control 12.3 {'scaleK': '0.969 (28/28)', 'scaleV': '0.969 (28/28)', 'scaleKV': '0.974 (27/28)'} Keys only 0.968 (25/28)
swap window 64 exact, x1000: uniform 2/3/4 [5.681, 1.117, 0.264] old-read head bits at mean 2.5/2.75 against uniform 3: 1.699 (1/28) 1.141 (8/28) at 2.5 against the geometric mean of 2 and 3: 0.753
```
Keys and Values shrink the same read in the same direction, so correcting ONE side is enough; correcting both is no better or worse. The factor can be folded into the stored scale: no bytes, no decoder change.

## 6. Ranking of what is left (reachable, not tried according to the brief)
1. **Old-read head widths.** Hold the newest 64 tokens exact (or at 8 bits), then give each KV head and side its width from the damage of reads of age >= 64 only. Static table, no tags, no new decoder path beyond widths per head. About 0.2-0.25 bit on old tokens in real errors inside a layer, 0.5 by formula over all layers. KILL: 4096 tokens, positions 2048+, same window in both arms: stop if KL is not at least 10% below uniform at equal bytes on two models, or if the table from all reads does as well.
2. **One-sided scale correction on `tcqw`** (unbiased scale is published; the one-sided form for the K-V pair is what I did not find in the brief). About 0.08-0.1 bit at 2 bits, 0.02 at 3. KILL: KL of `scaleV` at 2 bits not below `tcqw` on the first 4 articles.
3. **Widths per stored vector at window exit.** Damage of its reads of age 1-63, mixed with the head table, sets the width among 2/3/4 when the vector leaves the window. +0.17-0.22 bit on old tokens before rounding to whole bits; tag 0.016 bit. Near the settled result on guards per token, so expect little. KILL offline: real error with whole bits not 10% below item 1 on both folds.
4. **Value repays the Key error at window exit.** Fit the Value shift that cancels the known Key error on the reads of age 1-63, store the shifted Value. Measured only for odd -> even reads (22-36% of Key damage, partly the shrinkage of item 2), so for real later reads it is open. KILL offline: less than 10% of the old Key damage removed on both folds.
5. **Second encoding of Keys at window exit with W from the reads seen so far.** Bound x0.95 / 0.88 on the Key error of old reads, thus at most 0.05-0.1 bit on Keys. KILL: skip it unless items 1-3 already need a second encoding.
Items 3-5 are small. None is a second trellis.

## 7. Patch for the GPU (written, NOT run)
`explore_allocation.py`, branch `A.tap`: the perturbation must act on old reads only. Instead of `key + off[0], value + off[1]`:
```
old = torch.arange(T)[:, None] - torch.arange(T) >= 64
scores = (query @ K.mT + (query @ dK.mT) * old) * scaling + mask;  p = softmax(scores);  out = p @ V + (p * old) @ dV      # K, V, dK, dV repeated per query head
```
Then `allocate(...)` on `fisher_tune.npz` as before, scored with an exact window of 64. Offline reference: `python decomp2.py [swap]` (function `layer2`, arms `alloc_old_64`, `alloc_all_64`).

## 8. Limits
One model, two articles offline, 512 tokens, layer-local errors, attention of undisturbed inputs. Cells are weighted with a Fisher estimate for `shape`, not `tcqw`. The bounds on W are high-resolution formulas; the real trellis gets less. Prior art for item 1: one web search and the texts already in axis-novelty: widths per head (RateQuant 2605.06675, KV-COBRA 2609.24298) and age rules (PM-KVQ 2505.18610, TriAxialKV 2605.17170) exist separately; I found no paper that measures head sensitivity on old reads only, but I read none of them in full.
