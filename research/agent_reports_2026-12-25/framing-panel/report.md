# Which framing gives the strongest paper?

2026-12-25. No model was run. New here: `transfer.py`, `transfer_layers.py`, `tokens.py` (CPU, stored results only, development articles only) with outputs `transfer.txt`, `transfer_layers.txt`.
"Bits" = bits saved per value at equal mean bits, ln(KL ratio) / (2 ln 2), 95% t interval over articles. Order of models: Qwen3-1.7B / Phi-4-mini / SmolLM3-3B.
`[__]` marks a number that does not exist yet. Scores are my own judgement, 1-10, 6 = weak accept.

## 0. Verdict

Submit **E: "Where should KV-cache bits go? It depends on the quantizer."** A is its spine, D supplies the controls, C is only the strongest arm, and B's token result enters as a section, not as the headline.
As it stands today I would submit nothing: every framing scores 3-4 with a hostile reviewer. With about 40 GPU hours E becomes a solid TMLR paper and a borderline main-conference paper. I do not see a safe accept at a top venue in this data.

Three facts found while preparing this, each of which weakens a framing:

1. **B's headline is false at the budgets that matter.** Same 12 articles, measured KL, `diag`:

| mean bits | ladder minus per-head allocation, bits | ladder beyond "first token at 8 bits" |
|---|---|---|
| 2.5 | +0.01 [-0.05,+0.08] / **-0.09 [-0.14,-0.04]** / not run | not run |
| 3 | +0.22 [+0.08,+0.36] / +0.13 [+0.08,+0.17] / not run | +0.18 / +0.27 / +0.13 |
| 4 | +0.39 [+0.28,+0.50] / +0.25 [+0.20,+0.31] / not run | +0.31 / +0.35 / +0.20 |

   (The ladder and first-token arms carry the Key length correction, the per-head arms do not; it is worth 0.01-0.06 bit at 2.5-4 bits.)
   SmolLM3, whose results are not in BRIEF2, is the weakest: ladder against uniform is +0.03 [-0.07,+0.14] at 2.5 bits, +0.14 [+0.05,+0.23] at 3, +0.33 [+0.22,+0.45] at 4. Without the Key length correction the ladder loses to uniform on Qwen3-1.7B (-0.48 at 3 bits). The large token gains are at 4 bits, where uniform is already within 0.8 / 1.5 (100 x NLL) of FP16.
2. **A's and E's "allocations do not transfer between quantizers" is partly published.** RateQuant (2605.06675v2, Table 25, App. W.3; also abstract, Table 3) allocates with one quantizer's distortion curve and scores under another: on Qwen3-8B at 2.5 bits, TurboQuant's curve on KIVI gives perplexity 86.95 against 49.32 for uniform. Read through a page-reading tool, not by eye. First-round reports did not list this table. Do not claim the matrix as new.
3. **The largest effect in the data belongs to no framing A-D: a fixed memory budget over time** (arms `tc3` of ex11). See section E.

## 1. Cost basis

From file times of ex13 (28 arms) and ex11 (24 arms): one arm, 12 articles x 512 tokens, takes 0.38 / 0.70 / 0.50 min and 0.76 min on Qwen3-4B, set-up included: **2.3 min for four models**. Token rules take about 1.3 times that. Derived: 60 articles 12 min per arm; 12 texts of 2,048 tokens about 10 min; 12 texts of 4,096 tokens about 21 min (more attention work is a calculation, not a measurement).

| Block | Content | GPU hours |
|---|---|---|
| S1 | Rest of the running queue: ex9 on SmolLM3 and Qwen3-4B, ex11 on Qwen3-4B | 3 |
| S2 | KIVI (causal), QuaRot, TurboQuant: uniform and allocated, 42 arms at 512 tokens plus gradients; KIVI again at 2,048 tokens for fair bytes | 5 |
| S3 | Transfer measured with real KL: 5 x 5 quantizers, 2 budgets, with and without the Key/Value split (80 arms) | 3 |
| S4 | Axes x quantizers at 2,048 tokens: {rot, KIVI, diag, stack} x {uniform, heads, first token, ladder} x {2.5, 3} | 5.5 |
| S5 | Confirmation on the 60 sealed articles, 30 arms | 6 |
| S6 | RateQuant's allocator (gradient weights x fitted curve), `rot`, `diag`, KIVI | 1-1.5 (reviewer's estimate) |
| S7 | Old-fact tasks at 4K on Qwen3-1.7B and Phi-4-mini: pilot 1.5 h, then 2.2 h per arm (eval-design's calculation; decode speed guessed) | 15 for 6 arms |
| S8 | GSM8K, 256 questions: **no timing exists**; guess 1-2 h per arm and model | 10-20 for 5 arms, 2 models |
| S9 | Fixed budget over time at 4,096 tokens, 8 arms | 3.5 |

Text shortage: the 24 development articles hold 12,288 tokens, that is 3 texts of 4,096. S2, S4 and S9 need more development text first.
GSM8K with 256 questions can only see 5.5 to 7.8 points (80% power, 10 or 20% discordant answers); all 1,311 unused questions: 2.4 to 3.5 points.

## 2. The framings

### A. Explanation
**Title:** Layer-Wise KV Bit Allocation Mostly Repairs the Quantizer

**Abstract.** Mixed-precision KV caches give sensitive layers more bits and report gains from under one percent to several-fold. We show that much of this range comes from the quantizer. With model, text, bytes and allocator fixed, we change only the quantizer. Exact allocation over layers and between Keys and Values saves 1.02 bits per value on Qwen3-1.7B with a symmetric max-scaled code, 0.80 with better levels, 0.59 after a Hadamard rotation and 0.12 after Query-aware channel scaling. On Phi-4-mini the savings are 0.29, 0.21, 0.06 and 0.07. The unevenness between layers falls with them, although the weights do not change. KIVI's per-channel ranges flatten layers equally well, so the effect is not specific to our map. Results on two further models, on published quantizers and on sealed articles: [__]. Small gains remain, and we report them. Allocation studies should therefore include a normalized quantizer and the best uniform Key/Value split.

(Same allocator, `kl`, in all four arms; report9 on ex9. The brief's 0.73 and 0.17 / 0.11 and 0.10 use another allocator, `dp`: do not mix them. The KIVI statement rests on gradients whose KIVI error was computed with future tokens; S2 replaces it.)

**Figures.** (1) Sorted per-tensor KL, one panel per quantizer. (2) Bits saved against spread, one point per quantizer and model, KIVI and QuaRot included. (3) KL against real bytes, uniform and allocated: changing the quantizer moves the curve more than changing the allocation.

**Missing:** S1, S2, S3, S5, S6: **about 18 h**.

| Reviewer | Score | Deciding sentence |
|---|---|---|
| Hostile | 3 | "RateQuant's Tables 3 and 16 show large gains on a weak code and small ones on a good one; the authors rediscover this with a quantizer nobody uses." |
| Neutral | 5 | "The controlled experiment is clean and the spread result is new to me, but the conclusion is to stop doing something KIVI users never needed." |
| Friendly | 7 | "This explains contradictory numbers in a crowded literature and gives two controls every later paper should run." |

### B. Axes
**Title:** What Is Left to Allocate? KV Bits Across Layers, Heads and Tokens

**Abstract.** A KV-cache bit budget can be split between Keys and Values, over layers, heads or tokens. Papers usually study one axis with one quantizer. We cross the axes with quantizers at equal bytes. Under a Hadamard rotation, choosing the Key/Value split alone saves 1.51 bits per value at 3 bits on Qwen3-1.7B; after Query-aware channel scaling it saves nothing on either model tested. At 3 bits, what remains is 0.08 and 0.10 bits over layers, 0.23 and 0.16 over heads, and 0.40 and 0.27 over tokens by age on Qwen3-1.7B and Phi-4-mini. The order depends on the budget: at 2.5 bits heads match or beat token age, and on SmolLM3 token age saves only 0.14 bits at 3 bits. Protecting the first token explains about half of the token gain on Qwen3-1.7B and none on Phi-4-mini. Longer texts, retrieval of old facts and two further models: [__].

**Figures.** (1) Heat map, axes x quantizers. (2) Gain per axis against budget, with the crossing at 2.5 bits. (3) Accuracy on old facts, ladder against uniform against heads, by age of the fact.

**Missing:** S1, S4, S5, S7: **about 30 h**; S8 on top 10-20 h.

| Reviewer | Score | Deciding sentence |
|---|---|---|
| Hostile | 3 | "Recent tokens matter more in running text at 512 tokens; KVQuant, SKVQ and PM-KVQ already protect first and recent tokens, and nobody checked what happens to a fact stored early." |
| Neutral | 5 | "The crossed design is useful, but the ranking changes with budget and model, so the title promises more than the table." |
| Friendly | 7 | "The first equal-byte comparison of all axes; it tells method designers where to work." |

### C. Method
**Title:** Position-Robust, Query-Aware Codes for 2- to 4-bit KV Caches

**Abstract.** Linear maps learned for KV-cache quantization are fitted on short texts, but second moments of rotary Keys and Queries turn with position. We combine three known ideas: moments averaged over positions, rounding of Keys that minimizes the score error under the Query moment, and an exact first token. Storage and the read path do not change, apart from one stored token. Against the same diagonal map fitted at positions 0-511, KL from the unquantized cache at equal bits falls to 0.48-0.66 of its value at positions 0-511 and to 0.13-0.41 at positions 3,584-4,095, for 2 to 4 bits on four models of 1.7B to 4B parameters. Query-aware rounding without averaging increases KL by up to 1.41 times at late positions. Against KIVI, QuaRot, TurboQuant and WUSH-KV at equal bytes: [__]. GSM8K and long-context accuracy: [__]. Write cost and decoding speed: [__].

(Recomputed from ex13 on all four models.)

**Figures.** (1) KL against position for each map. (2) KL against bytes, all published quantizers. (3) GSM8K and 4K-8K tasks with FP16 and KIVI.

**Missing:** S2 at 4,096 tokens (about 10 h instead of 5), ex14 and ex15, S7, all of GSM8K (**guess 50 h and more**), one 8B model (4-6 h, download), Rust code and an idle-machine benchmark: **80 h and more, plus weeks of engine work.**

| Reviewer | Score | Deciding sentence |
|---|---|---|
| Hostile | 2 | "Position averaging is in FlagRot, PM-KVQ and Dual-QK, Query-aware rounding in SQuat, the exact first token in KVQuant; no 7B model and no speed." |
| Neutral | 4 | "The gain over the authors' own `diag` is large, but I cannot place it against any published system." |
| Friendly | 6 | "A sensible, cheap recipe with a real failure mode exposed; I would use it." |

Worst choice for this hardware. The competition runs 8B-70B models on CUDA.

### D. Evaluation critique
**Title:** Five Ways to Overstate a KV-Cache Quantizer, Reproduced in One Harness

**Abstract.** We reproduce five common choices in KV-cache quantization studies in one harness and measure how each changes the conclusion. (1) Bytes: a causal KIVI cache labelled 3 bits stores 4.98 bits per value at 512 tokens and 3.58 at 4,096. (2) Baseline split: under rotation, replacing K3V3 by the equally large K4V2 lowers KL eight-fold on Qwen3-1.7B, but raises it on Phi-4-mini. (3) Weak codes: the same allocator saves 1.02 or 0.12 bits depending on the quantizer. (4) Short calibration: Query-aware rounding cuts KL by 28% at early positions and raises it by 15% near position 4,000 (Qwen3-1.7B, 3 bits). (5) Saturated tests: the unquantized model answers all 138 needle questions, so the test cannot rank good caches. Scale ranges over grouped tokens can also read the future; its size on real models is [__]. How many published comparisons are affected: [__]. We release a checklist and the harness.

(The sign change in (4) is clear at 3 bits on Qwen3-1.7B only; at late positions the ratio is 1.04 / 0.76 / 1.03 on Phi-4-mini / SmolLM3 / Qwen3-4B. KIVI bytes: arithmetic of the `baselines` report. Needles: 60 + 48 + 30 on Qwen3-1.7B, DEVLOG.)

**Figures.** (1) Same methods, ranking before and after each correction. (2) KL ratio against position, with the sign change. (3) Questions needed to separate two caches, for NLL, KL, needles and GSM8K.

**Missing:** leakage and byte arms at 512 and 4,096 tokens (4-6 h), S7 and S8 for figure 3 (25-35 h), and a hand check of about 20 papers (no GPU). **About 35 h**; about 6 h without figure 3.

| Reviewer | Score | Deciding sentence |
|---|---|---|
| Hostile | 3 | "The worst examples are the authors' own earlier code; they do not show that one published ranking changes." |
| Neutral | 5 | "Useful checklist, each item known to experts; it needs the audit of published papers to matter." |
| Friendly | 8 | "Every reviewer in this area needs this paper." |

Best fit for an evaluation track. The audit decides it: if no published ranking flips, the score stays at 5. It also accuses named authors, so every item must be checked in their code.

### E. My choice: the quantizer decides the axis, with a time section behind a gate
**Title:** Where Should KV-Cache Bits Go? It Depends on the Quantizer

**Question.** Not "is allocation useful" but "which unevenness belongs to the model, and which to the quantizer?" The loss of a tensor is a network term times a quantizer term (theory report, Prop. 1). KVTuner (2502.04420v5, Sec. 4.5 and 5.3, read through a tool) calls layer sensitivity an inherent model property and tests no schedule under a second quantizer. RateQuant reuses one set of sensitivities for all quantizers (Sec. 3.2, same way of reading).

**Abstract.** Mixed-precision KV caches treat layer sensitivity as a property of the model. We show that it is largely set by the quantizer. Across six quantizers with identical weights, the spread of sensitivity over layers and Key/Value tensors at 3 bits ranges from 1.25 bits to 0.21 on Qwen3-1.7B and from 0.61 to 0.20 on Phi-4-mini. Two unrelated remedies, KIVI's per-channel ranges and Query-aware channel scaling, both flatten it; rotation alone does not on Qwen3-1.7B. A schedule made for the wrong quantizer can be worse than none: the schedule of a max-scaled code, used with channel scaling, is predicted to lose 0.22 bits on Qwen3-1.7B. After normalization, layers offer 0.08-0.15 bits at 3 and 4 bits, heads 0.16-0.25, and token age 0.14-0.59, most at 4 bits. Measured transfer, 2,048-token texts, old-fact retrieval and sealed articles: [__]. We give a three-step protocol for deciding where bits go.

(Layers and heads: two models; token age: three. The six quantizers are the paper's, KIVI, `rot`, `diag` and two weaker versions of `diag`.)

**New evidence for it** (offline, second order, 10 tune articles for the schedule, 24 others for the score, mean of 2.5-4 bits):

| Schedule from -> used with | Qwen3-1.7B, layers and K/V | layers only | Phi-4-mini, layers and K/V | layers only |
|---|---|---|---|---|
| own schedule (paper -> paper) | +0.68 | +0.38 | +0.18 | +0.03 |
| paper -> diag | **-0.22** [-0.25,-0.20] | **-0.29** [-0.33,-0.24] | +0.03 | -0.00 |
| paper -> KIVI | -0.64 | -0.40 | -0.16 | +0.04 |
| rot -> diag | -0.02 | -0.09 | +0.11 | +0.03 |
| diag -> KIVI | -0.06 | -0.02 | +0.00 | -0.03 |
| mid -> diag | not available | | -0.17 | -0.18 |
| own schedule (diag -> diag) | +0.15 | +0.08 | +0.11 | +0.03 |

Limits: predicted, not measured; the KIVI column uses an error computed with future tokens (`baselines` report, point 6); on Phi-4-mini schedules move freely between `rot` and `diag`. Rank correlation of tensor sensitivity with `diag` stays high within Keys (0.80-0.89 on Qwen3-1.7B), so "the ranking is random" would be false: size and Key/Value balance change most.

**The time section (opens only if the gate passes).** A device has a fixed memory budget, not a fixed bit width. Store at 8 bits, and drop low bits of old tokens when memory is full. At a budget of 3 bits x 512 tokens, KL x 1000 over the whole text is 91 / 70 / 56 for uniform 3 bits, 23 / 17 / 12 if all tokens are cut equally, and 5.2 / 4.6 / 4.5 if old tokens are cut first. In the last block, where all arms hold the same bytes, the old-first rule still saves +1.14 / +0.90 / +0.80 bits. NLL agrees: -5.58 [-8.28,-2.87] / -2.68 [-4.07,-1.30] / -1.66 [-2.47,-0.86] (100 x NLL against uniform). This is the only effect here that is large on all three models and visible in NLL, and a 16 GB machine is its natural test bed. PM-KVQ (Sec. 3.1) already shrinks a full cache in place, so the claim is the equal-memory measurement and the single cuttable code, not the idea.

**Figures.** (1) Spread and gain for six quantizers, with the weights unchanged. (2) Map of axes x quantizers x budgets. (3) KL against tokens written under one memory budget, next to accuracy on old facts. If the gate fails, figure 3 becomes the measured transfer matrix.

**Missing:** S1-S7 and S9: **about 42 h**; S8 on top 10-20 h.

| Reviewer | Score | Deciding sentence |
|---|---|---|
| Hostile | 4 | "RateQuant already shows that a mismatched curve is worse than uniform (Table 25), and the authors stop at 4B parameters." |
| Neutral | 6 | "A careful map that corrects a stated assumption of KVTuner and RateQuant, with confirmation on unseen text; limited scale." |
| Friendly | 8 | "It turns a dozen incompatible allocation papers into one picture and tells me what to do with my own quantizer." |

These scores assume the missing experiments come out as the exploratory ones did. Today subtract two.

## 3. Ranking

| | Novelty | Risk that results reverse | GPU hours | Hostile / neutral / friendly |
|---|---|---|---|---|
| **E** | medium | medium | 42 | 4 / 6 / 8 |
| D | medium-low | low | 35 | 3 / 5 / 8 |
| A | low-medium | low | 18 | 3 / 5 / 7 |
| B | medium-low | **high** (retrieval, length) | 30 | 3 / 5 / 7 |
| C | low | high | 80+ | 2 / 4 / 6 |

## 4. Minimum set, in this order

1. **S1** (3 h). No new code. SmolLM3 and Qwen3-4B decide whether "small after normalization" holds on four models.
2. **S2 + S6** (6.5 h). KIVI has never been scored in ex9: the 105 arms are `paper`, `mid`, `rot` and `diag` only.
3. **S9 plus the old-fact pilot** (5 h). This is the gate for the time section.
4. **S3** (3 h), measured transfer.
5. **S4** (5.5 h), then lock, then **S5** (6 h).
6. **S7** (13.5 h after the pilot), one allocated and one uniform arm per claim.
Total about 42 h, a week of nights. Do not run full GSM8K for E: at 256 questions it cannot see the differences claimed; report it once as a sanity check against FP16.

## 5. What would change my mind

| Result | Then |
|---|---|
| KIVI, causal and with bytes counted, gains more than 0.3 bit from layers at 2.5-3 bits | The explanation breaks. RateQuant's KIVI result at 2.5 bits (perplexity 49.32 to 14.86, mainly from separate Key/Value budgets) is the warning. Go to D |
| RateQuant's allocator, with quantizer-free weights, matches the measured schedule on all quantizers | Sensitivity is reusable after all. Drop E and A, go to D |
| Measured transfer loss is within 0.05 bit of zero on 3 of 4 models | Drop the transfer claim, submit A to TMLR |
| Old-first cutting keeps at least 0.5 bit in the last block at 4,096 tokens and loses less than 5 points on old facts | Make the fixed-budget result the headline: "Do not choose a bit width: cut when full". Compare with PM-KVQ directly |
| It loses 5 points or more on old facts | Token section shrinks to "first token and recent window"; E continues without it |
| `diag` gains over layers above 0.25 bit on Qwen3-4B or SmolLM3 | "Mostly" is wrong; report by model |

## 6. The five most damaging true sentences, and the cheapest fix

1. **"The unevenness that allocation repairs is created by the authors' own code; KIVI from 2024 is already as flat (spread 0.21 / 0.20 against 0.26 / 0.20 for `diag`), and they never measured allocation on any published quantizer."** Fix: S2, about 5 h; the patch exists in `baselines/`.
2. **"All model results come from 12-24 development articles of 512 tokens, reused in every study, with rules and arms chosen on the same data."** Fix: lock 30 arms and run the 60 sealed articles once, 6 h. Part of those articles' text already serves in stage 8; say so.
3. **"No task score exists for `stack`, for any allocated conditioned cache, or for the ladder."** Fix: old-fact pilot with 5 arms on Qwen3-1.7B, about 2-3 h, before anything larger.
4. **"The token result was measured where old tokens hardly matter, half of it on Qwen3-1.7B is the known first-token trick, and at 2.5 bits per-head allocation is as good or better."** Fix: add first-token and per-head arms to every token table (0 h for existing data) and run S4.
5. **"Quantization is simulated in PyTorch on Q4_0 models of at most 4B parameters, two of the four from one family; nothing is stored, timed or tested at 8B."** Fix: score `stack` on 24 articles in the Rust evaluator as was done for `diag` (agreement within noise at 4 and 3 bits, audit report); needs a code port, CPU only. Claim no speed. One 8B model costs 4-6 h and a download the owner must approve.

Next in line: at 4 bits uniform `diag` is within 0.5-1.3 (100 x NLL) of FP16, so most of the "bits saved" there have no visible consequence. Fix: lead with 2.5 and 3 bits, 0 h.

## 7. Not checked
Qwen3-4B on the token axis; per-head allocation on SmolLM3 and Qwen3-4B; stage 8 results; ex14 and ex15. Transfer is predicted from gradients, on two models. No GSM8K or 4K task time was measured. Venue rules and deadlines: see the `venue` agent. RateQuant and KVTuner were read through a page-reading tool; the RateQuant tool output gives 184.2 (Table 25) and 271.9 (Table 3) for TurboQuant's curve on QuaRot, so check both by eye before citing. Other prior-art statements come from the first-round reports and the briefs.
