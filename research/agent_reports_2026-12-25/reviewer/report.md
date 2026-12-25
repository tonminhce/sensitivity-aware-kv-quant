# Review of the planned paper: "Is layer-wise KV bit allocation necessary, or does it hide a weak quantizer?"

What I read: `paper/journal_draft.tex` (all), the 2026-12-24 Mac entry of `DEVLOG.md`, `paper/revision_notes_vi.md`, `research/run_stage7_conditioning.py`, `explore_v8.py`, the stage 8 protocol, and `LIMITATIONS.md` and `NOVELTY_ANALYSIS.md` in part (many long lines cut). On the web: Tables 3, 7, 19, 20, 25 and 33 of RateQuant and Table 1 of WUSH-KV, parsed from the HTML; the RateQuant Appendix M.4 text and numbers from the same HTML; other parts only as machine summaries (marked).
What I computed: `check_ex6.py`, `check_more.py`, `check_predictor.py`, `check_ladder.py`, `check_constants.py` in this folder. They read only `benchmarks/exploratory/ex5_*` and `ex6_*` (development articles). All losses below are 100 x mean NLL per token. Model order: Qwen3-1.7B / SmolLM3-3B / Qwen3-4B / Phi-4-mini.

## 0. Five findings that decide the paper

**F1. Two of the drafted primary tests of stage 7 can hardly fail.** Fix this before the lock.
- `C2_after` asks whether allocation gains less than 1.0 at 4 and 3.5 bits (`run_stage7_conditioning.py:37,95`). The *whole* loss of the conditioned layer-uniform arm against FP16 is +0.54 / +0.66 / -0.33 / +1.27 at 4 bits and +0.73 / +1.27 / -0.38 / +1.70 at 3.5 bits. On most cells even an allocator that recovers all of the loss passes as "no gain". Only noise, or an allocation that does harm, can fail the test there.
- `C2_removed` asks whether the 3-bit gain after conditioning is below 10% of the gain before (`:96`). On the development data the limits are 41 / 3.8 / 52 / 12, and the whole 3-bit loss left is 2.87 / 3.07 / -0.03 / 3.38. It would pass on every model even with a perfect allocator, because the reference arm has collapsed.

**F2. In relative units the picture is weaker, but it is real.** Share of the loss of the best layer-uniform split that the measured allocation removes:

| Mean bits | Paper quantizer | Hadamard (`rot`) | Diagonal and Hadamard (`diag`) |
|---|---|---|---|
| 4 | 98 / 3 / 99 / -8% | 100 / 49 / 28 / -14% | 23 / 54 / n.a. / 2% (loss near zero) |
| 3.5 | 85 / -7 / 96 / 8% | 77 / -6 / 58 / -15% | 53 / 20 / n.a. / -32% (loss near zero) |
| 3 | 64 / 59 / 84 / 65% | 56 / 9 / 18 / 13% | **103** / 22 / n.a. / -13% |
| 2.5 | 55 / 35 / 56 / 48% | 90 / 19 / 51 / 15% | -8 / 17 / 17 / 18% |

n.a.: the layer-uniform arm is not worse than FP16. The honest sentence today is: "before conditioning, allocation removes 35-84% of the loss at 2.5-3 bits; after it, mostly 0-20%, with one model at about 100%". The point estimates at 2.5 bits agree on three models, so a reviewer will not accept "no gain".

**F3. RateQuant already prints the headline.** The brief lists its Theorem 3 and Table 3, not its Appendix M.4 (arXiv 2605.06675v2, https://arxiv.org/html/2605.06675v2).
- Table 16 there uses symmetric per-token codes, the same type as the quantizer of the old paper. Qwen3-8B, uniform to allocated: 18.76 to 10.82 at 4 bits and 38.42 to 14.85 at 3.5 bits (FP16 9.53). The text calls this "the weakest quantizer tested" and explains the large gain by the large error.
- Table 3 there: with KIVI or QuaRot at 3.5-4 bits allocation is worth 0.7-2.3%. That is the 4-bit half of the new claim. At 3 bits it is still worth 11% with QuaRot and 4.6-9.5% with TurboQuant, and at 4 bits 2.7-3.5% with TurboQuant, which also rotates.
- A machine summary of its Section 4.5 adds two conditions: allocation needs unequal sensitivities and enough remaining loss.
- WUSH-KV Table 1 (https://arxiv.org/html/2609.38121): Qwen3-8B at 4 bits, any rotation 9.77, FP 9.72. Uniform 4-bit after rotation is a solved case.
- What is left as new: the unequal sensitivity is a property of the *quantizer*, not of the model. RateQuant lists it per model from gradients (Table 19, AM/GM 1.92 for Qwen3-4B). Here the measured spread on that same model goes from 3.40 to 0.17 bits when only the quantizer changes. I did not check whether RateQuant fits its distortion curve per head.

**F4. The allocator is handicapped at 4 bits and unproven elsewhere.**
- `measure` uses only 2, 3, 4 and 8 bits (`explore_v8.py:401`). A tensor above 4 bits must jump to 8 and pay with four others. With 5, 6 and 7 bits added (log-linear between the measured 4 and 8 bits; the measured slope there is 0.99 of the 4^-b law), the KL cut that the dynamic program itself predicts at 4 bits with `diag` rises from 8 / 7 / 0 / 21% to 22 / 25 / 15 / 35%. At 3 bits and below the ladder does not matter. RateQuant Table 20 also finds that a wider bit range helps.
- With 5 bits available, layer-uniform K5V3 is predicted to beat `dp4` on Qwen3-4B with `rot`. The layer-uniform side is handicapped too.
- On Phi-4-mini the allocator's own model is wrong: with `diag` it predicts a 42% cut at 3 bits and the loss gets worse (-13%); with `rot` at 4 bits it predicts 48% and gets -14%. "Allocation does not help" and "this additive allocator from three articles does not help" cannot be told apart.

**F5. The predictor does not yet predict where it matters.** Predicted against realised bits saved, Spearman: 0.85 (paper quantizer, 16 cells) and 0.82 (`mid`, 16), but 0.24 (`rot`, 15), -0.52 (`diag`, 12) and 0.00 (`rot` and `diag` together, 27). The absolute size is right (`diag`: 0.15 bits predicted on average, 0.14 realised in the median), the ranking is not. A paper sold on a predictor would fall on this plot. More positive: summed single-tensor KL ranks the loss of the conditioned arms well (Spearman 0.88), and KL follows 4^-b almost exactly after conditioning (slopes 0.96-1.00, against 1.4 between 2 and 3 bits before).

## 1. Three reviews
Scale of NeurIPS, 1 (strong reject) to 6 (strong accept). Scores are for a paper with ex2-ex8 and stage 7 as drafted.

### Reviewer 1, quantization. Score 2, confidence 5
**Strongest reason to reject.** The "weak quantizer" is the authors' own: symmetric, one absmax scale per token, 15 levels, no protected first tokens. RateQuant calls that type the weakest it tested and already reports the large gain there and the small gain with better quantizers at 3.5-4 bits. Conditioning is QuaRot plus the diagonal of WUSH-KV, so the method is not new. In the one regime where the question is open (2-3 bits), the paper has a coarse allocator, and RateQuant reports 8-19% at 2.5 bits on top of rotation.
Further points:
- One Key tensor, layer 0, carries 86% / 98% of the summed KL on the two Qwen3 models. "Allocation fixes a weak quantizer" may only mean "protect the Keys of layer 0", or even "do not quantize the first token".
- The collapse is far larger than published: +755 and +635 at 4 bits here, against about +68 for symmetric per-token codes on Qwen3-8B (RateQuant Table 16) and +16 with no transform (WUSH-KV Table 1). Other models and settings, but the gap needs an explanation.
- "Layer-uniform" hides an allocation. The best 3-bit split is K4V2 on Qwen3-4B (-0.03, against +4.01 for K3V3) and K3V3 on the other three. No fixed split wins on all four models.
- Nominal bits are not bytes: with the FP32 scale, "4 bits" is 4.25 (30,464 bytes per token over 57,344 values). KIVI-style headers differ. Curves must use bytes.

**What changes the score.** (a) Paper quantizer with the first 1 and 4 tokens unquantized. (b) RateQuant's allocator (gradient weights, per head, separate Key and Value budgets) on `rot`, `diag` and KIVI at 2.5, 3 and 3.5 bits with codes 2-7. If its gain shrinks from `rot` to `diag` on at least three models: 4. If not, the claim is false and I stay at 2.

### Reviewer 2, systems. Score 2, confidence 4
**Strongest reason to reject.** No deployment number supports either answer. If layer-uniform bits are "enough", the benefit is a simpler and faster cache, and that is not measured: no decode or prefill time for a conditioned, a uniform and a mixed cache, no cost of the two extra transforms per token and head, no resident memory. The old paper times only calibration, and it says itself that the 29-43x equals the number of passes saved (`journal_draft.tex`, Section 5.6).
Further points:
- Evidence is at 512 tokens; the memory argument starts at tens of thousands. Qwen3-4B at 4 bits needs 39,168 bytes per token: 20 MB at 512 tokens, 1.3 GB at 32K.
- Stage 8 has no allocated arm, so retrieval says nothing about the title question. It has 15 documents per model and context, neighbouring 4K documents share half of their text, and the margin is 10 points.
- A Rust engine is not a contribution. The formats people run on CPUs are the block formats of llama.cpp, and they are not tested.

**What changes the score.** One table: tokens per second at 1K, 4K and 8K for FP16, K8V4, conditioned uniform 4 and 3 bits and a conditioned mixed cache at equal bytes, at least 5 repetitions with raw samples and load record, plus resident memory; and the block format of llama.cpp as one more quantizer in the ladder. With both: 3 to 4. For MLSys I would also ask for a GPU, which this project cannot provide.

### Reviewer 3, empirical methods. Score 2, confidence 5
**Strongest reason to reject.** F1: the confirmatory tests cannot fail in the way that matters. "Equivalent within 1%" where the total loss is below 1% is a floor effect, not evidence about allocation.
Further points:
- One allocation per cell, from three tuning articles. The intervals cover evaluation articles only, not the choice of calibration text.
- In ex6 the best layer-uniform split is picked on the articles that are scored, which favours "no gain". The stage 7 draft does fix this split on development data.
- Four models, two of them Qwen3, and the large effects at 4 bits are exactly these two. "3 of 4 models" is a description, not an inference about models.
- One text source (Wikipedia), one length, Q4_0 weights everywhere.
- NLL can fall below FP16 (Qwen3-4B, -0.33), so "share of loss removed" is undefined there. KL to the FP16 output cannot.
- 33 of the 74 runs per model only repeat an arm with a neutral constant. On ex5, four constants instead of one narrow the paired interval by a factor of 1.25-1.43; four times the articles would give 2.0. The compute is better spent on articles.
- The locked SmolLM3 result against the old claim (Key-only 10 answers behind Joint, Holm p = 0.025) must be in the paper.

**What changes the score.** Primary outcome = share of the remaining loss removed, or bits saved at equal loss, at 2.5 and 3 bits, measured as KL to FP16; five allocations from disjoint calibration texts; and an allocation fitted on the evaluation articles as an upper bound. If even that bound is small after conditioning, the negative result is convincing: 4 to 5.

## 2. Area chair

**Decision as drafted: reject. Strongest story: the unified explanation, with the negative result as its consequence.** One sentence: *how unequal the layers look is a property of the quantizer; condition the Keys and Values and most of what layer-wise allocation can gain disappears, except for the Key/Value split.*

| Story | Verdict |
|---|---|
| Negative result alone | Weak. RateQuant Table 3 and Appendix M.4 show the pattern, and the 4-bit part is a floor effect |
| Method paper | No. The parts are QuaRot and the diagonal of WUSH-KV |
| Explanation with predictor | **Best, if the dose-response test (E5) works.** Use the spread as an explanation of the size of the gain, not as a ranking tool (F5) |
| Evaluation methodology | One good section (floor effects, collapsed baselines, amplified rounding, split choice). Too thin alone for these venues |

If E5 or E4 fails, the fallback is a careful negative result in relative units for TMLR.

The title needs care: "necessary" invites one counterexample, and Qwen3-1.7B at 3 bits is one. Safer: *"Layer sensitivity belongs to the quantizer: what is left for KV bit allocation after conditioning"*.

**Old paper**
- **Keep in the main text:** Key-only against Joint and Value-only at equal bytes on held-out articles, as the "before" case (one table with FP16 and K8V4); layer 0 Keys as the cause; exact byte accounting; locked protocols and sealed articles; the SmolLM3 result against the old claim.
- **Move to the appendix:** the selectors P1, RRF and P4 (one table); the correlation with gradient scores, corrected; QA and retrieval with the 48-token cap; Gemma-4; engine and kernels; calibration time.
- **Drop:** Proposition 2 and the causal form of P4 (no measured advantage, stated in the draft itself); Proposition 1 as a "proposition" (it is arithmetic, one sentence is enough); Takeaway 3 (contradicted on the modern models: Taylor 0.81 and RateQuant 0.80 against scale 0.60, `revision_notes_vi.md`); the 29-43x headline; the microsecond scale scan; the 2024-model causal chain and pilots; CVaR, Pareto and local swap; the 16-token retrieval runs.
- **Say openly** that the advice of the old preprint (Key-only upgrades chosen by scale) does not carry over to conditioned caches.

### One-page outline
1. **Introduction.** Reported gains of layer-wise allocation range from under 1% to more than a factor of three (RateQuant Table 3, KIVI). Claim: the quantizer explains most of that range. Say at once what RateQuant, QuaRot and WUSH-KV already show.
   - **Figure 1.** Same model, four quantizers: KL per tensor, sorted. Claim: the spread falls from 2.74 / 0.54 / 3.40 bits to 0.24 / 0.26 / 0.17 (Qwen3-1.7B, SmolLM3, Qwen3-4B) with the weights unchanged; Phi-4-mini, 0.37 after conditioning, is shown too.
2. **Setup.** Bytes including scales, quantizers, allocators, outcome (share of loss removed, bits saved at equal loss), locked tests.
   - **Table 1.** Quantizers and allocators with bytes and calibration cost; which are published. No claim.
3. **Before conditioning.**
   - **Table 2.** Key-only, Joint, Value-only, measured allocation and "protect only layer 0 Keys" at equal bytes. Claim: allocation removes 35-84% of the loss at 2.5-3 bits, and on Qwen3 mostly by protecting one tensor.
4. **After conditioning.**
   - **Figure 2.** Loss against bytes, uniform and allocated, for paper, KIVI, llama.cpp block, `rot` and `diag`. Claim: changing the quantizer moves the curve much further than changing the allocation.
   - **Table 3 (confirmatory).** Share of loss removed at 2.5, 3 and 3.5 bits, four models, sealed articles, with intervals. Claim: small on most models; exceptions named.
5. **Why.**
   - **Figure 3.** Dose-response: turn conditioning up in steps, plot spread and gain. Claim: the gain follows the spread within each model.
   - **Table 4.** Scaling only, rotation only, better codes only, all. Claim: which part removes the spread.
6. **Is it the allocator?**
   - **Table 5.** Additive program, per-head, RateQuant, upper bound fitted on the evaluation articles, five calibration sets. Claim: a stronger allocator does not bring the gain back.
7. **What still needs choosing.**
   - **Table 6.** Fixed Key/Value splits against the split chosen on development data. Claim: the split matters more than the layers and differs by model.
8. **Practice.**
   - **Table 7.** Retrieval, one reasoning task, longer context, with an allocated arm. Claim: same ordering outside perplexity.
   - **Table 8.** Speed and memory of uniform and mixed caches. Claim: whatever is measured.
9. **Limitations.**

The claims for Figure 3 and Tables 4, 5, 7 and 8 are hypotheses today.

## 3. Missing experiments, ranked by value per compute hour
Unit: one arm, 24 articles, one model = 54 s on average (33 / 51 / 70 / 63 s by model, derived from the ex6 file times); all four models = 3.6 min. Hours are estimates for four models on an otherwise idle GPU, without coding or reruns.

| Rank | Experiment | Hours | Why |
|---|---|---|---|
| E0 | Restate ex6 as share of loss and bits saved; rewrite C2 before the lock; use one constant and more articles | 0 | Without it stage 7 (about 11 h as drafted) proves little |
| E1 | Paper quantizer with the first 1 and 4 tokens unquantized, and with only layer 0 Keys at 8 bits | 0.3 | Tests whether the whole "before" case is one token or one tensor |
| E2 | Codes with 5, 6 and 7 bits: K5V3, `dp4`, `dp3.5` for `rot` and `diag`; bits 5-7 by interpolation, two tensors checked | 0.4 | Removes the ladder objection |
| E3 | KL to FP16 next to NLL in every run | 1.1 to redo the main `rot` and `diag` arms; little if built into stage 7 | No floor at zero |
| E4 | RateQuant allocator (gradients, per head) on `rot`, `diag`, KIVI; ex8 covers part | 1-1.5 | The published counterexample. Risk: backward pass in 16 GB |
| E5 | Dose-response: diagonal to the power 0.25, 0.5, 0.75, with and without Hadamard | 1.3-3.5 | Figure 3, the core of the story |
| E6 | Q4_0-type block format of llama.cpp in the ladder (KIVI is running as ex7) | 1.6 | The format in use on CPUs |
| E7 | Five calibration sets, 3-bit measurement only (the 4^-b law gives the rest) | 1.9 | Interval over calibration text |
| E8 | Allocation fitted on the evaluation articles as upper bound, `diag`, 3-bit measurement only | 2.2 | Makes the negative result independent of the allocator |
| E9 | Second text source and 2,048 tokens, 8 arms | 1-1.5 | More than Wikipedia at 512 tokens |
| E10 | Scaling only, rotation only, codes only, for the parts not in ex6 | 1.5 | Table 4 |
| E11 | BF16 weights on Qwen3-1.7B | 0.5 | Q4_0 weights as a confounder. One model, so lower value |
| E12 | Rewritten stage 7 on the 60 sealed articles | 5-7 | Confirmation, after E0-E4 and E8 |
| E13 | Speed table, two models, idle machine | 2-3 | Reviewer 2 |
| E14 | An allocated arm in retrieval, and more documents | 3-5 (rough) | Links the tasks to the question |
| E15 | One reasoning task (100-200 problems), 5-6 arms, two models | 10+ (rough, decode speed not measured) | Often requested, weak at separating allocations |
| E16 | One 8B model | 4-6 (rough) | Direct comparison with RateQuant and WUSH-KV on Qwen3-8B |

E0-E8 together are about 10-13 h. **Stop rule: if E1 removes the collapse, or RateQuant still gains more than about 10% of perplexity at 2.5-3 bits with `diag`, change the story before spending the sealed articles.**

On E16: the brief sets 4B as the limit. The old paper ran Qwen2.5-7B Q4_0 in the Rust engine on a 16 GB machine, so 8B looks possible there. In the PyTorch harness 8B weights would take about 9 GB as int8 codes (my estimate, not tested). It needs a download, which the owner must approve.

## 4. Demands that cannot be met on this machine, and how to say so

| Demand | Text for the limitations section |
|---|---|
| 14B-70B models | "We test four models of 1.7B-4B parameters. RateQuant reports similar head heterogeneity at 32B (its Table 19), but whether conditioning removes it there is open." |
| CUDA speed, serving frameworks, batches | "Times are from one CPU engine with batch size one. They compare cache formats inside this engine and are not a claim about GPU serving." |
| AIME, LiveCodeBench or GPQA with generations of 65K-92K tokens and three seeds (WUSH-KV, machine summary) | "We do not test long generated reasoning, where errors can accumulate over tens of thousands of tokens. Our conclusion covers scoring and short answers." |
| Contexts of 32K and more over many documents | "Perplexity is measured up to 2K tokens and retrieval up to 4K. The memory saving matters most beyond that range." |
| Full reruns of KVTuner, KVmix and others | "We reimplement the allocation rules on our quantizers; we do not reproduce the full systems." |
| Many model families | "The four models are a sample of convenience. We report each and make no statistical claim about the population of models." |

Do not write "due to limited resources" alone. Name the untested regime and the direction in which it could change the result.

## 5. Not checked
- No model was run, so all experiments above are untested. ex7 (KIVI) and ex8 (per head) were not finished.
- RateQuant's method for its distortion curve and its Section 4.5, and WUSH-KV beyond Table 1, only as machine summaries. QuaRot, KIVI and the other papers in the brief were not opened.
- One web search found no paper with the same question after conditioning; that is not a novelty check. TurboAngle (https://arxiv.org/html/2603.27467, machine summary) uses per-layer bits after a rotation but has no control at equal bits. It is cited in the old draft and missing from the brief's list.
- The sealed file was not opened.
