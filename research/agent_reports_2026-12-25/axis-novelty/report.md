# Novelty attack on the "allocation axes x quantizer strength" claim
Date 2026-12-25. 10 extended web searches (list at the end), plus the page texts cached by the first-round agents.
Marks: **R** = I read that table or passage myself in this round (arXiv HTML text). **F** = number taken from the first-round reports `novelty/report.md` or `citations/report.md`, not re-read. Figures were not inspected.
Bits saved = ln(KL uniform / KL method) / (2 ln 2).

## 1. Verdict: THIN (one part dead, one part open)
| Part of the claim | Status | Why |
|---|---|---|
| "The Key/Value axis disappears with a better quantizer" | **DEAD as a novelty** | arXiv 2611.20565 (16 Nov 2026) runs this as a controlled test at equal mean bits and states it in the abstract |
| "Layer rules repair a weak quantizer" | **THIN** | PRO-KV 2612.19709 shows it for vLLM's skip-layer rule; RateQuant Tables 3, 7, 16 show parts of it for bit allocation |
| "Tokens matter more than layers" | **THIN, and contested** | RDKV says so without a test; MultiAlloc's matched-budget tables point the other way |
| Several axes crossed with a quantizer ladder, one harness, equal bits | **OPEN** | Not found with my queries. This is a study design, not a new principle |

"Not found" is not proof of absence.

### The claim as worded is also not supported by our own data
1. **"Removes the Key/Value axis" fails on Qwen3-4B.** I recomputed `ex6_*.json` (24 development articles, conditioned `diag`, 100 x NLL, 95% paired t interval, negative = more Key bits better):

| Mean bits | Contrast | Qwen3-1.7B | SmolLM3-3B | Qwen3-4B | Phi-4-mini |
|---|---|---|---|---|---|
| 3 | K4V2 - K3V3 | +2.02 [+0.15,+3.89] | +0.56 [-0.25,+1.38] | **-4.04 [-5.73,-2.36]** | +3.99 [+3.07,+4.92] |
| 3.5 | K4V3 - K3V4 | -2.76 [-4.35,-1.17] | -0.86 [-1.78,+0.06] | -4.98 [-5.95,-4.01] | -1.46 [-2.26,-0.66] |
| 2.5 | K3V2 - K2V3 | -15.41 [-18.36,-12.46] | -6.50 [-8.38,-4.62] | -6.87 [-8.55,-5.20] | -7.06 [-8.88,-5.24] |

   The brief's 0.00 is for two models at whole-number budgets, where K3V3 and K4V4 win. At half-bit budgets the extra bit still belongs to Keys (SmolLM3 at 3.5 bits: interval touches zero).
2. **"Removes the layer axis" is too strong.** The brief gives 0.08-0.15 bits left. In `axis-theory/axis.txt` (another agent's output) the Qwen3-1.7B intervals exclude zero: 3 bits +0.083 [+0.001,+0.164], 4 bits +0.148 [+0.089,+0.206].
3. **KV heads also remain** (0.16-0.25 bits), so "leaves the token axis" is wrong.
4. **On Qwen3-1.7B about half of the token gain is the first token alone** (same file): 3 bits 0.214 of 0.396; 4 bits 0.277 of 0.586. The remainder is 0.18 and 0.31 bits, about the size of the head gain (0.23, 0.25). Protecting the first token is old (IntactKV, KVSink, SmoothQuant-style sink work).
5. **The cross is incomplete.** Token arms exist for `diag` only as far as I can see (ex11). Head arms are printed for `rot` and `diag` only. I found no channel-axis measurement. `diag` is itself a kind of channel allocation, so "channel" cannot be listed as an independent axis without saying this.
6. The brief says equal mean bits. "Equal bytes" needs scales and side information counted for each arm.

## 2. Table of papers
"Equal?" = are different AXES compared at equal memory. "Quantizer varied?" = does the same allocation test run on more than one quantizer.

| Paper | Axes | Quantizer(s) | Equal? | Quantizer varied? | Where, and what it says | Read |
|---|---|---|---|---|---|---|
| **Quantized Draft KV Cache**, [2611.20565](https://arxiv.org/html/2611.20565) | K/V | per-token symmetric; KIVI-like grouped per-channel Keys | Yes (K8V4 vs K4V8, K4V2 vs K2V4) | **Yes, controlled** | Abstract, Sec. 3, Table 4 text: K8V4 minus K4V8 goes from +28.70 to -0.33 pp, K4V2 minus K2V4 from +15.05 to -3.66 pp when only the Key quantizer changes. Table 3: six model pairs, all gaps under 1 pp with grouped Keys | R |
| **RateQuant**, [2605.06675v2](https://arxiv.org/html/2605.06675v2) | layer, global K/V, head | KIVI, TurboQuant, QuaRot, RTN | **Yes** (Table 7) | Partly: Table 7 uses 2.5 bits for KIVI, 3.5 for TurboQuant | Table 7. KIVI 49.32 uniform; layer 38.41 / 35.73; K>V 31.06; head 14.86. TurboQuant 10.00; layer 9.85; head 9.72. No token axis | R (Table 7); F (Tables 3, 16) |
| **MultiAlloc**, [2610.18642](https://arxiv.org/html/2610.18642) | layer, token | affine only | **Yes** | No | Table 2 (Llama-3-8B, 423 MB, LongBench-v2): layer-only 25.58, token-only 24.88, both 25.85. Tables 1 and 4: see Sec. 4 | R |
| **PRO-KV**, [2612.19709](https://arxiv.org/html/2612.19709) | layer skip; K or V kept in 16 bit | vLLM TurboQuant, int4, q4_0, each with and without mean removal | No: the skip uses MORE memory (27% fewer tokens fit) | **Yes** (with/without the fix) | Calls the layer skip a costly workaround for the Key offset. With the fix, all layers quantized match or beat the skip on multi-key retrieval for every model. Table 19 (App. H): the damage is in the Keys | R |
| **RDKV**, [paper text cached](file:///private/tmp/claude-501/s/395372284326/scratchpad/swarm/citations/txt/rdkv.txt) | token (V), channel (K), eviction, K/V budget | one | Partly (Table 4: quant-only 39.06, evict-only 42.53, joint 47.43) | No | Appendix, baseline rationale: calls layer-level precision a coarse granularity "consistently outperformed by token-level alternatives such as ZipCache". No experiment there | R |
| **DEFECT**, [2612.22714](https://arxiv.org/html/2612.22714) | RoPE pair; per-layer vs whole-model budget | several Key codebooks (Table 3) | Yes, Keys at 2 bits | Codebooks vary, but not as a cross with the axes | Table A3: equal budget per layer 1.008 of the model-wide optimum, uniform bits 3.194. Values fixed, no token allocation; 32 sink and 128 recent tokens stay in BF16 | R (text); F (numbers) |
| **SemKV**, [2608.28911](https://arxiv.org/html/2608.28911) | token only, same for all layers and heads | affine + Hadamard; TurboQuant-MSE | One axis | **Yes** | Above a quality cliff, eight importance scores are statistically indistinguishable; a better quantizer lowers the cliff | R (parts) |
| **PM-KVQ**, [2505.18610](https://arxiv.org/html/2505.18610) | age (progressive), block (layer) | group-wise affine | No: more memory per sample in the block-wise setting | No | Sec. 4.2: progressive step up to 8% over KIVI; block-wise step adds up to 0.84% | R (text; Table 2 cells not parsed) |
| **TriAxialKV**, [2605.17170](https://arxiv.org/html/2605.17170) | three TOKEN axes: recency, modality, role | one | Yes (drop one axis, same mean bits) | No | Sec. 4.4, Table 5: on BFCL role matters 3-4 times more than recency; on Claw-Eval the order reverses | R (text) |
| **KV-COBRA**, [2609.24298](https://arxiv.org/html/2609.24298) | head, rank vs bits | SVD + Hadamard | Compares allocators | No weak arm | Sec. 6: at 2 bits per dimension and above the allocator barely matters | R (line); F |
| **CoMixKV**, [2611.10096](https://arxiv.org/html/2611.10096) | agent x layer | one | Yes | No | Table 8 (AIME25): uniform 36.67, fixed layer sensitivity 36.67, online 40.00 | R (text); F |
| **KVmix** (AAAI 2026) | layer (K and V widths), recent tokens | KIVI-like | No: removing the recent window frees memory | No | Random layers lose 4.06% against 1.67% for chosen layers; without the recent window it loses 3.28% more | R (text) |
| **AutoQuant KV**, [NVIDIA page](https://nvidia.github.io/Model-Optimizer/announcements/20261008-autoquant-kv.html) | layer x K/V | NVFP4, FP8 | Against uniform only | No | Both maps keep all Values in NVFP4 and raise only Keys | R (lines) |
| **KVTuner**, [2502.04420](https://arxiv.org/abs/2502.04420) | layer x K/V pair | per-token and per-channel affine | Against uniform | Yes, for sensitivity | Sec. 4.2: changing the quantization mode can move the importance of Key against Value | R (line) |
| **Block-GTQ**, [2606.24033](https://arxiv.org/abs/2606.24033) | RoPE block inside a head | TurboQuant-MSE | Against uniform | No | Table 4a, 3 bits: Qwen2.5-7B 0.00 -> 72.25 | F |
| **MixKVQ** (ACL) | channel | affine | Against KVTuner | No | Appendix B argues a sensitive dimension breaks a layer rule even in "non-critical" layers | R (text) |
| **STAR-KV**, [2606.08382](https://arxiv.org/html/2606.08382) | mixed precision with/without Hadamard | low-rank + quantization | 75% low-rank compression | On/off | Table 9 text: neither rotation nor mixed precision alone is enough | R (text) |
| **Allotrope**, [2612.14202](https://arxiv.org/html/2612.14202) | taxonomy: token, head, layer, intra-head | nine existing policies | No | No | Table 1 is the axis list a reviewer will expect. A serving system; it does not rank axes | R |
| **MiKV**, [2402.18096](https://arxiv.org/abs/2402.18096); **ZipCache**, [2405.14256](https://arxiv.org/abs/2405.14256); **SKVQ**, [2405.06219](https://arxiv.org/abs/2405.06219); **SpectrumKV**, [2606.08635](https://arxiv.org/abs/2606.08635) | token | affine | Against uniform or eviction | No | Keyword search of the full text found no layer-against-token test. SpectrumKV names per-layer budgets as an extension it does not implement | keyword lines only |
| **DiffKV** (was LeanKV), [2412.03131](https://arxiv.org/abs/2412.03131) | K/V, token, head | affine | Dynamic vs static per-head token share | No | Claims three levels of differentiation, no ranking of them | keyword lines only |
| **Survey**, [2608.25188](https://arxiv.org/html/2608.25188) | per coordinate, weights | many | - | - | Sec. 7: at high rate a random rotation nearly replaces per-coordinate allocation. Keyword search found no statement about KV layers, heads or tokens | R (passage) |
| **KVBudget** (GitHub README) | uniform vs layer pairs vs independent K/V | MLX affine | Yes | No | 3M-parameter toy model only; the real-model table is empty | R |

Weights (all F): Ordentlich & Polyanskiy 2605.13768 and WaterSIC (rotation replaces most of the per-coordinate allocation), Q-Palette 2509.20214 Tables 3 and 10 (allocation gain 8063.91 -> 7.33 without rotation, 6.64 -> 6.39 with), equal-byte search 2611.28318 (search on top of GPTQ picks uniform 4 bits). So the general principle is known for weights.

## 3. The three closest papers, and the sentence that survives
1. **2611.20565.** "Gupta and Li show that the Key/Value preference depends on the Key quantizer, for draft caches in speculative decoding and two quantizer layouts; we do not claim that result, and ask whether the same holds for layers, KV heads and tokens, measured with one loss at one budget."
2. **RateQuant.** "RateQuant compares layer, Key/Value and head allocation at matched bits, but its granularity table uses different budgets for its two quantizers and has no token axis; we hold the budget fixed while changing the quantizer and add token age."
3. **MultiAlloc.** "MultiAlloc compares layer-only and token-only allocation under one memory budget with a single affine quantizer; we vary the quantizer, which it does not."

Fourth, and the most dangerous for the layer half: **PRO-KV**. "PRO-KV shows that one correction makes vLLM's fixed layer skip unnecessary; we test measured, optimized layer allocation at equal bits instead of a fixed skip that spends more memory."

These sentences are true only after the token and head arms have been run for the weak quantizers too (Sec. 1, point 5).

## 4. Strongest wording that is still safe
Once the missing cells are filled:

> "We cross four allocation axes (Key/Value, layer, KV head, token age) with a ladder of quantizers at equal mean bits. Earlier work showed that the Key/Value preference depends on the quantizer [2611.20565] and that a fixed layer skip can be replaced by a better quantizer [PRO-KV]. We find that conditioning shrinks the layer gain to at most 0.15 bits on two models, while KV heads (0.16-0.25 bits) and token age (0.27-0.59 bits, on running text) keep a measurable gain."

Today only the `diag` numbers in that sentence are supported, and only for Qwen3-1.7B and Phi-4-mini at 3 and 4 bits.

Avoid: "removes", "belongs to tokens, not to layers", "first to show", "Key/Value allocation is unnecessary", any channel claim, and "equal bytes" without a byte audit. The headline "KV bits belong to tokens, not to layers" does not survive points 1-4 of Sec. 1.

## 5. Contrary evidence the paper must discuss
1. **MultiAlloc, layer beats token.** Table 2: 25.58 against 24.88. FP16 scores 24.79 on the same benchmark (Table 1), so these gaps are probably inside the noise. Table 1: the layer method PM-KVQ has a higher average than the token method OTT on all five models. Table 4: PM-KVQ wins 11 of 12 GSM8K cells; the exception is the tightest Llama budget (58.83 against 76.88). PM-KVQ also uses token age, so it is not a pure layer method. Our answer would be "affine quantizer", which needs our own weak-quantizer token arm.
2. **Qwen3-4B, our own data:** K4V2 still beats K3V3 after conditioning.
3. **RateQuant Tables 3 and 7:** gains stay on rotated quantizers, per layer (10.00 -> 9.85) and more per head (9.72).
4. **Block-GTQ Table 4a:** a very large gain inside the head on top of TurboQuant (F).
5. **SemKV:** above the cliff, the choice of token score makes no detectable difference. A reviewer can say token allocation is not needed there either.
6. **TriAxialKV Sec. 4.4:** recency is not always the main token property; role matters more on BFCL.
7. **Retrieval:** ZipCache warns that recency rules can hurt when salient tokens are old. SpectrumKV reports needles lost in the middle of the context at low budgets. Our token arm was tested on running text only.
8. **CoMixKV Table 8:** fixed layer sensitivity equals uniform. This one supports us.
9. **PRO-KV:** on Llama-3.1-8B no layer stands out and the loss is spread over heads. This supports "not layers" but points to heads.

## 6. What would raise it from thin to solid
- Run head and token arms for `paper`, `mid` and `rot`. Without them there is no cross.
- Report the first token separately from age.
- Add Qwen3-4B and SmolLM3-3B, and one KIVI-style quantizer: `axis-theory/axis.txt` shows its K/V spread is already only 0.02 bits on Qwen3-1.7B, which fits 2611.20565.
- One retrieval task for the age rule.
- A pre-stated margin for "small".

## 7. Not checked
- ChanMix (ICLR 2026 PDF) and OTT: not opened. ChanMix may contain a layer-against-channel ablation.
- TalkMosaic: arXiv HTML not available.
- MiKV, ZipCache, SKVQ, SpectrumKV, DiffKV, Kitty: keyword lines only, not full tables.
- PM-KVQ Table 2 and STAR-KV Table 9 cells: text only.
- OpenReview and Google Scholar were reached only through web search. Late-December papers may be missing from the index.
- Weight and activation papers: first-round reading only, plus two searches that found nothing closer.

## 8. Queries (all "extended")
1 mixed-precision allocation layer/head/channel/token after rotation; 2 layer-wise unnecessary after Hadamard, token-wise better; 3 unified study of policies, which granularity matters; 4 mixed precision after rotation, weights and activations; 5 TriAxialKV; 6 recent tokens against layer-wise at the same bits; 7 across tokens against across layers, rate-distortion; 8 December 2026 negative result on layer allocation; 9 OpenReview ICLR 2027, where to spend bits (this one found 2611.20565). That is 9 distinct queries; the header's "10" is a miscount.
