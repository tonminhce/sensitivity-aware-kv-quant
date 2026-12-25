# prior-art-3: is the Query-weighted trellis encoder for KV caches new?
25 Dec 2026. Text only, no computing. 17 web searches (list at the end) and the papers' own text.
Marks: **R** = I read that passage in the paper's text (arXiv HTML, or the PDF text for CurveTQ and CPTC). **A** = abstract page only. **X** = search excerpt or another paper's description, not opened. Figures were not inspected. "Not found" is not proof of absence.

## 1. Verdicts
| Idea | Verdict | Closest work |
|---|---|---|
| A. Query-weighted error e'E[qq']e when quantizing Keys | metric: **published** for KV caches. Greedy rounding: **published**. Inside a trellis search with full coupling: **partly** (not found for KV; diagonal form published for weights) | SQuat, A2ATS, QuantWM; CurveTQ, XOR-Trellis, QTIP |
| B. Weights from the text's own Queries, 0 bytes, same decoder | **published** | SQuat, QuantWM |
| C. Error feedback across tokens; Values that compensate Key errors | **not found** for softmax KV caches | 2611.38968 (recurrent state only), Argus (offline) |
| D. Fisher / gradient second moment as rounding metric | **partly**: used for KV codebooks, bits and token choice, and for rounding of weights; not found as the KV encoding metric | Argus, LoopVQ, GSRQ; YAQA |
| E. Trellis codes for KV caches | **published, at least three times** | MiSTiQ, SealKV, a llama.cpp fork |
| F. Trellis decoding on CPU SIMD | **published for weights**; not found for caches | CPTC, ik_llama.cpp PR 113 |
| G. "With a strong encoder the map no longer matters" | **published for weights**; for KV not found, and our own data contradict the general wording | CurveTQ Table 3; SealKV Table 20 |

## 2. News that changes our plan
**SealKV** (2612.02036, 1 Dec 2026, https://arxiv.org/html/2612.02036, R) is missing from the brief. It is now the main baseline.
- Tail-biting trellis per token vector, window L = 10, exact-style Viterbi with 2^(L-b) states: 256 at 2 bits (App. H). Plain squared error (text after Eq. 1). No calibration.
- Subtracts the mean of each 16-token block from Keys AND Values, stored at 4 bits (0.28 bits per value). First 128 and last 256 tokens stay BF16. So mean removal combined with a trellis is published too.
- Fused CUDA attention in vLLM: 2.81x (4 bits) and 3.44x (2 bits) the peak decode throughput of BF16 at 64K (abstract, Sec. 4.7). Prefill cost: first token 1.24 to 1.27x as long (App. C.1).
- Models: Qwen3 (8B, 14B and others), GPT-OSS. The paper says code comes at publication; a public repository exists (I opened the page https://github.com/zihaomu/sealkv-kv-quant-inference, a fork of Dao-AILab; I did not read or run code).
- I found no Query weight in it: text search for "query", "weighted", "Hessian", "sensitiv" gives only unrelated uses.

**CurveTQ** (2610.09212, https://arxiv.org/abs/2610.09212, PDF text, R) and **XOR-Trellis** (2610.00432, https://arxiv.org/html/2610.00432, R) already did for WEIGHTS what we do for Keys: put the curvature into the trellis search, keep the decoder unchanged, and conclude that rotation and weighted search replace each other.

## 3. Idea by idea
### A. Query-weighted error
KV caches:
- **SQuat** 2503.24358, https://arxiv.org/html/2503.24358, Eq. 1-3, Prop. 1, Alg. 1 (R). Minimizes |e|^2 + lambda |Q^ e|^2, where Q^ holds the top r singular vectors times their singular values. That IS e'(I + lambda Q'Q)e with Q'Q cut to rank r: our W plus a ridge. Sequential: quantize some elements, update the rest. Used with r = 5 to 60 and blocks of 32 or 64 elements at 2 bits (App. D.2).
- **A2ATS** 2502.12665, https://arxiv.org/html/2502.12665, Sec. 4.2, Eq. 13-16 (R). H = Query second moment; both the codebook AND the code choice minimize (k-c)H(k-c)'. Ablation in Table 2 (caption only). So "the encoder uses E[qq']" is published for KV caches.
- **QuantWM** 2609.26425, https://arxiv.org/html/2609.26425, Eq. 6-9 (R). Same formula, diagonal used to pick centroids (video models).
- NOVA-KV 2608.04074 (R), TaSQ 2610.03027 (R, parts), OSCAR, WUSH-KV: the weight sits in the map, then plain nearest-neighbour search.
Weights, trellis:
- **QTIP** 2406.11235, App. A.2, Alg. 5 (R): Hessian feedback BETWEEN blocks, plain Viterbi inside.
- **CurveTQ** Sec. 3 and Eq. 2 (R): adds the diagonal of the LDL factor to the branch cost; says in words that the off-diagonal part inside a block is omitted (blocks of 64). Cites classical weighted and feedback trellis coding (Marcellin & Fischer 1990, Fischer & Wang 1992, Eyuboglu & Qureshi 1988; X).
- **XOR-Trellis** Eq. 26 and 36, App. D.5 (R): the same diagonal weight; states that nothing extra is stored and the decoder is unchanged.
Vector search:
- **ScaNN** 1908.10396, Sec. 3, Theorem 3.2, Sec. 4 (R): score-aware loss, assignment under that loss. Queries assumed uniform on the sphere; it notes that the expectation can be recomputed for a known query distribution.
- "Query-Aware Quantization for MIPS", AAAI 2023, https://ojs.aaai.org/index.php/AAAI/article/view/25613 (X; the PDF was blocked): replaces that assumption by the real query distribution. Anisotropic additive quantization, AAAI 2022 (X).
Difference: every survivor path carries the full 128 x 128 coupling of W, inside one token vector, online. CurveTQ and XOR-Trellis keep only a diagonal; SQuat keeps one path and scalar codes.
Why it matters: CurveTQ Table 3 row S1: after a Hadamard rotation the DIAGONAL weight adds +0.36, +0.08, -0.13 points, so nothing. We gain about 2x in KL after a Hadamard map (0.541 -> 0.265), so our gain should come from the off-diagonal part. This is an inference, not yet measured.
Honest sentence: "Query-weighted rounding [SQuat] and Query-weighted codeword choice [A2ATS] are known; we carry the full Query second moment through the survivors of a trellis search, which earlier weighted trellis quantizers for weights reduce to a diagonal [CurveTQ, XOR-Trellis]."

### B. The current text's own Queries, 0 bytes
- SQuat Sec. 3.2 (R): the subspace comes from an SVD of the prompt's own Queries; nothing extra is needed by the reader. Fig. 2 text: prompt Queries and Queries of ANOTHER sequence of the same dataset fit equally well, another dataset is slightly worse. App. (batch note): sharing the first sample's matrices over the batch does not degrade results. Both suggest a SMALL gain from adapting to the text.
- QuantWM Eq. 6 and its cold-start appendix (R): running, causal E[qq'] from earlier steps, updated during generation, uniform weights at the start.
Difference: only the form (full matrix, mixed with a calibration prior, inside a trellis).
Honest sentence: "As in SQuat and QuantWM, the encoder may use Queries already seen in the text; we measure how much this adds to an offline second moment."

### C. Across tokens
- 2611.38968, https://arxiv.org/html/2611.38968, Sec. 4.3 and 6.2 (R, parts): error feedback on the RECURRENT state of linear-attention layers, with a full-precision residual buffer. Not on the KV cache. 2612.08134 (R, parts) repeats this for image tokens; it calls the gain nothing in one setting.
- Values adapted to Key errors: Argus 2611.10511 Sec. 3 (R, parts) fits Key centre, scales and both codebooks jointly to the attention output, offline. OptR 2608.02691 fits Value rotations with the quantized Key path fixed (X, as described by Argus). KVLinC 2510.05373 learns correction adapters (X).
- 2605.26266 corrects scores and leaves Values alone (X here; read by algo-correction).
Difference: per-token, online cancellation in the attention sum was not found (3 searches).
Honest sentence: "We are not aware of error feedback across cached tokens for softmax attention." Use it only if enc-noise finds a gain.

### D. Fisher metric
- Argus Sec. 3.3 (R): writes the loss change as e'E[gg']e, says the full matrix couples channels, K/V and positions, then uses a DIAGONAL, pooled over positions, to choose which tokens stay in FP16.
- LoopVQ 2611.05304, Eq. 3 (R): Fisher-weighted k-means; says it only shapes codebooks and encoding stays nearest-entry.
- GSRQ 2607.01065, Sec. 5.3, Table 6 (R): per-token gradient-norm weights while learning codebooks; raw norms are unstable, a logarithm helps.
- KVQuant 2401.18079 (R, lines): diagonal Fisher for the levels. TaSQ (R, line): Fisher weight per channel group.
- Weights: YAQA 2505.22988, Sec. 3 and Table 1 (R): end-to-end Fisher sketches as the ROUNDING metric, with QTIP's trellis; KL 30% below LDLQ.
Difference: using a full within-vector gradient second moment to choose the codes of each cached Key and Value was not found.
Warning: one scalar weight per token cannot change that token's codes at a fixed rate (a common factor leaves the search unchanged; CurveTQ Remark 2). Only the SHAPE of the matrix inside the vector can help. A gradient norm per token is useful for bits, not for rounding.
Honest sentence: "Following YAQA for weights and Argus for token selection, we replace the Query moment by the loss-gradient moment as the encoding metric."

### E. Trellis codes for KV caches
**MiSTiQ** 2611.21216 (16 Nov 2026), https://arxiv.org/html/2611.21216 (R):
| Item | Value | Where |
|---|---|---|
| Rate | about 1.25 and 2.25 effective bits; also below 1 bit | Table 1, Fig. 4, App. G.1 |
| State | 16 bits (65,536), trellis of 1024 values, 4 or 8 values per step, 8 start bits | Sec. 6.1, App. A |
| Search | beam search, width 128, not exact | Sec. 4, Eq. 4 |
| Metric | plain squared error, scale refitted per path. No Query weight | Eq. 5, Sec. 5.2 |
| Pipeline | replaces the codebook inside NSNQuant (its normalization and Hadamard kept) | Sec. 6.1 |
| K/V | may give Keys more bits | Sec. 5.3, Fig. 6 |
| Models | Llama-3.1-8B-Instruct, Qwen3-8B; WikiText-2, 7 LongBench tasks, GSM8K | Sec. 6 |
| Speed | none found by text search (runtime, latency, throughput, seconds) | - |
| Code | promised "upon acceptance" | reproducibility statement |
Others: SealKV (Sec. 2 above). "Closing the Gap: Trellis-Coded Quantization for KV Cache at 2-3 Bits", https://huggingface.co/datasets/spiritbuun/turboquant-tcq-kv-cache (README, R): 256 / 512 states, exact Viterbi, Hadamard, codebooks and CUDA code public, claims to be the first. Not peer reviewed; I did not verify its date or its PDF.
Citations: Semantic Scholar lists 0 papers citing MiSTiQ and 6 citing SealKV (25 Dec; the index lags). By title none is a Query-weighted trellis; I did not open "Context Folding Compresses KV Caches". The query for SQuat was refused (rate limit).
Honest sentence: "Trellis codes for KV caches were introduced by [MiSTiQ, SealKV, buun]; all minimize the plain squared error."

### F. CPU SIMD
- "Windowed" decoding, each value from a short bit window, is QTIP's design and is used by MiSTiQ and SealKV (Eq. 1).
- **CPTC** 2611.22019, PDF text (R): Table 24, one core, 4 bits, billions of values per second: AVX-512 15.0-25.3, AVX2 2.4-4.7, NEON 3.9-6.8. Table 5: 0.97-0.98x of INT4 at full-socket forward passes. Names KV caches as future work (Sec. 6).
- QTIP appendix (R) already proposes the NEON 64-entry table instruction that `dot.c` uses.
- ik_llama.cpp PR 113, https://github.com/ikawrakow/ik_llama.cpp/pull/113 (R): trellis weights on CPU, AVX2 encoder.
Honest sentence: "CPU decoding of trellis-coded weights is known [CPTC, ik_llama.cpp]; we apply a 16-state variant to a KV cache." Engineering, not a claim.

### G. "The map no longer matters"
- **CurveTQ** Sec. 3.2, 4.2, Table 3 (R): 2 x 2 test, rotation x metric. Rotated plain search against unrotated weighted search: +1.10, +0.39, +0.07 points. They call the two substitutes. XOR-Trellis Sec. 4.4 and App. D.3 (R): related but not equivalent.
- 2605.13768 (R, abstract and Fig. 5 text): GPTQ with a random rotation is within 0.1 bit of a scheme that does not depend on the basis.
- **Against us, SealKV Table 20** (R), KL x 1000 with the same trellis, no rotation / Hadamard: 92.1 / 19.2 at 2 bits, 30.66 / 1.53 at 4 bits. With a plain trellis the map matters a lot.
- **Against us, our own data**: `algo-correction` has `rot` + shaped 1.479 against `diag` + shaped 0.466 (KL ratio, 4 bits). The map mattered by a factor of 3 there. Our result covers two Query-aware maps only (tdiag and WUSH-KV).
Honest sentence: "Once the search uses the Query metric, a cheap diagonal map and a dense optimal map give the same error (57.1 and 55.8 at 2 bits); CurveTQ reports the same substitution for weights."

## 4. Strongest honest claim for A + B + D + E
> "Trellis codes for KV caches minimize the plain reconstruction error, and Query-aware KV quantizers either change the transform or round greedily. We combine the two: a 16-state trellis whose survivors each carry the full Query second moment, at the same bytes and with the same decoder. On one model the layer-output error falls to 0.63 / 0.67 / 0.67 of the same trellis with a plain search at 2 / 3 / 4 bits, and the choice between a cheap and a dense Query-aware map no longer matters."

(Numbers from the brief: 57.1/91, 12.5/18.7, 3.1/4.6. Offline, Qwen3-1.7B. End-to-end results are still missing.) B and D enter only as measured ablations ("which moment should the encoder use: calibration Queries, the text's own Queries, or loss gradients?"). That three-way comparison was not found and is a fair second contribution, even if the answer is negative.
Do not write: "first trellis", "first Query-aware encoder", "encoder-only information is new", "the map does not matter", "optimal search" (with per-path feedback Viterbi is a heuristic).

## 5. What a hostile reviewer will answer
1. "SQuat's objective in QTIP's code. Known parts." -> True. The answer is the size of the gain and the controls in 2.
2. "CurveTQ and XOR-Trellis already weight the trellis search." -> They drop the in-block coupling. Needs data: (i) plain trellis, (ii) diagonal weight, (iii) QTIP-style feedback between blocks of 8 / 16 / 64, (iv) full feedback per path. If (iii) with small blocks matches (iv), the claim is gone.
3. "Where is SealKV?" -> Must be a baseline, at equal bytes with its block means and BF16 windows counted. It uses 256 states at 2 bits against our 16, and has real GPU speed.
4. "Needs calibration, SealKV does not." -> Idea B without calibration is the best reply, if it works.
5. "Writing costs 15 us per vector, 14 s of one core for 4096 tokens (algo-codes); a cache is written online." -> Needs a faster encoder.
6. "One small model, offline proxy." -> Needs the queued end-to-end runs on four models.

## 6. Not checked
AAAI 2023 paper body, OmniQuant (not opened; from memory it tunes clipping and scaling for weights), Fischer & Wang 1992 and the other classical papers, SealKV and MiSTiQ appendices in full, HeadQ (withdrawn), OpenReview, Google Scholar, papers of the last days. "Quantize What Counts" 2502.15075 (R, parts) allocates bits from weight norms and "NSNQuant" 2505.18231 (R, parts) adjusts scales by the angle; my text search found no Query-weighted rounding in either. AATC 2608.14191 (R, parts, App. C3) uses the Query weight for bits per channel, not for rounding.

## 7. Searches (17; all "extended" except one)
trellis KV cache MiSTiQ; Query-weighted Key error; Query-aware trellis or beam search; Fisher KV per token; noise shaping across tokens; "Closing the Gap" TCQ; citing MiSTiQ/SealKV; Hessian-weighted Viterbi for weights; error feedback across generated tokens; vector search with query distribution; AdaRound for KV; trellis on CPU SIMD; strong quantizer makes rotation irrelevant; AAAI 2023 paper (standard); delayed-decision noise shaping in speech; Values refitted to quantized Keys; Query-weighted Viterbi December 2026. Speech coding: RFC 6716 describes a delayed-decision noise-shaping search (X), so feedback per path is an old idea.
