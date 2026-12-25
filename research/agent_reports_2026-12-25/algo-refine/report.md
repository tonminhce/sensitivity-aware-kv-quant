# Coarse-to-fine reads of a KV cache (algo-refine)

All numbers: Qwen3-1.7B, all 28 layers, development articles tune0/tune1 (512 tokens), query rows 67..511. Maps from `moments.npz`.
Error = ||output - unquantized output|| / ||unquantized output|| per layer after W_O, root mean square over 56 layer-articles. This is a proxy. No NLL or KL of the model was measured. Nothing was timed.
Bytes are per context token and KV head, d = 128, FP32 scale per stored vector: uniform 4-bit = 64 + 4 + 64 + 4 = 136.

## 1. Result
Stored bytes are the same 136 in every row of this table except the 6-bit one (200).

| cache | bytes read | error | worst layer |
|---|---:|---:|---:|
| uniform 2,2 / 3,3 | 72 / 104 | 0.427 / 0.231 | 0.580 / 0.305 |
| uniform 4,4 | 136 | 0.1179 | 0.152 |
| uniform 4,4, Keys centred | 136 | 0.1118 | 0.154 |
| K2+2 V4 centred, tau 2^-6 | 43.0 | 0.194 | 0.266 |
| tau 2^-7 | 46.9 | 0.150 | 0.201 |
| tau 2^-8 | 53.2 | 0.128 | 0.161 |
| tau 2^-9 | 62.3 | 0.1173 | 0.155 |
| K2+4 V6 (stores 200 B), Keys and Values centred, tau 2^-8 (run3, all layers) | 63.6 | 0.068 | 0.105 |

- Equal error to uniform 4-bit at 46% of its bytes (2.2x fewer), or +8% error at 39% (2.6x fewer).
- At equal stored bytes the ceiling is the fully read 4-bit cache. Centring the Keys lowers that ceiling's error by 5% at no per-token cost. It is known: RaBitQCache, Self-Indexing KVCache and ReadKV all subtract a mean. Centring the Values did not help at 3-4 bits (run3).
- Better quality than uniform 4-bit with fewer reads needs more memory: 6-bit storage, last table row.
- Sources: `run5.json`, `run4.json`, `run3.json`; tables with `show.py <file>`.

**Baseline correction.** run2, run3 and run4 decode the uniform caches with cell centroids, which makes uncentred 4-bit look worse (0.129). run5 uses the harness decode (midpoints, 0.118). Use run5 for baselines.

## 2. Algorithm
Store Q4(M(k - mu)) as two 2-bit planes sharing one scale, V in 4 bits, and one running FP32 sum of V per KV head.
1. Scan: s_c = q'.k_c from the two leading bits (cell centroids of a Gaussian: 1.721 and 5.481 steps). p_c = softmax(s_c).
2. S = tokens with p_c > tau for any Query head of the group. One threshold.
3. For S read the other 2 Key bits and V. p = softmax of fine scores on S and coarse scores elsewhere.
4. output = sum_S p v + (tail mass) x (mean of the unread Values) = (running sum - sum_S v) / (T - |S|).

Why an absolute tau: with incoherent errors, reading token i removes about p_i^2 ||v_i||^2 of squared error for a fixed number of bytes, so the Lagrangian solution is one threshold on p_i for all queries, heads and layers.

**Bound on reads.** The p_c sum to 1, so |S| <= G/tau for G Query heads per KV head (G = 2 here), whatever T is. Reads per token <= 36 + 512/T + 100 min(1, G/(tau T)). This is a proof, not a fit.

**Bound on selection.** After the Hadamard step the score error of token i has standard deviation sigma_i = scaling ||q'|| Delta_i sqrt(rho), rho = 1.267 (2 of 4 bits) or 0.0875 (4 bits) in squared steps, so it is known from the stored scale. If |e_i| <= z sigma for all tokens, p_i <= p_c,i exp(2 z sigma); choosing p_c > tau exp(-2 z sigma) then misses no token with p > tau. Measured (uncentred, 10 layers, tune0): sigma 0.61-0.84 logits for the 2-bit scan and 0.16-0.22 for 4 bits; measured/predicted spread 1.12-1.36 for the scan (residuals are not Gaussian, 99.9% quantile 4.1-4.9 sigma) and 1.01-1.03 for 4 bits. So the bound is loose for the scan. sigma varies little, hence a margin acts like a smaller tau; the code has no margin. Attention mass on tokens with p > 2 tau that the scan missed (tau 2^-8, centred, 56 layer-articles): 0.34% / 0.06% / 0.01% for z = 0 / 1 / 2, while the share of tokens selected per Query head rises from 10% to 15% and 21%.

**Error model.** E||err||^2 = sum_S p^2 (sigma_f^2 ||v-o||^2 + ||dv||^2) + sum_tail p^2 (||v-mean||^2 + sigma_c^2 ||v-o||^2), and sum_tail p_c^2 <= tau x tail mass. It assumes incoherent errors. Measured/predicted at tau 2^-8: 1.07 (rms, mean over layer-articles; worst 1.20), 95% quantile over single queries 1.56 on average, 1.86 at worst. Mean tail mass: 10.2% at 2^-7, 6.5% at 2^-8, 3.7% at 2^-9.

## 3. What each part is worth (run4 and run5, centred Keys)
- Refining the Keys is essential: without step 3's Key bits the error is 0.359 / 0.351 instead of 0.149 / 0.126 (tau 2^-7 / 2^-8) for 3-5 bytes less.
- Scan width: 1 bit 0.130 at 54.5 B, 2 bits 0.126 at 53.2 B, 3 bits 0.125 at 65.3 B, full Keys 0.126 at 78.9 B (tau 2^-8). 1 and 2 bits tie at 512 tokens; the 1-bit scan has the lower floor (20 B against 36 B) at long contexts but reads almost twice as many tokens. Not included in the patch.
- Tail: dropping it is much worse (layer 0 only, run1, tau 2^-7: 0.165 against 0.099). A fixed calibration mean is worse than the running mean (run3). Means per 64-token block help little: 0.143 against 0.149 at 2^-7, 0.124 against 0.126 at 2^-8, for 4 more stored bytes per token as counted.
- A variance correction of the coarse scores (+-sigma^2/2) changed little (layer 0 only); left out.
- My imitation of ReadKV at 4 stored bits (Key planes per channel, Value planes per token, no second Key pass): 0.403 at 56.5 B and 0.163 at 105.8 B, against 0.160 at 48.8 B for K2+2 without centring (run2). It lacks ReadKV's Lloyd codes and channel standardization, so this is not a result about ReadKV itself.
- Fathom-like scan (planes per channel chosen per query, unrotated channels, token 0 exact): alone it is poor (0.45 at 29 B). With a second row-wise copy of the Keys it reaches 0.139 at 41.4 B and 0.122 at 52.9 B, but stores about 50% more. Without the copy, refining one token touches all 512 plane words of its block.

## 4. Heads and context length
Mean |S| per KV head and decoded token (2 Query heads together; run3, centred):

| tau | t 64-128 | 128-256 | 256-512 | exponent of t | share of tokens, head q10/50/90 |
|---|---:|---:|---:|---:|---|
| 2^-7 | 18.7 | 18.9 | 18.8 | 0.00 | 1.7 / 4.6 / 8.4% |
| 2^-8 | 29.8 | 33.3 | 35.2 | 0.12 | 3.1 / 9.0 / 15.7% |
| 2^-9 | 43.0 | 53.7 | 61.9 | 0.26 | 5.4 / 15.8 / 29.1% |

Sharp heads read few rows; diffuse heads read up to the cap and send the rest to the mean.
The error is not constant in t: tau 2^-7 gives 0.135 / 0.143 / 0.157 over the three ranges, 2^-8 0.122 / 0.124 / 0.131, 2^-9 0.118 / 0.115 / 0.118; uniform 4-bit 0.121 / 0.118 / 0.117.

Bytes read per token (EXTRAPOLATED beyond 512; per-head power law from t = 64..512 / constant share of tokens / proven cap):

| tau | 512 | 4K | 32K |
|---|---|---|---|
| 2^-7 | 41 / 42 / 87 | 37 / 40 / 42 | 36 / 37 / 37 |
| 2^-8 | 44 / 46 / 137 | 37 / 44 / 49 | 36 / 38 / 38 |
| 2^-9 | 50 / 53 / 137 | 39 / 51 / 61 | 37 / 39 / 39 |

(512 column: |S| of t = 256..512, lower than the row average in section 1.) Quality at 4K and 32K is unknown: fixed tau loses quality slowly as t grows, so tau may have to shrink and the cap grows with it.

**When does it matter?** Every decoded token also reads all weights once. From the Q4_0 file sizes, KV reads of a uniform 4-bit cache equal weight reads at 35K tokens (Qwen3-1.7B), 61K (Qwen3-4B), 67K (Phi-4-mini) and 92K (SmolLM3-3B), batch 1. Total bytes read fall by at most about 1.01x at 512 tokens, 1.03-1.07x at 4K and 1.23-1.54x at 32K (tau 2^-8, extrapolated reads). Batching B sequences divides that context length by B.

## 5. SIMD and layout (design, not implemented or timed)
- Scan array per KV head, contiguous: 32 B of 2-bit codes + scale per token. Unpack with shift/mask and a 4-entry table (`tbl` / `pshufb`) to int8, then `sdot` / `vpdpbusd` with an int8 Query.
- Payload array: 32 B Key refinement + 64 B Value + 4 B scale = 100 B, padded to 128 B: one Apple cache line, two x86 lines. Padding costs 28 stored bytes per token; without it a row can straddle lines. Counting 128 B per selected row adds 28 B x share read (4 B per token at tau 2^-8).
- Two passes over T scores (softmax sum, then compare with tau), in L1/L2. Prefetch payload rows from the list of selected indices.
- Reusing s_c: fine score = coarse part + refinement part only with equal-step codes; the centroid levels need the full code re-evaluated, which is in the 32 + 32 B anyway (the coarse 32 B are read again, from cache or memory; not counted).
- The engine decodes `mid` rows with scalar code today (`docs/learning/10b`, section 7), so it is probably limited by arithmetic, not memory. That must be fixed before any bandwidth claim.

## 6. Published work
Read by me through a page-reading tool (HTML unless noted), not line by line:
- ReadKV, 2610.11245: nested codes written once; Key planes per channel from the query, then Value planes per token from the squared approximate probability (Eq. 2-3, Algorithm 1). Table 2: (4,2) loses 3.4-12.1% perplexity, (8,4) at most 0.66%. Closest work.
- LoopKV, 2611.04137, section 3.3: 4-bit Values as 2+2 planes, low plane only where the attention weight needs it, error bound (Proposition 1); Keys read in full; looped transformers.
- Fathom, 2609.17652, sections 3.2-3.3: 4-bit Keys in bit planes, depth per channel and query by reverse water-filling, top-k rows in bf16; separate index of 68 B.
- RaBitQCache, 2606.31519 (PDF text, method parts): separate 1-bit rotated Key index, unbiased estimator with error bound, top-p selection, full-precision KV for the selected.
- Self-Indexing KVCache, 2603.14224: sign bits are both index and part of the stored Key (1 + 2 bits), top-k, 2-bit Values. So nested coarse-to-fine Keys without extra memory are published.
- PQ-HSA, 2609.33746: tail keeps its approximate logit in the same softmax, times a mean Value per list (Eq. 4-5). So the tail treatment is published. Its Table 8 lists Quest and PQCache as dropping the tail and MagicPIG as a sampling estimate.
- SparQ, 2312.04985v6: approximate scores from r query components, top-k rows, tail times running mean Value (Eq. 10); Keys stored twice (+50%); CPU speedup up to 2.5x in llama.cpp.
- FIER, 2508.08256 (search summary only): 1-bit Keys choose top-k. ParisKV, 2602.07721: code pass, 4-bit rerank, full-precision fetch.
- EmbedKV, 2612.30841: embedded bit planes cut at transmission time, not per query.
- Accelerators (abstract/search summary only): BitStopper 2512.06457, PADE 2512.14322, LeOPArd ISCA 2022: Key bit planes with early termination.
- Not verified: RetrievalAttention, MagicPIG, InfLLM, Quest, PQCache originals (seen only through other papers' summaries), SparK, Energon, ACL 2026 long 326 (PDF not readable).

**What remains, stated narrowly.** I did not find one paper that has all of: (a) one 4-bit cache, no second copy, where the same per-token test unlocks both the other Key bits and the Value; (b) an absolute threshold with the cap G/tau on rows read; (c) the running mean of exactly the unread Values. Each ingredient is published. This supports an engine feature or a systems section citing the papers above, not a main contribution.
A possible use for the paper's own question: after conditioning, little is gained by choosing bits per layer at write time, while choosing tokens at read time saves more than half of the bytes at equal proxy error. That sentence needs the GPU KL first.

## 7. Patch
`refine.patch` against `research/explore_allocation.py` (sha256 5122704f...c168f7); full patched file in `final/research/`. Apply with `patch -p1 < refine.patch` in the repo root.
- `python research/explore_allocation.py check` (CPU): passes. It compares `refine` with a loop over rows, the bytes with a loop count, the cap G/tau, and tau < 0 with the uniform cache.
- `python research/explore_allocation.py reads --model M --out DIR --articles 12`: 20 arms; writes `reads.json` with KL and NLL per article and `read[arm]` = bytes read / bytes of the same uniform cache, summed over all decoded rows from token 1.
- Real tensors, first version of the patch (`verify_patch.py`, `patch/b`; `refine` is unchanged by the rebase): uniform 0.1178, centred 0.1114, tau 2^-7 0.150 at 33.1% of the bytes, 2^-8 0.127 at 37.0%, 6-bit tau 2^-8 0.066 at 29.5% of 200 B.
- Not run on MPS or with a model. It uses only float32, cumsum, where, any and unflatten. Rounding on the GPU is not controlled here.
- Key means come from calibration + tune articles, so tune is not held out; the arms are scored on validation.
