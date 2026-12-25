# algo-crossfield: ideas from other fields for KV-cache compression

Setup: real tensors of Qwen3-1.7B (`tune0`, `tune1`, 512 tokens each), maps from `moments.npz` (other articles). Score: squared error of the causal attention output after W_O, relative to `diag` + `mid+clip`, in dB (6.02 dB = 1 bit on the tensor concerned). Bytes: b bits + one f32 scale per 128 values (0.25 bit/value, `storage.rs:125`) for every method.
Token 0 is stored exactly for ALL methods unless "token 0 coded" is written. It draws 48% of the attention on average (`stats.py`), and hides or inverts differences. Cost: (16 - b)/T bits per value, the same for every method.
"K 3b, 20 cells" = Keys at 3 bits, 10 layers x 2 articles. "56 cells" = all 28 layers x 2.
This is a proxy on one model. No NLL or KL of the model was computed. Method choices (eps 1e-3, scale rule, beta) were made on the same two articles that are scored here.

## Survivors
### 1. Channel prediction with equal bits (`survivor1_channel_prediction.patch`, kind `gtd`)
Closed-loop prediction of each channel from the channels already coded, after a fixed map that gives every residual the same variance (geometric mean decomposition). Every channel gets the same bit width. The decoder is linear, so a Key is scored with one mapped query, as in WUSH-KV `full`.
Origin: triangular transform coding, where uniform bits are optimal for the GMD coder (Weng, Chen, Vaidyanathan 2010, https://authors.library.caltech.edu/records/m7n1z-hdd37, read as search extracts only); Wiener post filter (Zamir et al. 2008, from memory, not verified).

| Keys, gain over diag (dB) | 2 bits | 3 bits | 4 bits | cells |
|---|---|---|---|---|
| full (WUSH-KV map) | +0.22 | +0.74 | +0.93 | 20 |
| eigen channels + bits per channel (KVTC/AATC-like, integer 0..8) | +6.86 | +6.19 | +5.67 | 20 |
| **gtd, equal bits** | +4.38 | +4.99 | +5.91 | 20, better 20/20 each |
| **gtd + unbiased scale** | +5.56 | +5.83 | +6.40 | 20, better 20/20 each |
| gtd, token 0 coded in both arms | +3.60 | +4.45 | +4.75 | 20, better 20/20 each |

**The bar to beat is not `diag`.** Subtracting a static mean Key and using the unbiased scale, both published and almost free, gives most of the gain at 2 bits (`meanfair.log`, same 20 cells, dB over diag):

| Keys | 2 bits | 3 bits | 4 bits |
|---|---|---|---|
| mean + diag | +1.86 | +1.94 | +2.07 |
| mean + diag + unbiased scale | +5.20 | +3.95 | +3.40 |
| gtd + unbiased scale | +5.56 | +5.83 | +6.40 |
| **net gain of channel prediction** | **+0.4** | **+1.9** | **+3.0** |

1.9 dB is 0.3 bit per Key value at 3 bits. At 4 bits the net gain is largest, but there `diag` is already close to FP16 in NLL, so there is little left to win.

All 28 layers, Keys at 2 bits: gtd +4.15 (worst +1.04), with unbiased scale +5.15 (worst +2.03), 56/56; Keys and Values both at 2 bits: +2.35 / +2.81, 56/56.
All 28 layers, Keys at 3 bits: gtd +4.79 (worst +1.98), with unbiased scale +5.50 (worst +3.32), 56/56 better. Keys and Values both at 3 bits: +2.28 / +2.55, 56/56. Same at 4 bits: Keys +5.82 / +6.23, Keys and Values +2.44 / +2.56, 56/56.
Values stay on `diag`: gtd on both tensors instead of Keys only changes the K+V result by -0.17 / +0.03 / +0.32 dB at 2 / 3 / 4 bits.
Why this matters for the paper: with this coder, separate bit widths per channel matter much less. Without the unbiased scale on either side, equal bits are 2.5 / 1.2 dB behind the allocated coder at 2 / 3 bits and 0.2 dB ahead at 4. The allocated coder was not run with the unbiased scale.

Costs: 0 extra bytes per token. Static tables E, A, B for Keys: 3 x 8 x 28 x 128 x 128 = 11.0 M numbers = 44 MB FP32 (22 MB FP16) for one bit width; `diag` needs 0.03 M. Encoder: a 128 x 128 map plus a triangular recursion for 7 clip values, 128 sequential steps. Decoder: one 128 x 128 query map per block.
**Condition: positions.** Fitted at positions 0..511 and used at 4096+, the same text loses 9.9 dB against diag at 0 (K 3b, 18 cells, with unbiased scale). The patch therefore stores Keys with positions relative to their block (`--block 512`): q.k does not change when both are turned back by the block start, so the statistics are always those of positions 0..511. One more query map per 512 tokens, about 25% of the dot-product work (16384 of 65536 multiplications).

Published for KV caches? I found no KV paper with channel prediction, triangular/geometric-mean decomposition or uniform bits by design. Nearest: AATC (https://arxiv.org/html/2608.14191v1, HTML read by a summarizing fetch, first half: attention-weighted transform coding, integer bits per channel by dynamic program, no prediction), KVTC (https://arxiv.org/html/2511.01815v2, same way: PCA + dynamic program + DEFLATE), SQuat (https://arxiv.org/html/2503.24358v2, same way: after each element the remaining ones are updated so that the error avoids the query subspace; no whitening, no equal-variance design). SQuat is the closest relative: a reviewer will ask for it as a baseline. Absence from a few searches is not proof of novelty.

### 2. Unbiased decode scale (`survivor2_unbiased_scale.patch`, code flag `+unb`) - NOT new
Store s' = s <y,y>/<y,yq> instead of s, so that the coded Key has the right projection on the Key. Zero bytes, zero decode cost.
Keys, 20 cells: +3.19 / +1.97 / +1.38 dB at 2 / 3 / 4 bits, 20/20 each; all layers at 3 bits +1.86, 56/56. Values: +0.09 / - / +0.05.
Only with token 0 exact. Token 0 coded: -0.39 (4/20 better) / +0.55 (17/20) / +0.94 (20/20).
Published: this is RaBitQ's estimator, and arXiv 2604.19528v2 section 4.4 already uses RaBitQ for KV caches (https://arxiv.org/html/2604.19528, read by summarizing fetch). Use it as a stronger baseline, not as a contribution.

### No third patch
Token prediction (idea 3) also passed offline, but folder `algo-redundancy` is working on it, so I left it there.

## Finding outside the task: the static `diag` map depends on the position
Exact attention does not change when all positions are shifted. The quantized one does. Keys at 3 bits, 18 cells, maps fitted at 0..511, dB relative to diag at 0:
| | at 0 | at 1024 | at 4096 | at 16384 |
|---|---|---|---|---|
| diag | 0 | -1.97 | -5.51 | -8.19 |
| rot | -6.59 | not run | -6.78 | not run |
So most of the lead of `diag` over `rot` is gone at 4096. One scale per rotary pair does not depend on the position but loses 3.85 dB at once (idea 27). This shifts the whole text, token 0 included; a real long prompt has not been tested. All development articles have 512 tokens, so the current NLL results cannot show it. It concerns every long-context claim, including retrieval if its contexts are longer than the fitting texts. `--offset 4096` in patch 1 tests it on the GPU; `--block 512` is the repair.

## All ideas
"calc" = killed by calculation, "test" = measured here, "pub" = already published for KV caches.

| # | Idea (field) | Why it could work; bytes and compute | Killing test and number | Verdict |
|---|---|---|---|---|
| 1 | Channel prediction, equal bits (transform coding, MIMO) | eigenvalue spread of Keys is worth 5.6 dB beyond `full` in theory; 0 bytes, 44 MB static | test: +4.99 dB, K 3b, 20/20 | **survives** |
| 2 | Unbiased decode scale (RaBitQ, vector search) | coded Keys are too short; 0 bytes | test: +1.97 dB, K 3b, 20/20 | **survives, pub** |
| 3 | Token prediction with score recursion s_j = q.r_j + beta s_(j-1) (DPCM) | neighbouring Keys correlate 0.56; 0 bytes, 1 multiplication per score | test: +3.68 dB, with #2 +4.96, K 3b, 20/20 | passes; left to algo-redundancy |
| 4 | Eigen channels + bits per channel (reverse water-filling) | as #1; mixed widths need more kernels | test: +6.19 dB, but KVTC and AATC | pub |
| 5 | Remove the mean Key (softmax ignores a common shift) | mean = 66% of Key energy; 0 bytes | test: +1.94 dB K 3b, 20/20; with #2 +3.95; token 0 coded only +0.89 dB K, -1.87 V. Added to #1 it harms (-5.77 dB). NSNQuant subtracts means | pub; use it as the baseline |
| 6 | Wiener read-out on `diag` | decoder only, 0 bytes | test (token 0 coded): -0.43 dB K 3b, -2.06 V | killed |
| 7 | Wiener read-out on `full` | same | test (token 0 coded): +0.15 dB K 3b, -0.71 V | killed |
| 8 | Dense map `full` | known optimum without prediction | test: +0.74 dB K 3b; WUSH-KV | pub |
| 9 | Trellis-coded / dependent quantization (VVC) | about 1 dB from better cells; Viterbi at encoding | MiSTiQ, arXiv 2611.21216 (abstract read) | pub |
| 10 | E8 / Leech lattice (error-correcting codes) | denser packing | calc: 0.65 / 1.03 dB at most, below #9 | killed |
| 11 | Small vector codebooks, additive quantization | joint coding of 2 to 8 channels | calc: 1.3 dB for pairs over the best scalar code at high rate; NSNQuant uses a Gaussian codebook | pub |
| 12 | Sign-data hiding: scale bits in code parities (HEVC) | saves 8 to 16 bits per vector | calc: saves 0.38 dB, costs 0.10 dB (8-bit scale, 16 values per hidden bit), net 0.28 | killed: too small |
| 13 | 8-bit logarithmic scale | 0.25 -> 0.0625 bit/value | test: quality +0.09 (2b), +0.50 dB (4b) on K, so 4.4% fewer bytes at 4 bits, 5.8% at 3, 8.3% at 2 | keep as bookkeeping, no contribution |
| 14 | Least-squares decode scale | 0 bytes | test: +0.08 (2b), +0.85 dB (4b) K, below #2 | killed |
| 15 | Noise feedback along tokens (sigma-delta) | attention averages neighbours | calc: neighbour weights correlate 0.059, bound 0.015 dB; test beta 0.1: +0.30 / 0.00 dB K 2b/4b | killed |
| 16 | New random rotation per token (noise averaging) | decorrelates errors | test: -0.09 / -0.17 dB K 2b/4b | killed |
| 17 | Subtractive dither | removes bias | calc: error stays step^2/12, 0 dB | killed |
| 18 | Unbiased stochastic rounding | errors average out | calc: step^2/6 instead of /12, -3 dB, only 7 effective tokens to average | killed |
| 19 | Half of the eigen channels at twice the bits (compressed sensing with a known basis) | low-rank Keys | test: +2.31 dB K 2b, -9.60 K 4b, -4.83 V 2b | killed |
| 20 | Random sketch, 64 of 128 dimensions (sketching) | shorter vectors | calc: score variance 1/128 against 0.0115/128, -19 dB at 4 bits | killed |
| 21 | Redundant frame, twice the coefficients at half the bits (sampling theory) | oversampling | calc: 0.1188/2 = 0.059 against 0.0115, -7.1 dB at 4 bits | killed |
| 22 | Block transform over 8 tokens (JPEG, video) | neighbours correlate | calc: bound 1.6 dB K, 0.36 dB V from the lag-1 correlation; #3 is simpler | killed |
| 23 | Reference token (motion compensation) | nearest earlier token | statistic: 3.2 dB K, 2.2 dB V (median), minus 0.4 dB for a 9-bit index; PatternKV codes residuals to patterns (search extract) | pub |
| 24 | Prediction from the previous layer | same residual stream | calc: every score reads two layers, memory traffic x2; CORAL-KV does it for video (title only) | killed |
| 25 | Recompute layer 0 from token ids | exact, no cache for one layer | calc: saves 1/28 = 3.6% and costs a matrix product per cached token and step | killed |
| 26 | Entropy coding, fixed-size blocks per token | 0.53 bit/value at 4 bits | calc: 235 M symbols to decode per new token at T = 4096; KVTC uses DEFLATE | killed for an active cache, pub |
| 27 | One scale per rotary pair | map commutes with the rotary embedding | test: -3.85 dB K 3b, 0/20 | killed |
| 28 | Wyner-Ziv binning with the query as side information | decoder knows q | calc: even one coordinate known exactly saves 1/128 = 0.8% of the bits; the useful part (weighting by the query moment) is already in `diag` | killed |
| 29 | Unequal error protection, parity bits (channel coding) | protects important bits | calc: memory has no bit errors, gain 0, costs bytes | killed |
| 30 | Progressive decoding: high bits for all tokens, low bits for attended ones (scalable video) | less traffic | calc: all bits are still stored, 0 bytes saved | killed |
| 31 | Score-aware anisotropic loss (ScaNN) | error along the Key matters most | #2 removes that component completely; not tested separately | merged with #2 |
| 32 | Block-relative positions (gauge symmetry) | statistics no longer depend on the position; 0 bytes | test: +5.29 against +4.99 dB with 128-token blocks, K 3b; no gain by itself | part of patch 1 |

## Patches and commands
Built against `explore_v8.py`, which was identical to `research/explore_kv_transforms.py` at 09:36. `all.patch` = both.
- The patches do not contain mean removal; the arm `mean + diag + unb` has to come from another folder (`algo-redundancy` or `algo-maps` test centred maps). Without it the GPU result for `gtd` cannot be judged.
- Arms: `3,3:gtd,diag:mid+clip` and `3,3:gtd,diag:mid+clip+unb` against `3,3:diag,diag:mid+clip` and `3,3:diag,diag:mid+clip+unb`. Then `4,4`, `2,2`, `3,2`. Add `--offset 4096` with and without `--block 512`. For Phi-4-mini keep offset + 512 below 4096: I believe its rotary frequencies change there (not checked).
- In `explore_allocation.py`: QUANTIZERS entries use one kind for both sides (`[kind, kind]` in `all_maps`), so `gtd` for Keys and `diag` for Values needs a pair there; `use()` must also set `ex.S.unbiased`; set `ex.S.offset` / `ex.S.block` after fitting. Use its first-token option (`A.skip = 1`) in every arm. I did not patch or run that file.
- `gtd` always uses mid+clip codes and supports 2, 3, 4, 5, 6 and 8 bits. `--export` does not support it.
- Self-checks passed on the CPU: `check1.py` (synthetic gain, code count, per-head bits, equality with the reference on a real layer), `check23.py` (tiny random Qwen3: the offset leaves exact attention unchanged, block-relative Keys make the result independent of it).
- MPS: only float32 operations on the device and all decompositions on the CPU, but it was not run on MPS. Encoding is 128 sequential steps per tensor: 0.3 to 0.45 s per layer for 512 tokens on one CPU thread. Fitting takes about 0.9 s per layer and tensor.

## Not checked
NLL or KL of a model; other models; real long prompts; SQuat as a baseline; paired tests between gtd and the allocated coder.
Ideas 6 and 7 were tested with token 0 coded only, so their numbers could change with token 0 exact.
Raw output: `mean.log` (first screen, token 0 coded, 7 layers x 2), `meanfair.log`, `b.log`, `c.log`, `pos.log`, `s.log`.
