# Calibration-free conditioning of the KV cache

Status: exploratory. Offline, real tensors of Qwen3-1.7B, all 28 layers, two development articles of 512 tokens, `mid+clip` codes.
Scores: KL of the attention weights and relative output error of one layer (NSR), rows 256..511. No NLL, no end-to-end KL, no MPS run.
SmolLM3, Phi-4-mini and Qwen3-4B are untested with real data; the patch only passed synthetic checks for their structure.

## 1. Maps from the weights alone are as good as the calibrated maps
Model of the input: the RMS-normalized input of the block is isotropic, so C = W diag(g^2) W^T; QK-norm then gives gain * x / rms(x); then the
rotary embedding averaged over the positions of the context. Value weights W_O^T W_O were data-free already.
Ratio to the maps in use (`diag`, moments.npz, eps 1e-2), geometric mean over 28 layers x 2 articles; in brackets worst layer. Below 1 is better.

| map | KL 2b | KL 3b | KL 4b | output NSR 2b | 3b | 4b |
|---|---|---|---|---|---|---|
| Hadamard only | 3.94 | 4.27 | 4.41 | 2.91 (18.9 L05) | 3.24 (25.7 L05) | 3.42 (19.7 L05) |
| weights only | 0.862 | 0.926 | 0.979 | 0.940 (1.12 L20) | 0.937 (1.14 L02) | 0.980 (1.20 L11) |
| weights + first 8 tokens | 0.823 | 0.871 | 0.942 | 0.898 (1.09) | 0.900 (1.19) | 0.953 (1.17) |
| weights + first 16 tokens | 0.836 | 0.868 | 0.919 | 0.914 (1.15) | 0.900 (1.13) | 0.930 (1.12) |
| weights + first 64 tokens | 0.884 | 0.907 | 0.945 | 0.940 (1.13) | 0.920 (1.42 L23) | 0.980 (1.36 L26) |
| first 64 tokens, un-rotated, no weights | 0.905 | 0.923 | 0.964 | 0.958 (1.18) | 0.944 (1.44 L23) | 0.990 (1.23) |
| blocks: refit at 64, 128, 256 tokens | 0.871 | 0.897 | 0.930 | 0.931 (1.14) | 0.914 (1.47 L23) | 0.959 (1.20) |
| first 16 tokens, plain statistics | 1.342 | 1.418 | 1.495 | 1.348 (7.8 L05) | 1.368 (7.7 L05) | 1.435 (7.7 L05) |
| first 64 tokens, plain statistics | 1.142 | 1.181 | 1.232 | 1.150 (2.8 L04) | 1.152 (2.7 L04) | 1.210 (3.1 L05) |
| the scored article itself | 1.003 | 0.983 | 0.985 | 0.994 | 0.987 | 0.999 |

Only two articles, so gains of a few per cent (weights below calibration) are not established. "Equal" is what the data support.
That a map fitted on the scored article does not win shows that the diagonal second-moment target is not exactly the loss.
With the expected squared Key score error instead (no codes, t1.py): Hadamard only 1.8..192 times the best diagonal map, weights 1.12..1.44, calibration 1.01..1.26 (layer means).
QK-norm gains with an identity covariance already give 1.23..1.66. So in this model the gains carry most of the Key anisotropy.
Values have no norm: weights 1.066, calibration 1.008..1.014, Hadamard only 1.126 (geometric means). Weights remove about half of the excess there.
**Risk:** SmolLM3 and Phi-4-mini have no QK-norm, so their Keys may behave like the Values here. Use `wdiag16` next to `wdiag` on them.

## 2. Calibrated maps are tied to the token positions of the calibration text
Moments of stored Keys turn with the rotary angle. The maps in use come from texts of 128 and 512 tokens.
Test: turn Keys and Queries of tune1 by the same number of positions. Scores stay the same, only the code sees the shift (t7.py; KL x 100, mean of layers, Key only).

| last position | bits | Hadamard only | map in use | calibration, moments turned to 0..T | weights turned to 0..T |
|---|---|---|---|---|---|
| 512 | 4 | 8.32 | 1.16 | 1.15 | 1.16 |
| 2048 | 4 | 8.37 | 2.27 | 1.39 | 1.39 |
| 4096 | 4 | 8.56 | 3.77 (worst 19.2, L07) | 1.66 | 1.56 |
| 8192 | 4 | 9.07 | 8.42 (worst 68.7, L04) | 1.84 | 1.79 |
| 4096 | 3 | 34.7 | 15.5 | 6.02 | 5.57 |
| 8192 | 3 | 36.0 | 36.2 | 7.02 | 6.55 |

At position 8192 the maps in use are no better than Hadamard only. The fix is a closed form over the position average and costs nothing at run time.
Consequences:
- Stage 8 (running, locked) uses `*_diag_diag.mkvc` at 2048 and 4096 tokens (`benchmarks/j7_revision/stage8_conditioned_retrieval_protocol.json`). `diag_u4` and `diag_u3` are handicapped there. I did not touch it. The effect on retrieval accuracy is not measured; the protocol's own development check gave 17 and 17 of 18.
- The layers become unequal again at long positions (worst / mean KL 5 to 8). An allocation study at long context with these maps would find a gain that comes from the maps.
- Scores on 512-token articles are not affected.
Caveat: the activations are those of a 512-token text; real long texts can differ in more than the angle.

## 3. Convergence and shift
- Expected Key error over the best diagonal map (t3.py, fit tune0, test tune1): plain prefix 16/64/256 tokens 1.47/1.24/1.07, worst layer 4.4/2.2/1.3. Un-rotated prefix 1.17/1.07/1.05. With weights as 16 tokens, 4/8/16/64 tokens: 1.25/1.19/1.14/1.07. Calibration: 1.04.
- Plain prefixes fail because slow rotary pairs have not turned yet. Equal scales inside each rotary pair remove the drift but cost a factor 2.6 (12 in layer 5): rejected.
- Between WikiText articles nothing is lost (other article 0.98..1.01).
- Domain shift, layer 0 only (exact from the embedding table, t6.py; other layers need a model run). Key error over optimum, calibration / weights / own 16 tokens + weights: code 1.054/1.091/1.056, Vietnamese 1.045/1.071/1.038, Chinese 1.053/1.083/1.043, Russian 1.047/1.075/1.041, digit tables 1.182/1.265/1.125. Values on digit tables: 1.202/1.892/1.109; elsewhere at most 1.114. These use eps 1e-3.
- Worst layers: 3, 4, 5, 7 for anything that ignores positions; 11, 13, 23, 26 otherwise.
- eps: 1e-2 leaves 1.26 in layer 0, 1e-3 leaves 1.05 in the worst layer (t4.py). With real codes the mean gain is only 0.5 to 2 %.

## 4. Cost
4-bit cache: 4.25 bits per value with an FP32 scale per 128 values (30,464 bytes per token, from the stage 8 protocol).
- `wdiag`, `tdiag`: one table per model, 229 KB for Qwen3-1.7B, as now. No per-document bytes, same engine kernels, same export format.
- `wdiagN`: one table per document, 229 KB in FP32 = 7.5 tokens of cache = 32/T bits per value (0.063 at T = 512, 0.008 at 4096), half in FP16. The first N tokens stay FP16 until the fit.
- Every further map per document adds the same bytes and one more mapped Query (128 products + 896 additions per head, about as much as scoring 4 to 8 Keys).
- Blocks do not pay: refits at 64/128/256 are no better than one fit at 16 tokens. One map per 512-token block against one averaged map: KL 1.44 vs 1.66 at 4096 and 1.57 vs 1.84 at 8192 (4 bits), a possible later step, and published (Dual-QK).

## 5. Published work (read by me)
- **InnerQ** (https://arxiv.org/html/2602.23200, section 4.3): per-channel Key factors sqrt(max |K|) computed once at the end of prefill, folded into W_Q and W_K. So scales from the prompt are published. No Query statistics, no treatment of positions found.
- **Dual-QK** (https://arxiv.org/html/2610.09827, section 3.4): states that rotary embedding changes the channel statistics seen by a fixed basis beyond the calibration window, and fixes it with buckets of 2048 positions relative to an anchor. So the position effect and the block fix are published. It also fits Query-weighted diagonal scales per KV head (section 3.3). Not in the brief's list: add it.
- **KV-COBRA** (https://arxiv.org/html/2609.24298, appendix G): post-rotary covariance depends on position; a static basis sees the average.
- **WUSH-KV** (https://arxiv.org/html/2609.38121): calibrates on 128 sequences of 32,768 tokens. Our 128 and 512 tokens are not a fair copy of it at long context.
- **RotateKV** (https://arxiv.org/html/2501.16383, Algorithm 1): "tuning-free" but its channel order comes from a calibration pass on WikiText-2.
- **TurboQuant** (https://arxiv.org/html/2504.19874): "data-oblivious" = random rotation and fixed codebooks. I searched the text for online and calibration claims only; InnerQ says the TurboQuant code it timed also uses online per-channel normalization (not verified).
- **NSNQuant** (https://arxiv.org/html/2505.18231v2, section 3.2; read through a page summary): calibration-free, normalizes and shifts chunks of 64 tokens online.
- **OSCAR** (https://arxiv.org/html/2605.17757v1): rotations from an offline calibration set. **OScaR** (https://arxiv.org/html/2605.19660v1): online Hadamard and token norms.
- Not found in four searches: maps computed from W_Q, W_K and QK-norm gains alone; the closed-form position average; un-rotated prefix statistics with the weights as prior. Four searches do not prove novelty.

## 6. Patch
- `calibration_free_v8_to_v9.patch` against explore_v8.py (same bytes as research/explore_kv_transforms.py, sha1 fbb80a06). Full file: `explore_v9.py`.
- `explore_calibration_free.py`: add-on for KL scoring. It imports research/explore_allocation.py and does not edit it, because that file is still changing. It needs v9 in place as research/explore_kv_transforms.py. Checked against the version of explore_allocation.py present at the last run of the check.
- New kinds: `wdiag` (weights), `wdiag16` (weights + first 16 tokens of the scored document, then frozen), `tdiag` (calibration, turned to the context). `diag` is unchanged.
- `--offset P` (add-on: `OFFSET=P`) scores the same articles at positions P.. . The NLL of the F16 arm must not change; that is the control. Phi-4-mini switches its rotary factors beyond 4096 tokens; compare it only with its own F16 arm.
- Checks, CPU: `check_v9.py` (tiny Qwen3, SmolLM3 with layers without rotary embedding, Phi-3 with partial rotary; un-rotated moments equal those of the projections; offset leaves unquantized logits unchanged; maps invert; real tensors of layers 0, 5, 13) and `stack/check_stack.py` (v9, the add-on and explore_allocation.py together; F16 NLL equal at offsets 0 and 5000; any float64 result during scoring raises an error, export in the compact engine format). Not run on MPS.
- Do not use `wdiag16` with the `fisher` step: it sees the map of an earlier document.

Suggested queue, per model:

    OFFSET=0    python research/explore_calibration_free.py arms --model M --out DIR/p0    --articles 12
    OFFSET=3584 python research/explore_calibration_free.py arms --model M --out DIR/p3584 --articles 12

16 arms: F16 and rot, diag, tdiag, wdiag, wdiag16 at 2,2 / 3,3 / 4,4 bits.

Decision rule to fix beforehand: `wdiag` replaces calibration if its KL is within a chosen margin of `tdiag` at both offsets on all four models.

## 7. Deviations
`weights.py` peaked at 798 MB once, above the 700 MB limit, for 6 seconds. It read single tensors of the 1.06 GB GGUF through mmap; no model was loaded or run.
