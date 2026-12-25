# algo-codes: better 2 and 3 bit codes for conditioned Keys and Values

All numbers are offline proxies on Qwen3-1.7B or synthetic data. No NLL was computed. Nothing ran on MPS.

## 1. Result
`tcq` = 16-state trellis code, int8 levels trained on Gaussian vectors, 1-byte logarithmic scale.
`tcqw` = same storage, same decoder; the search minimizes e^T W e, W = Query second moment (Keys) or W_O^T W_O (Values) seen through the inverse map, plus 0.1 x its mean on the diagonal.

Ratio to `diag` + `mid+clip`, geometric mean over all 28 layers, 95% interval over layers, article tune1. Maps and W come from moments.npz (other articles). Levels come from synthetic data only. Source: run3_K.json, run3_V.json, printed by sum3.py.

| code (map) | Key KL, 2 bits | Key KL, 3 bits | Value output error, 2 bits | 3 bits |
|---|---|---|---|---|
| lloyd (diag) | 0.855 [0.800, 0.914] | 1.052 [0.983, 1.126] | 0.848 [0.843, 0.852] | 0.817 [0.814, 0.821] |
| tcq (diag) | 0.541 [0.504, 0.580] | 0.578 [0.541, 0.618] | 0.529 [0.521, 0.537] | 0.467 [0.462, 0.472] |
| tcqw (diag) | 0.265 [0.241, 0.291] | 0.267 [0.245, 0.290] | 0.487 [0.477, 0.498] | 0.437 [0.430, 0.444] |
| mid (full) | 0.799 [0.757, 0.843] | 0.839 [0.793, 0.887] | 0.977 [0.965, 0.990] | 0.973 [0.959, 0.988] |
| tcq (full) | 0.444 [0.416, 0.475] | 0.465 [0.433, 0.499] | 0.522 [0.513, 0.530] | 0.460 [0.453, 0.468] |
| tcqw (full) | 0.268 [0.247, 0.291] | 0.260 [0.240, 0.282] | not run | not run |

- `tcq` and `tcqw` lower Key KL and Value error in 28 of 28 layers at both rates. Exception: the output error caused by Keys at 3 bits, `tcq` on `diag`, better in 27 of 28 (worst layer 1.08).
- With `tcqw` the dense `full` map no longer helps: 0.268 against 0.265, and 0.260 against 0.267.
- Use `tcqw` for Keys and `tcq` for Values. On Values the weight adds only 6 to 8%, because their error weight is nearly flat (section 4).

### What `tcqw` adds over greedy weighted rounding
Same article (tune1), Keys, 28 layers, same `diag` map, same W, same share 0.1, same element order, equal bytes (greedy.py, greedy.log). "Greedy" keeps one path and pushes each error into the later elements; on `mid` levels the scale is the best of the seven CLIPS in the weighted error; on Lloyd-Max levels it is the rms scale without a refit, whereas `tcqw` refits its scale, so a small part of that gap can come from the refit.

| Key KL ratio | 2 bits | 3 bits |
|---|---|---|
| greedy on `mid` levels / `mid+clip` | 0.553 [0.503, 0.606] | 0.467 [0.433, 0.502] |
| greedy on Lloyd-Max levels, 1-byte scale / `mid+clip` | 0.434 [0.403, 0.468] | 0.456 [0.423, 0.492] |
| **`tcqw` / greedy on `mid` levels** | 0.479 [0.439, 0.522] | 0.571 [0.548, 0.595] |
| **`tcqw` / greedy on Lloyd-Max levels, 1-byte scale** | 0.610 [0.586, 0.634] | 0.585 [0.573, 0.597] |

All ratios are below 1 in 28 of 28 layers. The gains of the weight and of the trellis roughly multiply. This KL is of the attention weights of one layer, so it cannot be compared with the GPU figures 0.62 to 0.77 (I did not see that code or data). Greedy keeps 1 path instead of 16, so its search should be much cheaper than 15 us; I did not time it. Greedy on Lloyd-Max levels also keeps a cheaper read path (plain table lookup).

### One bit less?
```
K: tcq at 36 bytes / mid+clip at 52 bytes 2.21 [2.06, 2.38], lower in 0/28
K: tcqw at 36 bytes / mid+clip at 52 bytes 1.08 [1.00, 1.17], lower in 10/28
V: tcq at 36 bytes / mid+clip at 52 bytes 1.95 [1.93, 1.96], lower in 0/28
V: tcqw at 36 bytes / mid+clip at 52 bytes 1.79 [1.77, 1.82], lower in 0/28
```

## 2. Bytes
36 bytes per vector of 128 values at "2 bits" (2.25 bits per value) and 52 at "3 bits" (3.25), the same as `mid` with its f32 scale.
Layout of `tcq` and `tcqw`: 108 values x b bits + 20 values x (b+1) bits + 4 bits start state + 8 bits scale = 8 x 36 or 8 x 52.
About a fifth of the gain (in log units) comes from the smaller scale alone: `mid8` (uniform levels, 1-byte scale, 24 extra bits) has Key KL 0.896 / 0.890 and Value error 0.862 / 0.870 (run2.json, tune0). A reviewer will ask for this control.
Scale range on real tokens: -1.9 to +3.0 octaves around the median of the head (structure.log); the byte covers 16 octaves. The harness does not clip to that range.
Fixed memory, independent of tokens: 960 bytes of levels for 2 to 4 bits; for `tcqw` one triangular 128 x 128 matrix per head, needed only when a token is written (7.4 MB as f32 for all Keys of Qwen3-1.7B, computed: 28 x 8 x 8256 x 4 bytes).

## 3. Synthetic comparison (synth_2bit.log, synth_3bit.log)
Gap in dB to the Gaussian bound 2^(-2R), R = all bytes including the scale. G = i.i.d. Gaussian. S = structured data that I designed (spread spectrum, token norms, lag-1 correlation 0.5, 0.5% massive tokens).

| code | G 2.25 | G 3.25 | S 2.25 | S 3.25 |
|---|---|---|---|---|
| max (paper) | 11.24 | 8.33 | 11.19 | 8.17 |
| mid+clip | 4.23 | 5.08 | 4.13 | 4.95 |
| uniform + dither | 4.03 | 4.63 | 3.93 | 4.49 |
| mid8 | 3.64 | 4.50 | 3.54 | 4.36 |
| Lloyd-Max | 3.56 | 4.22 | 3.47 | 4.10 |
| product codes (4 and 2 dims) | 2.85 | 3.47 | 2.81 | 3.43 |
| E8, ball codebook | 2.74 | 3.17 | 2.69 | 3.14 |
| entropy-coded scalar, fixed budget, ideal coder | 2.47 | 2.56 | 2.49 | 2.58 |
| Leech, ball codebook (one E8 block) | 1.94 | 2.35 | 1.91 | 2.34 |
| trellis, 8 states | 1.99 | 2.12 | 1.94 | 2.07 |
| **trellis, 16 states** | 1.79 | 1.94 | 1.77 | 1.89 |
| trellis, 64 states | 1.55 | 1.65 | 1.53 | 1.62 |
| Lloyd-Max + previous token | | | 2.63 | 3.20 |
| trellis 16 + previous token | | | 0.89 | 0.97 |

- E8 and Leech are optimistic: I counted the points in the ball and did not write an index. The entropy coder is an ideal one.
- D4 was not run: its granular gain (0.37 dB, from memory) is below E8, which already loses to the trellis.
- Dithering is only slightly better than `mid+clip` and worse than the same bytes without dither (`mid8`).
- Scale choice: rescaling to keep <k^, k> = <k, k> gives no clear gain over least squares (tcq16-unb against tcq16, run2.json: KL 0.528 against 0.542 at 2 bits, 0.574 against 0.554 at 3 bits).
- Previous-token prediction looks strong but makes every token depend on the one before it. On real mapped Keys the unquantized lag-1 gain is 2.5 to 4.2 dB, on Values 0.0 to 1.0 dB (structure.log). Not tested with quantization on real data here.

## 4. Why the weight matters for Keys
Arithmetic over geometric mean of the eigenvalues of W after `diag`: 2.9 to 5.1 dB for Keys, 0.1 to 0.5 dB for Values (10 of 28 layers, structure.log). `diag` flattens only the diagonal. This is the room that the search can use.
The regularizer was fixed at 0.1 before the sweep. On tune0, layers 0, 9, 18 and 27, values 0.03 to 0.3 give Key KL 0.42 to 0.65 of `tcq` (lam.log).

## 5. Cost (dot.c, enc.c: one thread, loaded M4, best of many runs, no raw samples kept: anecdotal)
- Read: decode + int8 dot product per Key: 2-bit plain 2.9 ns, 4-bit plain 1.5 ns, trellis 8.3 ns at 2 bits and 14.2 ns at 3 bits. The kernels equal a scalar reference. No state machine is needed: every value depends on 5 neighbouring stored bits and its own symbol, then one table lookup. The extra bit of the last 20 values is not included. With 4096 cached tokens and 224 KV heads, trellis at 2 bits adds about 5 ms per generated token on one thread (computed).
- Write: `tcq` 3.1 us and `tcqw` 15 us per vector in plain C. For Qwen3-1.7B (224 Keys per token) that is 0.7 ms and 3.4 ms per token on one thread (computed). In a long prefill this is a real cost: 4096 tokens x 3.4 ms = 14 s of one core.
- AVX2 has no 64-entry table instruction; it needs four 16-entry lookups and blends. Not written, not timed.

## 6. What is published
"Read" means that I queried the page through a fetch tool that summarizes it; I did not check every sentence against the PDF.
- Trellis codes for KV caches: **published**. MiSTiQ, https://arxiv.org/abs/2611.21216 (HTML read): trellis with 16-bit state, beam search of 128, GPU formats, Keys and Values, 1.25 and 2.25 bits (Table 1). I saw no Query weight in its search and no CPU or latency numbers.
- Trellis codes for weights: QTIP, https://arxiv.org/html/2406.11235v4, Table 1 (read): 2-bit Gaussian MSE 0.118 Lloyd-Max, 0.089 E8, 0.068 to 0.071 trellis, bound 0.063. My 2-bit tables: 0.1166 Lloyd-Max, 0.0801 with 16 states and 64 levels.
- E8 for Keys: https://arxiv.org/html/2610.15384 (read), 2.25 bits per value with the norm.
- Greedy, Query-aware sequential rounding with an unchanged decoder: **published**. SQuat, https://arxiv.org/html/2503.24358 (read), Eq. 2 and 3: a penalty on the error inside the Query subspace, later elements updated after each quantized one. GPTQ-like shaped rounding should therefore not be called new.
- Query-weighted metric with vector codes: NOVA-KV, https://arxiv.org/html/2608.04074 (read): the weight sits in the map, the search is plain Euclidean.
- The rescaling |v|^2 / <v, vQ> is in NSNQuant, https://arxiv.org/html/2505.18231v2 (read).
- HeadQ, https://arxiv.org/abs/2605.03562: the arXiv page says that the author withdrew it. Do not cite it as support.
- **Not found** in three searches on this point: a trellis search for KV caches in which every survivor carries feedback under the Query second moment. This is a combination of known parts, so claim it only as such. Trellis search with noise feedback and per-survivor processing are old ideas in speech coding and communications (from memory, not verified).

## 7. Files (this folder)
- `tcq.patch`: against explore_v8.py. New arm codes: `lloyd`, `tcq`, `tcqw`, for example `3,3:diag,diag:tcqw`. 8 bits fall back to `mid` with clip. `explore_v8_tcq.py` is the patched file, `make_patch.py` builds both.
- `check_tcq.py`: CPU self-check, passes. It covers: no float64 inside `coded`; stored bits rebuild every table index; the `tcq` search equals brute force; weighted search with identity weight equals `tcq`; lists of bits per head; zero vectors.
- `research/explore_allocation.py`, function `use`: the code list ("mid", "kivi") must become ("mid", "kivi", "lloyd", "tcqw", "tcq"), and QUANTIZERS needs entries such as "diag_tcqw": ("diag", "tcqw"). Its calls to `ex.coded` work unchanged; the maps now have a third element.
- `tcqw` applies to both sides. For a mixed arm (Keys `tcqw`, Values `tcq`) a small change is needed; the expected loss from using it on both sides is only time.

## 8. Limits
- One model, two articles, offline proxies. The other three models, NLL and retrieval are open.
- `tcqw` depends on calibration Queries. A shift of domain or language can reduce the gain; not tested.
- Intervals are over layers of one article, not over articles.
- MPS speed and memory are unknown. The weighted search holds 8 x 512 x 16 x 128 floats (34 MB) at a time and runs 128 steps per 512 tokens and layer.

## 9. An error of mine
My first queue script contained `pkill` with a pattern that also matched `run2.py` of algo-maps and algo-redundancy. I stopped the script before that line ran; both processes were still alive afterwards. The replacement killed only process 22066, which was mine.
