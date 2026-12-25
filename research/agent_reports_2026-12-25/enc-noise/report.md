# enc-noise: errors of different tokens and heads made to cancel

Exploratory. Qwen3-1.7B only, offline tensors, 28 layers, 512 tokens, scored on rows 256..511. **No KL or NLL.** 25 Dec 2026.

## Verdict
Zero extra bytes, same decoder. Output error against `tcqw` at 2 / 3 bits: x0.711 / x0.765 (tune1) and x0.694 / x0.750 (tune0), 28 of 28 layers each time.
Part of that comes from fitting the newest token to its own Query, which a real engine gets for free by reading that token exactly. With the newest token exact for its own Query: x0.798 / 0.861 and x0.786 / 0.840. This is the number to quote.
Behind an exact window of 64 tokens: x0.74 / 0.82 and x0.72 / 0.81.

## Ceiling asked for first (ceil.py)
- E[a_ij a_i(j-1)] / E[a_ij^2]: Values 0.26 / 0.27 (per layer 0.07..0.47), Keys -0.01.
- Fixed filter over distance (classical sigma-delta): Values x0.907 / 0.901, Keys x0.982 / 0.982. Below the 10% stop line for the whole output error.
- Oracle with later attention rows: Values x0.705 / 0.695, Keys x0.861 / 0.859. The gap is content, and the attention row of the token at write time shows part of it, so I did not stop. First-order analysis with white errors, not a proven bound: the closed loop on Values also changes the trellis metric.
- Metric over the 8 heads of one Value: sequential bound x0.80, inside one head x0.925.

## Encoder
Target of token t = x_t - (weighted sum of the errors of tokens < t) - (term for heads already coded), then the trellis. Pieces:
1. `s`: the weight of an old error is a small linear model per head: distance profile, attention row of t, row of t-1, row of t-1 moved by one, mean attention received. Fitted on the fitting texts.
2. `j`: trellis metric of Values = W_O^T W_O times the calibrated co-attention of head pairs; the error of a coded head moves the target of the next head.
3. `z`: residual that the Key errors leave in the own row, as a predictor for later rows.
4. Keys: as 1, each weight times <v_t - o_t, v_s - o_t> / |v_t - o_t|^2 in the output metric.
5. Reader `all` only: exact own-row term.
6. The shift is capped at c x (usual rounding error), c in {0.5, 1, 2, 4} chosen per layer on the fitting texts. **Needed**: without the cap layers 19 and 26 of tune0 blew up (Value error x36 and x5 at 3 bits, run1).

`all` = yardstick s1w0. `own` = newest token exact for its own Query. A trailing x = encoder made for the other reader. No suffix after KV/K/V = control.
KVj metric only; KVs feedback only; KVz with Key residual; KVjz with metric; KVall with Keys too.
```
tune1 28 layers: error x1000 at 2 / 3 bits, ratio to tcqw (layers better), worst layer
  all KV       57.14 x1.000 (0) worst 1.00    12.52 x1.000 (0) worst 1.00
  all K        24.53 x1.000 (0) worst 1.00     5.07 x1.000 (0) worst 1.00
  all V        29.84 x1.000 (0) worst 1.00     7.09 x1.000 (0) worst 1.00
  all Vm       26.58 x0.891 (28) worst 0.97     6.43 x0.908 (28) worst 0.98
  all Vj       25.79 x0.864 (28) worst 0.95     6.28 x0.886 (28) worst 0.97
  all Vs       24.01 x0.805 (28) worst 0.94     5.91 x0.834 (28) worst 0.96
  all Vjs      21.93 x0.735 (28) worst 0.89     5.41 x0.764 (28) worst 0.89
  all Ks       23.32 x0.951 (22) worst 1.12     4.84 x0.955 (19) worst 1.06
  all KVj      52.06 x0.911 (28) worst 0.96    11.65 x0.930 (28) worst 0.98
  all KVs      44.80 x0.784 (28) worst 0.88    10.22 x0.816 (28) worst 0.92
  all KVz      43.92 x0.769 (28) worst 0.88    10.19 x0.814 (28) worst 0.92
  all KVjz     41.85 x0.732 (28) worst 0.81     9.74 x0.778 (28) worst 0.85
  all KVall    40.65 x0.711 (28) worst 0.79     9.59 x0.765 (28) worst 0.84
  all KVjzx    48.21 x0.844 (26) worst 1.24    11.27 x0.900 (24) worst 1.41
  all KVallx   47.17 x0.825 (26) worst 1.22    11.18 x0.892 (24) worst 1.40
  own KV       39.26 x1.000 (0) worst 1.00     8.58 x1.000 (0) worst 1.00
  own K        18.45 x1.000 (0) worst 1.00     3.89 x1.000 (0) worst 1.00
  own V        19.58 x1.000 (0) worst 1.00     4.55 x1.000 (0) worst 1.00
  own Vm       17.43 x0.890 (28) worst 0.96     4.16 x0.913 (28) worst 0.98
  own Vj       16.91 x0.864 (28) worst 0.94     4.06 x0.892 (28) worst 0.98
  own Vs       15.71 x0.802 (28) worst 0.92     3.86 x0.847 (28) worst 0.95
  own Vjs      14.33 x0.732 (28) worst 0.87     3.53 x0.775 (28) worst 0.91
  own Ks       17.45 x0.946 (25) worst 1.07     3.81 x0.979 (15) worst 1.07
  own KVj      36.05 x0.918 (28) worst 0.97     8.05 x0.939 (28) worst 0.98
  own KVs      34.47 x0.878 (28) worst 0.94     7.84 x0.914 (28) worst 0.96
  own KVz      33.51 x0.853 (28) worst 0.92     7.81 x0.911 (28) worst 0.97
  own KVjz     32.04 x0.816 (28) worst 0.88     7.46 x0.870 (28) worst 0.93
  own KVall    31.33 x0.798 (28) worst 0.88     7.39 x0.861 (28) worst 0.95
  own KVjzx    32.04 x0.816 (28) worst 0.93     7.52 x0.876 (28) worst 0.94
  own KVallx   31.23 x0.795 (28) worst 0.88     7.43 x0.866 (28) worst 0.94
tune0 28 layers: error x1000 at 2 / 3 bits, ratio to tcqw (layers better), worst layer
  all KV       56.55 x1.000 (0) worst 1.00    12.30 x1.000 (0) worst 1.00
  all K        24.57 x1.000 (0) worst 1.00     5.09 x1.000 (0) worst 1.00
  all V        28.92 x1.000 (0) worst 1.00     6.82 x1.000 (0) worst 1.00
  all Vs       22.98 x0.795 (28) worst 0.96     5.66 x0.830 (27) worst 1.02
  all Vjs      20.96 x0.725 (28) worst 0.93     5.18 x0.759 (28) worst 0.96
  all Ks       23.15 x0.942 (22) worst 1.04     4.81 x0.947 (23) worst 1.12
  all KVz      42.49 x0.751 (28) worst 0.89     9.87 x0.802 (28) worst 0.92
  all KVjz     40.41 x0.715 (28) worst 0.80     9.46 x0.769 (28) worst 0.86
  all KVall    39.27 x0.694 (28) worst 0.79     9.23 x0.750 (28) worst 0.85
  all KVjzx    46.93 x0.830 (27) worst 1.29    10.92 x0.887 (23) worst 1.40
  all KVallx   45.78 x0.810 (27) worst 1.28    10.67 x0.868 (23) worst 1.38
  own KV       39.31 x1.000 (0) worst 1.00     8.51 x1.000 (0) worst 1.00
  own K        18.56 x1.000 (0) worst 1.00     3.90 x1.000 (0) worst 1.00
  own V        19.22 x1.000 (0) worst 1.00     4.45 x1.000 (0) worst 1.00
  own Vs       15.15 x0.789 (28) worst 0.90     3.71 x0.835 (28) worst 0.94
  own Vjs      13.86 x0.721 (28) worst 0.85     3.41 x0.767 (28) worst 0.90
  own Ks       17.78 x0.958 (22) worst 1.12     3.71 x0.952 (20) worst 1.05
  own KVz      32.97 x0.839 (28) worst 0.93     7.63 x0.897 (28) worst 0.97
  own KVjz     31.46 x0.800 (28) worst 0.88     7.32 x0.860 (28) worst 0.96
  own KVall    30.91 x0.786 (28) worst 0.89     7.15 x0.840 (28) worst 0.94
  own KVjzx    31.38 x0.798 (28) worst 0.99     7.37 x0.866 (26) worst 1.06
  own KVallx   30.63 x0.779 (28) worst 0.90     7.23 x0.849 (25) worst 1.06
```
## Encoder memory and exact windows (run4.py)
KVall-READER-B: the encoder remembers the errors of the last B tokens. W: newest tokens the reader keeps exact.
```
tune1 28 layers. Control error x1000 and ratio to it, 2 / 3 bits; W = newest tokens that the reader keeps exact
  KV              W0  57.14  12.52  W1  39.26   8.58  W16  10.06   1.99  W64   5.45   1.08
  KVall-all-16    W0 0.734(28) 0.780(28)  W1 0.813(28) 0.867(28)  W16 0.771(28) 0.875(27)  W64 0.802(28) 0.895(26)
  KVall-all-4     W0 0.749(28) 0.794(28)  W1 0.822(28) 0.878(27)  W16 0.794(28) 0.892(24)  W64 0.819(28) 0.906(25)
  KVall-all-512   W0 0.711(28) 0.765(28)  W1 0.795(28) 0.866(28)  W16 0.731(28) 0.846(26)  W64 0.741(28) 0.848(25)
  KVall-all-64    W0 0.719(28) 0.774(28)  W1 0.796(28) 0.866(28)  W16 0.740(28) 0.860(27)  W64 0.762(28) 0.880(26)
  KVall-own-16    W0 0.847(25) 0.897(24)  W1 0.822(28) 0.866(28)  W16 0.773(28) 0.859(28)  W64 0.795(28) 0.874(28)
  KVall-own-4     W0 0.858(25) 0.914(24)  W1 0.833(28) 0.888(28)  W16 0.797(28) 0.884(28)  W64 0.813(28) 0.892(28)
  KVall-own-512   W0 0.825(26) 0.892(24)  W1 0.798(28) 0.861(28)  W16 0.720(28) 0.816(28)  W64 0.738(28) 0.816(28)
  KVall-own-64    W0 0.830(25) 0.899(24)  W1 0.802(28) 0.868(28)  W16 0.740(28) 0.843(28)  W64 0.758(28) 0.854(27)
tune0 28 layers. Control error x1000 and ratio to it, 2 / 3 bits; W = newest tokens that the reader keeps exact
  KV              W0  56.55  12.30  W1  39.31   8.51  W16   9.41   1.84  W64   5.68   1.12
  KVall-all-16    W0 0.719(28) 0.771(28)  W1 0.800(28) 0.860(26)  W16 0.757(28) 0.861(27)  W64 0.786(28) 0.889(26)
  KVall-all-4     W0 0.738(28) 0.788(28)  W1 0.816(28) 0.876(26)  W16 0.790(28) 0.885(28)  W64 0.818(28) 0.908(24)
  KVall-all-512   W0 0.694(28) 0.750(28)  W1 0.779(28) 0.849(25)  W16 0.711(28) 0.818(27)  W64 0.733(27) 0.837(27)
  KVall-all-64    W0 0.705(28) 0.763(28)  W1 0.784(28) 0.857(26)  W16 0.731(28) 0.839(27)  W64 0.752(28) 0.860(27)
  KVall-own-16    W0 0.823(27) 0.889(23)  W1 0.801(28) 0.863(28)  W16 0.756(27) 0.855(28)  W64 0.776(27) 0.877(28)
  KVall-own-4     W0 0.846(27) 0.898(24)  W1 0.825(28) 0.876(28)  W16 0.794(28) 0.889(28)  W64 0.815(28) 0.911(27)
  KVall-own-512   W0 0.810(27) 0.868(23)  W1 0.786(28) 0.840(28)  W16 0.706(28) 0.794(28)  W64 0.724(27) 0.805(28)
  KVall-own-64    W0 0.818(27) 0.878(23)  W1 0.795(28) 0.854(28)  W16 0.736(27) 0.827(28)  W64 0.759(27) 0.835(28)
```
## Limits
- **Encoder memory.** The feedback needs the errors of earlier tokens, so their originals. Free in prefill. In decoding it is a transient buffer of B tokens. If a buffer exists, reading it exactly is worth far more (W16 cuts the control error by about 4), so the use is prefill, or on top of an exact window, where the buffer is already there.
- The encoder must match the reader: made for `own`, read as `all`, single layers get worse (up to x1.29 at 2 bits, x1.41 at 3).
- Keys alone gain 4 to 6%, with 15 to 25 of 28 layers better and a worst layer of x1.12. The "common shift" idea has nearly nothing to use: the static Key correlation is about 0 (except layer 0, -0.31).
- Values compensating Key errors: KVz / KVs = x0.98 at 2 bits, x0.997 at 3 bits (tune1). Small.
- Two scored articles, one model, no error propagation between layers, at most 512 tokens. A cap of 4 is the end of my grid in some layers.
- Each token is encoded at write time. Waiting until it leaves the window would show more attention rows; not tried.

## Checks
- C encoder equals trellis.compact on 512 vectors per case (check.py); control equals the table of the brief on both folds.
- Causality: changing all Queries, Keys and Values from token 300 on leaves the codes before 300 bit-identical (causal.py, layer 18).
- arm.py reproduces run3 on layers 5 and 22 (arm.log).

## Cost (counted by hand, Qwen3-1.7B, per layer and token)
- Stored bytes per token: 0. Decoder: unchanged.
- Encoder on top of tcqw: weighted trellis for Values 1.05 M multiplications, heads 0.46 M, feedback about 0.5 M at B = 64 or about 2.4 M over 512 tokens. Total about 2 to 4 M against about 50 M for the layer weights.
- Encoder tables: metric over heads 0.52 M numbers per layer (59 MB FP32 for the model), computable from the weights plus a 16 x 16 matrix; about 100 fitted numbers per layer.
- Measured: 0.7 s per layer for 511 tokens on one shared CPU thread (Keys and Values, partly Python).

## Literature
Three web searches (sigma-delta, noise shaping, error diffusion, error feedback for KV caches) found no feedback between cached tokens. Closest:
- 2611.38968 (HTML answer from a fetch tool, sec. 4.2, 4.3): error feedback for the recurrent state only; Keys and Values are quantized once without a carried residual.
- SQuat 2503.24358 (search summary only): feedback inside one Key.
- KVQuant++ (PyPI page did not load) claims attention-weighted quantization: **not checked**.
Error feedback itself is old (sigma-delta, GPTQ); do not claim it as such.

## End to end
arm.py: state = fit(maps, wo, texts, bits, own); k_hat, v_hat = apply(state, q, k, v). Not connected to published_arms.py. Shapes of Qwen3 are fixed in lib.py and vit.c.
