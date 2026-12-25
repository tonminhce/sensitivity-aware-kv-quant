# 10b — Conditioned KV Quantization: Fixed Maps Before a Per-Token Quantizer

Code: `crates/mnemosyne-nn/src/kv/conditioner.rs` (maps), `kv/quantized/codec.rs` (`encode_mid`,
`decode_mid`), `research/explore_kv_transforms.py` (calibration and prototype).

**Status:** exploratory. The maps are not new: the unrestricted optimum below is the one used by
WUSH-KV (arXiv 2609.38121), and scaling Keys by a diagonal before quantization appears in QServe
(arXiv 2405.04532).

## 1. Mathematical Foundations

A Key `k` is only used through scores `q·k`. For any invertible `M`,

```
q·k = (M⁻ᵀ q) · (M k),
```

so the cache may store `Q(M k)` and read with `M⁻ᵀ q`. With `Q(M k) = M k + e` the score error is
`(M⁻ᵀ q)·e`. One scale per vector and a rotation that spreads the energy over all channels give
error components of about equal variance, proportional to `‖M k‖² / d`. With `P = MᵀM`,
`Σk = E[k kᵀ]` and `Σq = E[q qᵀ]`, the mean squared score error is proportional to

```
tr(P Σk) · tr(P⁻¹ Σq).
```

Setting the derivative to zero gives `P Σk P ∝ Σq`:

- **any `P`:** `P = Σk⁻¹ # Σq`, the matrix geometric mean (the WUSH-KV map);
- **diagonal `P`:** `p_i = sqrt(Σq,ii / Σk,ii)` (Cauchy–Schwarz). This is the map `diag`.

`P` fixes `M` up to a rotation on the left. We take `M = H D`, with `D = diag(± p_i^½)` and `H` the
orthonormal Sylvester–Hadamard matrix. Values follow the same argument with outputs in place of
scores: store `Q(W v)`, multiply the attention output by `W⁻¹`, and use `W_Oᵀ W_O` for `Σq`.

**Integer codes.** The older formats store `round(x / s)` in `[-m, m]`, `m = 2^(b-1) - 1`, and leave
one level unused. `mid<b>k<b>v` stores `i + ½`, `-2^(b-1) ≤ i < 2^(b-1)`, which uses all `2^b`
levels, and picks the scale with the smallest squared error among seven fractions of the max-abs
scale. Relative squared error on Gaussian vectors, `d = 128`:

| bits | max-abs, `round` | half-integer codes, best scale |
| ---: | ---: | ---: |
| 2 | 0.589 | 0.117 |
| 3 | 0.075 | 0.036 |
| 4 | 0.0138 | 0.0102 |

## 2. Tensor Dimensions

`d` = head dimension, `n_kv` = KV heads, `n_q` = Query heads, `L` = layers. Keys and Values are
`[1, n_kv, T, d]`, Queries and outputs `[1, n_q, T, d]`. There is one pair `(M, W)` per layer and KV
head; the `n_q / n_kv` Query heads of a group share it.

## 3. Memory Representation

The maps are model data. They are reserved once under `MemoryCategory::Weights` and add **no bytes
per token**.

| form | file magic | values | Qwen3-1.7B (`L=28, n_kv=8, d=128`) |
| :--- | :--- | :--- | ---: |
| dense | `MKVCOND1` | `4 · L · n_kv · d²` | 58,720,256 B |
| Hadamard | `MKVCONDH` | `2 · L · n_kv · d` | 229,376 B |

Both have a header of three `u32` (`L, n_kv, d`) and little-endian `f32` values. A `mid` vector takes
`ceil(b·d / 8)` bytes and one `f32` scale; eight codes fill exactly `b` bytes.

The maps use the dimension order of the engine. SmolLM3 GGUF files store Keys and Queries as
interleaved rotary pairs `(0, d/2, 1, d/2 + 1, ...)`, so the columns of its Key maps are reordered at
export. A map in the wrong order still runs and only costs accuracy: compare with PyTorch per model.

## 4. Numerical Stability

- `M` and `M⁻¹` must match. The Hadamard form derives both from the same `D`; zero diagonals and
  non-finite values are rejected when the maps are loaded.
- Second moments are shrunk toward their mean diagonal before they are inverted (`eps = 0.01`).
- Rounding turns last-bit differences into whole steps. Multiplying `D` by a constant changes
  nothing in exact arithmetic, but on Qwen3-1.7B (3 articles, 3 bits) the mean NLL excess over FP16
  moved between 0.032 and 0.077 over eight such runs. Average several constants before comparing two
  arms that are close.
- Exact zeros sit on the boundary between the codes `-½` and `+½`. Regular synthetic vectors produce
  many of them after a Hadamard step, so tests use random vectors.

## 5. Computational Complexity

Each new token maps `2 n_kv` stored vectors, `n_q` Queries and `n_q` outputs per layer, whatever the
context length. A dense map costs `2d²` FLOPs per vector (32,768 at `d = 128`), the Hadamard form
`d log₂ d + 2d` (1,152).

## 6. Memory Bandwidth Implications

The attention sweep reads `b/16` of the F16 bytes, as for any `b`-bit cache; the maps do not change
it. A dense map reads its whole matrix for every head and step (64 KiB at `d = 128`), which competes
with the KV rows for L1 and L2. The diagonal is 512 bytes.

## 7. Hardware-Specific Optimization Opportunities

- The integer attention kernels are unchanged: they see encodings, not maps.
- The butterflies vectorize over blocks of four lanes and more. The first two stages (`half` 1 and
  2) would need shuffles (`vtrn`/`vzip` on NEON, `vhaddps`/`vperm2f128` on AVX2).
- `mid` rows are decoded to `f32` by scalar code. For 4 bits a table lookup (`tbl`, `pshufb`), as in
  the older packed kernel, is the obvious next step; 3 bits need a bit-field unpack first.

## 8. Trade-Offs (Speed, Memory, Accuracy)

- Against `Int8KInt4V` (44,800 bytes per token on Qwen3-1.7B), 4-bit Keys and Values take 30,464 and
  3-bit ones 23,296. Dense maps cost as much as 4,096 tokens of the first saving; the Hadamard form
  costs 16.
- The diagonal cannot remove correlations between channels; the dense optimum can.
- The maps depend on calibration data and on the model. Another domain can shift `Σk` and `Σq`.
- Quality numbers are kept in `DEVLOG.md` and `benchmarks/exploratory/` until a locked test confirms
  them.
