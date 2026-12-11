# 07b — Quantized GEMM, 64-Byte `Q8ActBlock` Activations, and AVX2/NEON `Q6_K` Kernels

> Companion guide to `crates/mnemosyne-quant/src/{scalar.rs, simd_x86.rs, simd_arm.rs, lib.rs}` and [ADR-0014](../adr/0014-quantized-gemm-q8-activation-blocks-and-q6k-simd.md).

---

## 1. Mathematical Foundations

In quantized linear layers `Y = X · W^T` (`X: [M, K]`, `W: [N, K]`), dynamically quantizing each activation row `x` of length `K` into symmetric 8-bit integer blocks `Q8ActBlock` converts inner products from floating-point FMA chains into high-throughput integer multiply-accumulate instructions:

1. **Symmetric `Q8_0` Activation Quantization (per 32-element block $b$):**
   $$d_x = \frac{\max_{i=0}^{31} |x_i|}{127.0}, \qquad q_x[i] = \text{clamp}(\text{round}(x_i / d_x), -127, 127) \in \mathbb{Z}_{[-127,127]}$$

2. **`Q8_0 × Q8ActBlock` Dot Product:**
   $$x \cdot w \approx \sum_{b=0}^{K/32 - 1} d_{w,b}\, d_{x,b} \sum_{i=0}^{31} q_{w,b}[i]\, q_{x,b}[i]$$

3. **`Q4_0 × Q8ActBlock` Zero-Point Elimination (`z = -8`):**
   A `Q4_0` block stores unsigned nibbles $u_j \in [0, 15]$ representing $q_{w,j} = u_j - 8$ with split-half nibble packing (low nibbles map to indices `0..15`, high nibbles to indices `16..31`). Expanding algebraically:
   $$\sum_{j=0}^{15} (u_{0,j} - 8) q_x[j] + \sum_{j=0}^{15} (u_{1,j} - 8) q_x[j + 16] = \underbrace{\sum_{j=0}^{15} u_{0,j} q_x[j] + u_{1,j} q_x[j+16]}_{\text{purely unsigned }\times\text{ signed integer MAC}} - 8 \underbrace{\left(\text{sum\_lo} + \text{sum\_hi}\right)}_{\text{precomputed once in } Q8ActBlock}$$
   By storing `sum_lo` and `sum_hi` inside `Q8ActBlock` once per activation vector, the inner nibble loop performs **zero bias subtractions**!

4. **`Q6_K × Q8ActBlock` Super-Block Dot Product (`256` weights per super-block):**
   Each `Q6_K` super-block splits 256 weights into `16` sub-blocks of `16` elements (`sc[0..15]`), reconstructing signed 6-bit weights $w_i \in [-32, 31]$ from low 4-bit nibbles `ql[128]` and high 2-bit slices `qh[64]` (`q6 = (low4 | (hi2 << 4)) - 32`):
   $$x \cdot w \approx d_w \sum_{s=0}^{15} \text{sc}[s] \cdot d_{x,\lfloor s/2 \rfloor} \sum_{i=0}^{15} \left((u_{s,i}) - 32\right) q_{x,\text{block}}[16(s\bmod 2) + i]$$

### Worked Example (`Q4_0` Algebraic Trick)
Suppose `Q4_0` nibble low bytes for `j=0..2` are `u_0 = [10, 8, 5]` (true `q_w = [+2, 0, -3]`), and `q_x = [20, -10, 4]` (`sum_lo = 20 - 10 + 4 = 14`).
- Direct signed dot: `2*20 + 0*(-10) + (-3)*4 = 40 - 12 = 28`.
- `Q8ActBlock` trick: `(10*20 + 8*(-10) + 5*4) - 8 * 14 = (200 - 80 + 20) - 112 = 140 - 112 = 28`. Exact integer identity!

---

## 2. Tensor Dimensions

| Tensor | Logical Shape | Physical Block Count per Row |
|---|---|---|
| Input `X` | `[M, K]` (FP32) -> `[M, K/32]` `Q8ActBlock` | `K / 32` activation blocks per token |
| Weight `W` (`Q4_0`/`Q8_0`) | `[N, K]` | `K / 32` blocks (`18 B` or `34 B` each) |
| Weight `W` (`Q6_K`) | `[N, K]` | `K / 256` super-blocks (`210 B` each) |
| Output `Y` | `[M, N]` | Dense FP32 |

Note how Qwen2.5-7B uses `Q6_K` on `output.weight` (`N = 152,064`, `K = 3,584`, `K / 256 = 14` super-blocks/row) where `K` is divisible by 256.

---

## 3. Memory Representation & Alignment

```text
#[repr(C, align(32))]
pub struct Q8ActBlock {   // Exact size: 64 bytes = 1 CPU L1 cache line!
    pub qs: [i8; 32],     // Offset  0..32 (32 B AVX2 YMM-aligned payload)
    pub d: f32,           // Offset 32..36 (FP32 block delta)
    pub sum_lo: i32,      // Offset 36..40 (sum qs[0..16])
    pub sum_hi: i32,      // Offset 40..44 (sum qs[16..32])
    _pad: [u32; 5],       // Offset 44..64 (20 B padding -> 64 B cache line)
}
```

Wait: notice why `_pad` pads `Q8ActBlock` to `64` bytes even though only `44` bytes carry data: every element `x_blocks[b]` begins cleanly on a `32`-byte YMM boundary AND never splits across two 64-byte CPU cache lines, preventing split-load stalls in hardware!

---

## 4. Numerical Stability

- **Symmetric integer quantization vs FP32**: Dynamic `Q8_0` activation quantization preserves ~7 bits + sign (`~1.0%` relative per-block step), introducing zero catastrophic cancellation when accumulated in exact `i32` (`_mm256_maddubs_epi16 -> _mm256_madd_epi16`) before converting each 32/256-element block partial sum to `f32` and scaling via `fma(d_w * d_x, block_dot_f32, acc)`.
- **Zero-vector edge case**: When `max_abs == 0.0`, `quantize_row_q8_act` sets `d = 0.0`, `sum_lo = 0`, `sum_hi = 0`, emitting `0.0` instead of `0.0 / 0.0 = NaN`.
- **Overflow guard**: Inside a 32-element block, `max(|q_w * q_x|) <= 127 * 127 = 16,129`, so two-element horizontal pair sums fit cleanly in signed `i16` (`<= 32,258 < 32,767`!)—unless a degenerate signed `Q8_0 * (-128)` hits `-128 * -128 * 2 = +32,768`! Notice Mnemosyne's `quantize_row_q8_act` clamps `q_x` strictly to `[-127, 127]` specifically so `_mm256_maddubs_epi16` **never** wraps `i16::MAX` (`+127 * 255 = 32,385` fits even for unsigned `[0..255]`; wait: in `Q8_0` signed-signed `_mm256_maddubs_epi16(abs_u8, sign_adjusted_i8)` or `_mm256_sign_epi8`: clamping `q_x >= -127` guarantees `negate_i8(-127) = +127` never overflows `-(-128)` in two's complement!).

---

## 5. Computational Complexity

- **GEMV (`M = 1`, Decode):** `2 * N * K` ops (fused integer MAC + scale), weight loads `N * B_row`.
- **Tiled GEMM (`M > 1`, Prefill):** `2 * M * N * K` ops, where loading each quantized weight row ONCE across a micro-panel of `MR = 4` quantized `Q8ActBlock` activation rows cuts weight DRAM reads by **up to `4x`**!
- **`Q8ActBlock` amortization:** Row quantization costs `O(M * K)` (`< 0.1%` of `O(M * N * K)` matmul work for `N >= 1024`).

---

## 6. Memory Bandwidth Implications (Roofline)

On Intel Core i5-14600K (`~65 GB/s` dual-channel DDR5 DRAM peak):
- Uncached `Q8_0` GEMV (`[1536, 1536]`, `M = 1`, `~2.38 MiB` weights): achieved `48.21 GB/s` (~`74%` of practical DDR5 bandwidth).
- When `M = 64` runs row-by-row GEMV, arithmetic intensity stays `AI ≈ 32 * 2 / 18 ≈ 3.5 FLOP/byte` (`Q4_0` GEMV is memory-bound!). Grouping `MR = 4` rows lifts effective intensity by `4x` (`~14 FLOP/byte`), pushing compute out of pure DRAM stalls (`227.64 GFLOP/s` on `Q4_0`, `220.93 GFLOP/s` on `Q8_0`, and `177.09 GFLOP/s` on `Q6_K`, vs `~3-5 GFLOP/s` scalar!).

---

## 7. Hardware-Specific Optimizations (x86-64 AVX2/F16C vs Apple ARM64 NEON)

- **x86-64 (`simd_x86.rs`):**
  - `_mm256_cvtph_ps` (F16C) converts `f16` block scales in 1 cycle instead of software bit shifts.
  - `_mm256_maddubs_epi16` multiplies `32` unsigned `u8` nibbles against `32` signed `i8` activations into `16` `i16` lanes in one instruction; `_mm256_madd_epi16` pairwise reduces into `8` `i32` lanes.
  - Slab size `SLAB = 32` output rows prevents Intel P-core (`5.3 GHz`) vs E-core (`4.0 GHz`) work-stealing stragglers across `14-20` threads.
- **ARM64 (`simd_arm.rs`):**
  - Uses `vmulq_s8` + `vpaddlq_s16` (`NEON`) baseline (`dotprod` `vdotq_s32` ready as future extension; currently `Pending (macOS ARM64 / Mac mini M4)`).

---

## 8. Trade-Offs (Speed, Memory, Accuracy)

| Choice | Gain | Cost / Limitation |
|---|---|---|
| Keep GGML on-disk block layout (`Q4_0`/`Q6_K`) vs `llama.cpp` repacked `Q4_0x8` | Zero weight re-layout RAM spike & 1:1 GGUF sharing | ~3x lower prefill throughput (`18.5 tok/s` vs `57.9 tok/s` on 7B) due to nibble unpacking across non-interleaved blocks |
| `MR = 4` L2 weight-reuse panel + `SLAB = 32` | Up to 99.5x GEMM kernel speedup & strong hybrid P/E balance | Small transient `MemoryCategory::Scratch` allocation (`BM=64` rows of `Q8ActBlock`, falls back cleanly to zero-scratch scalar on strict budgets) |
| Clamp `Q8ActBlock` to `[-127, 127]` | Prevents two's-complement `_mm256_sign_epi8(-128)` overflow | Negligible `~0.7%` dynamic range trim on peak activation value |

---

## Review Questions & Mini-Exercise
1. **Why is `sum_lo` and `sum_hi` stored separately inside `Q8ActBlock` for `Q4_0`?** (Wait: could `sum_lo + sum_hi` be collapsed into one `sum: i32` for `Q4_0`? Yes—keeping both matches future symmetric/asymmetric packed formats cleanly!)
2. **Exercise:** Calculate the exact byte size and arithmetic intensity (`FLOP / byte`) of `Qwen2.5-7B` `Q6_K` LM-head (`[152064, 3584]`) for `M = 1` vs `M = 4`. Verify why `LM-head` stays purely memory-bound during decode (`M = 1`) on CPU.
