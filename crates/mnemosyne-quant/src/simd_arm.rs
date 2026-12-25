//! Isolated `aarch64` NEON low-precision & quantized dot-product kernels.
//!
//! Runtime execution is verified on Apple Silicon (Mac mini M4).

#![allow(unsafe_code)]
// The F16 conversion and `sdot` intrinsics are newer than the declared `rust-version`; the
// toolchain that builds this workspace is pinned in `rust-toolchain.toml`.
#![allow(clippy::incompatible_msrv)]
#![allow(clippy::cast_precision_loss)]

use half::f16;

use crate::scalar::{
    Q4_0_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8ActBlock, QK_K, QK4_0, QK8_0,
};

/// Safe runtime-checked ARM64 NEON `dot(bf16, f32)` wrapper.
pub fn try_dot_bf16_f32(w_bits: &[u16], x: &[f32]) -> Option<f32> {
    // SAFETY: `neon` is mandatory on `aarch64` targets and lengths match.
    Some(unsafe { dot_bf16_f32_neon(w_bits, x) })
}

/// Safe ARM64 `dot(f16, f32)` wrapper.
pub fn try_dot_f16_f32(w_bits: &[u16], x: &[f32]) -> Option<f32> {
    Some(crate::scalar::dot_f16_f32(w_bits, x))
}

/// Safe ARM64 `dot(Q8_0, f32)` wrapper.
pub fn try_dot_q8_0_f32(w_blocks: &[u8], x: &[f32]) -> Option<f32> {
    let _ = (QK4_0, QK8_0);
    Some(crate::scalar::dot_q8_0_f32(w_blocks, x))
}

/// Safe ARM64 `dot(Q4_0, f32)` wrapper.
pub fn try_dot_q4_0_f32(w_blocks: &[u8], x: &[f32]) -> Option<f32> {
    Some(crate::scalar::dot_q4_0_f32(w_blocks, x))
}

/// Safe ARM64 NEON `dot(Q8_0, Q8_0)` wrapper.
pub fn try_dot_q8_0_q8_0(w_blocks: &[u8], x_blocks: &[u8]) -> Option<f32> {
    // SAFETY: `neon` is baseline on `aarch64` and slices match block sizes.
    Some(unsafe { dot_q8_0_q8_0_neon(w_blocks, x_blocks) })
}

/// Safe ARM64 `dot(Q4_0, Q8_0)` wrapper.
pub fn try_dot_q4_0_q8_0(w_blocks: &[u8], x_blocks: &[u8]) -> Option<f32> {
    let _ = Q4_0_BLOCK_BYTES;
    Some(crate::scalar::dot_q4_0_q8_0(w_blocks, x_blocks))
}

/// Computes `dot(bf16, f32)` via `aarch64` NEON vector shift & FMA.
///
/// # Safety
/// Caller must ensure NEON is available and `w_bits.len() == x.len()`.
pub unsafe fn dot_bf16_f32_neon(w_bits: &[u16], x: &[f32]) -> f32 {
    use std::arch::aarch64::{
        vaddvq_f32, vdupq_n_f32, vfmaq_f32, vget_high_u16, vget_low_u16, vld1q_f32, vld1q_u16,
        vmovl_u16, vreinterpretq_f32_u32, vshlq_n_u32,
    };
    debug_assert_eq!(w_bits.len(), x.len());
    let len = w_bits.len();
    let mut acc = unsafe { vdupq_n_f32(0.0) };
    let mut i = 0_usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` guarantees 8 u16 and 8 f32 elements exist.
        unsafe {
            let w8 = vld1q_u16(w_bits.as_ptr().add(i));
            let w_lo = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(w8))));
            let w_hi = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_high_u16(w8))));
            let x_lo = vld1q_f32(x.as_ptr().add(i));
            let x_hi = vld1q_f32(x.as_ptr().add(i + 4));
            acc = vfmaq_f32(acc, w_lo, x_lo);
            acc = vfmaq_f32(acc, w_hi, x_hi);
        }
        i += 8;
    }
    let mut sum = unsafe { vaddvq_f32(acc) };
    while i < len {
        sum += half::bf16::from_bits(w_bits[i]).to_f32() * x[i];
        i += 1;
    }
    sum
}

/// Computes `dot(Q8_0, Q8_0)` on `aarch64` NEON via widening signed 8->16->32 multiply-add.
///
/// # Safety
/// Caller must ensure NEON is available and block slice lengths match.
pub unsafe fn dot_q8_0_q8_0_neon(w_blocks: &[u8], x_blocks: &[u8]) -> f32 {
    use std::arch::aarch64::{
        vaddq_s32, vaddvq_s32, vdupq_n_s16, vdupq_n_s32, vget_high_s8, vget_low_s8, vld1q_s8,
        vmlal_s8, vpaddlq_s16,
    };
    let n_blocks = w_blocks.len() / Q8_0_BLOCK_BYTES;
    let mut total = 0.0_f32;
    for blk in 0..n_blocks {
        let wb = &w_blocks[blk * Q8_0_BLOCK_BYTES..(blk + 1) * Q8_0_BLOCK_BYTES];
        let xb = &x_blocks[blk * Q8_0_BLOCK_BYTES..(blk + 1) * Q8_0_BLOCK_BYTES];
        let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
        let dx = f16::from_le_bytes([xb[0], xb[1]]).to_f32();
        // SAFETY: block contains 32 i8 payload bytes starting at offset 2.
        let acc = unsafe {
            let w0 = vld1q_s8(wb.as_ptr().add(2).cast::<i8>());
            let w1 = vld1q_s8(wb.as_ptr().add(18).cast::<i8>());
            let x0 = vld1q_s8(xb.as_ptr().add(2).cast::<i8>());
            let x1 = vld1q_s8(xb.as_ptr().add(18).cast::<i8>());
            let mut sum32 = vdupq_n_s32(0);
            let p0 = vmlal_s8(vdupq_n_s16(0), vget_low_s8(w0), vget_low_s8(x0));
            let p1 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
            let p2 = vmlal_s8(vdupq_n_s16(0), vget_low_s8(w1), vget_low_s8(x1));
            let p3 = vmlal_s8(p2, vget_high_s8(w1), vget_high_s8(x1));
            sum32 = vaddq_s32(sum32, vpaddlq_s16(p1));
            sum32 = vaddq_s32(sum32, vpaddlq_s16(p3));
            vaddvq_s32(sum32)
        };
        total += (acc as f32) * (dw * dx);
    }
    total
}

/// Safe ARM64 NEON `dot(Q8_0, Q8ActBlock)` wrapper.
pub fn try_dot_q8_0_q8_act(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> Option<f32> {
    // SAFETY: `neon` is baseline on `aarch64` and slices match block sizes.
    Some(unsafe { dot_q8_0_q8_act_neon(w_blocks, x_blocks) })
}

/// Safe ARM64 `dot(Q4_0, Q8ActBlock)` wrapper; `None` without the dot-product extension.
pub fn try_dot_q4_0_q8_act(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> Option<f32> {
    assert_eq!(w_blocks.len(), x_blocks.len() * Q4_0_BLOCK_BYTES);
    // SAFETY: the extension is checked and the assertion covers every access.
    has_dotprod().then(|| unsafe { dot_q4_0_q8_act_dotprod(w_blocks, x_blocks) })
}

/// Safe ARM64 NEON `dot(Q6_K, Q8ActBlock)` wrapper.
pub fn try_dot_q6_k_q8_act(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> Option<f32> {
    // SAFETY: `neon` is baseline on `aarch64` and slices match super-block sizes.
    Some(unsafe { dot_q6_k_q8_act_neon(w_blocks, x_blocks) })
}

/// Computes `dot(Q8_0, Q8ActBlock)` on `aarch64` NEON.
///
/// # Safety
/// Caller must ensure NEON is available and block slice lengths match.
pub unsafe fn dot_q8_0_q8_act_neon(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> f32 {
    use std::arch::aarch64::{
        vaddq_s32, vaddvq_s32, vdupq_n_s16, vget_high_s8, vget_low_s8, vld1q_s8, vmlal_s8,
        vpaddlq_s16,
    };
    let mut total = 0.0_f32;
    for (blk, xb) in x_blocks.iter().enumerate() {
        let wb = &w_blocks[blk * Q8_0_BLOCK_BYTES..(blk + 1) * Q8_0_BLOCK_BYTES];
        let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
        // SAFETY: block contains 32 i8 payload bytes and `Q8ActBlock` contains 32 i8s.
        let acc = unsafe {
            let w0 = vld1q_s8(wb.as_ptr().add(2).cast::<i8>());
            let w1 = vld1q_s8(wb.as_ptr().add(18).cast::<i8>());
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let p0 = vmlal_s8(vdupq_n_s16(0), vget_low_s8(w0), vget_low_s8(x0));
            let p1 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
            let p2 = vmlal_s8(vdupq_n_s16(0), vget_low_s8(w1), vget_low_s8(x1));
            let p3 = vmlal_s8(p2, vget_high_s8(w1), vget_high_s8(x1));
            let sum32 = vaddq_s32(vpaddlq_s16(p1), vpaddlq_s16(p3));
            vaddvq_s32(sum32)
        };
        total += (acc as f32) * (dw * xb.d);
    }
    total
}

fn has_dotprod() -> bool {
    std::arch::is_aarch64_feature_detected!("dotprod")
}

/// Computes `dot(Q4_0, Q8ActBlock)` with `sdot`.
///
/// Block sums are exact integers and the total is one fused multiply-add per block, as in
/// [`try_gemm_q4_0_q8_act_8rows`], so both give the same bits.
///
/// # Safety
/// Caller must ensure the `dotprod` extension and `w_blocks.len() == 18 * x_blocks.len()`.
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_0_q8_act_dotprod(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> f32 {
    use std::arch::aarch64::{
        vaddvq_s32, vandq_u8, vdotq_s32, vdupq_n_s32, vdupq_n_u8, vld1q_s8, vld1q_u8,
        vreinterpretq_s8_u8, vshrq_n_u8,
    };
    let mask = vdupq_n_u8(0x0F);
    let mut total = 0.0_f32;
    for (wb, xb) in w_blocks.chunks_exact(Q4_0_BLOCK_BYTES).zip(x_blocks) {
        let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
        // SAFETY: a block has 16 nibble bytes at offset 2; `qs` has 32 bytes.
        let sum = unsafe {
            let packed = vld1q_u8(wb.as_ptr().add(2));
            let w0 = vreinterpretq_s8_u8(vandq_u8(packed, mask));
            let w1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(packed));
            let acc = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xb.qs.as_ptr()));
            vaddvq_s32(vdotq_s32(acc, w1, vld1q_s8(xb.qs.as_ptr().add(16))))
        };
        let exact = (sum - 8 * (xb.sum_lo + xb.sum_hi)) as f32;
        total = exact.mul_add(dw * xb.d, total);
    }
    total
}

/// Weight rows per call of [`try_gemm_q4_0_q8_act_8rows`].
pub const Q4_0_GEMM_ROWS: usize = 8;
/// Largest number of tokens per call of [`try_gemm_q4_0_q8_act_8rows`].
pub const Q4_0_GEMM_MAX_TOKENS: usize = 64;
/// Blocks unpacked at a time, so that the unpacked weights stay in the L1 cache.
const Q4_0_GEMM_BLOCKS: usize = 32;

/// One `Q4_0` block from each of 8 rows, unpacked to bytes and interleaved so that every
/// 32 bytes hold 4 consecutive elements of all 8 rows.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Nibbles8 {
    q: [i8; 256],
    d: [f32; 8],
}

/// Safe wrapper: `Q4_0` GEMM over 8 weight rows and up to 64 tokens, writing
/// `out_rows[r * m_chunk + m]`. Returns `false` without the dot-product extension.
pub fn try_gemm_q4_0_q8_act_8rows(
    w_rows: &[u8],
    row_bytes: usize,
    x_blocks: &[Q8ActBlock],
    blocks_per_row: usize,
    m_chunk: usize,
    out_rows: &mut [f32],
) -> bool {
    assert_eq!(row_bytes, blocks_per_row * Q4_0_BLOCK_BYTES);
    assert_eq!(w_rows.len(), Q4_0_GEMM_ROWS * row_bytes);
    assert_eq!(x_blocks.len(), m_chunk * blocks_per_row);
    assert_eq!(out_rows.len(), Q4_0_GEMM_ROWS * m_chunk);
    assert!(m_chunk <= Q4_0_GEMM_MAX_TOKENS);
    if !has_dotprod() {
        return false;
    }
    // SAFETY: the extension was checked above and the assertions cover every access.
    unsafe {
        gemm_q4_0_q8_act_8rows_dotprod(
            w_rows,
            row_bytes,
            x_blocks,
            blocks_per_row,
            m_chunk,
            out_rows,
        );
    }
    true
}

/// Unpacks block `blk` of 8 rows into the interleaved layout of [`Nibbles8`].
///
/// # Safety
/// `w` must point to 8 rows of `row_bytes` bytes that contain block `blk`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn unpack_q4_0_8rows(w: *const u8, row_bytes: usize, blk: usize, out: &mut Nibbles8) {
    use std::arch::aarch64::{
        vandq_u8, vdupq_n_u8, vld1q_u8, vreinterpretq_s8_u32, vreinterpretq_u32_u8,
        vreinterpretq_u32_u64, vreinterpretq_u64_u32, vshrq_n_u8, vst1q_s8, vtrn1q_u32, vtrn1q_u64,
        vtrn2q_u32, vtrn2q_u64,
    };
    let mask = vdupq_n_u8(0x0F);
    let mut n = [[vreinterpretq_u32_u8(mask); 8]; 2];
    for r in 0..8 {
        // SAFETY: guaranteed by the caller; a block has 2 scale bytes and 16 nibble bytes.
        unsafe {
            let p = w.add(r * row_bytes + blk * Q4_0_BLOCK_BYTES);
            out.d[r] = f16::from_le_bytes([*p, *p.add(1)]).to_f32();
            let packed = vld1q_u8(p.add(2));
            n[0][r] = vreinterpretq_u32_u8(vandq_u8(packed, mask));
            n[1][r] = vreinterpretq_u32_u8(vshrq_n_u8::<4>(packed));
        }
    }
    for (half, rows) in n.iter().enumerate() {
        for (side, four) in rows.chunks_exact(4).enumerate() {
            // 4x4 transpose of 32-bit groups (4 elements each).
            let a0 = vreinterpretq_u64_u32(vtrn1q_u32(four[0], four[1]));
            let a1 = vreinterpretq_u64_u32(vtrn2q_u32(four[0], four[1]));
            let a2 = vreinterpretq_u64_u32(vtrn1q_u32(four[2], four[3]));
            let a3 = vreinterpretq_u64_u32(vtrn2q_u32(four[2], four[3]));
            let t = [
                vtrn1q_u64(a0, a2),
                vtrn1q_u64(a1, a3),
                vtrn2q_u64(a0, a2),
                vtrn2q_u64(a1, a3),
            ];
            for (g, v) in t.into_iter().enumerate() {
                // SAFETY: the largest offset is `128 + 96 + 16`, so 16 bytes fit into `q`.
                unsafe {
                    let dst = out.q.as_mut_ptr().add(half * 128 + g * 32 + side * 16);
                    vst1q_s8(dst, vreinterpretq_s8_u32(vreinterpretq_u32_u64(v)));
                }
            }
        }
    }
}

/// See [`try_gemm_q4_0_q8_act_8rows`]. Four tokens share each load of the unpacked weights.
///
/// # Safety
/// Caller must ensure the `dotprod` extension and the lengths checked by the safe wrapper.
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q4_0_q8_act_8rows_dotprod(
    w_rows: &[u8],
    row_bytes: usize,
    x_blocks: &[Q8ActBlock],
    blocks_per_row: usize,
    m_chunk: usize,
    out_rows: &mut [f32],
) {
    let mut acc = [[0.0_f32; Q4_0_GEMM_ROWS]; Q4_0_GEMM_MAX_TOKENS];
    let mut nib = [Nibbles8 {
        q: [0; 256],
        d: [0.0; 8],
    }; Q4_0_GEMM_BLOCKS];
    for b0 in (0..blocks_per_row).step_by(Q4_0_GEMM_BLOCKS) {
        let n = (blocks_per_row - b0).min(Q4_0_GEMM_BLOCKS);
        for (i, slot) in nib[..n].iter_mut().enumerate() {
            // SAFETY: `b0 + i < blocks_per_row` and `w_rows` holds 8 full rows.
            unsafe { unpack_q4_0_8rows(w_rows.as_ptr(), row_bytes, b0 + i, slot) };
        }
        let x = |m: usize| &x_blocks[m * blocks_per_row + b0..][..n];
        let mut chunks = acc[..m_chunk].chunks_exact_mut(4);
        let mut m = 0_usize;
        for four in &mut chunks {
            let four: &mut [[f32; 8]; 4] = four.try_into().expect("chunk of 4");
            // SAFETY: `dotprod` is available and every token slice has `n` blocks.
            unsafe { add_blocks(&nib[..n], std::array::from_fn(|k| x(m + k)), four) };
            m += 4;
        }
        for one in chunks.into_remainder() {
            // SAFETY: as above.
            unsafe { add_blocks(&nib[..n], [x(m)], std::array::from_mut(one)) };
            m += 1;
        }
    }
    for (r, row) in out_rows.chunks_exact_mut(m_chunk).enumerate() {
        for (slot, acc_m) in row.iter_mut().zip(&acc) {
            *slot = acc_m[r];
        }
    }
}

/// Adds the products of the unpacked blocks with `M` tokens to `acc[token][row]`.
///
/// # Safety
/// Caller must ensure the `dotprod` extension and `x[k].len() == nib.len()`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn add_blocks<const M: usize>(
    nib: &[Nibbles8],
    x: [&[Q8ActBlock]; M],
    acc: &mut [[f32; 8]; M],
) {
    use std::arch::aarch64::{
        vcvtq_f32_s32, vdotq_laneq_s32, vdupq_n_f32, vdupq_n_s32, vfmaq_f32, vld1q_f32, vld1q_s8,
        vmulq_f32, vst1q_f32, vsubq_s32,
    };
    // SAFETY: `q` has 256 bytes, `d` and each `acc` row 8 floats, `qs` 32 bytes, and block `b`
    // exists for every token.
    unsafe {
        let mut sums: [_; M] = std::array::from_fn(|k| {
            [
                vld1q_f32(acc[k].as_ptr()),
                vld1q_f32(acc[k].as_ptr().add(4)),
            ]
        });
        for (b, w) in nib.iter().enumerate() {
            let xb: [&Q8ActBlock; M] = std::array::from_fn(|k| x[k].get_unchecked(b));
            let mut s = [[vdupq_n_s32(0); 2]; M];
            macro_rules! group {
                ($xv:ident, $half:literal, $lane:literal) => {
                    let wp = w.q.as_ptr().add($half * 128 + $lane * 32);
                    let (w0, w1) = (vld1q_s8(wp), vld1q_s8(wp.add(16)));
                    for k in 0..M {
                        s[k][0] = vdotq_laneq_s32::<$lane>(s[k][0], w0, $xv[k]);
                        s[k][1] = vdotq_laneq_s32::<$lane>(s[k][1], w1, $xv[k]);
                    }
                };
            }
            let lo: [_; M] = std::array::from_fn(|k| vld1q_s8(xb[k].qs.as_ptr()));
            group!(lo, 0, 0);
            group!(lo, 0, 1);
            group!(lo, 0, 2);
            group!(lo, 0, 3);
            let hi: [_; M] = std::array::from_fn(|k| vld1q_s8(xb[k].qs.as_ptr().add(16)));
            group!(hi, 1, 0);
            group!(hi, 1, 1);
            group!(hi, 1, 2);
            group!(hi, 1, 3);
            let dw = [vld1q_f32(w.d.as_ptr()), vld1q_f32(w.d.as_ptr().add(4))];
            for k in 0..M {
                let offset = vdupq_n_s32(8 * (xb[k].sum_lo + xb[k].sum_hi));
                let dx = vdupq_n_f32(xb[k].d);
                for side in 0..2 {
                    let exact = vcvtq_f32_s32(vsubq_s32(s[k][side], offset));
                    sums[k][side] = vfmaq_f32(sums[k][side], exact, vmulq_f32(dw[side], dx));
                }
            }
        }
        for (row, v) in acc.iter_mut().zip(sums) {
            vst1q_f32(row.as_mut_ptr(), v[0]);
            vst1q_f32(row.as_mut_ptr().add(4), v[1]);
        }
    }
}

/// NEON version of [`crate::scalar::quantize_row_q8_act`] with bit-identical results.
///
/// `vrndaq_f32` rounds half away from zero, as `f32::round` does. Blocks that contain NaN, or
/// whose reciprocal scale is not finite, go through the scalar code.
pub fn quantize_row_q8_act(src: &[f32], dst: &mut [Q8ActBlock]) {
    use std::arch::aarch64::{
        vabsq_f32, vaddlvq_s8, vcombine_s8, vcombine_s16, vcvtq_s32_f32, vdupq_n_f32, vld1q_f32,
        vmaxq_f32, vmaxvq_f32, vminq_f32, vmulq_n_f32, vqmovn_s16, vqmovn_s32, vrndaq_f32,
        vst1q_s8,
    };
    assert_eq!(src.len(), dst.len() * QK8_0);
    for (block, out) in src.chunks_exact(QK8_0).zip(dst.iter_mut()) {
        // SAFETY: NEON is baseline on aarch64; `block` has 32 floats and `out.qs` 32 bytes.
        unsafe {
            let v: [_; 8] = std::array::from_fn(|k| vld1q_f32(block.as_ptr().add(4 * k)));
            // `vmaxq_f32` returns NaN if either input is NaN.
            let amax = vmaxvq_f32(
                v.iter()
                    .fold(vdupq_n_f32(0.0), |m, &x| vmaxq_f32(m, vabsq_f32(x))),
            );
            let d = amax / 127.0_f32;
            let inv = if d == 0.0 { 0.0 } else { 1.0_f32 / d };
            if !amax.is_finite() || !inv.is_finite() {
                crate::scalar::quantize_row_q8_act(block, std::slice::from_mut(out));
                continue;
            }
            let q = v.map(|x| {
                let r = vrndaq_f32(vmulq_n_f32(x, inv));
                vqmovn_s32(vcvtq_s32_f32(vminq_f32(
                    vmaxq_f32(r, vdupq_n_f32(-127.0)),
                    vdupq_n_f32(127.0),
                )))
            });
            let pack = |a: usize| {
                vcombine_s8(
                    vqmovn_s16(vcombine_s16(q[a], q[a + 1])),
                    vqmovn_s16(vcombine_s16(q[a + 2], q[a + 3])),
                )
            };
            let (lo, hi) = (pack(0), pack(4));
            vst1q_s8(out.qs.as_mut_ptr(), lo);
            vst1q_s8(out.qs.as_mut_ptr().add(16), hi);
            out.d = d;
            out.sum_lo = i32::from(vaddlvq_s8(lo));
            out.sum_hi = i32::from(vaddlvq_s8(hi));
        }
    }
}

/// Computes `dot(Q6_K, Q8ActBlock)` on `aarch64` NEON.
///
/// # Safety
/// Caller must ensure NEON is available and block slice lengths match.
pub unsafe fn dot_q6_k_q8_act_neon(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> f32 {
    use std::arch::aarch64::{
        vaddvq_s32, vandq_u8, vdupq_n_s16, vdupq_n_u8, vget_high_s8, vget_low_s8, vld1q_s8,
        vld1q_u8, vmlal_s8, vorrq_u8, vpaddlq_s16, vreinterpretq_s8_u8, vshlq_n_u8, vshrq_n_u8,
    };
    let n_super = x_blocks.len() / (QK_K / QK8_0);
    let mut total = 0.0_f32;
    let m_lo = unsafe { vdupq_n_u8(0x0F) };
    let m_hi2 = unsafe { vdupq_n_u8(0x30) };

    for s_idx in 0..n_super {
        let blk = &w_blocks[s_idx * Q6_K_BLOCK_BYTES..(s_idx + 1) * Q6_K_BLOCK_BYTES];
        let dw = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
        let x_super = &x_blocks[s_idx * 8..(s_idx + 1) * 8];
        let mut super_sum = 0.0_f32;

        for half_idx in 0..2 {
            let ql = &blk[half_idx * 64..(half_idx + 1) * 64];
            let qh = &blk[128 + half_idx * 32..128 + (half_idx + 1) * 32];
            let sc = &blk[192 + half_idx * 8..192 + (half_idx + 1) * 8];
            let xb = &x_super[half_idx * 4..(half_idx + 1) * 4];

            let mut acc = [0_i32; 4];
            for ch in 0..2 {
                let off = ch * 16;
                // SAFETY: `ql` has 64 B, `qh` has 32 B, `xb[..].qs` has 32 B.
                unsafe {
                    let ql0 = vld1q_u8(ql.as_ptr().add(off));
                    let ql1 = vld1q_u8(ql.as_ptr().add(32 + off));
                    let qhv = vld1q_u8(qh.as_ptr().add(off));

                    let w0 = vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql0, m_lo),
                        vandq_u8(vshlq_n_u8::<4>(qhv), m_hi2),
                    ));
                    let w1 = vreinterpretq_s8_u8(vorrq_u8(
                        vandq_u8(ql1, m_lo),
                        vandq_u8(vshlq_n_u8::<2>(qhv), m_hi2),
                    ));
                    let w2 =
                        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0), vandq_u8(qhv, m_hi2)));
                    let w3 = vreinterpretq_s8_u8(vorrq_u8(
                        vshrq_n_u8::<4>(ql1),
                        vandq_u8(vshrq_n_u8::<2>(qhv), m_hi2),
                    ));

                    let ws = [w0, w1, w2, w3];
                    for (g, &wg) in ws.iter().enumerate() {
                        let xg = vld1q_s8(xb[g].qs.as_ptr().add(off));
                        let p16 = vmlal_s8(vdupq_n_s16(0), vget_low_s8(wg), vget_low_s8(xg));
                        let p16_2 = vmlal_s8(p16, vget_high_s8(wg), vget_high_s8(xg));
                        let s_val = i32::from(i8::from_le_bytes([sc[g * 2 + ch]]));
                        acc[g] += s_val * vaddvq_s32(vpaddlq_s16(p16_2));
                    }
                }
            }
            for g in 0..4 {
                let s_even = i32::from(i8::from_le_bytes([sc[g * 2]]));
                let s_odd = i32::from(i8::from_le_bytes([sc[g * 2 + 1]]));
                let adj = acc[g] - 32 * (s_even * xb[g].sum_lo + s_odd * xb[g].sum_hi);
                super_sum += (adj as f32) * xb[g].d;
            }
        }
        total += super_sum * dw;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::{
        Q4_0_BLOCK_BYTES, Q8ActBlock, has_dotprod, quantize_row_q8_act, try_dot_q4_0_q8_act,
        try_gemm_q4_0_q8_act_8rows,
    };
    use crate::scalar;

    fn noise(n: usize, mut state: u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1_u32 << 24) as f32 - 0.5) * 6.0
            })
            .collect()
    }

    #[test]
    fn eight_row_gemm_matches_the_row_kernel_bits_and_the_scalar_reference() {
        if !has_dotprod() {
            return;
        }
        // 65 and 130 blocks cross the unpacking window.
        for blocks in [1_usize, 3, 64, 65, 130] {
            for tokens in [1_usize, 2, 5, 63, 64] {
                let row_bytes = blocks * Q4_0_BLOCK_BYTES;
                let mut w = vec![0_u8; 8 * row_bytes];
                scalar::quantize_row_q4_0(&noise(8 * blocks * 32, 7 + blocks as u64), &mut w);
                w[2..18].fill(0xFF); // largest nibbles
                let mut x = noise(tokens * blocks * 32, 99 + tokens as u64);
                x[..32].fill(if tokens % 2 == 0 { 3.0 } else { -3.0 });
                let mut xq = vec![Q8ActBlock::default(); tokens * blocks];
                scalar::quantize_row_q8_act(&x, &mut xq);
                let mut got = vec![0.0_f32; 8 * tokens];
                assert!(try_gemm_q4_0_q8_act_8rows(
                    &w, row_bytes, &xq, blocks, tokens, &mut got
                ));
                for r in 0..8 {
                    let wr = &w[r * row_bytes..(r + 1) * row_bytes];
                    for m in 0..tokens {
                        let xm = &xq[m * blocks..(m + 1) * blocks];
                        let g = got[r * tokens + m];
                        let row = try_dot_q4_0_q8_act(wr, xm).unwrap();
                        assert_eq!(g.to_bits(), row.to_bits(), "{blocks} {tokens} {r} {m}");
                        let reference = scalar::dot_q4_0_q8_act(wr, xm);
                        assert!((g - reference).abs() <= 1e-4 * (1.0 + reference.abs()));
                    }
                }
            }
        }
    }

    #[test]
    fn neon_activation_quantizer_is_bit_identical_to_scalar() {
        let mut x = noise(32 * 4096, 12345);
        // Exact ties, zeros, subnormals, infinities and NaN.
        for (i, b) in x.chunks_exact_mut(32).enumerate().take(1024) {
            b[0] = 127.0;
            for (k, v) in b.iter_mut().enumerate().skip(1) {
                *v = ((i * 7 + k * 13) % 253) as f32 * 0.5 - 63.0;
            }
        }
        x[32 * 2000..32 * 2001].fill(0.0);
        x[32 * 2001..32 * 2002].fill(1.0e-41);
        x[32 * 2002 + 5] = f32::INFINITY;
        x[32 * 2003 + 9] = f32::NAN;
        x[32 * 2004..32 * 2005].fill(f32::NAN);
        let mut a = vec![Q8ActBlock::default(); 4096];
        let mut b = a.clone();
        scalar::quantize_row_q8_act(&x, &mut a);
        quantize_row_q8_act(&x, &mut b);
        for (i, (p, q)) in a.iter().zip(&b).enumerate() {
            assert_eq!(p.qs, q.qs, "block {i}");
            assert_eq!(p.d.to_bits(), q.d.to_bits(), "block {i}");
            assert_eq!((p.sum_lo, p.sum_hi), (q.sum_lo, q.sum_hi), "block {i}");
        }
    }
}
