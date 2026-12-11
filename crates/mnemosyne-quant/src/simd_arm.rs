//! Isolated `aarch64` NEON low-precision & quantized dot-product kernels.
//!
//! Runtime execution is verified on Apple Silicon (Mac mini M4).

#![allow(unsafe_code)]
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

/// Safe ARM64 NEON `dot(Q8_0, Q8ActBlock)` wrapper (`Pending (macOS ARM64)`).
pub fn try_dot_q8_0_q8_act(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> Option<f32> {
    // SAFETY: `neon` is baseline on `aarch64` and slices match block sizes.
    Some(unsafe { dot_q8_0_q8_act_neon(w_blocks, x_blocks) })
}

/// Safe ARM64 NEON `dot(Q4_0, Q8ActBlock)` wrapper (`Pending (macOS ARM64)`).
pub fn try_dot_q4_0_q8_act(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> Option<f32> {
    // SAFETY: `neon` is baseline on `aarch64` and slices match block sizes.
    Some(unsafe { dot_q4_0_q8_act_neon(w_blocks, x_blocks) })
}

/// Safe ARM64 NEON `dot(Q6_K, Q8ActBlock)` wrapper (`Pending (macOS ARM64)`).
pub fn try_dot_q6_k_q8_act(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> Option<f32> {
    // SAFETY: `neon` is baseline on `aarch64` and slices match super-block sizes.
    Some(unsafe { dot_q6_k_q8_act_neon(w_blocks, x_blocks) })
}

/// Computes `dot(Q8_0, Q8ActBlock)` on `aarch64` NEON (`Pending (macOS ARM64)`).
///
/// # Safety
/// Caller must ensure NEON is available and block slice lengths match.
pub unsafe fn dot_q8_0_q8_act_neon(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> f32 {
    use std::arch::aarch64::{
        vaddq_s32, vaddvq_s32, vdupq_n_s16, vdupq_n_s32, vget_high_s8, vget_low_s8, vld1q_s8,
        vmlal_s8, vpaddlq_s16,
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

/// Computes `dot(Q4_0, Q8ActBlock)` on `aarch64` NEON (`Pending (macOS ARM64)`).
///
/// # Safety
/// Caller must ensure NEON is available and block slice lengths match.
pub unsafe fn dot_q4_0_q8_act_neon(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> f32 {
    use std::arch::aarch64::{
        vaddq_s32, vaddvq_s32, vandq_u8, vdupq_n_s16, vdupq_n_u8, vget_high_s8, vget_low_s8,
        vld1q_s8, vld1q_u8, vmlal_s8, vpaddlq_s16, vreinterpretq_s8_u8, vshrq_n_u8,
    };
    let mut total = 0.0_f32;
    let mask = unsafe { vdupq_n_u8(0x0F) };
    for (blk, xb) in x_blocks.iter().enumerate() {
        let wb = &w_blocks[blk * Q4_0_BLOCK_BYTES..(blk + 1) * Q4_0_BLOCK_BYTES];
        let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
        // SAFETY: block contains 16 packed nibble bytes starting at offset 2.
        let acc = unsafe {
            let packed = vld1q_u8(wb.as_ptr().add(2));
            let w0 = vreinterpretq_s8_u8(vandq_u8(packed, mask));
            let w1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(packed));
            let x0 = vld1q_s8(xb.qs.as_ptr());
            let x1 = vld1q_s8(xb.qs.as_ptr().add(16));
            let p0 = vmlal_s8(vdupq_n_s16(0), vget_low_s8(w0), vget_low_s8(x0));
            let p1 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
            let p2 = vmlal_s8(vdupq_n_s16(0), vget_low_s8(w1), vget_low_s8(x1));
            let p3 = vmlal_s8(p2, vget_high_s8(w1), vget_high_s8(x1));
            let sum32 = vaddq_s32(vpaddlq_s16(p1), vpaddlq_s16(p3));
            vaddvq_s32(sum32) - 8 * (xb.sum_lo + xb.sum_hi)
        };
        total += (acc as f32) * (dw * xb.d);
    }
    total
}

/// Computes `dot(Q6_K, Q8ActBlock)` on `aarch64` NEON (`Pending (macOS ARM64)`).
///
/// # Safety
/// Caller must ensure NEON is available and block slice lengths match.
pub unsafe fn dot_q6_k_q8_act_neon(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> f32 {
    use std::arch::aarch64::{
        vaddq_s32, vaddvq_s32, vandq_u8, vdupq_n_s16, vdupq_n_u8, vget_high_s8, vget_low_s8,
        vld1q_s8, vld1q_u8, vmlal_s8, vorrq_u8, vpaddlq_s16, vreinterpretq_s8_u8, vshlq_n_u8,
        vshrq_n_u8,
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
