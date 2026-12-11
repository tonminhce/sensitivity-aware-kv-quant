//! Isolated `aarch64` NEON low-precision & quantized dot-product kernels.
//!
//! Runtime execution is verified on Apple Silicon (Mac mini M4).

#![allow(unsafe_code)]
#![allow(clippy::cast_precision_loss)]

use half::f16;

use crate::scalar::{Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK4_0, QK8_0};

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
