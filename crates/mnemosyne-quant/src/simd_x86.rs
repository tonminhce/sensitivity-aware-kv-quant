//! Isolated `x86_64` AVX2 + FMA (+ F16C) low-precision & quantized dot-product kernels.

#![allow(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_ptr_alignment
)]

use std::arch::x86_64::{
    __m128i, __m256, __m256i, _mm_loadu_si128, _mm256_and_si256, _mm256_castps256_ps128,
    _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cvtepi8_epi32, _mm256_cvtepu16_epi32,
    _mm256_cvtph_ps, _mm256_extractf128_ps, _mm256_extracti128_si256, _mm256_fmadd_ps,
    _mm256_loadu_ps, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set_m128i,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setzero_ps, _mm256_sign_epi8,
    _mm256_slli_epi32,
};

use half::{bf16, f16};

use crate::scalar::{Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK4_0, QK8_0};

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_ps_256(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum4 = std::arch::x86_64::_mm_add_ps(lo, hi);
    let shuf = std::arch::x86_64::_mm_movehdup_ps(sum4);
    let sum2 = std::arch::x86_64::_mm_add_ps(sum4, shuf);
    let shuf2 = std::arch::x86_64::_mm_movehl_ps(sum2, sum2);
    let sum1 = std::arch::x86_64::_mm_add_ss(sum2, shuf2);
    std::arch::x86_64::_mm_cvtss_f32(sum1)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_i32_256(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256::<1>(v);
    let lo = _mm256_castsi256_si128(v);
    let sum4 = std::arch::x86_64::_mm_add_epi32(lo, hi);
    let hi2 = std::arch::x86_64::_mm_shuffle_epi32::<0xEE>(sum4);
    let sum2 = std::arch::x86_64::_mm_add_epi32(sum4, hi2);
    let hi1 = std::arch::x86_64::_mm_shuffle_epi32::<0x55>(sum2);
    let sum1 = std::arch::x86_64::_mm_add_epi32(sum2, hi1);
    std::arch::x86_64::_mm_cvtsi128_si32(sum1)
}

/// Safe runtime-checked AVX2+FMA `dot(bf16, f32)` wrapper.
pub fn try_dot_bf16_f32(w_bits: &[u16], x: &[f32]) -> Option<f32> {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: runtime AVX2+FMA detection succeeded and slices match.
        Some(unsafe { dot_bf16_f32_avx2(w_bits, x) })
    } else {
        None
    }
}

/// Safe runtime-checked AVX2+FMA+F16C `dot(f16, f32)` wrapper.
pub fn try_dot_f16_f32(w_bits: &[u16], x: &[f32]) -> Option<f32> {
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        // SAFETY: runtime AVX2+FMA+F16C detection succeeded.
        Some(unsafe { dot_f16_f32_avx2_f16c(w_bits, x) })
    } else {
        None
    }
}

/// Safe runtime-checked AVX2+FMA `dot(Q8_0, f32)` wrapper.
pub fn try_dot_q8_0_f32(w_blocks: &[u8], x: &[f32]) -> Option<f32> {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: runtime AVX2+FMA detection succeeded.
        Some(unsafe { dot_q8_0_f32_avx2(w_blocks, x) })
    } else {
        None
    }
}

/// Safe runtime-checked AVX2+FMA `dot(Q4_0, f32)` wrapper.
pub fn try_dot_q4_0_f32(w_blocks: &[u8], x: &[f32]) -> Option<f32> {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: runtime AVX2+FMA detection succeeded.
        Some(unsafe { dot_q4_0_f32_avx2(w_blocks, x) })
    } else {
        None
    }
}

/// Safe runtime-checked AVX2 `dot(Q8_0, Q8_0)` wrapper.
pub fn try_dot_q8_0_q8_0(w_blocks: &[u8], x_blocks: &[u8]) -> Option<f32> {
    if is_x86_feature_detected!("avx2") {
        // SAFETY: runtime AVX2 detection succeeded.
        Some(unsafe { dot_q8_0_q8_0_avx2(w_blocks, x_blocks) })
    } else {
        None
    }
}

/// Safe runtime-checked AVX2 `dot(Q4_0, Q8_0)` wrapper.
pub fn try_dot_q4_0_q8_0(w_blocks: &[u8], x_blocks: &[u8]) -> Option<f32> {
    if is_x86_feature_detected!("avx2") {
        // SAFETY: runtime AVX2 detection succeeded.
        Some(unsafe { dot_q4_0_q8_0_avx2(w_blocks, x_blocks) })
    } else {
        None
    }
}

/// Computes `dot(bf16, f32)` using AVX2 + FMA shift-by-16 upcasting.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` are supported by the CPU and `w_bits.len() == x.len()`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_bf16_f32_avx2(w_bits: &[u16], x: &[f32]) -> f32 {
    debug_assert_eq!(w_bits.len(), x.len());
    let len = w_bits.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0_usize;

    let w_ptr = w_bits.as_ptr();
    let x_ptr = x.as_ptr();
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` guarantees 8 valid u16 and 8 valid f32 reads.
        unsafe {
            let raw16 = _mm_loadu_si128(w_ptr.add(i).cast::<__m128i>());
            let ext32 = _mm256_cvtepu16_epi32(raw16);
            let shifted = _mm256_slli_epi32::<16>(ext32);
            let wf = _mm256_castsi256_ps(shifted);
            let xf = _mm256_loadu_ps(x_ptr.add(i));
            acc = _mm256_fmadd_ps(wf, xf, acc);
        }
        i += 8;
    }

    // SAFETY: helper uses AVX2 intrinsics verified on entry.
    let mut sum = unsafe { hsum_ps_256(acc) };
    while i < len {
        sum += bf16::from_bits(w_bits[i]).to_f32() * x[i];
        i += 1;
    }
    sum
}

/// Computes `dot(f16, f32)` using AVX2 + FMA + F16C `_mm256_cvtph_ps`.
///
/// # Safety
/// Caller must ensure `avx2`, `fma`, and `f16c` are supported by the CPU and `w_bits.len() == x.len()`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_f16_f32_avx2_f16c(w_bits: &[u16], x: &[f32]) -> f32 {
    debug_assert_eq!(w_bits.len(), x.len());
    let len = w_bits.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0_usize;

    let w_ptr = w_bits.as_ptr();
    let x_ptr = x.as_ptr();
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` guarantees 8 valid u16 and 8 valid f32 reads.
        unsafe {
            let raw16 = _mm_loadu_si128(w_ptr.add(i).cast::<__m128i>());
            let wf = _mm256_cvtph_ps(raw16);
            let xf = _mm256_loadu_ps(x_ptr.add(i));
            acc = _mm256_fmadd_ps(wf, xf, acc);
        }
        i += 8;
    }

    // SAFETY: helper uses AVX2 intrinsics verified on entry.
    let mut sum = unsafe { hsum_ps_256(acc) };
    while i < len {
        sum += f16::from_bits(w_bits[i]).to_f32() * x[i];
        i += 1;
    }
    sum
}

/// Computes `dot(Q8_0, f32)` with AVX2 + FMA directly on packed 34-byte blocks.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` are supported and `w_blocks.len() == (x.len() / 32) * 34`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q8_0_f32_avx2(w_blocks: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % QK8_0, 0);
    let n_blocks = x.len() / QK8_0;
    debug_assert_eq!(w_blocks.len(), n_blocks * Q8_0_BLOCK_BYTES);

    let mut total_vec = _mm256_setzero_ps();
    let mut w_ptr = w_blocks.as_ptr();
    let mut x_ptr = x.as_ptr();

    for _ in 0..n_blocks {
        // SAFETY: block pointer and `x_ptr` each cover `Q8_0_BLOCK_BYTES` / `32` elements.
        unsafe {
            let d = f16::from_le_bytes([*w_ptr, *w_ptr.add(1)]).to_f32();
            if d != 0.0 {
                let d_vec = _mm256_set1_epi32(d.to_bits() as i32);
                let d_ps = _mm256_castsi256_ps(d_vec);
                let q_ptr = w_ptr.add(2);
                let mut blk_acc = _mm256_setzero_ps();
                for sub in 0..4_usize {
                    let q8 =
                        std::arch::x86_64::_mm_loadl_epi64(q_ptr.add(sub * 8).cast::<__m128i>());
                    let q32 = _mm256_cvtepi8_epi32(q8);
                    let qf = std::arch::x86_64::_mm256_cvtepi32_ps(q32);
                    let xf = _mm256_loadu_ps(x_ptr.add(sub * 8));
                    blk_acc = _mm256_fmadd_ps(qf, xf, blk_acc);
                }
                total_vec = _mm256_fmadd_ps(blk_acc, d_ps, total_vec);
            }
            w_ptr = w_ptr.add(Q8_0_BLOCK_BYTES);
            x_ptr = x_ptr.add(QK8_0);
        }
    }

    // SAFETY: AVX2 supported on entry.
    unsafe { hsum_ps_256(total_vec) }
}

/// Computes `dot(Q8_0, Q8_0)` using AVX2 integer `maddubs_epi16` + `madd_epi16`.
///
/// # Safety
/// Caller must ensure `avx2` is supported and `w_blocks.len() == x_blocks.len()`.
#[target_feature(enable = "avx2")]
pub unsafe fn dot_q8_0_q8_0_avx2(w_blocks: &[u8], x_blocks: &[u8]) -> f32 {
    debug_assert_eq!(w_blocks.len(), x_blocks.len());
    let n_blocks = w_blocks.len() / Q8_0_BLOCK_BYTES;
    let ones = _mm256_set1_epi16(1);
    let mut total = 0.0_f32;
    let mut w_ptr = w_blocks.as_ptr();
    let mut x_ptr = x_blocks.as_ptr();

    for _ in 0..n_blocks {
        // SAFETY: both slices have `n_blocks * Q8_0_BLOCK_BYTES` bytes.
        unsafe {
            let dw = f16::from_le_bytes([*w_ptr, *w_ptr.add(1)]).to_f32();
            let dx = f16::from_le_bytes([*x_ptr, *x_ptr.add(1)]).to_f32();
            let qw = _mm256_loadu_si256(w_ptr.add(2).cast::<__m256i>());
            let qx = _mm256_loadu_si256(x_ptr.add(2).cast::<__m256i>());
            let abs_w = std::arch::x86_64::_mm256_abs_epi8(qw);
            let signed_x = _mm256_sign_epi8(qx, qw);
            let prod16 = _mm256_maddubs_epi16(abs_w, signed_x);
            let prod32 = _mm256_madd_epi16(prod16, ones);
            let acc = hsum_i32_256(prod32);
            total += (acc as f32) * (dw * dx);
            w_ptr = w_ptr.add(Q8_0_BLOCK_BYTES);
            x_ptr = x_ptr.add(Q8_0_BLOCK_BYTES);
        }
    }
    total
}

/// Computes `dot(Q4_0, Q8_0)` using AVX2 nibble unpacking and `maddubs_epi16`.
///
/// Uses `sum((q4 - 8) * q8) = sum(q4 * q8) - 8 * sum(q8)` with zero `i16` overflow risk
/// because `q4 in [0..15]` (`15 * 127 * 2 = 3810 << 32767`).
///
/// # Safety
/// Caller must ensure `avx2` is supported and block byte lengths match `QK4_0` / `QK8_0`.
#[target_feature(enable = "avx2")]
pub unsafe fn dot_q4_0_q8_0_avx2(w_blocks: &[u8], x_blocks: &[u8]) -> f32 {
    let n_blocks = w_blocks.len() / Q4_0_BLOCK_BYTES;
    debug_assert_eq!(x_blocks.len(), n_blocks * Q8_0_BLOCK_BYTES);

    let low_mask = _mm256_set1_epi8(0x0F);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut total = 0.0_f32;
    let mut w_ptr = w_blocks.as_ptr();
    let mut x_ptr = x_blocks.as_ptr();

    for _ in 0..n_blocks {
        // SAFETY: both slices have valid block sizes for `n_blocks`.
        unsafe {
            let dw = f16::from_le_bytes([*w_ptr, *w_ptr.add(1)]).to_f32();
            let dx = f16::from_le_bytes([*x_ptr, *x_ptr.add(1)]).to_f32();

            let packed128 = _mm_loadu_si128(w_ptr.add(2).cast::<__m128i>());
            let hi_128 = std::arch::x86_64::_mm_srli_epi16::<4>(packed128);
            let nibs_32 = _mm256_set_m128i(hi_128, packed128);
            let w_u8 = _mm256_and_si256(nibs_32, low_mask);
            let x_i8 = _mm256_loadu_si256(x_ptr.add(2).cast::<__m256i>());

            let dot16 = _mm256_maddubs_epi16(w_u8, x_i8);
            let dot32 = _mm256_madd_epi16(dot16, ones_i16);

            let sumx16 = _mm256_maddubs_epi16(ones_u8, x_i8);
            let sumx32 = _mm256_madd_epi16(sumx16, ones_i16);

            let acc = hsum_i32_256(dot32) - 8 * hsum_i32_256(sumx32);
            total += (acc as f32) * (dw * dx);

            w_ptr = w_ptr.add(Q4_0_BLOCK_BYTES);
            x_ptr = x_ptr.add(Q8_0_BLOCK_BYTES);
        }
    }
    total
}

/// Computes `dot(Q4_0, f32)` via AVX2 + FMA directly without quantizing `x`.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` are supported and block lengths match `x.len() / 32`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_0_f32_avx2(w_blocks: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % QK4_0, 0);
    let n_blocks = x.len() / QK4_0;
    debug_assert_eq!(w_blocks.len(), n_blocks * Q4_0_BLOCK_BYTES);

    let mut total_vec = _mm256_setzero_ps();
    let mut w_ptr = w_blocks.as_ptr();
    let mut x_ptr = x.as_ptr();

    for _ in 0..n_blocks {
        // SAFETY: block pointer and `x_ptr` each cover 18 bytes / 32 floats.
        unsafe {
            let d = f16::from_le_bytes([*w_ptr, *w_ptr.add(1)]).to_f32();
            if d != 0.0 {
                let d_ps = _mm256_castsi256_ps(_mm256_set1_epi32(d.to_bits() as i32));
                let packed128 = _mm_loadu_si128(w_ptr.add(2).cast::<__m128i>());
                let lo_bytes = std::arch::x86_64::_mm_and_si128(
                    packed128,
                    std::arch::x86_64::_mm_set1_epi8(0x0F),
                );
                let hi_bytes = std::arch::x86_64::_mm_and_si128(
                    std::arch::x86_64::_mm_srli_epi16::<4>(packed128),
                    std::arch::x86_64::_mm_set1_epi8(0x0F),
                );
                let bias = std::arch::x86_64::_mm_set1_epi8(8);
                let lo_signed = std::arch::x86_64::_mm_sub_epi8(lo_bytes, bias);
                let hi_signed = std::arch::x86_64::_mm_sub_epi8(hi_bytes, bias);

                let lo_q0 = _mm256_cvtepi8_epi32(lo_signed);
                let lo_q1 = _mm256_cvtepi8_epi32(std::arch::x86_64::_mm_srli_si128::<8>(lo_signed));
                let hi_q0 = _mm256_cvtepi8_epi32(hi_signed);
                let hi_q1 = _mm256_cvtepi8_epi32(std::arch::x86_64::_mm_srli_si128::<8>(hi_signed));

                let mut blk = _mm256_setzero_ps();
                blk = _mm256_fmadd_ps(
                    std::arch::x86_64::_mm256_cvtepi32_ps(lo_q0),
                    _mm256_loadu_ps(x_ptr),
                    blk,
                );
                blk = _mm256_fmadd_ps(
                    std::arch::x86_64::_mm256_cvtepi32_ps(lo_q1),
                    _mm256_loadu_ps(x_ptr.add(8)),
                    blk,
                );
                blk = _mm256_fmadd_ps(
                    std::arch::x86_64::_mm256_cvtepi32_ps(hi_q0),
                    _mm256_loadu_ps(x_ptr.add(16)),
                    blk,
                );
                blk = _mm256_fmadd_ps(
                    std::arch::x86_64::_mm256_cvtepi32_ps(hi_q1),
                    _mm256_loadu_ps(x_ptr.add(24)),
                    blk,
                );
                total_vec = _mm256_fmadd_ps(blk, d_ps, total_vec);
            }
            w_ptr = w_ptr.add(Q4_0_BLOCK_BYTES);
            x_ptr = x_ptr.add(QK4_0);
        }
    }
    // SAFETY: AVX2 verified on entry.
    unsafe { hsum_ps_256(total_vec) }
}
