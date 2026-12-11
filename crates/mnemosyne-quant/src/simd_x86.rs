//! Isolated `x86_64` AVX2 + FMA (+ F16C) low-precision & quantized dot-product kernels.

#![allow(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_ptr_alignment,
    clippy::similar_names
)]

use std::arch::x86_64::{
    __m128, __m128i, __m256, __m256i, _mm_add_epi32, _mm_cvtph_ps, _mm_cvtsi32_si128,
    _mm_cvtss_f32, _mm_fmadd_ps, _mm_loadu_si128, _mm_mul_ps, _mm_set_epi32, _mm_set1_epi16,
    _mm_set1_epi32, _mm_set1_ps, _mm_setzero_ps, _mm_storeu_ps, _mm_sub_epi32, _mm256_abs_epi8,
    _mm256_and_si256, _mm256_castps256_ps128, _mm256_castsi256_ps, _mm256_castsi256_si128,
    _mm256_cvtepi8_epi32, _mm256_cvtepu16_epi32, _mm256_cvtph_ps, _mm256_extractf128_ps,
    _mm256_extracti128_si256, _mm256_fmadd_ps, _mm256_hadd_epi32, _mm256_loadu_ps,
    _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_or_si256, _mm256_set_m128i,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setzero_ps, _mm256_sign_epi8,
    _mm256_slli_epi16, _mm256_slli_epi32, _mm256_srli_epi16,
};

use half::{bf16, f16};

use crate::scalar::{
    Q4_0_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8ActBlock, QK_K, QK4_0, QK8_0,
};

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

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn f16_le_to_f32_f16c(ptr: *const u8) -> f32 {
    // SAFETY: caller ensures `ptr` has 2 readable bytes and `f16c` is enabled.
    unsafe {
        let bits = u16::from_le_bytes([*ptr, *ptr.add(1)]);
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
    }
}

/// Reduces four 8-lane `i32` accumulators `[a, b, c, d]` into one 4-lane `__m128i`
/// `[sum(a), sum(b), sum(c), sum(d)]` using 3 horizontal add instructions total.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum4_i32_256(a: __m256i, b: __m256i, c: __m256i, d: __m256i) -> __m128i {
    let ab = _mm256_hadd_epi32(a, b);
    let cd = _mm256_hadd_epi32(c, d);
    let abcd = _mm256_hadd_epi32(ab, cd);
    _mm_add_epi32(
        _mm256_castsi256_si128(abcd),
        _mm256_extracti128_si256::<1>(abcd),
    )
}

#[inline]
fn has_avx2_fma_f16c() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

/// Safe AVX2+FMA+F16C `dot(Q8_0, Q8ActBlock)`.
pub fn try_dot_q8_0_q8_act(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> Option<f32> {
    if has_avx2_fma_f16c() {
        // SAFETY: runtime AVX2+FMA+F16C check succeeded.
        Some(unsafe { dot_q8_0_q8_act_avx2(w_blocks, x_blocks) })
    } else {
        None
    }
}

/// Safe AVX2+FMA+F16C 4-row `dot(Q8_0, Q8ActBlock)` wrapper.
pub fn try_dot_q8_0_q8_act_4rows(w_rows: [&[u8]; 4], x_blocks: &[Q8ActBlock]) -> Option<[f32; 4]> {
    if has_avx2_fma_f16c() {
        // SAFETY: runtime AVX2+FMA+F16C check succeeded.
        Some(unsafe { dot_q8_0_q8_act_4rows_avx2(w_rows, x_blocks) })
    } else {
        None
    }
}

/// Safe AVX2+FMA+F16C `dot(Q4_0, Q8ActBlock)`.
pub fn try_dot_q4_0_q8_act(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> Option<f32> {
    if has_avx2_fma_f16c() {
        // SAFETY: runtime AVX2+FMA+F16C check succeeded.
        Some(unsafe { dot_q4_0_q8_act_avx2(w_blocks, x_blocks) })
    } else {
        None
    }
}

/// Safe AVX2+FMA+F16C 4-row `dot(Q4_0, Q8ActBlock)` wrapper.
pub fn try_dot_q4_0_q8_act_4rows(w_rows: [&[u8]; 4], x_blocks: &[Q8ActBlock]) -> Option<[f32; 4]> {
    if has_avx2_fma_f16c() {
        // SAFETY: runtime AVX2+FMA+F16C check succeeded.
        Some(unsafe { dot_q4_0_q8_act_4rows_avx2(w_rows, x_blocks) })
    } else {
        None
    }
}

/// Safe AVX2+FMA+F16C `dot(Q6_K, Q8ActBlock)`.
pub fn try_dot_q6_k_q8_act(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> Option<f32> {
    if has_avx2_fma_f16c() {
        // SAFETY: runtime AVX2+FMA+F16C check succeeded.
        Some(unsafe { dot_q6_k_q8_act_avx2(w_blocks, x_blocks) })
    } else {
        None
    }
}

/// Safe AVX2+FMA+F16C 2-row `dot(Q6_K, Q8ActBlock)` wrapper.
pub fn try_dot_q6_k_q8_act_2rows(w_rows: [&[u8]; 2], x_blocks: &[Q8ActBlock]) -> Option<[f32; 2]> {
    if has_avx2_fma_f16c() {
        // SAFETY: runtime AVX2+FMA+F16C check succeeded.
        Some(unsafe { dot_q6_k_q8_act_2rows_avx2(w_rows, x_blocks) })
    } else {
        None
    }
}

/// Safe AVX2+FMA+F16C tiled GEMM micro-kernel for `Q4_0` weights (`mr <= 4` tokens).
pub fn try_gemm_q4_0_q8_act_mr4(
    w_slab: &[u8],
    row_bytes: usize,
    slab_rows: usize,
    x_rows: [&[Q8ActBlock]; 4],
    actual_mr: usize,
    out_slab: &mut [f32],
    stride_m: usize,
) -> bool {
    if has_avx2_fma_f16c() {
        // SAFETY: runtime AVX2+FMA+F16C check succeeded and caller validated bounds.
        unsafe {
            gemm_q4_0_q8_act_mr4_avx2(
                w_slab, row_bytes, slab_rows, x_rows, actual_mr, out_slab, stride_m,
            );
        }
        true
    } else {
        false
    }
}

/// Safe AVX2+FMA+F16C tiled GEMM micro-kernel for `Q8_0` weights (`mr <= 4` tokens).
pub fn try_gemm_q8_0_q8_act_mr4(
    w_slab: &[u8],
    row_bytes: usize,
    slab_rows: usize,
    x_rows: [&[Q8ActBlock]; 4],
    actual_mr: usize,
    out_slab: &mut [f32],
    stride_m: usize,
) -> bool {
    if has_avx2_fma_f16c() {
        // SAFETY: runtime AVX2+FMA+F16C check succeeded and caller validated bounds.
        unsafe {
            gemm_q8_0_q8_act_mr4_avx2(
                w_slab, row_bytes, slab_rows, x_rows, actual_mr, out_slab, stride_m,
            );
        }
        true
    } else {
        false
    }
}

/// Safe AVX2+FMA+F16C tiled GEMM micro-kernel for `Q6_K` weights (`mr <= 4` tokens).
pub fn try_gemm_q6_k_q8_act_mr4(
    w_slab: &[u8],
    row_bytes: usize,
    slab_rows: usize,
    x_rows: [&[Q8ActBlock]; 4],
    actual_mr: usize,
    out_slab: &mut [f32],
    stride_m: usize,
) -> bool {
    if has_avx2_fma_f16c() {
        // SAFETY: runtime AVX2+FMA+F16C check succeeded and caller validated bounds.
        unsafe {
            gemm_q6_k_q8_act_mr4_avx2(
                w_slab, row_bytes, slab_rows, x_rows, actual_mr, out_slab, stride_m,
            );
        }
        true
    } else {
        false
    }
}

/// Computes `dot(Q8_0, Q8ActBlock)` via AVX2+FMA+F16C.
///
/// # Safety
/// Caller must ensure AVX2, FMA, and F16C are supported and slice lengths match.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q8_0_q8_act_avx2(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> f32 {
    let n_blocks = x_blocks.len();
    debug_assert_eq!(w_blocks.len(), n_blocks * Q8_0_BLOCK_BYTES);
    let ones = _mm256_set1_epi16(1);
    let mut total = 0.0_f32;
    let mut w_ptr = w_blocks.as_ptr();
    for xb in x_blocks {
        // SAFETY: `w_ptr` has `Q8_0_BLOCK_BYTES` bytes and `xb.qs` has 32 i8 elements.
        unsafe {
            let dw = f16_le_to_f32_f16c(w_ptr);
            let qw = _mm256_loadu_si256(w_ptr.add(2).cast::<__m256i>());
            let qx = _mm256_loadu_si256(xb.qs.as_ptr().cast::<__m256i>());
            let abs_w = _mm256_abs_epi8(qw);
            let signed_x = _mm256_sign_epi8(qx, qw);
            let prod16 = _mm256_maddubs_epi16(abs_w, signed_x);
            let prod32 = _mm256_madd_epi16(prod16, ones);
            let acc = hsum_i32_256(prod32);
            total += (acc as f32) * (dw * xb.d);
            w_ptr = w_ptr.add(Q8_0_BLOCK_BYTES);
        }
    }
    total
}

/// Computes 4 simultaneous `Q8_0 · Q8ActBlock` row dots reusing every activation block 4x.
///
/// # Safety
/// Caller must ensure AVX2, FMA, and F16C are supported and all 4 rows match `x_blocks`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q8_0_q8_act_4rows_avx2(w_rows: [&[u8]; 4], x_blocks: &[Q8ActBlock]) -> [f32; 4] {
    let ones = _mm256_set1_epi16(1);
    let mut acc4 = _mm_setzero_ps();
    let mut ptrs = [
        w_rows[0].as_ptr(),
        w_rows[1].as_ptr(),
        w_rows[2].as_ptr(),
        w_rows[3].as_ptr(),
    ];
    for xb in x_blocks {
        // SAFETY: pointers and `xb` match `Q8_0_BLOCK_BYTES` and 32 i8 elements.
        unsafe {
            let qx = _mm256_loadu_si256(xb.qs.as_ptr().cast::<__m256i>());
            let mut dots = [_mm256_set1_epi32(0); 4];
            let mut dws = [0.0_f32; 4];
            for r in 0..4 {
                dws[r] = f16_le_to_f32_f16c(ptrs[r]);
                let qw = _mm256_loadu_si256(ptrs[r].add(2).cast::<__m256i>());
                let prod16 = _mm256_maddubs_epi16(_mm256_abs_epi8(qw), _mm256_sign_epi8(qx, qw));
                dots[r] = _mm256_madd_epi16(prod16, ones);
                ptrs[r] = ptrs[r].add(Q8_0_BLOCK_BYTES);
            }
            let sum4 = hsum4_i32_256(dots[0], dots[1], dots[2], dots[3]);
            let dw_vec = _mm_set_epi32(
                dws[3].to_bits() as i32,
                dws[2].to_bits() as i32,
                dws[1].to_bits() as i32,
                dws[0].to_bits() as i32,
            );
            let scale4 = _mm_mul_ps(
                std::arch::x86_64::_mm_castsi128_ps(dw_vec),
                _mm_set1_ps(xb.d),
            );
            acc4 = _mm_fmadd_ps(std::arch::x86_64::_mm_cvtepi32_ps(sum4), scale4, acc4);
        }
    }
    let mut out = [0.0_f32; 4];
    // SAFETY: `out` has 4 aligned/unaligned f32 slots.
    unsafe {
        _mm_storeu_ps(out.as_mut_ptr(), acc4);
    }
    out
}

/// Computes `dot(Q4_0, Q8ActBlock)` via AVX2+FMA+F16C without per-block `sum(x)` recomputation.
///
/// # Safety
/// Caller must ensure AVX2, FMA, and F16C are supported and slice lengths match.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q4_0_q8_act_avx2(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> f32 {
    let n_blocks = x_blocks.len();
    debug_assert_eq!(w_blocks.len(), n_blocks * Q4_0_BLOCK_BYTES);
    let low_mask = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut total = 0.0_f32;
    let mut w_ptr = w_blocks.as_ptr();

    for xb in x_blocks {
        // SAFETY: `w_ptr` has `Q4_0_BLOCK_BYTES` bytes and `xb.qs` has 32 i8s.
        unsafe {
            let dw = f16_le_to_f32_f16c(w_ptr);
            let packed128 = _mm_loadu_si128(w_ptr.add(2).cast::<__m128i>());
            let hi_128 = std::arch::x86_64::_mm_srli_epi16::<4>(packed128);
            let nibs = _mm256_and_si256(_mm256_set_m128i(hi_128, packed128), low_mask);
            let x_i8 = _mm256_loadu_si256(xb.qs.as_ptr().cast::<__m256i>());
            let dot16 = _mm256_maddubs_epi16(nibs, x_i8);
            let dot32 = _mm256_madd_epi16(dot16, ones_i16);
            let acc = hsum_i32_256(dot32) - 8 * (xb.sum_lo + xb.sum_hi);
            total += (acc as f32) * (dw * xb.d);
            w_ptr = w_ptr.add(Q4_0_BLOCK_BYTES);
        }
    }
    total
}

/// Computes 4 simultaneous `Q4_0 · Q8ActBlock` row dots reusing every activation block 4x.
///
/// # Safety
/// Caller must ensure AVX2, FMA, and F16C are supported and all 4 rows match `x_blocks`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q4_0_q8_act_4rows_avx2(w_rows: [&[u8]; 4], x_blocks: &[Q8ActBlock]) -> [f32; 4] {
    let low_mask = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut acc4 = _mm_setzero_ps();
    let mut ptrs = [
        w_rows[0].as_ptr(),
        w_rows[1].as_ptr(),
        w_rows[2].as_ptr(),
        w_rows[3].as_ptr(),
    ];

    for xb in x_blocks {
        // SAFETY: `ptrs` and `xb` hold full blocks for every element.
        unsafe {
            let x_i8 = _mm256_loadu_si256(xb.qs.as_ptr().cast::<__m256i>());
            let x_bias = _mm_set1_epi32(8 * (xb.sum_lo + xb.sum_hi));
            let dx_vec = _mm_set1_ps(xb.d);

            let mut dws = [0.0_f32; 4];
            let mut dots = [_mm256_set1_epi32(0); 4];
            for r in 0..4 {
                dws[r] = f16_le_to_f32_f16c(ptrs[r]);
                let packed128 = _mm_loadu_si128(ptrs[r].add(2).cast::<__m128i>());
                let hi_128 = std::arch::x86_64::_mm_srli_epi16::<4>(packed128);
                let nibs = _mm256_and_si256(_mm256_set_m128i(hi_128, packed128), low_mask);
                dots[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(nibs, x_i8), ones_i16);
                ptrs[r] = ptrs[r].add(Q4_0_BLOCK_BYTES);
            }
            let sum4 = _mm_sub_epi32(hsum4_i32_256(dots[0], dots[1], dots[2], dots[3]), x_bias);
            let dw_bits = _mm_set_epi32(
                dws[3].to_bits() as i32,
                dws[2].to_bits() as i32,
                dws[1].to_bits() as i32,
                dws[0].to_bits() as i32,
            );
            let scale4 = _mm_mul_ps(std::arch::x86_64::_mm_castsi128_ps(dw_bits), dx_vec);
            acc4 = _mm_fmadd_ps(std::arch::x86_64::_mm_cvtepi32_ps(sum4), scale4, acc4);
        }
    }
    let mut out = [0.0_f32; 4];
    // SAFETY: `out` has 4 f32 slots.
    unsafe {
        _mm_storeu_ps(out.as_mut_ptr(), acc4);
    }
    out
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn unpack_q6_k_half(
    ql_ptr: *const u8,
    qh_ptr: *const u8,
    m_lo4: __m256i,
    m_hi2: __m256i,
) -> [__m256i; 4] {
    // SAFETY: `ql_ptr` has 64 bytes and `qh_ptr` has 32 bytes.
    unsafe {
        let ql0 = _mm256_loadu_si256(ql_ptr.cast::<__m256i>());
        let ql1 = _mm256_loadu_si256(ql_ptr.add(32).cast::<__m256i>());
        let qhv = _mm256_loadu_si256(qh_ptr.cast::<__m256i>());

        let w0 = _mm256_or_si256(
            _mm256_and_si256(ql0, m_lo4),
            _mm256_and_si256(_mm256_slli_epi16::<4>(qhv), m_hi2),
        );
        let w1 = _mm256_or_si256(
            _mm256_and_si256(ql1, m_lo4),
            _mm256_and_si256(_mm256_slli_epi16::<2>(qhv), m_hi2),
        );
        let w2 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), m_lo4),
            _mm256_and_si256(qhv, m_hi2),
        );
        let w3 = _mm256_or_si256(
            _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), m_lo4),
            _mm256_and_si256(_mm256_srli_epi16::<2>(qhv), m_hi2),
        );
        [w0, w1, w2, w3]
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q6_k_half_dot_scaled(ws: [__m256i; 4], sc: &[u8], xb: &[Q8ActBlock]) -> __m128 {
    // SAFETY: caller ensures `sc` has >= 8 bytes and `xb` has >= 4 blocks.
    unsafe {
        let mut p32 = [_mm256_set1_epi32(0); 4];
        let mut corr = [0_i32; 4];
        let mut dxs = [0.0_f32; 4];

        for g in 0..4 {
            let s_even = i16::from(i8::from_le_bytes([sc[g * 2]]));
            let s_odd = i16::from(i8::from_le_bytes([sc[g * 2 + 1]]));
            let s_vec = _mm256_set_m128i(_mm_set1_epi16(s_odd), _mm_set1_epi16(s_even));
            let x_v = _mm256_loadu_si256(xb[g].qs.as_ptr().cast::<__m256i>());
            let p16 = _mm256_maddubs_epi16(ws[g], x_v);
            p32[g] = _mm256_madd_epi16(p16, s_vec);
            corr[g] = 32 * (i32::from(s_even) * xb[g].sum_lo + i32::from(s_odd) * xb[g].sum_hi);
            dxs[g] = xb[g].d;
        }
        let raw4 = hsum4_i32_256(p32[0], p32[1], p32[2], p32[3]);
        let corr4 = _mm_set_epi32(corr[3], corr[2], corr[1], corr[0]);
        let adj4 = _mm_sub_epi32(raw4, corr4);
        let dx_bits = _mm_set_epi32(
            dxs[3].to_bits() as i32,
            dxs[2].to_bits() as i32,
            dxs[1].to_bits() as i32,
            dxs[0].to_bits() as i32,
        );
        _mm_mul_ps(
            std::arch::x86_64::_mm_cvtepi32_ps(adj4),
            std::arch::x86_64::_mm_castsi128_ps(dx_bits),
        )
    }
}

/// Computes `dot(Q6_K, Q8ActBlock)` via AVX2+FMA+F16C.
///
/// # Safety
/// Caller must ensure AVX2, FMA, and F16C are supported and slice lengths match `QK_K`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q6_k_q8_act_avx2(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> f32 {
    debug_assert_eq!(x_blocks.len() % (QK_K / QK8_0), 0);
    let n_super = x_blocks.len() / (QK_K / QK8_0);
    debug_assert_eq!(w_blocks.len(), n_super * Q6_K_BLOCK_BYTES);

    let m_lo4 = _mm256_set1_epi8(0x0F);
    let m_hi2 = _mm256_set1_epi8(0x30);
    let mut total = 0.0_f32;

    for s_idx in 0..n_super {
        let blk = &w_blocks[s_idx * Q6_K_BLOCK_BYTES..(s_idx + 1) * Q6_K_BLOCK_BYTES];
        // SAFETY: `blk` has 210 bytes and `x_super` has 8 blocks.
        unsafe {
            let dw = f16_le_to_f32_f16c(blk.as_ptr().add(208));
            let x_super = &x_blocks[s_idx * 8..(s_idx + 1) * 8];
            let mut sum4 = _mm_setzero_ps();
            for half_idx in 0..2 {
                let ws = unpack_q6_k_half(
                    blk.as_ptr().add(half_idx * 64),
                    blk.as_ptr().add(128 + half_idx * 32),
                    m_lo4,
                    m_hi2,
                );
                let sc = &blk[192 + half_idx * 8..192 + (half_idx + 1) * 8];
                let xb = &x_super[half_idx * 4..(half_idx + 1) * 4];
                sum4 = std::arch::x86_64::_mm_add_ps(sum4, q6_k_half_dot_scaled(ws, sc, xb));
            }
            let h1 = std::arch::x86_64::_mm_movehdup_ps(sum4);
            let s2 = std::arch::x86_64::_mm_add_ps(sum4, h1);
            let h2 = std::arch::x86_64::_mm_movehl_ps(s2, s2);
            let s1 = std::arch::x86_64::_mm_add_ss(s2, h2);
            total += _mm_cvtss_f32(s1) * dw;
        }
    }
    total
}

/// Computes 2 simultaneous `Q6_K · Q8ActBlock` row dots reusing activation loads across rows.
///
/// # Safety
/// Caller must ensure AVX2, FMA, and F16C are supported and rows match `x_blocks`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q6_k_q8_act_2rows_avx2(w_rows: [&[u8]; 2], x_blocks: &[Q8ActBlock]) -> [f32; 2] {
    let n_super = x_blocks.len() / (QK_K / QK8_0);
    let m_lo4 = _mm256_set1_epi8(0x0F);
    let m_hi2 = _mm256_set1_epi8(0x30);
    let mut tot = [0.0_f32; 2];

    for s_idx in 0..n_super {
        let off = s_idx * Q6_K_BLOCK_BYTES;
        let x_super = &x_blocks[s_idx * 8..(s_idx + 1) * 8];
        // SAFETY: both rows contain valid 210-byte super-blocks for `n_super`.
        unsafe {
            let mut sum0 = _mm_setzero_ps();
            let mut sum1 = _mm_setzero_ps();
            for half_idx in 0..2 {
                let xb = &x_super[half_idx * 4..(half_idx + 1) * 4];
                let ws0 = unpack_q6_k_half(
                    w_rows[0].as_ptr().add(off + half_idx * 64),
                    w_rows[0].as_ptr().add(off + 128 + half_idx * 32),
                    m_lo4,
                    m_hi2,
                );
                let ws1 = unpack_q6_k_half(
                    w_rows[1].as_ptr().add(off + half_idx * 64),
                    w_rows[1].as_ptr().add(off + 128 + half_idx * 32),
                    m_lo4,
                    m_hi2,
                );
                sum0 = std::arch::x86_64::_mm_add_ps(
                    sum0,
                    q6_k_half_dot_scaled(ws0, &w_rows[0][off + 192 + half_idx * 8..], xb),
                );
                sum1 = std::arch::x86_64::_mm_add_ps(
                    sum1,
                    q6_k_half_dot_scaled(ws1, &w_rows[1][off + 192 + half_idx * 8..], xb),
                );
            }
            let hsum4 = |v: __m128| {
                let h1 = std::arch::x86_64::_mm_movehdup_ps(v);
                let s2 = std::arch::x86_64::_mm_add_ps(v, h1);
                let h2 = std::arch::x86_64::_mm_movehl_ps(s2, s2);
                _mm_cvtss_f32(std::arch::x86_64::_mm_add_ss(s2, h2))
            };
            let dw0 = f16_le_to_f32_f16c(w_rows[0].as_ptr().add(off + 208));
            let dw1 = f16_le_to_f32_f16c(w_rows[1].as_ptr().add(off + 208));
            tot[0] += hsum4(sum0) * dw0;
            tot[1] += hsum4(sum1) * dw1;
        }
    }
    tot
}

/// Tiled GEMM (`MR <= 4` prompt tokens) unpacking each `Q4_0` block ONCE across 4 tokens.
///
/// Writes `out_slab[r * stride_m + m]` (`r < slab_rows`, `m < actual_mr`).
///
/// # Safety
/// Caller must ensure AVX2, FMA, and F16C are supported and all slab/slice bounds match.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemm_q4_0_q8_act_mr4_avx2(
    w_slab: &[u8],
    row_bytes: usize,
    slab_rows: usize,
    x_rows: [&[Q8ActBlock]; 4],
    actual_mr: usize,
    out_slab: &mut [f32],
    stride_m: usize,
) {
    let n_blocks = x_rows[0].len();
    let low_mask = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);

    for r in 0..slab_rows {
        let mut w_ptr = unsafe { w_slab.as_ptr().add(r * row_bytes) };
        let mut acc4 = _mm_setzero_ps();
        for blk_idx in 0..n_blocks {
            // SAFETY: block pointers and 4 token `Q8ActBlock` arrays are valid for `n_blocks`.
            unsafe {
                let dw_vec = _mm_set1_ps(f16_le_to_f32_f16c(w_ptr));
                let packed128 = _mm_loadu_si128(w_ptr.add(2).cast::<__m128i>());
                let hi_128 = std::arch::x86_64::_mm_srli_epi16::<4>(packed128);
                let nibs = _mm256_and_si256(_mm256_set_m128i(hi_128, packed128), low_mask);

                let b0 = &x_rows[0][blk_idx];
                let b1 = &x_rows[1][blk_idx];
                let b2 = &x_rows[2][blk_idx];
                let b3 = &x_rows[3][blk_idx];

                let d0 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(
                        nibs,
                        _mm256_loadu_si256(b0.qs.as_ptr().cast::<__m256i>()),
                    ),
                    ones_i16,
                );
                let d1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(
                        nibs,
                        _mm256_loadu_si256(b1.qs.as_ptr().cast::<__m256i>()),
                    ),
                    ones_i16,
                );
                let d2 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(
                        nibs,
                        _mm256_loadu_si256(b2.qs.as_ptr().cast::<__m256i>()),
                    ),
                    ones_i16,
                );
                let d3 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(
                        nibs,
                        _mm256_loadu_si256(b3.qs.as_ptr().cast::<__m256i>()),
                    ),
                    ones_i16,
                );
                let x_bias = _mm_set_epi32(
                    8 * (b3.sum_lo + b3.sum_hi),
                    8 * (b2.sum_lo + b2.sum_hi),
                    8 * (b1.sum_lo + b1.sum_hi),
                    8 * (b0.sum_lo + b0.sum_hi),
                );
                let sum4 = _mm_sub_epi32(hsum4_i32_256(d0, d1, d2, d3), x_bias);
                let dx_bits = _mm_set_epi32(
                    b3.d.to_bits() as i32,
                    b2.d.to_bits() as i32,
                    b1.d.to_bits() as i32,
                    b0.d.to_bits() as i32,
                );
                let scale4 = _mm_mul_ps(std::arch::x86_64::_mm_castsi128_ps(dx_bits), dw_vec);
                acc4 = _mm_fmadd_ps(std::arch::x86_64::_mm_cvtepi32_ps(sum4), scale4, acc4);
                w_ptr = w_ptr.add(Q4_0_BLOCK_BYTES);
            }
        }
        let mut tmp = [0.0_f32; 4];
        // SAFETY: `tmp` holds 4 floats; `out_slab` bounds verified by caller.
        unsafe {
            _mm_storeu_ps(tmp.as_mut_ptr(), acc4);
        }
        out_slab[r * stride_m..r * stride_m + actual_mr].copy_from_slice(&tmp[..actual_mr]);
    }
}

/// Tiled GEMM (`MR <= 4` prompt tokens) unpacking each `Q8_0` block ONCE across 4 tokens.
///
/// # Safety
/// Caller must ensure AVX2, FMA, and F16C are supported and bounds match.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemm_q8_0_q8_act_mr4_avx2(
    w_slab: &[u8],
    row_bytes: usize,
    slab_rows: usize,
    x_rows: [&[Q8ActBlock]; 4],
    actual_mr: usize,
    out_slab: &mut [f32],
    stride_m: usize,
) {
    let n_blocks = x_rows[0].len();
    let ones_i16 = _mm256_set1_epi16(1);

    for r in 0..slab_rows {
        let mut w_ptr = unsafe { w_slab.as_ptr().add(r * row_bytes) };
        let mut acc4 = _mm_setzero_ps();
        for blk_idx in 0..n_blocks {
            // SAFETY: valid `Q8_0` and `Q8ActBlock` pointers for `n_blocks`.
            unsafe {
                let dw_vec = _mm_set1_ps(f16_le_to_f32_f16c(w_ptr));
                let qw = _mm256_loadu_si256(w_ptr.add(2).cast::<__m256i>());
                let abs_w = _mm256_abs_epi8(qw);

                let b0 = &x_rows[0][blk_idx];
                let b1 = &x_rows[1][blk_idx];
                let b2 = &x_rows[2][blk_idx];
                let b3 = &x_rows[3][blk_idx];

                let d0 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(
                        abs_w,
                        _mm256_sign_epi8(_mm256_loadu_si256(b0.qs.as_ptr().cast::<__m256i>()), qw),
                    ),
                    ones_i16,
                );
                let d1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(
                        abs_w,
                        _mm256_sign_epi8(_mm256_loadu_si256(b1.qs.as_ptr().cast::<__m256i>()), qw),
                    ),
                    ones_i16,
                );
                let d2 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(
                        abs_w,
                        _mm256_sign_epi8(_mm256_loadu_si256(b2.qs.as_ptr().cast::<__m256i>()), qw),
                    ),
                    ones_i16,
                );
                let d3 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(
                        abs_w,
                        _mm256_sign_epi8(_mm256_loadu_si256(b3.qs.as_ptr().cast::<__m256i>()), qw),
                    ),
                    ones_i16,
                );
                let sum4 = hsum4_i32_256(d0, d1, d2, d3);
                let dx_bits = _mm_set_epi32(
                    b3.d.to_bits() as i32,
                    b2.d.to_bits() as i32,
                    b1.d.to_bits() as i32,
                    b0.d.to_bits() as i32,
                );
                let scale4 = _mm_mul_ps(std::arch::x86_64::_mm_castsi128_ps(dx_bits), dw_vec);
                acc4 = _mm_fmadd_ps(std::arch::x86_64::_mm_cvtepi32_ps(sum4), scale4, acc4);
                w_ptr = w_ptr.add(Q8_0_BLOCK_BYTES);
            }
        }
        let mut tmp = [0.0_f32; 4];
        // SAFETY: `tmp` has 4 floats.
        unsafe {
            _mm_storeu_ps(tmp.as_mut_ptr(), acc4);
        }
        out_slab[r * stride_m..r * stride_m + actual_mr].copy_from_slice(&tmp[..actual_mr]);
    }
}

/// Tiled GEMM (`MR <= 4` prompt tokens) unpacking each `Q6_K` super-block ONCE across 4 tokens.
///
/// # Safety
/// Caller must ensure AVX2, FMA, and F16C are supported and bounds match.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemm_q6_k_q8_act_mr4_avx2(
    w_slab: &[u8],
    row_bytes: usize,
    slab_rows: usize,
    x_rows: [&[Q8ActBlock]; 4],
    actual_mr: usize,
    out_slab: &mut [f32],
    stride_m: usize,
) {
    let n_super = x_rows[0].len() / (QK_K / QK8_0);
    let m_lo4 = _mm256_set1_epi8(0x0F);
    let m_hi2 = _mm256_set1_epi8(0x30);

    for r in 0..slab_rows {
        let row_slice = &w_slab[r * row_bytes..(r + 1) * row_bytes];
        let mut acc4 = _mm_setzero_ps();
        for s_idx in 0..n_super {
            let blk = &row_slice[s_idx * Q6_K_BLOCK_BYTES..(s_idx + 1) * Q6_K_BLOCK_BYTES];
            // SAFETY: valid 210-byte `Q6_K` block and 8-block `Q8ActBlock` slices.
            unsafe {
                let dw_vec = _mm_set1_ps(f16_le_to_f32_f16c(blk.as_ptr().add(208)));
                let mut super4 = _mm_setzero_ps();
                for half_idx in 0..2 {
                    let ws = unpack_q6_k_half(
                        blk.as_ptr().add(half_idx * 64),
                        blk.as_ptr().add(128 + half_idx * 32),
                        m_lo4,
                        m_hi2,
                    );
                    let sc = &blk[192 + half_idx * 8..192 + (half_idx + 1) * 8];
                    let base = s_idx * 8 + half_idx * 4;
                    for g in 0..4 {
                        let s_even = i16::from(i8::from_le_bytes([sc[g * 2]]));
                        let s_odd = i16::from(i8::from_le_bytes([sc[g * 2 + 1]]));
                        let s_vec = _mm256_set_m128i(_mm_set1_epi16(s_odd), _mm_set1_epi16(s_even));
                        let b0 = &x_rows[0][base + g];
                        let b1 = &x_rows[1][base + g];
                        let b2 = &x_rows[2][base + g];
                        let b3 = &x_rows[3][base + g];
                        let p0 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(
                                ws[g],
                                _mm256_loadu_si256(b0.qs.as_ptr().cast::<__m256i>()),
                            ),
                            s_vec,
                        );
                        let p1 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(
                                ws[g],
                                _mm256_loadu_si256(b1.qs.as_ptr().cast::<__m256i>()),
                            ),
                            s_vec,
                        );
                        let p2 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(
                                ws[g],
                                _mm256_loadu_si256(b2.qs.as_ptr().cast::<__m256i>()),
                            ),
                            s_vec,
                        );
                        let p3 = _mm256_madd_epi16(
                            _mm256_maddubs_epi16(
                                ws[g],
                                _mm256_loadu_si256(b3.qs.as_ptr().cast::<__m256i>()),
                            ),
                            s_vec,
                        );
                        let se32 = i32::from(s_even);
                        let so32 = i32::from(s_odd);
                        let corr = _mm_set_epi32(
                            32 * (se32 * b3.sum_lo + so32 * b3.sum_hi),
                            32 * (se32 * b2.sum_lo + so32 * b2.sum_hi),
                            32 * (se32 * b1.sum_lo + so32 * b1.sum_hi),
                            32 * (se32 * b0.sum_lo + so32 * b0.sum_hi),
                        );
                        let adj = _mm_sub_epi32(hsum4_i32_256(p0, p1, p2, p3), corr);
                        let dx_bits = _mm_set_epi32(
                            b3.d.to_bits() as i32,
                            b2.d.to_bits() as i32,
                            b1.d.to_bits() as i32,
                            b0.d.to_bits() as i32,
                        );
                        super4 = _mm_fmadd_ps(
                            std::arch::x86_64::_mm_cvtepi32_ps(adj),
                            std::arch::x86_64::_mm_castsi128_ps(dx_bits),
                            super4,
                        );
                    }
                }
                acc4 = _mm_fmadd_ps(super4, dw_vec, acc4);
            }
        }
        let mut tmp = [0.0_f32; 4];
        // SAFETY: `tmp` holds 4 floats.
        unsafe {
            _mm_storeu_ps(tmp.as_mut_ptr(), acc4);
        }
        out_slab[r * stride_m..r * stride_m + actual_mr].copy_from_slice(&tmp[..actual_mr]);
    }
}
