//! Isolated `x86_64` AVX2 + FMA SIMD kernels (`#![allow(unsafe_code)]`).
//!
//! All `unsafe` intrinsic calls live strictly in this leaf module behind explicit
//! `std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")`
//! runtime checks and slice-length bounds assertions. Uses unaligned loads/stores
//! (`_mm256_loadu_ps` / `_mm256_storeu_ps`) consistent with natural `f32` alignment
//! per ADR 0005.

#![allow(unsafe_code)]

use std::arch::x86_64::{
    __m128i, __m256, __m256i, _mm_add_ps, _mm_add_ss, _mm_and_si128, _mm_cvtsi32_si128,
    _mm_cvtsi64_si128, _mm_cvtss_f32, _mm_movehl_ps, _mm_set1_epi8, _mm_shuffle_ps, _mm_srli_epi16,
    _mm_unpacklo_epi8, _mm256_add_ps, _mm256_castps256_ps128, _mm256_castsi256_ps,
    _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32, _mm256_cvtepu16_epi32,
    _mm256_cvtph_ps, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps,
    _mm256_set1_epi32, _mm256_set1_ps, _mm256_setzero_ps, _mm256_slli_epi32, _mm256_storeu_ps,
    _mm256_sub_epi32,
};

use rayon::prelude::*;

const MC: usize = 64;
const KC: usize = 128;
const NC: usize = 64;

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_shuffle_ps::<0x55>(sum64, sum64);
    let sum32 = _mm_add_ss(sum64, shuf2);
    _mm_cvtss_f32(sum32)
}

/// Computes `sum_i a[i] * b[i]` using 4x8-wide AVX2+FMA accumulators.
///
/// # Safety
/// Caller must ensure host supports `avx2` and `fma` and `a.len() == b.len()`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_avx2_fma_unchecked(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut idx = 0_usize;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    while idx + 32 <= len {
        // SAFETY: idx + 32 <= len guarantees all four 8-float unaligned loads are in bounds.
        unsafe {
            let va0 = _mm256_loadu_ps(a_ptr.add(idx));
            let vb0 = _mm256_loadu_ps(b_ptr.add(idx));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

            let va1 = _mm256_loadu_ps(a_ptr.add(idx + 8));
            let vb1 = _mm256_loadu_ps(b_ptr.add(idx + 8));
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);

            let va2 = _mm256_loadu_ps(a_ptr.add(idx + 16));
            let vb2 = _mm256_loadu_ps(b_ptr.add(idx + 16));
            acc2 = _mm256_fmadd_ps(va2, vb2, acc2);

            let va3 = _mm256_loadu_ps(a_ptr.add(idx + 24));
            let vb3 = _mm256_loadu_ps(b_ptr.add(idx + 24));
            acc3 = _mm256_fmadd_ps(va3, vb3, acc3);
        }
        idx += 32;
    }

    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len guarantees 8-float unaligned loads are in bounds.
        unsafe {
            let va = _mm256_loadu_ps(a_ptr.add(idx));
            let vb = _mm256_loadu_ps(b_ptr.add(idx));
            acc0 = _mm256_fmadd_ps(va, vb, acc0);
        }
        idx += 8;
    }

    let combined = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    // SAFETY: AVX2+FMA enabled by caller contract.
    let mut sum = unsafe { hsum256_ps(combined) };
    while idx < len {
        sum += a[idx] * b[idx];
        idx += 1;
    }
    sum
}

/// Updates `y[i] += alpha * x[i]` via 8-wide AVX2+FMA loads/stores.
///
/// # Safety
/// Caller must ensure host supports `avx2` and `fma` and `x.len() == y.len()`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn axpy_f32_avx2_fma_unchecked(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    let len = x.len();
    let va = _mm256_set1_ps(alpha);
    let mut idx = 0_usize;
    let x_ptr = x.as_ptr();
    let y_ptr = y.as_mut_ptr();

    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len guarantees unaligned read/write are in bounds on both slices.
        unsafe {
            let vx = _mm256_loadu_ps(x_ptr.add(idx));
            let vy = _mm256_loadu_ps(y_ptr.add(idx));
            let res = _mm256_fmadd_ps(va, vx, vy);
            _mm256_storeu_ps(y_ptr.add(idx), res);
        }
        idx += 8;
    }
    while idx < len {
        y[idx] += alpha * x[idx];
        idx += 1;
    }
}

/// `scores[r] = q . rows[r]` with the accumulator layout of [`dot_f32_i8_avx2_fma_unchecked`]
/// and its low-precision siblings, so decoded rows give bit-identical scores.
///
/// # Safety
/// Caller must ensure `avx2` and `fma`, `q.len() % 16 == 0`, and
/// `rows.len() == q.len() * scores.len()`.
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_tile_avx2_fma(q: &[f32], rows: &[f32], scores: &mut [f32]) {
    let width = q.len();
    let q_ptr = q.as_ptr();
    for (r, score) in scores.iter_mut().enumerate() {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        // SAFETY: row `r` spans `r * width..(r + 1) * width` of `rows`; `idx + 16 <= width`.
        unsafe {
            let row = rows.as_ptr().add(r * width);
            for idx in (0..width).step_by(16) {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(q_ptr.add(idx)),
                    _mm256_loadu_ps(row.add(idx)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(q_ptr.add(idx + 8)),
                    _mm256_loadu_ps(row.add(idx + 8)),
                    acc1,
                );
            }
            *score = hsum256_ps(_mm256_add_ps(acc0, acc1));
        }
    }
}

/// `out += alpha * rows[r]` for each term in order. Every element receives the same fused
/// multiply-adds in the same order as with one row at a time; only the traversal differs
/// (32 columns stay in registers across all rows).
///
/// # Safety
/// Caller must ensure `avx2` and `fma`, `out.len() % 16 == 0`, and that every row index in
/// `terms` is inside `rows`.
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_tile_avx2_fma(terms: &[(usize, f32)], rows: &[f32], out: &mut [f32]) {
    let width = out.len();
    let mut col = 0_usize;
    while col < width {
        let regs = if col + 32 <= width { 4 } else { 2 };
        // SAFETY: `col + 8 * regs <= width`, and the caller guarantees the row indices.
        unsafe {
            let dst = out.as_mut_ptr().add(col);
            let mut acc = [_mm256_setzero_ps(); 4];
            for (g, slot) in acc[..regs].iter_mut().enumerate() {
                *slot = _mm256_loadu_ps(dst.add(8 * g));
            }
            if regs == 4 {
                let [mut a0, mut a1, mut a2, mut a3] = acc;
                for &(r, alpha) in terms {
                    let va = _mm256_set1_ps(alpha);
                    let row = rows.as_ptr().add(r * width + col);
                    a0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(row), a0);
                    a1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(row.add(8)), a1);
                    a2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(row.add(16)), a2);
                    a3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(row.add(24)), a3);
                }
                acc = [a0, a1, a2, a3];
            } else {
                for &(r, alpha) in terms {
                    let va = _mm256_set1_ps(alpha);
                    let row = rows.as_ptr().add(r * width + col);
                    acc[0] = _mm256_fmadd_ps(va, _mm256_loadu_ps(row), acc[0]);
                    acc[1] = _mm256_fmadd_ps(va, _mm256_loadu_ps(row.add(8)), acc[1]);
                }
            }
            for (g, v) in acc[..regs].iter().enumerate() {
                _mm256_storeu_ps(dst.add(8 * g), *v);
            }
        }
        col += 8 * regs;
    }
}

/// Safe wrapper for [`dot_f32_tile_avx2_fma`].
pub fn dot_f32_tile(q: &[f32], rows: &[f32], scores: &mut [f32]) {
    assert!(q.len() % 16 == 0, "dot_f32_tile width");
    assert_eq!(
        rows.len(),
        q.len() * scores.len(),
        "dot_f32_tile length mismatch"
    );
    debug_assert!(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    // SAFETY: runtime AVX2+FMA support verified by the caller; lengths asserted above.
    unsafe { dot_f32_tile_avx2_fma(q, rows, scores) }
}

/// Safe wrapper for [`axpy_f32_tile_avx2_fma`].
pub fn axpy_f32_tile(terms: &[(usize, f32)], rows: &[f32], out: &mut [f32]) {
    let width = out.len();
    assert!(width % 16 == 0, "axpy_f32_tile width");
    assert!(terms.iter().all(|&(r, _)| (r + 1) * width <= rows.len()));
    debug_assert!(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    // SAFETY: runtime AVX2+FMA support verified by the caller; row indices asserted above.
    unsafe { axpy_f32_tile_avx2_fma(terms, rows, out) }
}

/// Safe AVX2+FMA dot product (`a.len() == b.len()`).
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32 length mismatch");
    debug_assert!(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    // SAFETY: runtime AVX2+FMA support verified; equal slice lengths asserted above.
    unsafe { dot_f32_avx2_fma_unchecked(a, b) }
}

/// Safe AVX2+FMA `y += alpha * x` (`x.len() == y.len()`).
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len(), "axpy_f32 length mismatch");
    debug_assert!(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    // SAFETY: runtime AVX2+FMA support verified; equal slice lengths asserted above.
    unsafe { axpy_f32_avx2_fma_unchecked(alpha, x, y) }
}

/// Safe AVX2+FMA contiguous `out[i] = a[i] + b[i]`.
pub fn add_contig(a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    // SAFETY: AVX2 availability verified; equal lengths asserted.
    unsafe { add_contig_avx2(a, b, out) }
}

#[target_feature(enable = "avx2")]
unsafe fn add_contig_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
    let len = a.len();
    let mut idx = 0_usize;
    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len ensures valid unaligned 8-float slices.
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(idx));
            let vb = _mm256_loadu_ps(b.as_ptr().add(idx));
            _mm256_storeu_ps(out.as_mut_ptr().add(idx), _mm256_add_ps(va, vb));
        }
        idx += 8;
    }
    while idx < len {
        out[idx] = a[idx] + b[idx];
        idx += 1;
    }
}

/// Safe AVX2+FMA contiguous `out[i] = a[i] * b[i]`.
pub fn mul_contig(a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    // SAFETY: AVX2 availability verified; equal lengths asserted.
    unsafe { mul_contig_avx2(a, b, out) }
}

#[target_feature(enable = "avx2")]
unsafe fn mul_contig_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
    let len = a.len();
    let mut idx = 0_usize;
    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len ensures valid unaligned 8-float slices.
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(idx));
            let vb = _mm256_loadu_ps(b.as_ptr().add(idx));
            _mm256_storeu_ps(out.as_mut_ptr().add(idx), _mm256_mul_ps(va, vb));
        }
        idx += 8;
    }
    while idx < len {
        out[idx] = a[idx] * b[idx];
        idx += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn sum_squares_avx2_fma(x: &[f32]) -> f32 {
    let len = x.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut idx = 0_usize;
    while idx + 16 <= len {
        // SAFETY: idx + 16 <= len ensures valid unaligned 16-float reads.
        unsafe {
            let v0 = _mm256_loadu_ps(x.as_ptr().add(idx));
            let v1 = _mm256_loadu_ps(x.as_ptr().add(idx + 8));
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        }
        idx += 16;
    }
    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len ensures valid unaligned 8-float read.
        unsafe {
            let v0 = _mm256_loadu_ps(x.as_ptr().add(idx));
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        }
        idx += 8;
    }
    // SAFETY: AVX2+FMA enabled by target_feature.
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while idx < len {
        sum += x[idx] * x[idx];
        idx += 1;
    }
    sum
}

#[target_feature(enable = "avx2")]
unsafe fn rmsnorm_scale_avx2(xr: &[f32], inv_rms: f32, weight: Option<&[f32]>, out: &mut [f32]) {
    let len = xr.len();
    let v_scale = _mm256_set1_ps(inv_rms);
    let mut idx = 0_usize;
    if let Some(w) = weight {
        while idx + 8 <= len {
            // SAFETY: idx + 8 <= len guarantees all three 8-float slices are in bounds.
            unsafe {
                let vx = _mm256_loadu_ps(xr.as_ptr().add(idx));
                let vw = _mm256_loadu_ps(w.as_ptr().add(idx));
                let res = _mm256_mul_ps(_mm256_mul_ps(vx, v_scale), vw);
                _mm256_storeu_ps(out.as_mut_ptr().add(idx), res);
            }
            idx += 8;
        }
        while idx < len {
            out[idx] = xr[idx] * inv_rms * w[idx];
            idx += 1;
        }
    } else {
        while idx + 8 <= len {
            // SAFETY: idx + 8 <= len guarantees valid unaligned reads and writes.
            unsafe {
                let vx = _mm256_loadu_ps(xr.as_ptr().add(idx));
                _mm256_storeu_ps(out.as_mut_ptr().add(idx), _mm256_mul_ps(vx, v_scale));
            }
            idx += 8;
        }
        while idx < len {
            out[idx] = xr[idx] * inv_rms;
            idx += 1;
        }
    }
}

/// Safe AVX2+FMA contiguous `RMSNorm` across `[outer_count, last_dim]`.
#[allow(clippy::cast_precision_loss)]
pub fn rmsnorm_contig(
    x_all: &[f32],
    weight: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
    outer_count: usize,
    last_dim: usize,
) {
    let inv_dim = 1.0_f32 / (last_dim as f32);
    for row in 0..outer_count {
        let xr = &x_all[row * last_dim..(row + 1) * last_dim];
        let out_row = &mut out[row * last_dim..(row + 1) * last_dim];
        // SAFETY: AVX2+FMA support checked at dispatch; bounds guaranteed by slice splitting.
        let sum_sq = unsafe { sum_squares_avx2_fma(xr) };
        let inv_rms = 1.0_f32 / (sum_sq * inv_dim + eps).sqrt();
        // SAFETY: same as above.
        unsafe { rmsnorm_scale_avx2(xr, inv_rms, weight, out_row) };
    }
}

/// 4-row AVX2+FMA dot-product kernel over sequential row chunks of `w_data`.
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_chunk_avx2_fma(
    w_chunk: &[f32],
    w_row_stride: usize,
    x_data: &[f32],
    out_chunk: &mut [f32],
    in_features: usize,
) {
    let chunk_rows = out_chunk.len();
    let mut row = 0_usize;
    while row + 4 <= chunk_rows {
        let r0 = &w_chunk[row * w_row_stride..row * w_row_stride + in_features];
        let r1 = &w_chunk[(row + 1) * w_row_stride..(row + 1) * w_row_stride + in_features];
        let r2 = &w_chunk[(row + 2) * w_row_stride..(row + 2) * w_row_stride + in_features];
        let r3 = &w_chunk[(row + 3) * w_row_stride..(row + 3) * w_row_stride + in_features];

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut k = 0_usize;

        while k + 8 <= in_features {
            // SAFETY: k + 8 <= in_features ensures all 5 8-float unaligned loads are in bounds.
            unsafe {
                let vx = _mm256_loadu_ps(x_data.as_ptr().add(k));
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.as_ptr().add(k)), vx, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.as_ptr().add(k)), vx, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.as_ptr().add(k)), vx, acc2);
                acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.as_ptr().add(k)), vx, acc3);
            }
            k += 8;
        }

        // SAFETY: AVX2+FMA enabled by target_feature.
        let (mut s0, mut s1, mut s2, mut s3) = unsafe {
            (
                hsum256_ps(acc0),
                hsum256_ps(acc1),
                hsum256_ps(acc2),
                hsum256_ps(acc3),
            )
        };
        while k < in_features {
            let xv = x_data[k];
            s0 += r0[k] * xv;
            s1 += r1[k] * xv;
            s2 += r2[k] * xv;
            s3 += r3[k] * xv;
            k += 1;
        }
        out_chunk[row] = s0;
        out_chunk[row + 1] = s1;
        out_chunk[row + 2] = s2;
        out_chunk[row + 3] = s3;
        row += 4;
    }

    for r in row..chunk_rows {
        let rr = &w_chunk[r * w_row_stride..r * w_row_stride + in_features];
        // SAFETY: rr.len() == x_data.len() == in_features.
        out_chunk[r] = unsafe { dot_f32_avx2_fma_unchecked(rr, x_data) };
    }
}

/// Safe AVX2+FMA matrix-vector kernel (`W` contiguous along `in_features`), optionally parallelized.
pub fn matvec_unit_rows(
    w_data: &[f32],
    w_row_stride: usize,
    x_data: &[f32],
    out: &mut [f32],
    out_features: usize,
    in_features: usize,
    parallel: bool,
) {
    if !parallel || out_features * in_features < 65_536 || out_features < 32 {
        // SAFETY: AVX2+FMA support verified; slices bounded by caller contract.
        unsafe { matvec_chunk_avx2_fma(w_data, w_row_stride, x_data, out, in_features) };
        return;
    }

    let chunk_rows = (out_features / 32).max(16);
    out.par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let row_start = chunk_idx * chunk_rows;
            let w_start = row_start * w_row_stride;
            let w_len = (out_chunk.len() - 1) * w_row_stride + in_features;
            let w_slice = &w_data[w_start..w_start + w_len];
            // SAFETY: disjoint row chunks guarantee zero aliasing; AVX2+FMA verified at dispatch.
            unsafe {
                matvec_chunk_avx2_fma(w_slice, w_row_stride, x_data, out_chunk, in_features);
            }
        });
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_contig_block(
    lhs_chunk: &[f32],
    rhs: &[f32],
    out_chunk: &mut [f32],
    chunk_rows: usize,
    inner: usize,
    cols: usize,
) {
    out_chunk.fill(0.0);
    for j0 in (0..cols).step_by(NC) {
        let j_end = (j0 + NC).min(cols);
        for p0 in (0..inner).step_by(KC) {
            let p_end = (p0 + KC).min(inner);
            for i0 in (0..chunk_rows).step_by(MC) {
                let i_end = (i0 + MC).min(chunk_rows);
                for i in i0..i_end {
                    let a_row = &lhs_chunk[i * inner..(i + 1) * inner];
                    let c_block = &mut out_chunk[i * cols + j0..i * cols + j_end];
                    for p in p0..p_end {
                        let a_val = a_row[p];
                        let b_block = &rhs[p * cols + j0..p * cols + j_end];
                        // SAFETY: equal lengths `(j_end - j0)`, AVX2+FMA active.
                        unsafe { axpy_f32_avx2_fma_unchecked(a_val, b_block, c_block) };
                    }
                }
            }
        }
    }
}

/// Safe AVX2+FMA contiguous `[rows, inner] x [inner, cols]` matrix multiply.
pub fn matmul_2d_contig(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
    parallel: bool,
) {
    let flops = rows.saturating_mul(inner).saturating_mul(cols);
    if !parallel || flops < 262_144 || rows < 8 {
        // SAFETY: AVX2+FMA checked at dispatch; dimensions cover full slices.
        unsafe { matmul_contig_block(lhs, rhs, out, rows, inner, cols) };
        return;
    }

    let chunk_rows = 8_usize.max(rows.div_ceil(16));
    out.par_chunks_mut(chunk_rows * cols)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let c_rows = out_chunk.len() / cols;
            let row_start = chunk_idx * chunk_rows;
            let lhs_slice = &lhs[row_start * inner..(row_start + c_rows) * inner];
            // SAFETY: disjoint row chunks; AVX2+FMA enabled.
            unsafe { matmul_contig_block(lhs_slice, rhs, out_chunk, c_rows, inner, cols) };
        });
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_transposed_block(
    lhs_chunk: &[f32],
    rhs: &[f32],
    out_chunk: &mut [f32],
    chunk_rows: usize,
    inner: usize,
    cols: usize,
) {
    for r in 0..chunk_rows {
        let a_row = &lhs_chunk[r * inner..(r + 1) * inner];
        let c_row = &mut out_chunk[r * cols..(r + 1) * cols];
        let mut c = 0_usize;
        while c + 4 <= cols {
            let b0 = &rhs[c * inner..(c + 1) * inner];
            let b1 = &rhs[(c + 1) * inner..(c + 2) * inner];
            let b2 = &rhs[(c + 2) * inner..(c + 3) * inner];
            let b3 = &rhs[(c + 3) * inner..(c + 4) * inner];

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut k = 0_usize;
            while k + 8 <= inner {
                // SAFETY: k + 8 <= inner guarantees valid 8-float unaligned reads.
                unsafe {
                    let va = _mm256_loadu_ps(a_row.as_ptr().add(k));
                    acc0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0.as_ptr().add(k)), acc0);
                    acc1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1.as_ptr().add(k)), acc1);
                    acc2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2.as_ptr().add(k)), acc2);
                    acc3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3.as_ptr().add(k)), acc3);
                }
                k += 8;
            }
            // SAFETY: AVX2+FMA enabled by target_feature.
            let (mut s0, mut s1, mut s2, mut s3) = unsafe {
                (
                    hsum256_ps(acc0),
                    hsum256_ps(acc1),
                    hsum256_ps(acc2),
                    hsum256_ps(acc3),
                )
            };
            while k < inner {
                let av = a_row[k];
                s0 += av * b0[k];
                s1 += av * b1[k];
                s2 += av * b2[k];
                s3 += av * b3[k];
                k += 1;
            }
            c_row[c] = s0;
            c_row[c + 1] = s1;
            c_row[c + 2] = s2;
            c_row[c + 3] = s3;
            c += 4;
        }
        for col in c..cols {
            let bc = &rhs[col * inner..(col + 1) * inner];
            // SAFETY: equal lengths `inner`, AVX2+FMA active.
            c_row[col] = unsafe { dot_f32_avx2_fma_unchecked(a_row, bc) };
        }
    }
}

/// Safe AVX2+FMA contiguous `[rows, inner] x [cols, inner].T` matrix multiply.
pub fn matmul_2d_transposed_rhs(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
    parallel: bool,
) {
    let flops = rows.saturating_mul(inner).saturating_mul(cols);
    if !parallel || flops < 262_144 || rows < 8 {
        // SAFETY: AVX2+FMA verified; dimensions match slices.
        unsafe { matmul_transposed_block(lhs, rhs, out, rows, inner, cols) };
        return;
    }

    let chunk_rows = 8_usize.max(rows.div_ceil(16));
    out.par_chunks_mut(chunk_rows * cols)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let c_rows = out_chunk.len() / cols;
            let row_start = chunk_idx * chunk_rows;
            let lhs_slice = &lhs[row_start * inner..(row_start + c_rows) * inner];
            // SAFETY: disjoint row chunks; AVX2+FMA verified.
            unsafe { matmul_transposed_block(lhs_slice, rhs, out_chunk, c_rows, inner, cols) };
        });
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_i8x8_as_f32(ptr: *const i8) -> __m256 {
    // SAFETY: caller guarantees at least 8 readable `i8` elements at `ptr`.
    let raw8 = unsafe { std::ptr::read_unaligned(ptr.cast::<i64>()) };
    let v8 = _mm_cvtsi64_si128(raw8);
    let v32 = _mm256_cvtepi8_epi32(v8);
    _mm256_cvtepi32_ps(v32)
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn load_f16x8_as_f32(ptr: *const u16) -> __m256 {
    // SAFETY: caller guarantees at least 8 readable `u16` elements at `ptr`.
    let v16 = unsafe { std::ptr::read_unaligned(ptr.cast::<__m128i>()) };
    _mm256_cvtph_ps(v16)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_bf16x8_as_f32(ptr: *const u16) -> __m256 {
    // SAFETY: caller guarantees at least 8 readable `u16` elements at `ptr`.
    let v16 = unsafe { std::ptr::read_unaligned(ptr.cast::<__m128i>()) };
    let v32 = _mm256_cvtepu16_epi32(v16);
    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(v32))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn unpack_i4x8_avx2(ptr: *const u8, mask_0f: __m128i, bias_8: __m256i) -> __m256 {
    // SAFETY: caller guarantees at least 4 readable bytes at `ptr`.
    let raw4 = unsafe { std::ptr::read_unaligned(ptr.cast::<i32>()) };
    let bytes = _mm_cvtsi32_si128(raw4);
    let lo = _mm_and_si128(bytes, mask_0f);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(bytes), mask_0f);
    let interleaved = _mm_unpacklo_epi8(lo, hi);
    let u32_vals = _mm256_cvtepu8_epi32(interleaved);
    let i32_vals = _mm256_sub_epi32(u32_vals, bias_8);
    _mm256_cvtepi32_ps(i32_vals)
}

/// Computes `sum_i q[i] * (k_q[i] as f32)` using AVX2+FMA.
///
/// # Safety
/// Caller must ensure host supports `avx2` and `fma`, and `q.len() == k_q.len()`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_i8_avx2_fma_unchecked(q: &[f32], k_q: &[i8]) -> f32 {
    debug_assert_eq!(q.len(), k_q.len());
    let len = q.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut idx = 0_usize;
    let q_ptr = q.as_ptr();
    let k_ptr = k_q.as_ptr();

    while idx + 16 <= len {
        // SAFETY: idx + 16 <= len guarantees 16-element reads on `q` and `k_q` are in bounds.
        unsafe {
            let vq0 = _mm256_loadu_ps(q_ptr.add(idx));
            let vk0 = load_i8x8_as_f32(k_ptr.add(idx));
            acc0 = _mm256_fmadd_ps(vq0, vk0, acc0);

            let vq1 = _mm256_loadu_ps(q_ptr.add(idx + 8));
            let vk1 = load_i8x8_as_f32(k_ptr.add(idx + 8));
            acc1 = _mm256_fmadd_ps(vq1, vk1, acc1);
        }
        idx += 16;
    }

    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len guarantees 8-element reads on `q` and `k_q` are in bounds.
        unsafe {
            let vq = _mm256_loadu_ps(q_ptr.add(idx));
            let vk = load_i8x8_as_f32(k_ptr.add(idx));
            acc0 = _mm256_fmadd_ps(vq, vk, acc0);
        }
        idx += 8;
    }

    // SAFETY: AVX2+FMA enabled by caller contract.
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while idx < len {
        sum += q[idx] * f32::from(k_q[idx]);
        idx += 1;
    }
    sum
}

/// Updates `out[i] += alpha * (v_q[i] as f32)` using AVX2+FMA.
///
/// # Safety
/// Caller must ensure host supports `avx2` and `fma`, and `v_q.len() == out.len()`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn axpy_f32_i8_avx2_fma_unchecked(alpha: f32, v_q: &[i8], out: &mut [f32]) {
    debug_assert_eq!(v_q.len(), out.len());
    let len = v_q.len();
    let va = _mm256_set1_ps(alpha);
    let mut idx = 0_usize;
    let v_ptr = v_q.as_ptr();
    let out_ptr = out.as_mut_ptr();

    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len guarantees 8-element read/write bounds on `v_q` and `out`.
        unsafe {
            let vv = load_i8x8_as_f32(v_ptr.add(idx));
            let vy = _mm256_loadu_ps(out_ptr.add(idx));
            let res = _mm256_fmadd_ps(va, vv, vy);
            _mm256_storeu_ps(out_ptr.add(idx), res);
        }
        idx += 8;
    }

    while idx < len {
        out[idx] += alpha * f32::from(v_q[idx]);
        idx += 1;
    }
}

/// Computes `sum_i q[i] * f16::from_bits(k_bits[i])` using AVX2+FMA+F16C.
///
/// # Safety
/// Caller must ensure host supports `avx2`, `fma`, and `f16c`, and `q.len() == k_bits.len()`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_f32_f16_avx2_f16c_unchecked(q: &[f32], k_bits: &[u16]) -> f32 {
    debug_assert_eq!(q.len(), k_bits.len());
    let len = q.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut idx = 0_usize;
    let q_ptr = q.as_ptr();
    let k_ptr = k_bits.as_ptr();

    while idx + 16 <= len {
        // SAFETY: idx + 16 <= len guarantees 16-element reads on `q` and `k_bits` are in bounds.
        unsafe {
            let vq0 = _mm256_loadu_ps(q_ptr.add(idx));
            let vk0 = load_f16x8_as_f32(k_ptr.add(idx));
            acc0 = _mm256_fmadd_ps(vq0, vk0, acc0);

            let vq1 = _mm256_loadu_ps(q_ptr.add(idx + 8));
            let vk1 = load_f16x8_as_f32(k_ptr.add(idx + 8));
            acc1 = _mm256_fmadd_ps(vq1, vk1, acc1);
        }
        idx += 16;
    }

    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len guarantees 8-element reads on `q` and `k_bits` are in bounds.
        unsafe {
            let vq = _mm256_loadu_ps(q_ptr.add(idx));
            let vk = load_f16x8_as_f32(k_ptr.add(idx));
            acc0 = _mm256_fmadd_ps(vq, vk, acc0);
        }
        idx += 8;
    }

    // SAFETY: AVX2+FMA enabled by caller contract.
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while idx < len {
        sum += q[idx] * half::f16::from_bits(k_bits[idx]).to_f32();
        idx += 1;
    }
    sum
}

/// Updates `out[i] += alpha * f16::from_bits(v_bits[i])` using AVX2+FMA+F16C.
///
/// # Safety
/// Caller must ensure host supports `avx2`, `fma`, and `f16c`, and `v_bits.len() == out.len()`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn axpy_f32_f16_avx2_f16c_unchecked(alpha: f32, v_bits: &[u16], out: &mut [f32]) {
    debug_assert_eq!(v_bits.len(), out.len());
    let len = v_bits.len();
    let va = _mm256_set1_ps(alpha);
    let mut idx = 0_usize;
    let v_ptr = v_bits.as_ptr();
    let out_ptr = out.as_mut_ptr();

    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len guarantees 8-element read/write bounds on `v_bits` and `out`.
        unsafe {
            let vv = load_f16x8_as_f32(v_ptr.add(idx));
            let vy = _mm256_loadu_ps(out_ptr.add(idx));
            let res = _mm256_fmadd_ps(va, vv, vy);
            _mm256_storeu_ps(out_ptr.add(idx), res);
        }
        idx += 8;
    }

    while idx < len {
        out[idx] += alpha * half::f16::from_bits(v_bits[idx]).to_f32();
        idx += 1;
    }
}

/// Computes `sum_i q[i] * bf16::from_bits(k_bits[i])` using AVX2+FMA.
///
/// # Safety
/// Caller must ensure host supports `avx2` and `fma`, and `q.len() == k_bits.len()`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_bf16_avx2_fma_unchecked(q: &[f32], k_bits: &[u16]) -> f32 {
    debug_assert_eq!(q.len(), k_bits.len());
    let len = q.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut idx = 0_usize;
    let q_ptr = q.as_ptr();
    let k_ptr = k_bits.as_ptr();

    while idx + 16 <= len {
        // SAFETY: idx + 16 <= len guarantees 16-element reads on `q` and `k_bits` are in bounds.
        unsafe {
            let vq0 = _mm256_loadu_ps(q_ptr.add(idx));
            let vk0 = load_bf16x8_as_f32(k_ptr.add(idx));
            acc0 = _mm256_fmadd_ps(vq0, vk0, acc0);

            let vq1 = _mm256_loadu_ps(q_ptr.add(idx + 8));
            let vk1 = load_bf16x8_as_f32(k_ptr.add(idx + 8));
            acc1 = _mm256_fmadd_ps(vq1, vk1, acc1);
        }
        idx += 16;
    }

    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len guarantees 8-element reads on `q` and `k_bits` are in bounds.
        unsafe {
            let vq = _mm256_loadu_ps(q_ptr.add(idx));
            let vk = load_bf16x8_as_f32(k_ptr.add(idx));
            acc0 = _mm256_fmadd_ps(vq, vk, acc0);
        }
        idx += 8;
    }

    // SAFETY: AVX2+FMA enabled by caller contract.
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while idx < len {
        sum += q[idx] * half::bf16::from_bits(k_bits[idx]).to_f32();
        idx += 1;
    }
    sum
}

/// Updates `out[i] += alpha * bf16::from_bits(v_bits[i])` using AVX2+FMA.
///
/// # Safety
/// Caller must ensure host supports `avx2` and `fma`, and `v_bits.len() == out.len()`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn axpy_f32_bf16_avx2_fma_unchecked(alpha: f32, v_bits: &[u16], out: &mut [f32]) {
    debug_assert_eq!(v_bits.len(), out.len());
    let len = v_bits.len();
    let va = _mm256_set1_ps(alpha);
    let mut idx = 0_usize;
    let v_ptr = v_bits.as_ptr();
    let out_ptr = out.as_mut_ptr();

    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len guarantees 8-element read/write bounds on `v_bits` and `out`.
        unsafe {
            let vv = load_bf16x8_as_f32(v_ptr.add(idx));
            let vy = _mm256_loadu_ps(out_ptr.add(idx));
            let res = _mm256_fmadd_ps(va, vv, vy);
            _mm256_storeu_ps(out_ptr.add(idx), res);
        }
        idx += 8;
    }

    while idx < len {
        out[idx] += alpha * half::bf16::from_bits(v_bits[idx]).to_f32();
        idx += 1;
    }
}

/// Computes `sum_i q[i] * unpack_i4(k_packed, i)` using AVX2+FMA.
///
/// # Safety
/// Caller must ensure host supports `avx2` and `fma`, and `k_packed.len() == q.len().div_ceil(2)`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_i4_packed_avx2_fma_unchecked(q: &[f32], k_packed: &[u8]) -> f32 {
    debug_assert_eq!(k_packed.len(), q.len().div_ceil(2));
    let len = q.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mask_0f = _mm_set1_epi8(0x0F);
    let bias_8 = _mm256_set1_epi32(8);
    let mut idx = 0_usize;
    let q_ptr = q.as_ptr();
    let k_ptr = k_packed.as_ptr();

    while idx + 16 <= len {
        // SAFETY: `idx` is even and `idx + 16 <= len`, so `idx / 2 + 8 <= len.div_ceil(2) == k_packed.len()`.
        unsafe {
            let vq0 = _mm256_loadu_ps(q_ptr.add(idx));
            let vk0 = unpack_i4x8_avx2(k_ptr.add(idx / 2), mask_0f, bias_8);
            acc0 = _mm256_fmadd_ps(vq0, vk0, acc0);

            let vq1 = _mm256_loadu_ps(q_ptr.add(idx + 8));
            let vk1 = unpack_i4x8_avx2(k_ptr.add(idx / 2 + 4), mask_0f, bias_8);
            acc1 = _mm256_fmadd_ps(vq1, vk1, acc1);
        }
        idx += 16;
    }

    while idx + 8 <= len {
        // SAFETY: `idx` is even and `idx + 8 <= len`, so `idx / 2 + 4 <= len.div_ceil(2) == k_packed.len()`.
        unsafe {
            let vq = _mm256_loadu_ps(q_ptr.add(idx));
            let vk = unpack_i4x8_avx2(k_ptr.add(idx / 2), mask_0f, bias_8);
            acc0 = _mm256_fmadd_ps(vq, vk, acc0);
        }
        idx += 8;
    }

    // SAFETY: AVX2+FMA enabled by caller contract.
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while idx + 2 <= len {
        let byte = k_packed[idx / 2];
        let k0 = f32::from(byte & 0x0F) - 8.0_f32;
        let k1 = f32::from(byte >> 4) - 8.0_f32;
        sum += q[idx] * k0 + q[idx + 1] * k1;
        idx += 2;
    }
    if idx < len {
        let byte = k_packed[idx / 2];
        let k0 = f32::from(byte & 0x0F) - 8.0_f32;
        sum += q[idx] * k0;
    }
    sum
}

/// Updates `out[i] += alpha * unpack_i4(v_packed, i)` using AVX2+FMA.
///
/// # Safety
/// Caller must ensure host supports `avx2` and `fma`, and `v_packed.len() == out.len().div_ceil(2)`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn axpy_f32_i4_packed_avx2_fma_unchecked(alpha: f32, v_packed: &[u8], out: &mut [f32]) {
    debug_assert_eq!(v_packed.len(), out.len().div_ceil(2));
    let len = out.len();
    let va = _mm256_set1_ps(alpha);
    let mask_0f = _mm_set1_epi8(0x0F);
    let bias_8 = _mm256_set1_epi32(8);
    let mut idx = 0_usize;
    let v_ptr = v_packed.as_ptr();
    let out_ptr = out.as_mut_ptr();

    while idx + 16 <= len {
        // SAFETY: `idx` is even and `idx + 16 <= len`, so `idx / 2 + 8 <= v_packed.len()` and `out` has 16 elements.
        unsafe {
            let vv0 = unpack_i4x8_avx2(v_ptr.add(idx / 2), mask_0f, bias_8);
            let vy0 = _mm256_loadu_ps(out_ptr.add(idx));
            _mm256_storeu_ps(out_ptr.add(idx), _mm256_fmadd_ps(va, vv0, vy0));

            let vv1 = unpack_i4x8_avx2(v_ptr.add(idx / 2 + 4), mask_0f, bias_8);
            let vy1 = _mm256_loadu_ps(out_ptr.add(idx + 8));
            _mm256_storeu_ps(out_ptr.add(idx + 8), _mm256_fmadd_ps(va, vv1, vy1));
        }
        idx += 16;
    }

    while idx + 8 <= len {
        // SAFETY: `idx` is even and `idx + 8 <= len`, so `idx / 2 + 4 <= v_packed.len()` and `out` has 8 elements.
        unsafe {
            let vv = unpack_i4x8_avx2(v_ptr.add(idx / 2), mask_0f, bias_8);
            let vy = _mm256_loadu_ps(out_ptr.add(idx));
            _mm256_storeu_ps(out_ptr.add(idx), _mm256_fmadd_ps(va, vv, vy));
        }
        idx += 8;
    }

    while idx + 2 <= len {
        let byte = v_packed[idx / 2];
        let v0 = f32::from(byte & 0x0F) - 8.0_f32;
        let v1 = f32::from(byte >> 4) - 8.0_f32;
        out[idx] += alpha * v0;
        out[idx + 1] += alpha * v1;
        idx += 2;
    }
    if idx < len {
        let byte = v_packed[idx / 2];
        let v0 = f32::from(byte & 0x0F) - 8.0_f32;
        out[idx] += alpha * v0;
    }
}

/// Safe AVX2+FMA `f32 . i8` dot product (`q.len() == k_q.len()`).
pub fn dot_f32_i8(q: &[f32], k_q: &[i8]) -> f32 {
    assert_eq!(q.len(), k_q.len(), "dot_f32_i8 length mismatch");
    debug_assert!(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    // SAFETY: runtime AVX2+FMA support verified; equal slice lengths asserted above.
    unsafe { dot_f32_i8_avx2_fma_unchecked(q, k_q) }
}

/// Safe AVX2+FMA `out[i] += alpha * (v_q[i] as f32)` (`v_q.len() == out.len()`).
pub fn axpy_f32_i8(alpha: f32, v_q: &[i8], out: &mut [f32]) {
    assert_eq!(v_q.len(), out.len(), "axpy_f32_i8 length mismatch");
    debug_assert!(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    // SAFETY: runtime AVX2+FMA support verified; equal slice lengths asserted above.
    unsafe { axpy_f32_i8_avx2_fma_unchecked(alpha, v_q, out) }
}

/// Safe AVX2+FMA+F16C `f32 . f16` dot product (`q.len() == k_bits.len()`).
pub fn dot_f32_f16(q: &[f32], k_bits: &[u16]) -> f32 {
    assert_eq!(q.len(), k_bits.len(), "dot_f32_f16 length mismatch");
    debug_assert!(
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
    );
    // SAFETY: runtime AVX2+FMA+F16C support verified; equal slice lengths asserted above.
    unsafe { dot_f32_f16_avx2_f16c_unchecked(q, k_bits) }
}

/// Safe AVX2+FMA+F16C `out[i] += alpha * f16::from_bits(v_bits[i])` (`v_bits.len() == out.len()`).
pub fn axpy_f32_f16(alpha: f32, v_bits: &[u16], out: &mut [f32]) {
    assert_eq!(v_bits.len(), out.len(), "axpy_f32_f16 length mismatch");
    debug_assert!(
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
    );
    // SAFETY: runtime AVX2+FMA+F16C support verified; equal slice lengths asserted above.
    unsafe { axpy_f32_f16_avx2_f16c_unchecked(alpha, v_bits, out) }
}

/// Safe AVX2+FMA `f32 . bf16` dot product (`q.len() == k_bits.len()`).
pub fn dot_f32_bf16(q: &[f32], k_bits: &[u16]) -> f32 {
    assert_eq!(q.len(), k_bits.len(), "dot_f32_bf16 length mismatch");
    debug_assert!(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    // SAFETY: runtime AVX2+FMA support verified; equal slice lengths asserted above.
    unsafe { dot_f32_bf16_avx2_fma_unchecked(q, k_bits) }
}

/// Safe AVX2+FMA `out[i] += alpha * bf16::from_bits(v_bits[i])` (`v_bits.len() == out.len()`).
pub fn axpy_f32_bf16(alpha: f32, v_bits: &[u16], out: &mut [f32]) {
    assert_eq!(v_bits.len(), out.len(), "axpy_f32_bf16 length mismatch");
    debug_assert!(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    // SAFETY: runtime AVX2+FMA support verified; equal slice lengths asserted above.
    unsafe { axpy_f32_bf16_avx2_fma_unchecked(alpha, v_bits, out) }
}

/// Safe AVX2+FMA `f32 . packed-i4` dot product (`k_packed.len() == q.len().div_ceil(2)`).
pub fn dot_f32_i4_packed(q: &[f32], k_packed: &[u8]) -> f32 {
    assert_eq!(
        k_packed.len(),
        q.len().div_ceil(2),
        "dot_f32_i4_packed length mismatch"
    );
    debug_assert!(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    // SAFETY: runtime AVX2+FMA support verified; packed length asserted above.
    unsafe { dot_f32_i4_packed_avx2_fma_unchecked(q, k_packed) }
}

/// Safe AVX2+FMA `out[i] += alpha * unpack_i4(v_packed, i)` (`v_packed.len() == out.len().div_ceil(2)`).
pub fn axpy_f32_i4_packed(alpha: f32, v_packed: &[u8], out: &mut [f32]) {
    assert_eq!(
        v_packed.len(),
        out.len().div_ceil(2),
        "axpy_f32_i4_packed length mismatch"
    );
    debug_assert!(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    // SAFETY: runtime AVX2+FMA support verified; packed length asserted above.
    unsafe { axpy_f32_i4_packed_avx2_fma_unchecked(alpha, v_packed, out) }
}
