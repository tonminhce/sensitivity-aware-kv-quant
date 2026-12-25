//! Isolated `aarch64` NEON SIMD kernels (`#![allow(unsafe_code)]`) for Apple Silicon / ARM64.
//!
//! Tested on an Apple Mac mini M4; kept strictly isolated with explicit `// SAFETY:` comments so `x86_64` and `aarch64`
//! builds compile cleanly from the same repository.

#![allow(unsafe_code)]
// The F16 conversion and `sdot` intrinsics are newer than the declared `rust-version`; the
// toolchain that builds this workspace is pinned in `rust-toolchain.toml`.
#![allow(clippy::incompatible_msrv)]

use std::arch::aarch64::{
    float32x4_t, int16x8_t, uint8x8_t, vaddq_f32, vaddvq_f32, vand_u8, vcvt_f32_f16, vcvtq_f32_s32,
    vdup_n_u8, vdupq_n_f32, vdupq_n_s16, vfmaq_f32, vget_high_s16, vget_high_u16, vget_low_s16,
    vget_low_u16, vld1_s8, vld1_u8, vld1q_f32, vld1q_u16, vmovl_s8, vmovl_s16, vmovl_u8, vmovl_u16,
    vmulq_f32, vreinterpret_f16_u16, vreinterpretq_f32_u32, vreinterpretq_s16_u16, vshlq_n_u32,
    vshr_n_u8, vst1q_f32, vsubq_s16, vzip1_u8, vzip2_u8,
};

use rayon::prelude::*;

const MC: usize = 64;
const KC: usize = 128;
const NC: usize = 64;

/// Computes `sum_i a[i] * b[i]` using 4x4-wide ARM64 NEON accumulators.
///
/// # Safety
/// Caller must ensure `a.len() == b.len()` and NEON availability on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_f32_neon_unchecked(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut idx = 0_usize;

    while idx + 16 <= len {
        // SAFETY: idx + 16 <= len ensures 4 x 4-float loads are within bounds.
        unsafe {
            acc0 = vfmaq_f32(
                acc0,
                vld1q_f32(a.as_ptr().add(idx)),
                vld1q_f32(b.as_ptr().add(idx)),
            );
            acc1 = vfmaq_f32(
                acc1,
                vld1q_f32(a.as_ptr().add(idx + 4)),
                vld1q_f32(b.as_ptr().add(idx + 4)),
            );
            acc2 = vfmaq_f32(
                acc2,
                vld1q_f32(a.as_ptr().add(idx + 8)),
                vld1q_f32(b.as_ptr().add(idx + 8)),
            );
            acc3 = vfmaq_f32(
                acc3,
                vld1q_f32(a.as_ptr().add(idx + 12)),
                vld1q_f32(b.as_ptr().add(idx + 12)),
            );
        }
        idx += 16;
    }

    while idx + 4 <= len {
        // SAFETY: idx + 4 <= len ensures 4-float loads are within bounds.
        unsafe {
            acc0 = vfmaq_f32(
                acc0,
                vld1q_f32(a.as_ptr().add(idx)),
                vld1q_f32(b.as_ptr().add(idx)),
            );
        }
        idx += 4;
    }

    let combined = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    let mut sum = vaddvq_f32(combined);
    while idx < len {
        sum += a[idx] * b[idx];
        idx += 1;
    }
    sum
}

/// Updates `y[i] += alpha * x[i]` via 4-wide ARM64 NEON.
///
/// # Safety
/// Caller must ensure `x.len() == y.len()` and NEON availability on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn axpy_f32_neon_unchecked(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    let len = x.len();
    let va = vdupq_n_f32(alpha);
    let mut idx = 0_usize;
    while idx + 4 <= len {
        // SAFETY: idx + 4 <= len ensures valid 4-float reads and writes.
        unsafe {
            let vx = vld1q_f32(x.as_ptr().add(idx));
            let vy = vld1q_f32(y.as_ptr().add(idx));
            vst1q_f32(y.as_mut_ptr().add(idx), vfmaq_f32(vy, va, vx));
        }
        idx += 4;
    }
    while idx < len {
        y[idx] += alpha * x[idx];
        idx += 1;
    }
}

/// Safe NEON dot product.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    // SAFETY: aarch64 mandates NEON baseline; lengths asserted equal.
    unsafe { dot_f32_neon_unchecked(a, b) }
}

/// Safe NEON `y += alpha * x`.
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    // SAFETY: aarch64 mandates NEON baseline; lengths asserted equal.
    unsafe { axpy_f32_neon_unchecked(alpha, x, y) }
}

/// Safe NEON contiguous `add`.
pub fn add_contig(a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    let len = a.len();
    let mut idx = 0_usize;
    while idx + 4 <= len {
        // SAFETY: idx + 4 <= len ensures valid 4-float NEON loads/stores.
        unsafe {
            let va = vld1q_f32(a.as_ptr().add(idx));
            let vb = vld1q_f32(b.as_ptr().add(idx));
            vst1q_f32(out.as_mut_ptr().add(idx), vaddq_f32(va, vb));
        }
        idx += 4;
    }
    while idx < len {
        out[idx] = a[idx] + b[idx];
        idx += 1;
    }
}

/// Safe NEON contiguous `mul`.
pub fn mul_contig(a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    let len = a.len();
    let mut idx = 0_usize;
    while idx + 4 <= len {
        // SAFETY: idx + 4 <= len ensures valid 4-float NEON loads/stores.
        unsafe {
            let va = vld1q_f32(a.as_ptr().add(idx));
            let vb = vld1q_f32(b.as_ptr().add(idx));
            vst1q_f32(out.as_mut_ptr().add(idx), vmulq_f32(va, vb));
        }
        idx += 4;
    }
    while idx < len {
        out[idx] = a[idx] * b[idx];
        idx += 1;
    }
}

/// Safe NEON contiguous `RMSNorm`.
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
        // SAFETY: xr matches xr length and aarch64 supports NEON.
        let sum_sq = unsafe { dot_f32_neon_unchecked(xr, xr) };
        let inv_rms = 1.0_f32 / (sum_sq * inv_dim + eps).sqrt();
        if let Some(w) = weight {
            for ((dst, &xv), &gv) in out_row.iter_mut().zip(xr).zip(w) {
                *dst = xv * inv_rms * gv;
            }
        } else {
            for (dst, &xv) in out_row.iter_mut().zip(xr) {
                *dst = xv * inv_rms;
            }
        }
    }
}

/// Safe NEON matrix-vector multiply across contiguous weight rows.
pub fn matvec_unit_rows(
    w_data: &[f32],
    w_row_stride: usize,
    x_data: &[f32],
    out: &mut [f32],
    out_features: usize,
    in_features: usize,
    parallel: bool,
) {
    let chunk_rows = if !parallel || out_features * in_features < 65_536 || out_features < 32 {
        out_features.max(1)
    } else {
        (out_features / 16).max(16)
    };
    out.par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let row_start = chunk_idx * chunk_rows;
            for (local_r, dst) in out_chunk.iter_mut().enumerate() {
                let r = row_start + local_r;
                let w_row = &w_data[r * w_row_stride..r * w_row_stride + in_features];
                // SAFETY: slice bounds verified.
                *dst = unsafe { dot_f32_neon_unchecked(w_row, x_data) };
            }
        });
}

/// Safe NEON contiguous `matmul`.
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
    let chunk_rows = if !parallel || flops < 262_144 || rows < 8 {
        rows.max(1)
    } else {
        8_usize.max(rows.div_ceil(16))
    };
    out.par_chunks_mut(chunk_rows * cols)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            out_chunk.fill(0.0);
            let c_rows = out_chunk.len() / cols;
            let row_start = chunk_idx * chunk_rows;
            for j0 in (0..cols).step_by(NC) {
                let j_end = (j0 + NC).min(cols);
                for p0 in (0..inner).step_by(KC) {
                    let p_end = (p0 + KC).min(inner);
                    for i0 in (0..c_rows).step_by(MC) {
                        let i_end = (i0 + MC).min(c_rows);
                        for i in i0..i_end {
                            let a_row = &lhs[(row_start + i) * inner..(row_start + i + 1) * inner];
                            let c_block = &mut out_chunk[i * cols + j0..i * cols + j_end];
                            for p in p0..p_end {
                                let b_block = &rhs[p * cols + j0..p * cols + j_end];
                                // SAFETY: equal block lengths verified.
                                unsafe { axpy_f32_neon_unchecked(a_row[p], b_block, c_block) };
                            }
                        }
                    }
                }
            }
        });
}

/// Safe NEON transposed-RHS `matmul`.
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
    let chunk_rows = if !parallel || flops < 262_144 || rows < 8 {
        rows.max(1)
    } else {
        8_usize.max(rows.div_ceil(16))
    };
    out.par_chunks_mut(chunk_rows * cols)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let c_rows = out_chunk.len() / cols;
            let row_start = chunk_idx * chunk_rows;
            for r in 0..c_rows {
                let a_row = &lhs[(row_start + r) * inner..(row_start + r + 1) * inner];
                let c_row = &mut out_chunk[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    let b_row = &rhs[c * inner..(c + 1) * inner];
                    // SAFETY: equal row lengths verified.
                    c_row[c] = unsafe { dot_f32_neon_unchecked(a_row, b_row) };
                }
            }
        });
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_i8x8_as_f32x4x2(ptr: *const i8) -> (float32x4_t, float32x4_t) {
    // SAFETY: caller guarantees at least 8 readable `i8` elements at `ptr`.
    let v8 = unsafe { vld1_s8(ptr) };
    let v16 = vmovl_s8(v8);
    let lo32 = vmovl_s16(vget_low_s16(v16));
    let hi32 = vmovl_s16(vget_high_s16(v16));
    (vcvtq_f32_s32(lo32), vcvtq_f32_s32(hi32))
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_bf16x8_as_f32x4x2(ptr: *const u16) -> (float32x4_t, float32x4_t) {
    // SAFETY: caller guarantees at least 8 readable `u16` elements at `ptr`.
    let v16 = unsafe { vld1q_u16(ptr) };
    let lo32 = vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(v16)));
    let hi32 = vshlq_n_u32::<16>(vmovl_u16(vget_high_u16(v16)));
    (vreinterpretq_f32_u32(lo32), vreinterpretq_f32_u32(hi32))
}

#[inline]
#[target_feature(enable = "neon")]
fn unpack_u8x8_biased_i4(bytes: uint8x8_t, bias_8: int16x8_t) -> (float32x4_t, float32x4_t) {
    let s16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(bytes)), bias_8);
    let lo32 = vmovl_s16(vget_low_s16(s16));
    let hi32 = vmovl_s16(vget_high_s16(s16));
    (vcvtq_f32_s32(lo32), vcvtq_f32_s32(hi32))
}

/// Loads eight `f16` values as `f32`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_f16x8_as_f32x4x2(ptr: *const u16) -> (float32x4_t, float32x4_t) {
    // SAFETY: caller guarantees at least 8 readable `u16` elements at `ptr`.
    let v16 = unsafe { vld1q_u16(ptr) };
    (
        vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(v16))),
        vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(v16))),
    )
}

/// `sum_i q[i] * decode(k[i])`, where `load` decodes 8 elements and `decode` a single one.
///
/// All row kernels here and [`dot_f32_tile`] sum into the same 16 lanes, so decoded rows give
/// bit-identical scores when the width is a multiple of 16.
#[inline]
fn dot_decoded<T: Copy>(
    q: &[f32],
    k: &[T],
    load: impl Fn(*const T) -> (float32x4_t, float32x4_t),
    decode: impl Fn(T) -> f32,
) -> f32 {
    assert_eq!(q.len(), k.len(), "dot length mismatch");
    let len = q.len();
    let (q_ptr, k_ptr) = (q.as_ptr(), k.as_ptr());
    let mut idx = 0_usize;
    // SAFETY: NEON is baseline on aarch64 and every load ends at or before `len`.
    let mut sum = unsafe {
        let mut acc = [vdupq_n_f32(0.0); 4];
        while idx + 16 <= len {
            let (k0, k1) = load(k_ptr.add(idx));
            let (k2, k3) = load(k_ptr.add(idx + 8));
            for (g, kg) in [k0, k1, k2, k3].into_iter().enumerate() {
                acc[g] = vfmaq_f32(acc[g], vld1q_f32(q_ptr.add(idx + 4 * g)), kg);
            }
            idx += 16;
        }
        if idx + 8 <= len {
            let (k0, k1) = load(k_ptr.add(idx));
            acc[0] = vfmaq_f32(acc[0], vld1q_f32(q_ptr.add(idx)), k0);
            acc[1] = vfmaq_f32(acc[1], vld1q_f32(q_ptr.add(idx + 4)), k1);
            idx += 8;
        }
        sum_lanes(acc)
    };
    for (&x, &y) in q[idx..].iter().zip(&k[idx..]) {
        sum += x * decode(y);
    }
    sum
}

/// `out[i] += alpha * decode(v[i])`; `load` and `decode` as in [`dot_decoded`].
#[inline]
fn axpy_decoded<T: Copy>(
    alpha: f32,
    v: &[T],
    out: &mut [f32],
    load: impl Fn(*const T) -> (float32x4_t, float32x4_t),
    decode: impl Fn(T) -> f32,
) {
    assert_eq!(v.len(), out.len(), "axpy length mismatch");
    let len = v.len();
    let mut idx = 0_usize;
    while idx + 8 <= len {
        // SAFETY: NEON is baseline on aarch64 and `idx + 8 <= len`.
        unsafe {
            let va = vdupq_n_f32(alpha);
            let (v0, v1) = load(v.as_ptr().add(idx));
            let dst = out.as_mut_ptr().add(idx);
            vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), va, v0));
            vst1q_f32(dst.add(4), vfmaq_f32(vld1q_f32(dst.add(4)), va, v1));
        }
        idx += 8;
    }
    for (dst, &x) in out[idx..].iter_mut().zip(&v[idx..]) {
        *dst += alpha * decode(x);
    }
}

/// Horizontal sum of the 16 lanes shared by the row kernels and [`dot_f32_tile`].
#[inline]
fn sum_lanes(acc: [float32x4_t; 4]) -> f32 {
    // SAFETY: NEON is baseline on aarch64.
    unsafe {
        vaddvq_f32(vaddq_f32(
            vaddq_f32(acc[0], acc[1]),
            vaddq_f32(acc[2], acc[3]),
        ))
    }
}

/// `scores[r] = q . rows[r]` for decoded rows, with the lanes of the row kernels.
pub fn dot_f32_tile(q: &[f32], rows: &[f32], scores: &mut [f32]) {
    let width = q.len();
    assert!(width > 0 && width % 16 == 0, "dot_f32_tile width");
    assert_eq!(rows.len(), width * scores.len(), "dot_f32_tile length");
    for (score, row) in scores.iter_mut().zip(rows.chunks_exact(width)) {
        // SAFETY: NEON is baseline on aarch64; `q` and `row` hold `width` floats, a multiple of 16.
        *score = unsafe {
            let mut acc = [vdupq_n_f32(0.0); 4];
            for idx in (0..width).step_by(16) {
                for (g, slot) in acc.iter_mut().enumerate() {
                    let at = idx + 4 * g;
                    *slot = vfmaq_f32(
                        *slot,
                        vld1q_f32(q.as_ptr().add(at)),
                        vld1q_f32(row.as_ptr().add(at)),
                    );
                }
            }
            sum_lanes(acc)
        };
    }
}

/// `out += alpha * rows[r]` for each term in order. Every element receives the same fused
/// multiply-adds in the same order as with one row at a time; 32 columns stay in registers.
pub fn axpy_f32_tile(terms: &[(usize, f32)], rows: &[f32], out: &mut [f32]) {
    let width = out.len();
    assert!(width % 16 == 0, "axpy_f32_tile width");
    assert!(terms.iter().all(|&(r, _)| (r + 1) * width <= rows.len()));
    let mut col = 0_usize;
    while col < width {
        // SAFETY: NEON is baseline on aarch64; `col + 4 * REGS <= width` in each branch and the
        // assertion above bounds every row index.
        unsafe {
            if col + 32 <= width {
                axpy_columns::<8>(terms, rows.as_ptr().add(col), width, &mut out[col..]);
                col += 32;
            } else {
                axpy_columns::<4>(terms, rows.as_ptr().add(col), width, &mut out[col..]);
                col += 16;
            }
        }
    }
}

/// Columns `0..4 * REGS` of [`axpy_f32_tile`].
///
/// # Safety
/// `rows + r * width` must have `4 * REGS` readable floats for each `r` in `terms`, and `out`
/// must hold at least `4 * REGS` floats.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn axpy_columns<const REGS: usize>(
    terms: &[(usize, f32)],
    rows: *const f32,
    width: usize,
    out: &mut [f32],
) {
    debug_assert!(out.len() >= 4 * REGS);
    // SAFETY: guaranteed by the caller.
    unsafe {
        let mut acc: [float32x4_t; REGS] =
            std::array::from_fn(|g| vld1q_f32(out.as_ptr().add(4 * g)));
        for &(r, alpha) in terms {
            let va = vdupq_n_f32(alpha);
            let row = rows.add(r * width);
            for (g, slot) in acc.iter_mut().enumerate() {
                *slot = vfmaq_f32(*slot, va, vld1q_f32(row.add(4 * g)));
            }
        }
        for (g, v) in acc.into_iter().enumerate() {
            vst1q_f32(out.as_mut_ptr().add(4 * g), v);
        }
    }
}

/// Computes `sum_i q[i] * unpack_i4(k_packed, i)` using ARM64 NEON.
///
/// # Safety
/// Caller must ensure `k_packed.len() == q.len().div_ceil(2)` and NEON availability on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_f32_i4_packed_neon_unchecked(q: &[f32], k_packed: &[u8]) -> f32 {
    debug_assert_eq!(k_packed.len(), q.len().div_ceil(2));
    let len = q.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mask_0f = vdup_n_u8(0x0F);
    let bias_8 = vdupq_n_s16(8);
    let mut idx = 0_usize;
    let q_ptr = q.as_ptr();
    let k_ptr = k_packed.as_ptr();

    while idx + 16 <= len {
        // SAFETY: `idx` is even and `idx + 16 <= len`, so `idx / 2 + 8 <= k_packed.len()` and `q` has 16 elements.
        unsafe {
            let bytes = vld1_u8(k_ptr.add(idx / 2));
            let lo = vand_u8(bytes, mask_0f);
            let hi = vshr_n_u8::<4>(bytes);
            let (vk0, vk1) = unpack_u8x8_biased_i4(vzip1_u8(lo, hi), bias_8);
            let (vk2, vk3) = unpack_u8x8_biased_i4(vzip2_u8(lo, hi), bias_8);
            acc0 = vfmaq_f32(acc0, vld1q_f32(q_ptr.add(idx)), vk0);
            acc1 = vfmaq_f32(acc1, vld1q_f32(q_ptr.add(idx + 4)), vk1);
            acc2 = vfmaq_f32(acc2, vld1q_f32(q_ptr.add(idx + 8)), vk2);
            acc3 = vfmaq_f32(acc3, vld1q_f32(q_ptr.add(idx + 12)), vk3);
        }
        idx += 16;
    }

    while idx + 8 <= len {
        let mut buf = [0_u8; 8];
        // SAFETY: `idx` is even and `idx + 8 <= len`, so `idx / 2 + 4 <= k_packed.len()` and `q` has 8 elements.
        unsafe {
            std::ptr::copy_nonoverlapping(k_ptr.add(idx / 2), buf.as_mut_ptr(), 4);
            let bytes = vld1_u8(buf.as_ptr());
            let lo = vand_u8(bytes, mask_0f);
            let hi = vshr_n_u8::<4>(bytes);
            let (vk0, vk1) = unpack_u8x8_biased_i4(vzip1_u8(lo, hi), bias_8);
            acc0 = vfmaq_f32(acc0, vld1q_f32(q_ptr.add(idx)), vk0);
            acc1 = vfmaq_f32(acc1, vld1q_f32(q_ptr.add(idx + 4)), vk1);
        }
        idx += 8;
    }

    let combined = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    let mut sum = vaddvq_f32(combined);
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

/// Updates `out[i] += alpha * unpack_i4(v_packed, i)` using ARM64 NEON.
///
/// # Safety
/// Caller must ensure `v_packed.len() == out.len().div_ceil(2)` and NEON availability on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn axpy_f32_i4_packed_neon_unchecked(alpha: f32, v_packed: &[u8], out: &mut [f32]) {
    debug_assert_eq!(v_packed.len(), out.len().div_ceil(2));
    let len = out.len();
    let va = vdupq_n_f32(alpha);
    let mask_0f = vdup_n_u8(0x0F);
    let bias_8 = vdupq_n_s16(8);
    let mut idx = 0_usize;
    let v_ptr = v_packed.as_ptr();
    let out_ptr = out.as_mut_ptr();

    while idx + 16 <= len {
        // SAFETY: `idx` is even and `idx + 16 <= len`, so `idx / 2 + 8 <= v_packed.len()` and `out` has 16 elements.
        unsafe {
            let bytes = vld1_u8(v_ptr.add(idx / 2));
            let lo = vand_u8(bytes, mask_0f);
            let hi = vshr_n_u8::<4>(bytes);
            let (vv0, vv1) = unpack_u8x8_biased_i4(vzip1_u8(lo, hi), bias_8);
            let (vv2, vv3) = unpack_u8x8_biased_i4(vzip2_u8(lo, hi), bias_8);
            let vy0 = vld1q_f32(out_ptr.add(idx));
            let vy1 = vld1q_f32(out_ptr.add(idx + 4));
            let vy2 = vld1q_f32(out_ptr.add(idx + 8));
            let vy3 = vld1q_f32(out_ptr.add(idx + 12));
            vst1q_f32(out_ptr.add(idx), vfmaq_f32(vy0, va, vv0));
            vst1q_f32(out_ptr.add(idx + 4), vfmaq_f32(vy1, va, vv1));
            vst1q_f32(out_ptr.add(idx + 8), vfmaq_f32(vy2, va, vv2));
            vst1q_f32(out_ptr.add(idx + 12), vfmaq_f32(vy3, va, vv3));
        }
        idx += 16;
    }

    while idx + 8 <= len {
        let mut buf = [0_u8; 8];
        // SAFETY: `idx` is even and `idx + 8 <= len`, so `idx / 2 + 4 <= v_packed.len()` and `out` has 8 elements.
        unsafe {
            std::ptr::copy_nonoverlapping(v_ptr.add(idx / 2), buf.as_mut_ptr(), 4);
            let bytes = vld1_u8(buf.as_ptr());
            let lo = vand_u8(bytes, mask_0f);
            let hi = vshr_n_u8::<4>(bytes);
            let (vv0, vv1) = unpack_u8x8_biased_i4(vzip1_u8(lo, hi), bias_8);
            let vy0 = vld1q_f32(out_ptr.add(idx));
            let vy1 = vld1q_f32(out_ptr.add(idx + 4));
            vst1q_f32(out_ptr.add(idx), vfmaq_f32(vy0, va, vv0));
            vst1q_f32(out_ptr.add(idx + 4), vfmaq_f32(vy1, va, vv1));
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

/// NEON dot product of `q` with `k[i] as f32` (equal lengths).
pub fn dot_f32_i8(q: &[f32], k: &[i8]) -> f32 {
    // SAFETY: `dot_decoded` passes pointers with 8 readable elements.
    dot_decoded(q, k, |p| unsafe { load_i8x8_as_f32x4x2(p) }, f32::from)
}

/// NEON `out[i] += alpha * v[i]` with `v` decoded as in [`dot_f32_i8`] (equal lengths).
pub fn axpy_f32_i8(alpha: f32, v: &[i8], out: &mut [f32]) {
    // SAFETY: `axpy_decoded` passes pointers with 8 readable elements.
    axpy_decoded(
        alpha,
        v,
        out,
        |p| unsafe { load_i8x8_as_f32x4x2(p) },
        f32::from,
    );
}

/// NEON dot product of `q` with `f16::from_bits(k[i])` (equal lengths).
pub fn dot_f32_f16(q: &[f32], k: &[u16]) -> f32 {
    // SAFETY: `dot_decoded` passes pointers with 8 readable elements.
    dot_decoded(
        q,
        k,
        |p| unsafe { load_f16x8_as_f32x4x2(p) },
        |b| half::f16::from_bits(b).to_f32(),
    )
}

/// NEON `out[i] += alpha * v[i]` with `v` decoded as in [`dot_f32_f16`] (equal lengths).
pub fn axpy_f32_f16(alpha: f32, v: &[u16], out: &mut [f32]) {
    // SAFETY: `axpy_decoded` passes pointers with 8 readable elements.
    axpy_decoded(
        alpha,
        v,
        out,
        |p| unsafe { load_f16x8_as_f32x4x2(p) },
        |b| half::f16::from_bits(b).to_f32(),
    );
}

/// NEON dot product of `q` with `bf16::from_bits(k[i])` (equal lengths).
pub fn dot_f32_bf16(q: &[f32], k: &[u16]) -> f32 {
    // SAFETY: `dot_decoded` passes pointers with 8 readable elements.
    dot_decoded(
        q,
        k,
        |p| unsafe { load_bf16x8_as_f32x4x2(p) },
        |b| half::bf16::from_bits(b).to_f32(),
    )
}

/// NEON `out[i] += alpha * v[i]` with `v` decoded as in [`dot_f32_bf16`] (equal lengths).
pub fn axpy_f32_bf16(alpha: f32, v: &[u16], out: &mut [f32]) {
    // SAFETY: `axpy_decoded` passes pointers with 8 readable elements.
    axpy_decoded(
        alpha,
        v,
        out,
        |p| unsafe { load_bf16x8_as_f32x4x2(p) },
        |b| half::bf16::from_bits(b).to_f32(),
    );
}

/// Safe NEON `f32 . packed-i4` dot product (`k_packed.len() == q.len().div_ceil(2)`).
pub fn dot_f32_i4_packed(q: &[f32], k_packed: &[u8]) -> f32 {
    assert_eq!(
        k_packed.len(),
        q.len().div_ceil(2),
        "dot_f32_i4_packed length mismatch"
    );
    // SAFETY: aarch64 mandates NEON baseline; packed length asserted above.
    unsafe { dot_f32_i4_packed_neon_unchecked(q, k_packed) }
}

/// Safe NEON `out[i] += alpha * unpack_i4(v_packed, i)` (`v_packed.len() == out.len().div_ceil(2)`).
pub fn axpy_f32_i4_packed(alpha: f32, v_packed: &[u8], out: &mut [f32]) {
    assert_eq!(
        v_packed.len(),
        out.len().div_ceil(2),
        "axpy_f32_i4_packed length mismatch"
    );
    // SAFETY: aarch64 mandates NEON baseline; packed length asserted above.
    unsafe { axpy_f32_i4_packed_neon_unchecked(alpha, v_packed, out) }
}
