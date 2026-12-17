//! Portable 100% safe scalar reference quantization, dequantization, and dot kernels.

use half::{bf16, f16};

/// GGML block length in elements (`32` elements per block for `Q8_0` and `Q4_0`).
pub const QK8_0: usize = 32;
/// `Q8_0` block byte width: `2` (`f16` scale) + `32` (`i8` quants) = `34` bytes.
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// `Q4_0` block length in elements (`32` elements per block).
pub const QK4_0: usize = 32;
/// `Q4_0` block byte width: `2` (`f16` scale) + `16` (packed 4-bit nibbles) = `18` bytes.
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// `Q4_1` block length in elements (`32` elements per block).
pub const QK4_1: usize = 32;
/// `Q4_1` block byte width: `2` (`f16` scale `d`) + `2` (`f16` min `m`) + `16` (packed 4-bit nibbles) = `20` bytes.
pub const Q4_1_BLOCK_BYTES: usize = 20;

/// GGML K-quant super-block length in elements (`256` elements per super-block).
pub const QK_K: usize = 256;
/// `Q6_K` super-block byte width: `ql[128] + qh[64] + scales[16] + d(f16)` = `210` bytes.
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// Quantizes `src` (`src.len() % 32 == 0`) into GGML `Q8_0` blocks in `dst`.
#[allow(clippy::cast_possible_truncation)]
pub fn quantize_row_q8_0(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % QK8_0, 0);
    let n_blocks = src.len() / QK8_0;
    debug_assert_eq!(dst.len(), n_blocks * Q8_0_BLOCK_BYTES);

    for (blk_idx, src_blk) in src.chunks_exact(QK8_0).enumerate() {
        let mut amax = 0.0_f32;
        for &v in src_blk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0_f32;
        let d_f16 = f16::from_f32(d);
        let d_eff = d_f16.to_f32();
        let inv_d = if d_eff == 0.0 { 0.0 } else { 1.0_f32 / d_eff };

        let out_blk = &mut dst[blk_idx * Q8_0_BLOCK_BYTES..(blk_idx + 1) * Q8_0_BLOCK_BYTES];
        out_blk[0..2].copy_from_slice(&d_f16.to_le_bytes());
        for (i, &v) in src_blk.iter().enumerate() {
            let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
            out_blk[2 + i] = q.to_le_bytes()[0];
        }
    }
}

/// Dequantizes GGML `Q8_0` blocks `src` into `dst` (`f32`).
pub fn dequantize_row_q8_0(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(dst.len() % QK8_0, 0);
    let n_blocks = dst.len() / QK8_0;
    debug_assert_eq!(src.len(), n_blocks * Q8_0_BLOCK_BYTES);

    for (blk_idx, out_blk) in dst.chunks_exact_mut(QK8_0).enumerate() {
        let in_blk = &src[blk_idx * Q8_0_BLOCK_BYTES..(blk_idx + 1) * Q8_0_BLOCK_BYTES];
        let d = f16::from_le_bytes([in_blk[0], in_blk[1]]).to_f32();
        for i in 0..QK8_0 {
            let q = i8::from_le_bytes([in_blk[2 + i]]);
            out_blk[i] = f32::from(q) * d;
        }
    }
}

/// Quantizes `src` (`src.len() % 32 == 0`) into GGML `Q4_0` blocks in `dst`.
///
/// GGML `Q4_0` packs element `j` (`0..16`) in the low nibble and element
/// `j + 16` (`16..32`) in the high nibble, each stored unsigned `0..=15`
/// representing `(q - 8) * d`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn quantize_row_q4_0(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % QK4_0, 0);
    let n_blocks = src.len() / QK4_0;
    debug_assert_eq!(dst.len(), n_blocks * Q4_0_BLOCK_BYTES);

    for (blk_idx, src_blk) in src.chunks_exact(QK4_0).enumerate() {
        let mut amax = 0.0_f32;
        let mut max_val = 0.0_f32;
        for &v in src_blk {
            if v.abs() > amax {
                amax = v.abs();
                max_val = v;
            }
        }
        let d = max_val / -8.0_f32;
        let d_f16 = f16::from_f32(d);
        let d_eff = d_f16.to_f32();
        let inv_d = if d_eff == 0.0 { 0.0 } else { 1.0_f32 / d_eff };

        let out_blk = &mut dst[blk_idx * Q4_0_BLOCK_BYTES..(blk_idx + 1) * Q4_0_BLOCK_BYTES];
        out_blk[0..2].copy_from_slice(&d_f16.to_le_bytes());
        for j in 0..16 {
            let v0 = src_blk[j] * inv_d;
            let v1 = src_blk[j + 16] * inv_d;
            let q0 = ((v0 + 8.5).floor() as i32).clamp(0, 15) as u8;
            let q1 = ((v1 + 8.5).floor() as i32).clamp(0, 15) as u8;
            out_blk[2 + j] = q0 | (q1 << 4);
        }
    }
}

/// Dequantizes GGML `Q4_0` blocks `src` into `dst` (`f32`).
pub fn dequantize_row_q4_0(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(dst.len() % QK4_0, 0);
    let n_blocks = dst.len() / QK4_0;
    debug_assert_eq!(src.len(), n_blocks * Q4_0_BLOCK_BYTES);

    for (blk_idx, out_blk) in dst.chunks_exact_mut(QK4_0).enumerate() {
        let in_blk = &src[blk_idx * Q4_0_BLOCK_BYTES..(blk_idx + 1) * Q4_0_BLOCK_BYTES];
        let d = f16::from_le_bytes([in_blk[0], in_blk[1]]).to_f32();
        for j in 0..16 {
            let byte = in_blk[2 + j];
            let q0 = i8::try_from(byte & 0x0F).unwrap_or(0) - 8;
            let q1 = i8::try_from(byte >> 4).unwrap_or(0) - 8;
            out_blk[j] = f32::from(q0) * d;
            out_blk[j + 16] = f32::from(q1) * d;
        }
    }
}

/// Quantizes `src` (`src.len() % 32 == 0`) into GGML `Q4_1` blocks in `dst`.
///
/// Each 20-byte block stores `[d: f16, m: f16, qs: [u8; 16]]` representing
/// `x[j] = d * (qs[j] & 0x0F) + m` for `j in 0..16` and `x[j+16] = d * (qs[j] >> 4) + m`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn quantize_row_q4_1(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % QK4_1, 0);
    let n_blocks = src.len() / QK4_1;
    debug_assert_eq!(dst.len(), n_blocks * Q4_1_BLOCK_BYTES);

    for (blk_idx, src_blk) in src.chunks_exact(QK4_1).enumerate() {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in src_blk {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let d = (max_v - min_v) / 15.0_f32;
        let d_f16 = f16::from_f32(d);
        let m_f16 = f16::from_f32(min_v);
        let d_eff = d_f16.to_f32();
        let m_eff = m_f16.to_f32();
        let inv_d = if d_eff == 0.0 { 0.0 } else { 1.0_f32 / d_eff };

        let out_blk = &mut dst[blk_idx * Q4_1_BLOCK_BYTES..(blk_idx + 1) * Q4_1_BLOCK_BYTES];
        out_blk[0..2].copy_from_slice(&d_f16.to_le_bytes());
        out_blk[2..4].copy_from_slice(&m_f16.to_le_bytes());
        for j in 0..16 {
            let q0 = (((src_blk[j] - m_eff) * inv_d + 0.5).floor() as i32).clamp(0, 15) as u8;
            let q1 = (((src_blk[j + 16] - m_eff) * inv_d + 0.5).floor() as i32).clamp(0, 15) as u8;
            out_blk[4 + j] = q0 | (q1 << 4);
        }
    }
}

/// Dequantizes GGML `Q4_1` blocks `src` into `dst` (`f32`).
pub fn dequantize_row_q4_1(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(dst.len() % QK4_1, 0);
    let n_blocks = dst.len() / QK4_1;
    debug_assert_eq!(src.len(), n_blocks * Q4_1_BLOCK_BYTES);

    for (blk_idx, out_blk) in dst.chunks_exact_mut(QK4_1).enumerate() {
        let in_blk = &src[blk_idx * Q4_1_BLOCK_BYTES..(blk_idx + 1) * Q4_1_BLOCK_BYTES];
        let d = f16::from_le_bytes([in_blk[0], in_blk[1]]).to_f32();
        let m = f16::from_le_bytes([in_blk[2], in_blk[3]]).to_f32();
        for j in 0..16 {
            let byte = in_blk[4 + j];
            let q0 = f32::from(byte & 0x0F);
            let q1 = f32::from(byte >> 4);
            out_blk[j] = q0 * d + m;
            out_blk[j + 16] = q1 * d + m;
        }
    }
}

/// Computes the scalar dot product between `Q4_1` blocks (`w_blocks`) and `f32` vector `x`.
pub fn dot_q4_1_f32(w_blocks: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % QK4_1, 0);
    let n_blocks = x.len() / QK4_1;
    debug_assert_eq!(w_blocks.len(), n_blocks * Q4_1_BLOCK_BYTES);

    let mut total = 0.0_f32;
    for (blk_idx, x_blk) in x.chunks_exact(QK4_1).enumerate() {
        let blk = &w_blocks[blk_idx * Q4_1_BLOCK_BYTES..(blk_idx + 1) * Q4_1_BLOCK_BYTES];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let m = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let mut qsum = 0.0_f32;
        let mut xsum = 0.0_f32;
        for j in 0..16 {
            let byte = blk[4 + j];
            let q0 = f32::from(byte & 0x0F);
            let q1 = f32::from(byte >> 4);
            let x0 = x_blk[j];
            let x1 = x_blk[j + 16];
            qsum += q0 * x0 + q1 * x1;
            xsum += x0 + x1;
        }
        total += qsum * d + xsum * m;
    }
    total
}

/// Computes the scalar dot product between `F16` bits (`w_bits`) and `f32` vector `x`.
pub fn dot_f16_f32(w_bits: &[u16], x: &[f32]) -> f32 {
    debug_assert_eq!(w_bits.len(), x.len());
    let mut sum = 0.0_f32;
    for (&wb, &xv) in w_bits.iter().zip(x) {
        sum += f16::from_bits(wb).to_f32() * xv;
    }
    sum
}

/// Computes the scalar dot product between `BF16` bits (`w_bits`) and `f32` vector `x`.
pub fn dot_bf16_f32(w_bits: &[u16], x: &[f32]) -> f32 {
    debug_assert_eq!(w_bits.len(), x.len());
    let mut sum = 0.0_f32;
    for (&wb, &xv) in w_bits.iter().zip(x) {
        sum += bf16::from_bits(wb).to_f32() * xv;
    }
    sum
}

/// Computes the scalar dot product between `Q8_0` blocks (`w_blocks`) and `f32` vector `x`.
pub fn dot_q8_0_f32(w_blocks: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % QK8_0, 0);
    let n_blocks = x.len() / QK8_0;
    debug_assert_eq!(w_blocks.len(), n_blocks * Q8_0_BLOCK_BYTES);

    let mut total = 0.0_f32;
    for (blk_idx, x_blk) in x.chunks_exact(QK8_0).enumerate() {
        let blk = &w_blocks[blk_idx * Q8_0_BLOCK_BYTES..(blk_idx + 1) * Q8_0_BLOCK_BYTES];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let mut block_sum = 0.0_f32;
        for (i, &xv) in x_blk.iter().enumerate() {
            let q = i8::from_le_bytes([blk[2 + i]]);
            block_sum += f32::from(q) * xv;
        }
        total += block_sum * d;
    }
    total
}

/// Dequantizes GGML `Q6_K` super-blocks `src` into `dst` (`f32`).
///
/// Layout per 210-byte super-block (`QK_K = 256` weights):
/// `ql[0..128]` (low 4 bits), `qh[128..192]` (high 2 bits), `scales[192..208]` (`i8`), `d[208..210]` (`f16`).
#[allow(clippy::cast_precision_loss)]
pub fn dequantize_row_q6_k(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(dst.len() % QK_K, 0);
    let n_blocks = dst.len() / QK_K;
    debug_assert_eq!(src.len(), n_blocks * Q6_K_BLOCK_BYTES);

    for (blk_idx, out_blk) in dst.chunks_exact_mut(QK_K).enumerate() {
        let blk = &src[blk_idx * Q6_K_BLOCK_BYTES..(blk_idx + 1) * Q6_K_BLOCK_BYTES];
        let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
        for half_idx in 0..2 {
            let ql = &blk[half_idx * 64..(half_idx + 1) * 64];
            let qh = &blk[128 + half_idx * 32..128 + (half_idx + 1) * 32];
            let sc = &blk[192 + half_idx * 8..192 + (half_idx + 1) * 8];
            let out_h = &mut out_blk[half_idx * 128..(half_idx + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let s0 = f32::from(i8::from_le_bytes([sc[is]]));
                let s1 = f32::from(i8::from_le_bytes([sc[is + 2]]));
                let s2 = f32::from(i8::from_le_bytes([sc[is + 4]]));
                let s3 = f32::from(i8::from_le_bytes([sc[is + 6]]));

                let q1 = i32::from((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) - 32;
                let q2 = i32::from((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;

                out_h[l] = d * s0 * (q1 as f32);
                out_h[l + 32] = d * s1 * (q2 as f32);
                out_h[l + 64] = d * s2 * (q3 as f32);
                out_h[l + 96] = d * s3 * (q4 as f32);
            }
        }
    }
}

/// Quantizes `src` (`src.len() % 256 == 0`) into GGML `Q6_K` super-blocks in `dst`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn quantize_row_q6_k(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % QK_K, 0);
    let n_blocks = src.len() / QK_K;
    debug_assert_eq!(dst.len(), n_blocks * Q6_K_BLOCK_BYTES);

    let quant6 = |val: f32, inv_scale: f32| -> u8 {
        let q = (val * inv_scale).round() as i32;
        (q.clamp(-32, 31) + 32) as u8
    };

    for (blk_idx, src_blk) in src.chunks_exact(QK_K).enumerate() {
        let mut sub_scales = [0.0_f32; 16];
        let mut max_sub = 0.0_f32;
        for (sb, sc_slot) in sub_scales.iter_mut().enumerate() {
            let slice = &src_blk[sb * 16..(sb + 1) * 16];
            let amax = slice.iter().copied().fold(0.0_f32, |a, v| a.max(v.abs()));
            let s = amax / 31.0_f32;
            *sc_slot = s;
            max_sub = max_sub.max(s);
        }
        let d = max_sub / 127.0_f32;
        let d_f16 = f16::from_f32(d);
        let d_eff = d_f16.to_f32();
        let inv_d = if d_eff == 0.0 { 0.0 } else { 1.0_f32 / d_eff };

        let out_blk = &mut dst[blk_idx * Q6_K_BLOCK_BYTES..(blk_idx + 1) * Q6_K_BLOCK_BYTES];
        let mut sc_i8 = [0_i8; 16];
        for sb in 0..16 {
            let qs = (sub_scales[sb] * inv_d).round().clamp(-127.0, 127.0) as i8;
            sc_i8[sb] = qs;
            out_blk[192 + sb] = qs.to_le_bytes()[0];
        }
        out_blk[208..210].copy_from_slice(&d_f16.to_le_bytes());

        for half_idx in 0..2 {
            let src_h = &src_blk[half_idx * 128..(half_idx + 1) * 128];
            let scales_h = &sc_i8[half_idx * 8..(half_idx + 1) * 8];
            for l in 0..32 {
                let is = l / 16;
                let inv0 = if d_eff * f32::from(scales_h[is]) == 0.0 {
                    0.0
                } else {
                    1.0 / (d_eff * f32::from(scales_h[is]))
                };
                let inv1 = if d_eff * f32::from(scales_h[is + 2]) == 0.0 {
                    0.0
                } else {
                    1.0 / (d_eff * f32::from(scales_h[is + 2]))
                };
                let inv2 = if d_eff * f32::from(scales_h[is + 4]) == 0.0 {
                    0.0
                } else {
                    1.0 / (d_eff * f32::from(scales_h[is + 4]))
                };
                let inv3 = if d_eff * f32::from(scales_h[is + 6]) == 0.0 {
                    0.0
                } else {
                    1.0 / (d_eff * f32::from(scales_h[is + 6]))
                };

                let q1 = quant6(src_h[l], inv0);
                let q2 = quant6(src_h[l + 32], inv1);
                let q3 = quant6(src_h[l + 64], inv2);
                let q4 = quant6(src_h[l + 96], inv3);

                out_blk[half_idx * 64 + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                out_blk[half_idx * 64 + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                out_blk[128 + half_idx * 32 + l] = ((q1 >> 4) & 3)
                    | (((q2 >> 4) & 3) << 2)
                    | (((q3 >> 4) & 3) << 4)
                    | (((q4 >> 4) & 3) << 6);
            }
        }
    }
}

/// Computes the fused scalar dot product between `Q6_K` super-blocks (`w_blocks`) and `f32` `x`.
#[allow(clippy::cast_precision_loss)]
pub fn dot_q6_k_f32(w_blocks: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % QK_K, 0);
    let n_blocks = x.len() / QK_K;
    debug_assert_eq!(w_blocks.len(), n_blocks * Q6_K_BLOCK_BYTES);

    let mut total = 0.0_f32;
    for (blk_idx, x_blk) in x.chunks_exact(QK_K).enumerate() {
        let blk = &w_blocks[blk_idx * Q6_K_BLOCK_BYTES..(blk_idx + 1) * Q6_K_BLOCK_BYTES];
        let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
        let mut block_sum = 0.0_f32;
        for half_idx in 0..2 {
            let ql = &blk[half_idx * 64..(half_idx + 1) * 64];
            let qh = &blk[128 + half_idx * 32..128 + (half_idx + 1) * 32];
            let sc = &blk[192 + half_idx * 8..192 + (half_idx + 1) * 8];
            let x_h = &x_blk[half_idx * 128..(half_idx + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let s0 = f32::from(i8::from_le_bytes([sc[is]]));
                let s1 = f32::from(i8::from_le_bytes([sc[is + 2]]));
                let s2 = f32::from(i8::from_le_bytes([sc[is + 4]]));
                let s3 = f32::from(i8::from_le_bytes([sc[is + 6]]));

                let q1 = i32::from((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) - 32;
                let q2 = i32::from((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;

                block_sum += s0 * (q1 as f32) * x_h[l]
                    + s1 * (q2 as f32) * x_h[l + 32]
                    + s2 * (q3 as f32) * x_h[l + 64]
                    + s3 * (q4 as f32) * x_h[l + 96];
            }
        }
        total += block_sum * d;
    }
    total
}

/// Computes the scalar dot product between `Q4_0` blocks (`w_blocks`) and `f32` vector `x`.
pub fn dot_q4_0_f32(w_blocks: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % QK4_0, 0);
    let n_blocks = x.len() / QK4_0;
    debug_assert_eq!(w_blocks.len(), n_blocks * Q4_0_BLOCK_BYTES);

    let mut total = 0.0_f32;
    for (blk_idx, x_blk) in x.chunks_exact(QK4_0).enumerate() {
        let blk = &w_blocks[blk_idx * Q4_0_BLOCK_BYTES..(blk_idx + 1) * Q4_0_BLOCK_BYTES];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let mut block_sum = 0.0_f32;
        for j in 0..16 {
            let byte = blk[2 + j];
            let q0 = i8::try_from(byte & 0x0F).unwrap_or(0) - 8;
            let q1 = i8::try_from(byte >> 4).unwrap_or(0) - 8;
            block_sum += f32::from(q0) * x_blk[j] + f32::from(q1) * x_blk[j + 16];
        }
        total += block_sum * d;
    }
    total
}

/// Computes the scalar integer-quantized dot product `Q8_0 · Q8_0`.
pub fn dot_q8_0_q8_0(w_blocks: &[u8], x_blocks: &[u8]) -> f32 {
    debug_assert_eq!(w_blocks.len(), x_blocks.len());
    let n_blocks = w_blocks.len() / Q8_0_BLOCK_BYTES;
    let mut total = 0.0_f32;
    for blk_idx in 0..n_blocks {
        let wb = &w_blocks[blk_idx * Q8_0_BLOCK_BYTES..(blk_idx + 1) * Q8_0_BLOCK_BYTES];
        let xb = &x_blocks[blk_idx * Q8_0_BLOCK_BYTES..(blk_idx + 1) * Q8_0_BLOCK_BYTES];
        let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
        let dx = f16::from_le_bytes([xb[0], xb[1]]).to_f32();
        let mut acc = 0_i32;
        for i in 0..QK8_0 {
            let q0 = i32::from(i8::from_le_bytes([wb[2 + i]]));
            let q1 = i32::from(i8::from_le_bytes([xb[2 + i]]));
            acc += q0 * q1;
        }
        #[allow(clippy::cast_precision_loss)]
        {
            total += (acc as f32) * (dw * dx);
        }
    }
    total
}

/// Computes the scalar integer-quantized dot product `Q4_0 · Q8_0`.
pub fn dot_q4_0_q8_0(w_blocks: &[u8], x_blocks: &[u8]) -> f32 {
    let n_blocks = w_blocks.len() / Q4_0_BLOCK_BYTES;
    debug_assert_eq!(x_blocks.len(), n_blocks * Q8_0_BLOCK_BYTES);
    let mut total = 0.0_f32;
    for blk_idx in 0..n_blocks {
        let wb = &w_blocks[blk_idx * Q4_0_BLOCK_BYTES..(blk_idx + 1) * Q4_0_BLOCK_BYTES];
        let xb = &x_blocks[blk_idx * Q8_0_BLOCK_BYTES..(blk_idx + 1) * Q8_0_BLOCK_BYTES];
        let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
        let dx = f16::from_le_bytes([xb[0], xb[1]]).to_f32();
        let mut acc = 0_i32;
        for j in 0..16 {
            let byte = wb[2 + j];
            let q0 = i32::from(byte & 0x0F) - 8;
            let q1 = i32::from(byte >> 4) - 8;
            let x0 = i32::from(i8::from_le_bytes([xb[2 + j]]));
            let x1 = i32::from(i8::from_le_bytes([xb[2 + j + 16]]));
            acc += q0 * x0 + q1 * x1;
        }
        #[allow(clippy::cast_precision_loss)]
        {
            total += (acc as f32) * (dw * dx);
        }
    }
    total
}

/// Cache-line aligned (64 B) pre-quantized 8-bit activation block with precomputed
/// low-half (`[0..16)`) and high-half (`[16..32)`) integer element sums.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Q8ActBlock {
    /// Quantized signed 8-bit activations for 32 elements.
    pub qs: [i8; 32],
    /// Block scale (`amax / 127.0`).
    pub d: f32,
    /// Sum of `qs[0..16]`.
    pub sum_lo: i32,
    /// Sum of `qs[16..32]`.
    pub sum_hi: i32,
    /// Padding keeping each block aligned to one 64-byte cache line.
    _pad: [u32; 5],
}

/// Quantizes `src` (`src.len() % 32 == 0`) into 64-byte aligned [`Q8ActBlock`]s.
#[allow(clippy::cast_possible_truncation)]
pub fn quantize_row_q8_act(src: &[f32], dst: &mut [Q8ActBlock]) {
    debug_assert_eq!(src.len() % QK8_0, 0);
    let n_blocks = src.len() / QK8_0;
    debug_assert_eq!(dst.len(), n_blocks);

    for (blk_idx, src_blk) in src.chunks_exact(QK8_0).enumerate() {
        let mut amax = 0.0_f32;
        for &v in src_blk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0_f32;
        let inv_d = if d == 0.0 { 0.0 } else { 1.0_f32 / d };

        let out = &mut dst[blk_idx];
        out.d = d;
        let mut sum_lo = 0_i32;
        let mut sum_hi = 0_i32;
        for i in 0..16 {
            let q0 = (src_blk[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
            let q1 = (src_blk[i + 16] * inv_d).round().clamp(-127.0, 127.0) as i8;
            out.qs[i] = q0;
            out.qs[i + 16] = q1;
            sum_lo += i32::from(q0);
            sum_hi += i32::from(q1);
        }
        out.sum_lo = sum_lo;
        out.sum_hi = sum_hi;
    }
}

/// Computes the scalar dot product `Q8_0 · Q8ActBlock`.
#[allow(clippy::cast_precision_loss)]
pub fn dot_q8_0_q8_act(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> f32 {
    let n_blocks = x_blocks.len();
    debug_assert_eq!(w_blocks.len(), n_blocks * Q8_0_BLOCK_BYTES);
    let mut total = 0.0_f32;
    for (blk_idx, xb) in x_blocks.iter().enumerate() {
        let wb = &w_blocks[blk_idx * Q8_0_BLOCK_BYTES..(blk_idx + 1) * Q8_0_BLOCK_BYTES];
        let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
        let mut acc = 0_i32;
        for i in 0..QK8_0 {
            acc += i32::from(i8::from_le_bytes([wb[2 + i]])) * i32::from(xb.qs[i]);
        }
        total += (acc as f32) * (dw * xb.d);
    }
    total
}

/// Computes the scalar dot product `Q4_0 · Q8ActBlock`.
#[allow(clippy::cast_precision_loss)]
pub fn dot_q4_0_q8_act(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> f32 {
    let n_blocks = x_blocks.len();
    debug_assert_eq!(w_blocks.len(), n_blocks * Q4_0_BLOCK_BYTES);
    let mut total = 0.0_f32;
    for (blk_idx, xb) in x_blocks.iter().enumerate() {
        let wb = &w_blocks[blk_idx * Q4_0_BLOCK_BYTES..(blk_idx + 1) * Q4_0_BLOCK_BYTES];
        let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
        let mut acc = 0_i32;
        for j in 0..16 {
            let byte = wb[2 + j];
            let q0 = i32::from(byte & 0x0F);
            let q1 = i32::from(byte >> 4);
            acc += q0 * i32::from(xb.qs[j]) + q1 * i32::from(xb.qs[j + 16]);
        }
        acc -= 8 * (xb.sum_lo + xb.sum_hi);
        total += (acc as f32) * (dw * xb.d);
    }
    total
}

/// Computes the scalar dot product `Q4_1 · Q8ActBlock`.
#[allow(clippy::cast_precision_loss)]
pub fn dot_q4_1_q8_act(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> f32 {
    let n_blocks = x_blocks.len();
    debug_assert_eq!(w_blocks.len(), n_blocks * Q4_1_BLOCK_BYTES);
    let mut total = 0.0_f32;
    for (blk_idx, xb) in x_blocks.iter().enumerate() {
        let wb = &w_blocks[blk_idx * Q4_1_BLOCK_BYTES..(blk_idx + 1) * Q4_1_BLOCK_BYTES];
        let dw = f16::from_le_bytes([wb[0], wb[1]]).to_f32();
        let mw = f16::from_le_bytes([wb[2], wb[3]]).to_f32();
        let mut acc = 0_i32;
        for j in 0..16 {
            let byte = wb[4 + j];
            let q0 = i32::from(byte & 0x0F);
            let q1 = i32::from(byte >> 4);
            acc += q0 * i32::from(xb.qs[j]) + q1 * i32::from(xb.qs[j + 16]);
        }
        let xsum = (xb.sum_lo + xb.sum_hi) as f32;
        total += ((acc as f32) * dw + xsum * mw) * xb.d;
    }
    total
}

/// Computes the scalar integer-quantized dot product `Q6_K · Q8ActBlock`.
#[allow(clippy::cast_precision_loss)]
pub fn dot_q6_k_q8_act(w_blocks: &[u8], x_blocks: &[Q8ActBlock]) -> f32 {
    debug_assert_eq!(x_blocks.len() % (QK_K / QK8_0), 0);
    let n_super = x_blocks.len() / (QK_K / QK8_0);
    debug_assert_eq!(w_blocks.len(), n_super * Q6_K_BLOCK_BYTES);

    let mut total = 0.0_f32;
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
            let s0 = i32::from(i8::from_le_bytes([sc[0]]));
            let s1 = i32::from(i8::from_le_bytes([sc[1]]));
            let s2 = i32::from(i8::from_le_bytes([sc[2]]));
            let s3 = i32::from(i8::from_le_bytes([sc[3]]));
            let s4 = i32::from(i8::from_le_bytes([sc[4]]));
            let s5 = i32::from(i8::from_le_bytes([sc[5]]));
            let s6 = i32::from(i8::from_le_bytes([sc[6]]));
            let s7 = i32::from(i8::from_le_bytes([sc[7]]));

            for l in 0..16 {
                let q1 = i32::from((ql[l] & 0x0F) | ((qh[l] & 3) << 4));
                let q2 = i32::from((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4));
                let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4));
                let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4));
                acc[0] += s0 * q1 * i32::from(xb[0].qs[l]);
                acc[1] += s2 * q2 * i32::from(xb[1].qs[l]);
                acc[2] += s4 * q3 * i32::from(xb[2].qs[l]);
                acc[3] += s6 * q4 * i32::from(xb[3].qs[l]);
            }
            for l in 16..32 {
                let q1 = i32::from((ql[l] & 0x0F) | ((qh[l] & 3) << 4));
                let q2 = i32::from((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4));
                let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4));
                let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4));
                acc[0] += s1 * q1 * i32::from(xb[0].qs[l]);
                acc[1] += s3 * q2 * i32::from(xb[1].qs[l]);
                acc[2] += s5 * q3 * i32::from(xb[2].qs[l]);
                acc[3] += s7 * q4 * i32::from(xb[3].qs[l]);
            }
            acc[0] -= 32 * (s0 * xb[0].sum_lo + s1 * xb[0].sum_hi);
            acc[1] -= 32 * (s2 * xb[1].sum_lo + s3 * xb[1].sum_hi);
            acc[2] -= 32 * (s4 * xb[2].sum_lo + s5 * xb[2].sum_hi);
            acc[3] -= 32 * (s6 * xb[3].sum_lo + s7 * xb[3].sum_hi);

            super_sum += (acc[0] as f32) * xb[0].d
                + (acc[1] as f32) * xb[1].d
                + (acc[2] as f32) * xb[2].d
                + (acc[3] as f32) * xb[3].d;
        }
        total += super_sum * dw;
    }
    total
}
