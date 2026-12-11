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
