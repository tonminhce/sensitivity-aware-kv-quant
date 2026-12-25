//! Scalar encoders and decoders for one KV vector.

use mnemosyne_cpu::{KernelTier, axpy_f32_i4_packed_with_tier};

/// Quantizes `src` to signed 8-bit integers and returns the scale.
pub(super) fn quantize_symmetric_i8(src: &[f32], dst: &mut [i8]) -> f32 {
    let max_abs = src.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
    let inv = 1.0_f32 / scale;
    for (out, &v) in dst.iter_mut().zip(src) {
        #[allow(clippy::cast_possible_truncation)]
        let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
        *out = q;
    }
    scale
}

/// Quantizes `src` to 4-bit integers, two per byte, and returns the scale.
pub(super) fn quantize_symmetric_i4_packed(src: &[f32], dst: &mut [u8]) -> f32 {
    let max_abs = src.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
    let inv = 1.0_f32 / scale;
    let pairs = src.len() / 2;
    for j in 0..pairs {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q0 = ((src[2 * j] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q1 = ((src[2 * j + 1] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
        dst[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
    }
    if src.len() % 2 == 1 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q0 = ((src[src.len() - 1] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
        dst[pairs] = (q0 & 0x0F) | 0x80;
    }
    scale
}

/// Quantizes `vals` to 2-bit integers, four per byte, and returns `(scale, zero_point)`.
pub(super) fn quantize_asym_2bit_slice(vals: &[f32], packed_dst: &mut [u8]) -> (f32, f32) {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &x in vals {
        min_v = min_v.min(x);
        max_v = max_v.max(x);
    }
    if !min_v.is_finite() || !max_v.is_finite() {
        packed_dst.fill(0);
        return (1.0, 0.0);
    }
    let range = max_v - min_v;
    let scale = if range <= 1e-12 { 1.0 } else { range / 3.0 };
    let inv = 1.0_f32 / scale;
    packed_dst.fill(0);
    for (idx, &v) in vals.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q = ((v - min_v) * inv).round().clamp(0.0, 3.0) as u8;
        let byte_idx = idx / 4;
        let shift = (idx % 4) * 2;
        packed_dst[byte_idx] |= (q & 0x03) << shift;
    }
    (scale, min_v)
}

/// Reads element `idx` of a 2-bit packed slice.
#[inline]
pub(super) fn unpack_2bit(packed: &[u8], idx: usize) -> f32 {
    let byte = packed[idx / 4];
    let shift = (idx % 4) * 2;
    f32::from((byte >> shift) & 0x03)
}

/// Inverse of [`quantize_symmetric_i8`].
pub(super) fn dequantize_symmetric_i8(q_slice: &[i8], scale: f32, out: &mut [f32]) {
    for (dst, &q) in out.iter_mut().zip(q_slice) {
        *dst = f32::from(q) * scale;
    }
}

/// Inverse of [`quantize_symmetric_i4_packed`].
pub(super) fn dequantize_symmetric_i4_packed(packed: &[u8], scale: f32, out: &mut [f32]) {
    let hd = out.len();
    let pairs = hd / 2;
    for (j, &byte) in packed[..pairs].iter().enumerate() {
        let q0 = f32::from(i8::try_from(i32::from(byte & 0x0F) - 8).unwrap_or(0));
        let q1 = f32::from(i8::try_from(i32::from(byte >> 4) - 8).unwrap_or(0));
        out[2 * j] = q0 * scale;
        out[2 * j + 1] = q1 * scale;
    }
    if hd % 2 == 1 {
        let q0 = f32::from(i8::try_from(i32::from(packed[pairs] & 0x0F) - 8).unwrap_or(0));
        out[hd - 1] = q0 * scale;
    }
}

/// Elements decoded at a time when a row of half-integer codes is read; a multiple of 16, so that
/// rows and tiles use the same SIMD lanes.
pub(super) const MID_CHUNK: usize = 64;

/// Scales tried by [`encode_mid`], as fractions of the one that covers the largest element.
const MID_CLIPS: [f32; 7] = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4];

/// Encodes `src` as codes `i + 1/2` with `-2^(bits-1) <= i < 2^(bits-1)`, eight codes in `bits`
/// bytes, and returns the scale. Among [`MID_CLIPS`] the scale with the smallest squared error
/// wins; the first one wins ties.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(super) fn encode_mid(src: &[f32], bits: usize, dst: &mut [u8]) -> f32 {
    let half = f32::from(1_u8 << (bits - 1));
    let max_abs = src.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
    let top = if max_abs == 0.0 { 1.0 } else { max_abs };
    let code = |x: f32, scale: f32| (x / scale).floor().clamp(-half, half - 1.0);
    let error = |scale: f32| -> f32 {
        src.iter()
            .map(|&x| ((code(x, scale) + 0.5) * scale - x).powi(2))
            .sum()
    };
    let mut best = (top / half, f32::INFINITY);
    for clip in MID_CLIPS {
        let scale = top * clip / half;
        let e = error(scale);
        if e < best.1 {
            best = (scale, e);
        }
    }
    let scale = best.0;
    for (group, bytes) in src.chunks(8).zip(dst.chunks_mut(bits)) {
        let word = group.iter().enumerate().fold(0_u64, |w, (j, &x)| {
            w | u64::from((code(x, scale) + half) as u8) << (j * bits)
        });
        let n = bytes.len();
        bytes.copy_from_slice(&word.to_le_bytes()[..n]);
    }
    scale
}

/// Writes the codes `i + 1/2` of [`encode_mid`] to `out`, without the scale.
#[allow(clippy::cast_possible_truncation)]
pub(super) fn decode_mid(packed: &[u8], bits: usize, out: &mut [f32]) {
    let offset = 0.5 - f32::from(1_u8 << (bits - 1));
    let mask = (1_u64 << bits) - 1;
    for (bytes, group) in packed.chunks(bits).zip(out.chunks_mut(8)) {
        let mut word = [0_u8; 8];
        word[..bytes.len()].copy_from_slice(bytes);
        let word = u64::from_le_bytes(word);
        for (j, x) in group.iter_mut().enumerate() {
            *x = f32::from((word >> (j * bits) & mask) as u8) + offset;
        }
    }
}

/// [`decode_mid`] with the same bits, faster for 4-bit codes: they have the nibble order of `Int4`,
/// and their value is the `Int4` value plus one half.
pub(super) fn decode_mid_with_tier(packed: &[u8], bits: usize, out: &mut [f32], tier: KernelTier) {
    if bits == 4 {
        out.fill(0.5);
        axpy_f32_i4_packed_with_tier(1.0, &packed[..out.len().div_ceil(2)], out, tier);
    } else {
        decode_mid(packed, bits, out);
    }
}
