//! One side (Keys or Values) of a per-token KV store.

use half::{bf16, f16};
use mnemosyne_cpu::{
    KernelTier, axpy_f32_bf16_with_tier, axpy_f32_f16_with_tier, axpy_f32_i4_packed_with_tier,
    axpy_f32_i8_with_tier, axpy_f32_with_tier, dot_f32_bf16_with_tier, dot_f32_f16_with_tier,
    dot_f32_i4_packed_with_tier, dot_f32_i8_with_tier, dot_f32_with_tier,
};

use super::codec::{
    dequantize_symmetric_i4_packed, dequantize_symmetric_i8, quantize_symmetric_i4_packed,
    quantize_symmetric_i8,
};

/// Vectors of `head_dim` elements stored one after the other in a single encoding.
///
/// Vector `idx` is `token * n_kv_heads + kv_head`. Keys and Values are two independent payloads,
/// so a mixed precision such as `Int8KInt4V` is only a different pair.
#[derive(Debug, Clone)]
pub(super) enum Payload {
    F32(Vec<f32>),
    F16(Vec<u16>),
    Bf16(Vec<u16>),
    /// Symmetric 8-bit integers with one scale per vector.
    Int8 {
        q: Vec<i8>,
        scale: Vec<f32>,
    },
    /// Symmetric 4-bit integers, two per byte, with one scale per vector.
    Int4 {
        q: Vec<u8>,
        scale: Vec<f32>,
    },
}

/// Vector `idx` of a buffer that stores `len` units per vector.
fn vector<T>(data: &[T], idx: usize, len: usize) -> &[T] {
    &data[idx * len..(idx + 1) * len]
}

impl Payload {
    pub(super) const fn int8() -> Self {
        Self::Int8 {
            q: Vec::new(),
            scale: Vec::new(),
        }
    }

    pub(super) const fn int4() -> Self {
        Self::Int4 {
            q: Vec::new(),
            scale: Vec::new(),
        }
    }

    /// Bytes per vector of `hd` elements, including its scale.
    pub(super) const fn bytes_per_vector(&self, hd: usize) -> usize {
        match self {
            Self::F32(_) => hd * size_of::<f32>(),
            Self::F16(_) | Self::Bf16(_) => hd * size_of::<u16>(),
            Self::Int8 { .. } => hd + size_of::<f32>(),
            Self::Int4 { .. } => hd.div_ceil(2) + size_of::<f32>(),
        }
    }

    /// Bytes of the stored elements, without scales.
    pub(super) fn element_bytes(&self) -> usize {
        match self {
            Self::F32(x) => x.len() * size_of::<f32>(),
            Self::F16(x) | Self::Bf16(x) => x.len() * size_of::<u16>(),
            Self::Int8 { q, .. } => q.len(),
            Self::Int4 { q, .. } => q.len(),
        }
    }

    /// Per-vector scales of the integer encodings.
    pub(super) fn scales(&self) -> Option<&[f32]> {
        match self {
            Self::Int8 { scale, .. } | Self::Int4 { scale, .. } => Some(scale),
            Self::F32(_) | Self::F16(_) | Self::Bf16(_) => None,
        }
    }

    /// Removes all vectors and keeps the allocations.
    pub(super) fn clear(&mut self) {
        match self {
            Self::F32(x) => x.clear(),
            Self::F16(x) | Self::Bf16(x) => x.clear(),
            Self::Int8 { q, scale } => {
                q.clear();
                scale.clear();
            }
            Self::Int4 { q, scale } => {
                q.clear();
                scale.clear();
            }
        }
    }

    /// Reserves room for `n` more vectors of `hd` elements.
    pub(super) fn reserve(&mut self, n: usize, hd: usize) {
        match self {
            Self::F32(x) => x.reserve(n * hd),
            Self::F16(x) | Self::Bf16(x) => x.reserve(n * hd),
            Self::Int8 { q, scale } => {
                q.reserve(n * hd);
                scale.reserve(n);
            }
            Self::Int4 { q, scale } => {
                q.reserve(n * hd.div_ceil(2));
                scale.reserve(n);
            }
        }
    }

    /// Encodes one vector and appends it.
    pub(super) fn push(&mut self, x: &[f32]) {
        match self {
            Self::F32(data) => data.extend_from_slice(x),
            Self::F16(data) => data.extend(x.iter().map(|&v| f16::from_f32(v).to_bits())),
            Self::Bf16(data) => data.extend(x.iter().map(|&v| bf16::from_f32(v).to_bits())),
            Self::Int8 { q, scale } => {
                let start = q.len();
                q.resize(start + x.len(), 0);
                scale.push(quantize_symmetric_i8(x, &mut q[start..]));
            }
            Self::Int4 { q, scale } => {
                let start = q.len();
                q.resize(start + x.len().div_ceil(2), 0);
                scale.push(quantize_symmetric_i4_packed(x, &mut q[start..]));
            }
        }
    }

    /// Decodes vector `idx` into `out`.
    pub(super) fn decode(&self, idx: usize, out: &mut [f32]) {
        let hd = out.len();
        match self {
            Self::F32(x) => out.copy_from_slice(vector(x, idx, hd)),
            Self::F16(x) => {
                for (dst, &b) in out.iter_mut().zip(vector(x, idx, hd)) {
                    *dst = f16::from_bits(b).to_f32();
                }
            }
            Self::Bf16(x) => {
                for (dst, &b) in out.iter_mut().zip(vector(x, idx, hd)) {
                    *dst = bf16::from_bits(b).to_f32();
                }
            }
            Self::Int8 { q, scale } => {
                dequantize_symmetric_i8(vector(q, idx, hd), scale[idx], out);
            }
            Self::Int4 { q, scale } => {
                dequantize_symmetric_i4_packed(vector(q, idx, hd.div_ceil(2)), scale[idx], out);
            }
        }
    }

    /// Dot product of `query` with vector `idx`.
    pub(super) fn dot(&self, idx: usize, query: &[f32], tier: KernelTier) -> f32 {
        let hd = query.len();
        match self {
            Self::F32(x) => dot_f32_with_tier(query, vector(x, idx, hd), tier),
            Self::F16(x) => dot_f32_f16_with_tier(query, vector(x, idx, hd), tier),
            Self::Bf16(x) => dot_f32_bf16_with_tier(query, vector(x, idx, hd), tier),
            Self::Int8 { q, scale } => {
                dot_f32_i8_with_tier(query, vector(q, idx, hd), tier) * scale[idx]
            }
            Self::Int4 { q, scale } => {
                dot_f32_i4_packed_with_tier(query, vector(q, idx, hd.div_ceil(2)), tier)
                    * scale[idx]
            }
        }
    }

    /// Adds `weight * vector[idx]` to `out`.
    pub(super) fn axpy(&self, idx: usize, weight: f32, out: &mut [f32], tier: KernelTier) {
        self.axpy_unscaled(idx, self.scaled(idx, weight), out, tier);
    }

    /// Multiplies `x` by the scale of vector `idx`, if the encoding has scales.
    pub(super) fn scaled(&self, idx: usize, x: f32) -> f32 {
        self.scales().map_or(x, |scale| x * scale[idx])
    }

    /// Whether whole tiles may be decoded with [`Self::decode_tile_unscaled`]. `F32` rows are
    /// read in place instead.
    pub(super) const fn has_tile_decoder(&self) -> bool {
        !matches!(self, Self::F32(_))
    }

    /// Decodes the vectors `indices` into consecutive rows of `hd` floats, without their scales
    /// (see [`Self::scaled`]).
    pub(super) fn decode_tile_unscaled(
        &self,
        indices: impl Iterator<Item = usize>,
        hd: usize,
        out: &mut [f32],
        tier: KernelTier,
    ) {
        // Adding `1.0 * x` to zero decodes `x` exactly with the kernels used elsewhere.
        out.fill(0.0);
        for (idx, row) in indices.zip(out.chunks_exact_mut(hd)) {
            self.axpy_unscaled(idx, 1.0, row, tier);
        }
    }

    fn axpy_unscaled(&self, idx: usize, alpha: f32, out: &mut [f32], tier: KernelTier) {
        let hd = out.len();
        match self {
            Self::F32(x) => axpy_f32_with_tier(alpha, vector(x, idx, hd), out, tier),
            Self::F16(x) => axpy_f32_f16_with_tier(alpha, vector(x, idx, hd), out, tier),
            Self::Bf16(x) => axpy_f32_bf16_with_tier(alpha, vector(x, idx, hd), out, tier),
            Self::Int8 { q, .. } => axpy_f32_i8_with_tier(alpha, vector(q, idx, hd), out, tier),
            Self::Int4 { q, .. } => {
                axpy_f32_i4_packed_with_tier(alpha, vector(q, idx, hd.div_ceil(2)), out, tier);
            }
        }
    }
}
