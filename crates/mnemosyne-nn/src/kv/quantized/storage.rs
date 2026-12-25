//! Storage behind [`super::QuantizedLayerKvCache`].

use mnemosyne_core::{MnemosyneError, Result};

use super::KvPrecision;
use super::kivi::KiviStorage;
use super::payload::Payload;

/// Byte accounting breakdown for [`super::QuantizedLayerKvCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuantizedKvBytes {
    /// Bytes used for primary quantized/low-precision KV payloads.
    pub payload_bytes: usize,
    /// Bytes used for quantization scales and zero-points.
    pub metadata_bytes: usize,
    /// Bytes used for high-precision `KIVI` residual tail buffers.
    pub residual_bytes: usize,
}

impl QuantizedKvBytes {
    /// Sum of payload, metadata, and residual bytes tracked in `MemoryLedger`.
    pub const fn total(self) -> usize {
        self.payload_bytes + self.metadata_bytes + self.residual_bytes
    }
}

/// Key and Value vectors of one layer.
#[derive(Debug, Clone)]
pub(super) enum QuantStorage {
    /// Every token is encoded on its own.
    PerToken {
        k: Payload,
        v: Payload,
    },
    Kivi(KiviStorage),
}

impl QuantStorage {
    pub(super) fn empty(precision: KvPrecision, kivi_residual_len: usize) -> Self {
        let (k, v) = match precision {
            KvPrecision::F32 => (Payload::F32(Vec::new()), Payload::F32(Vec::new())),
            KvPrecision::F16 => (Payload::F16(Vec::new()), Payload::F16(Vec::new())),
            KvPrecision::Bf16 => (Payload::Bf16(Vec::new()), Payload::Bf16(Vec::new())),
            KvPrecision::Int8 => (Payload::int8(), Payload::int8()),
            KvPrecision::Int8KInt4V => (Payload::int8(), Payload::int4()),
            KvPrecision::Int4KInt8V => (Payload::int4(), Payload::int8()),
            KvPrecision::Int4 => (Payload::int4(), Payload::int4()),
            KvPrecision::Mid { k, v } => (Payload::mid(k), Payload::mid(v)),
            KvPrecision::Kivi2Bit => return Self::Kivi(KiviStorage::new(kivi_residual_len)),
        };
        Self::PerToken { k, v }
    }

    /// Removes all tokens and keeps the allocations.
    pub(super) fn clear(&mut self) {
        match self {
            Self::PerToken { k, v } => {
                k.clear();
                v.clear();
            }
            Self::Kivi(kivi) => kivi.clear(),
        }
    }

    /// Reserves room for `n` more Key and Value vectors of `hd` elements.
    pub(super) fn reserve(&mut self, n: usize, hd: usize) {
        if let Self::PerToken { k, v } = self {
            k.reserve(n, hd);
            v.reserve(n, hd);
        }
    }

    /// Appends the Key and Value of the next KV head. [`Self::end_token`] must follow the last
    /// head of every token.
    pub(super) fn push_head(&mut self, k_new: &[f32], v_new: &[f32]) {
        match self {
            Self::PerToken { k, v } => {
                k.push(k_new);
                v.push(v_new);
            }
            Self::Kivi(kivi) => kivi.push_head(k_new, v_new),
        }
    }

    pub(super) fn end_token(&mut self, n_kv: usize, hd: usize) {
        if let Self::Kivi(kivi) = self {
            kivi.end_token(n_kv, hd);
        }
    }

    pub(super) fn decode_key(&self, tok: usize, kv_h: usize, n_kv: usize, out: &mut [f32]) {
        match self {
            Self::PerToken { k, .. } => k.decode(tok * n_kv + kv_h, out),
            Self::Kivi(kivi) => kivi.decode_key(tok, kv_h, n_kv, out),
        }
    }

    pub(super) fn decode_value(&self, tok: usize, kv_h: usize, n_kv: usize, out: &mut [f32]) {
        match self {
            Self::PerToken { v, .. } => v.decode(tok * n_kv + kv_h, out),
            Self::Kivi(kivi) => kivi.decode_value(tok, kv_h, n_kv, out),
        }
    }

    /// Key and Value payloads if both store a symmetric scale per token and head.
    ///
    /// `Kivi2Bit` stores per-channel Key scales and per-token Value scales. They are not
    /// comparable with the per-token ones, so it is excluded. The scale of a `Mid` payload is not
    /// the maximum of the vector, so it is excluded too.
    pub(super) fn scaled_payloads(&self) -> Option<(&Payload, &Payload)> {
        match self {
            Self::PerToken { k, v } if k.has_max_abs_scale() && v.has_max_abs_scale() => {
                Some((k, v))
            }
            Self::PerToken { .. } | Self::Kivi(_) => None,
        }
    }

    pub(super) fn byte_breakdown(&self) -> QuantizedKvBytes {
        match self {
            Self::PerToken { k, v } => {
                let scales = |side: &Payload| side.scales().map_or(0, <[f32]>::len);
                QuantizedKvBytes {
                    payload_bytes: k.element_bytes() + v.element_bytes(),
                    metadata_bytes: (scales(k) + scales(v)) * size_of::<f32>(),
                    residual_bytes: 0,
                }
            }
            Self::Kivi(kivi) => kivi.byte_breakdown(),
        }
    }

    /// Total bytes once the store holds `tokens` tokens.
    pub(super) fn projected_bytes(&self, tokens: usize, n_kv: usize, hd: usize) -> Result<usize> {
        match self {
            Self::PerToken { k, v } => tokens
                .checked_mul(n_kv * (k.bytes_per_vector(hd) + v.bytes_per_vector(hd)))
                .ok_or(MnemosyneError::SizeOverflow {
                    context: "projected KV storage bytes",
                }),
            Self::Kivi(kivi) => kivi.projected_bytes(tokens, n_kv, hd),
        }
    }
}
