//! Phase 9C: Native low-precision and `KIVI`-style quantized KV cache with
//! fused dequantized online-softmax attention and explicit metadata accounting.

use std::sync::Arc;

use half::{bf16, f16};
use mnemosyne_core::{
    DType, Device, MemoryCategory, MemoryLedger, MemoryReservation, MnemosyneError, Result, Shape,
    Tensor,
};
use mnemosyne_cpu::{
    KernelTier, ScratchWorkspace, active_kernel_tier, axpy_f32_bf16_with_tier,
    axpy_f32_f16_with_tier, axpy_f32_i4_packed_with_tier, axpy_f32_i8_with_tier, axpy_f32_tile,
    axpy_f32_with_tier, dot_f32_bf16_with_tier, dot_f32_f16_with_tier, dot_f32_i4_packed_with_tier,
    dot_f32_i8_with_tier, dot_f32_tile, dot_f32_with_tier, get_execution_config,
    tile_kernels_available, with_execution_pool,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::range::{KvChannelProfile, percentile};

/// Storage precision for [`QuantizedLayerKvCache`] and unified [`super::ManagedKvCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvPrecision {
    /// Full 32-bit IEEE float KV storage (`4.0 B/elem`).
    #[default]
    F32,
    /// Native IEEE half precision (`2.0 B/elem`).
    F16,
    /// Native brain float 16 (`2.0 B/elem`).
    Bf16,
    /// Per-token per-head symmetric 8-bit integer (`1.0 B/elem` + `f32` scale/head-token).
    Int8,
    /// Mixed-precision per-token per-head KV: symmetric 8-bit integer Keys
    /// (`1.0 B/elem` + `f32` scale/head-token) and symmetric packed 4-bit integer Values
    /// (`0.5 B/elem` + `f32` scale/head-token).
    #[serde(rename = "int8k4v")]
    Int8KInt4V,
    /// Value-protected mirror of [`Self::Int8KInt4V`]: symmetric packed 4-bit integer Keys
    /// (`0.5 B/elem` + `f32` scale/head-token) and symmetric 8-bit integer Values
    /// (`1.0 B/elem` + `f32` scale/head-token). Identical managed bytes/token to `Int8KInt4V`.
    #[serde(rename = "int4k8v")]
    Int4KInt8V,
    /// Per-token per-head symmetric packed 4-bit integer (`0.5 B/elem` + `f32` scale/head-token).
    Int4,
    /// `KIVI`-style asymmetric 2-bit KV cache: per-channel Keys (`G`-token groups),
    /// per-token Values, and an FP32 residual tail of length `< kivi_residual_len`.
    #[serde(rename = "kivi2")]
    Kivi2Bit,
}

impl KvPrecision {
    /// Parses a CLI/config KV precision string.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            "bf16" => Ok(Self::Bf16),
            "int8" | "q8" | "i8" => Ok(Self::Int8),
            "int8k4v" | "i8k4v" | "k8v4" | "mixed_8_4" => Ok(Self::Int8KInt4V),
            "int4k8v" | "i4k8v" | "k4v8" | "mixed_4_8" => Ok(Self::Int4KInt8V),
            "int4" | "q4" | "i4" => Ok(Self::Int4),
            "kivi2" | "kivi" | "kivi2bit" | "int2" => Ok(Self::Kivi2Bit),
            _ => Err(MnemosyneError::InvalidParameter {
                name: "kv_dtype",
                reason: format!(
                    "unknown KV precision '{raw}' (expected f32, f16, bf16, int8, int8k4v, int4, or kivi2)"
                ),
            }),
        }
    }

    /// Canonical lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
            Self::Int8KInt4V => "int8k4v",
            Self::Int4KInt8V => "int4k8v",
            Self::Int4 => "int4",
            Self::Kivi2Bit => "kivi2",
        }
    }

    /// Returns `true` when KV storage introduces precision loss relative to `F32`.
    pub const fn is_lossy(self) -> bool {
        !matches!(self, Self::F32)
    }

    /// Monotonic compression rank from lossless (`0`) to most aggressive (`5`).
    pub const fn compression_rank(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::F16 | Self::Bf16 => 1,
            Self::Int8 => 2,
            Self::Int8KInt4V | Self::Int4KInt8V => 3,
            Self::Int4 => 4,
            Self::Kivi2Bit => 5,
        }
    }

    /// Estimated steady-state bytes per token per Transformer layer for this precision.
    pub const fn estimated_bytes_per_token_per_layer(
        self,
        n_kv_heads: usize,
        head_dim: usize,
        kivi_residual_len: usize,
    ) -> usize {
        let vec_elems = n_kv_heads.saturating_mul(head_dim);
        match self {
            Self::F32 => vec_elems.saturating_mul(8),
            Self::F16 | Self::Bf16 => vec_elems.saturating_mul(4),
            Self::Int8 => vec_elems
                .saturating_mul(2)
                .saturating_add(n_kv_heads.saturating_mul(8)),
            Self::Int8KInt4V | Self::Int4KInt8V => vec_elems
                .saturating_add(n_kv_heads.saturating_mul(head_dim.div_ceil(2)))
                .saturating_add(n_kv_heads.saturating_mul(8)),
            Self::Int4 => n_kv_heads
                .saturating_mul(head_dim.div_ceil(2))
                .saturating_mul(2)
                .saturating_add(n_kv_heads.saturating_mul(8)),
            Self::Kivi2Bit => {
                let g = if kivi_residual_len == 0 {
                    1
                } else {
                    kivi_residual_len
                };
                let g_pack = g.div_ceil(4);
                let v_pack = head_dim.div_ceil(4);
                let k_group_bytes = n_kv_heads
                    .saturating_mul(head_dim)
                    .saturating_mul(g_pack.saturating_add(8));
                let v_group_bytes = g.saturating_mul(
                    n_kv_heads
                        .saturating_mul(v_pack)
                        .saturating_add(n_kv_heads.saturating_mul(8)),
                );
                k_group_bytes.saturating_add(v_group_bytes).div_ceil(g)
            }
        }
    }
}

#[derive(Debug, Clone)]
enum QuantStorage {
    F32 {
        k: Vec<f32>,
        v: Vec<f32>,
    },
    U16 {
        is_bf16: bool,
        k: Vec<u16>,
        v: Vec<u16>,
    },
    Int8 {
        k_q: Vec<i8>,
        k_scale: Vec<f32>,
        v_q: Vec<i8>,
        v_scale: Vec<f32>,
    },
    Int8KInt4V {
        k_q: Vec<i8>,
        k_scale: Vec<f32>,
        v_q: Vec<u8>,
        v_scale: Vec<f32>,
    },
    Int4KInt8V {
        k_q: Vec<u8>,
        k_scale: Vec<f32>,
        v_q: Vec<i8>,
        v_scale: Vec<f32>,
    },
    Int4 {
        k_q: Vec<u8>,
        k_scale: Vec<f32>,
        v_q: Vec<u8>,
        v_scale: Vec<f32>,
    },
    Kivi2Bit {
        residual_len: usize,
        // Per flushed group of `residual_len` tokens:
        // k_packed_groups[g] length = n_kv_heads * head_dim * packed_group_bytes
        // k_scales[g] / k_zeros[g] length = n_kv_heads * head_dim
        k_packed_groups: Vec<Vec<u8>>,
        k_scales: Vec<Vec<f32>>,
        k_zeros: Vec<Vec<f32>>,
        // Per flushed token in [0 .. flushed_tokens]:
        v_packed: Vec<u8>,
        v_scales: Vec<f32>,
        v_zeros: Vec<f32>,
        flushed_tokens: usize,
        // High-precision residual tail (< residual_len tokens)
        k_res: Vec<f32>,
        v_res: Vec<f32>,
        res_tokens: usize,
    },
}

/// Keys per attention tile. The online softmax rescales once per tile, so this value is part
/// of the numerical definition of [`QuantizedLayerKvCache::sdpa`].
const TILE_KEYS: usize = 64;
/// Query rows that share one decoded tile.
const TILE_ROWS: usize = 16;
/// Smallest query length for which decoding whole tiles is used.
const MIN_TILE_ROWS: usize = 4;

impl QuantStorage {
    /// Whether [`Self::decode_tile`] supports this storage.
    const fn has_tile_decoder(&self) -> bool {
        !matches!(self, Self::F32 { .. } | Self::Kivi2Bit { .. })
    }

    /// Decodes Keys (`keys = true`) or Values of `tokens` for one KV head into rows of floats.
    /// Integer payloads are decoded without their scale (see [`Self::scaled`]).
    fn decode_tile(
        &self,
        keys: bool,
        tokens: std::ops::Range<usize>,
        n_kv: usize,
        kv_h: usize,
        tier: KernelTier,
        out: &mut [f32],
    ) {
        let hd = out.len() / tokens.len().max(1);
        // Adding `1.0 * x` to zero decodes `x` exactly with the kernels used elsewhere.
        out.fill(0.0);
        for (token, row) in tokens.zip(out.chunks_exact_mut(hd)) {
            let idx = token * n_kv + kv_h;
            let i4 = |q: &[u8], row: &mut [f32]| {
                let bytes = hd.div_ceil(2);
                axpy_f32_i4_packed_with_tier(1.0, &q[idx * bytes..(idx + 1) * bytes], row, tier);
            };
            let i8 = |q: &[i8], row: &mut [f32]| {
                axpy_f32_i8_with_tier(1.0, &q[idx * hd..(idx + 1) * hd], row, tier);
            };
            match self {
                Self::U16 { is_bf16, k, v } => {
                    let bits = &(if keys { k } else { v })[idx * hd..(idx + 1) * hd];
                    if *is_bf16 {
                        axpy_f32_bf16_with_tier(1.0, bits, row, tier);
                    } else {
                        axpy_f32_f16_with_tier(1.0, bits, row, tier);
                    }
                }
                Self::Int8 { k_q, v_q, .. } => i8(if keys { k_q } else { v_q }, row),
                Self::Int4 { k_q, v_q, .. } => i4(if keys { k_q } else { v_q }, row),
                Self::Int8KInt4V { k_q, v_q, .. } => {
                    if keys {
                        i8(k_q, row);
                    } else {
                        i4(v_q, row);
                    }
                }
                Self::Int4KInt8V { k_q, v_q, .. } => {
                    if keys {
                        i4(k_q, row);
                    } else {
                        i8(v_q, row);
                    }
                }
                Self::F32 { .. } | Self::Kivi2Bit { .. } => {
                    unreachable!("storage without tile decoder")
                }
            }
        }
    }

    /// Multiplies `x` by the Key or Value scale of token-head `idx`, if the storage has scales.
    fn scaled(&self, keys: bool, idx: usize, x: f32) -> f32 {
        match self {
            Self::Int8 {
                k_scale, v_scale, ..
            }
            | Self::Int8KInt4V {
                k_scale, v_scale, ..
            }
            | Self::Int4KInt8V {
                k_scale, v_scale, ..
            }
            | Self::Int4 {
                k_scale, v_scale, ..
            } => x * (if keys { k_scale } else { v_scale })[idx],
            Self::F32 { .. } | Self::U16 { .. } | Self::Kivi2Bit { .. } => x,
        }
    }
}

/// Byte accounting breakdown for [`QuantizedLayerKvCache`].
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

/// Single-layer quantized / low-precision KV cache with fused dequantized online-softmax
/// attention (zero full `[seq_len, head_dim]` dequantization materializations).
#[derive(Debug)]
pub struct QuantizedLayerKvCache {
    precision: KvPrecision,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    storage: QuantStorage,
    reservation: MemoryReservation,
}

fn quantize_symmetric_i8(src: &[f32], dst: &mut [i8]) -> f32 {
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

fn quantize_symmetric_i4_packed(src: &[f32], dst: &mut [u8]) -> f32 {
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

fn quantize_asym_2bit_slice(vals: &[f32], packed_dst: &mut [u8]) -> (f32, f32) {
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

#[inline]
fn unpack_2bit(packed: &[u8], idx: usize) -> f32 {
    let byte = packed[idx / 4];
    let shift = (idx % 4) * 2;
    f32::from((byte >> shift) & 0x03)
}

fn dequantize_symmetric_i8(q_slice: &[i8], scale: f32, out: &mut [f32]) {
    for (dst, &q) in out.iter_mut().zip(q_slice) {
        *dst = f32::from(q) * scale;
    }
}

fn dequantize_symmetric_i4_packed(packed: &[u8], scale: f32, out: &mut [f32]) {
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

fn empty_storage(precision: KvPrecision, kivi_residual_len: usize) -> QuantStorage {
    match precision {
        KvPrecision::F32 => QuantStorage::F32 {
            k: Vec::new(),
            v: Vec::new(),
        },
        KvPrecision::F16 => QuantStorage::U16 {
            is_bf16: false,
            k: Vec::new(),
            v: Vec::new(),
        },
        KvPrecision::Bf16 => QuantStorage::U16 {
            is_bf16: true,
            k: Vec::new(),
            v: Vec::new(),
        },
        KvPrecision::Int8 => QuantStorage::Int8 {
            k_q: Vec::new(),
            k_scale: Vec::new(),
            v_q: Vec::new(),
            v_scale: Vec::new(),
        },
        KvPrecision::Int8KInt4V => QuantStorage::Int8KInt4V {
            k_q: Vec::new(),
            k_scale: Vec::new(),
            v_q: Vec::new(),
            v_scale: Vec::new(),
        },
        KvPrecision::Int4KInt8V => QuantStorage::Int4KInt8V {
            k_q: Vec::new(),
            k_scale: Vec::new(),
            v_q: Vec::new(),
            v_scale: Vec::new(),
        },
        KvPrecision::Int4 => QuantStorage::Int4 {
            k_q: Vec::new(),
            k_scale: Vec::new(),
            v_q: Vec::new(),
            v_scale: Vec::new(),
        },
        KvPrecision::Kivi2Bit => QuantStorage::Kivi2Bit {
            residual_len: kivi_residual_len,
            k_packed_groups: Vec::new(),
            k_scales: Vec::new(),
            k_zeros: Vec::new(),
            v_packed: Vec::new(),
            v_scales: Vec::new(),
            v_zeros: Vec::new(),
            flushed_tokens: 0,
            k_res: Vec::new(),
            v_res: Vec::new(),
            res_tokens: 0,
        },
    }
}

fn storage_byte_breakdown(storage: &QuantStorage) -> QuantizedKvBytes {
    match storage {
        QuantStorage::F32 { k, v } => QuantizedKvBytes {
            payload_bytes: (k.len() + v.len()) * std::mem::size_of::<f32>(),
            metadata_bytes: 0,
            residual_bytes: 0,
        },
        QuantStorage::U16 { k, v, .. } => QuantizedKvBytes {
            payload_bytes: (k.len() + v.len()) * std::mem::size_of::<u16>(),
            metadata_bytes: 0,
            residual_bytes: 0,
        },
        QuantStorage::Int8 {
            k_q,
            k_scale,
            v_q,
            v_scale,
        } => QuantizedKvBytes {
            payload_bytes: k_q.len() + v_q.len(),
            metadata_bytes: (k_scale.len() + v_scale.len()) * std::mem::size_of::<f32>(),
            residual_bytes: 0,
        },
        QuantStorage::Int8KInt4V {
            k_q,
            k_scale,
            v_q,
            v_scale,
        } => QuantizedKvBytes {
            payload_bytes: k_q.len() + v_q.len(),
            metadata_bytes: (k_scale.len() + v_scale.len()) * std::mem::size_of::<f32>(),
            residual_bytes: 0,
        },
        QuantStorage::Int4KInt8V {
            k_q,
            k_scale,
            v_q,
            v_scale,
        } => QuantizedKvBytes {
            payload_bytes: k_q.len() + v_q.len(),
            metadata_bytes: (k_scale.len() + v_scale.len()) * std::mem::size_of::<f32>(),
            residual_bytes: 0,
        },
        QuantStorage::Int4 {
            k_q,
            k_scale,
            v_q,
            v_scale,
        } => QuantizedKvBytes {
            payload_bytes: k_q.len() + v_q.len(),
            metadata_bytes: (k_scale.len() + v_scale.len()) * std::mem::size_of::<f32>(),
            residual_bytes: 0,
        },
        QuantStorage::Kivi2Bit {
            k_packed_groups,
            k_scales,
            k_zeros,
            v_packed,
            v_scales,
            v_zeros,
            k_res,
            v_res,
            ..
        } => {
            let kp: usize = k_packed_groups.iter().map(Vec::len).sum();
            let ks: usize = k_scales.iter().map(|v| v.len() * 4).sum();
            let kz: usize = k_zeros.iter().map(|v| v.len() * 4).sum();
            QuantizedKvBytes {
                payload_bytes: kp + v_packed.len(),
                metadata_bytes: ks + kz + (v_scales.len() + v_zeros.len()) * 4,
                residual_bytes: (k_res.len() + v_res.len()) * 4,
            }
        }
    }
}

fn projected_storage_bytes(
    precision: KvPrecision,
    seq_len: usize,
    n_kv: usize,
    hd: usize,
    kivi_residual_len: usize,
) -> Result<usize> {
    let vec_elems = n_kv.checked_mul(hd).ok_or(MnemosyneError::SizeOverflow {
        context: "projected KV vec_elems",
    })?;
    let bytes = match precision {
        KvPrecision::F32 => seq_len
            .checked_mul(vec_elems)
            .and_then(|v| v.checked_mul(8)),
        KvPrecision::F16 | KvPrecision::Bf16 => seq_len
            .checked_mul(vec_elems)
            .and_then(|v| v.checked_mul(4)),
        KvPrecision::Int8 => {
            let per_tok = vec_elems
                .checked_mul(2)
                .and_then(|v| v.checked_add(n_kv * 8));
            per_tok.and_then(|p| seq_len.checked_mul(p))
        }
        KvPrecision::Int8KInt4V | KvPrecision::Int4KInt8V => {
            let per_tok = vec_elems
                .checked_add(n_kv * hd.div_ceil(2))
                .and_then(|v| v.checked_add(n_kv * 8));
            per_tok.and_then(|p| seq_len.checked_mul(p))
        }
        KvPrecision::Int4 => {
            let per_tok = (n_kv * hd.div_ceil(2))
                .checked_mul(2)
                .and_then(|v| v.checked_add(n_kv * 8));
            per_tok.and_then(|p| seq_len.checked_mul(p))
        }
        KvPrecision::Kivi2Bit => {
            let g = kivi_residual_len;
            let flushed_groups = seq_len / g;
            let flushed_tokens = flushed_groups * g;
            let rem_tokens = seq_len - flushed_tokens;
            let g_pack = g.div_ceil(4);
            let v_pack = hd.div_ceil(4);
            let k_group_bytes = vec_elems.checked_mul(g_pack + 8);
            let v_tok_bytes = n_kv * v_pack + n_kv * 8;
            let res_bytes = rem_tokens
                .checked_mul(vec_elems)
                .and_then(|v| v.checked_mul(8));
            k_group_bytes
                .and_then(|kg| flushed_groups.checked_mul(kg))
                .and_then(|k_all| {
                    flushed_tokens
                        .checked_mul(v_tok_bytes)
                        .and_then(|v_all| k_all.checked_add(v_all))
                })
                .and_then(|kv_all| res_bytes.and_then(|r| kv_all.checked_add(r)))
        }
    };
    bytes.ok_or(MnemosyneError::SizeOverflow {
        context: "projected KV storage bytes",
    })
}

fn flush_kivi_group_if_full(
    storage: &mut QuantStorage,
    n_kv: usize,
    hd: usize,
    chan_vals: &mut [f32],
    k_pack_buf: &mut [u8],
    v_pack_buf: &mut [u8],
) {
    let QuantStorage::Kivi2Bit {
        residual_len,
        k_packed_groups,
        k_scales,
        k_zeros,
        v_packed,
        v_scales,
        v_zeros,
        flushed_tokens,
        k_res,
        v_res,
        res_tokens,
    } = storage
    else {
        return;
    };
    let g = *residual_len;
    if *res_tokens != g {
        return;
    }
    let g_pack = g.div_ceil(4);
    let mut grp_k_packed = Vec::with_capacity(n_kv * hd * g_pack);
    let mut grp_k_scales = Vec::with_capacity(n_kv * hd);
    let mut grp_k_zeros = Vec::with_capacity(n_kv * hd);
    for h in 0..n_kv {
        for d in 0..hd {
            for (r_idx, dst) in chan_vals.iter_mut().enumerate() {
                *dst = k_res[(r_idx * n_kv + h) * hd + d];
            }
            let (sc, zp) = quantize_asym_2bit_slice(chan_vals, k_pack_buf);
            grp_k_packed.extend_from_slice(k_pack_buf);
            grp_k_scales.push(sc);
            grp_k_zeros.push(zp);
        }
    }
    k_packed_groups.push(grp_k_packed);
    k_scales.push(grp_k_scales);
    k_zeros.push(grp_k_zeros);

    for r_idx in 0..g {
        for h in 0..n_kv {
            let off = (r_idx * n_kv + h) * hd;
            let (sc, zp) = quantize_asym_2bit_slice(&v_res[off..off + hd], v_pack_buf);
            v_packed.extend_from_slice(v_pack_buf);
            v_scales.push(sc);
            v_zeros.push(zp);
        }
    }

    k_res.clear();
    v_res.clear();
    *res_tokens = 0;
    *flushed_tokens += g;
}

impl QuantizedLayerKvCache {
    /// Allocates a quantized KV cache for one layer.
    pub fn new(
        precision: KvPrecision,
        n_kv_heads: usize,
        head_dim: usize,
        kivi_residual_len: usize,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        if n_kv_heads == 0 || head_dim == 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "quantized_kv",
                reason: "n_kv_heads and head_dim must be > 0".to_string(),
            });
        }
        if precision == KvPrecision::Kivi2Bit && kivi_residual_len == 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "kivi_residual_len",
                reason: "kivi_residual_len must be > 0".to_string(),
            });
        }
        let storage = empty_storage(precision, kivi_residual_len);
        let reservation = ledger.try_reserve(MemoryCategory::KvCache, 0)?;
        Ok(Self {
            precision,
            n_kv_heads,
            head_dim,
            seq_len: 0,
            storage,
            reservation,
        })
    }

    /// Configured precision.
    pub const fn precision(&self) -> KvPrecision {
        self.precision
    }

    /// Number of logical tokens stored in this layer cache.
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Total bytes reserved in [`MemoryLedger`] by this layer cache.
    pub const fn total_reserved_bytes(&self) -> usize {
        self.reservation.reserved_bytes()
    }

    /// Per-layer **channel-magnitude profile**.
    ///
    /// The quantization scale of a token is `max_abs / qmax`, so it is
    /// dominated by the single largest channel in that token. The question this
    /// profile answers is whether that largest channel is an **outlier** (a few
    /// channels far above the typical magnitude, which is what the
    /// massive-activation literature predicts) or whether the layer is simply
    /// **large** across the board.
    ///
    /// For every channel `c` it records `max_t |K[t, c]|` over all tokens and
    /// heads. From that vector it derives:
    ///
    /// * `k_rms` - the RMS of the Keys, which contains **no maximum at all**;
    /// * `k_trimmed_max` - the median of the per-channel maxima, which
    ///   discards the outlier channels;
    /// * `k_p90_max` - the 90th percentile, which keeps a little of the tail;
    /// * `k_channel_max` - the largest per-channel maximum, i.e. the outlier
    ///   channel itself.
    ///
    /// If a layer's fragility is driven by magnitude, `k_rms` and
    /// `k_trimmed_max` predict it as well as the raw scale. If it is driven by
    /// outlier structure, only `k_channel_max` and the outlier factor do.
    ///
    /// The values are read from the **dequantized** cache, so nothing is stored
    /// and the memory accounting is unchanged.
    pub fn kv_channel_profile(&self) -> Result<Option<KvChannelProfile>> {
        let (k_len, v_len) = match &self.storage {
            QuantStorage::Int8 { .. }
            | QuantStorage::Int8KInt4V { .. }
            | QuantStorage::Int4KInt8V { .. }
            | QuantStorage::Int4 { .. } => (
                self.seq_len * self.n_kv_heads,
                self.seq_len * self.n_kv_heads,
            ),
            QuantStorage::F32 { .. } | QuantStorage::U16 { .. } | QuantStorage::Kivi2Bit { .. } => {
                return Ok(None);
            }
        };
        if k_len == 0 || v_len == 0 {
            return Ok(None);
        }
        let hd = self.head_dim;
        let mut buf = vec![0.0_f32; hd];

        let mut k_chan_max = vec![0.0_f64; hd];
        let mut k_sq = 0.0_f64;
        for tok in 0..self.seq_len {
            for h in 0..self.n_kv_heads {
                self.dequantize_token_head_k(tok, h, &mut buf)?;
                for (c, &x) in buf.iter().enumerate() {
                    let ax = f64::from(x.abs());
                    if ax > k_chan_max[c] {
                        k_chan_max[c] = ax;
                    }
                    k_sq += f64::from(x) * f64::from(x);
                }
            }
        }
        let mut v_chan_max = vec![0.0_f64; hd];
        let mut v_sq = 0.0_f64;
        for tok in 0..self.seq_len {
            for h in 0..self.n_kv_heads {
                self.dequantize_token_head_v(tok, h, &mut buf)?;
                for (c, &x) in buf.iter().enumerate() {
                    let ax = f64::from(x.abs());
                    if ax > v_chan_max[c] {
                        v_chan_max[c] = ax;
                    }
                    v_sq += f64::from(x) * f64::from(x);
                }
            }
        }

        let n = f64::from(
            u32::try_from(k_len).map_err(|_| MnemosyneError::InvalidParameter {
                name: "kv_len",
                reason: "the KV length does not fit in a u32".to_string(),
            })?,
        );
        let hd_f = f64::from(
            u32::try_from(hd).map_err(|_| MnemosyneError::InvalidParameter {
                name: "head_dim",
                reason: "the head dimension does not fit in a u32".to_string(),
            })?,
        );

        Ok(Some(KvChannelProfile {
            k_rms: (k_sq / (n * hd_f)).sqrt(),
            v_rms: (v_sq / (n * hd_f)).sqrt(),
            k_trimmed_max: percentile(&mut k_chan_max, 0.5),
            v_trimmed_max: percentile(&mut v_chan_max, 0.5),
            k_p90_max: percentile(&mut k_chan_max, 0.9),
            v_p90_max: percentile(&mut v_chan_max, 0.9),
            k_channel_max: k_chan_max.iter().fold(0.0_f64, |m, &x| m.max(x)),
            v_channel_max: v_chan_max.iter().fold(0.0_f64, |m, &x| m.max(x)),
        }))
    }

    /// Per-layer KV dynamic-range summary.
    ///
    /// For the symmetric per-token quantizers, the quantization `scale` of a
    /// token is `max_abs(value) / qmax`. The scale is therefore a direct
    /// measurement of that layer's **dynamic range**: a layer whose KV holds a
    /// few large-magnitude outlier channels gets a large scale, and every other
    /// channel in that token is then crushed into the low bits.
    ///
    /// This is the statistic that the *massive activation* / *attention sink*
    /// literature predicts should track KV-quantization sensitivity, and it is
    /// cheap to measure: one forward pass, no labels, no model evaluation.
    ///
    /// Returns `None` for precisions that do not store a per-token scale
    /// (`F32`, `F16`, `BF16`) or for an empty cache.
    pub fn kv_range(&self) -> Option<(f64, f64, f64, f64)> {
        let (k, v) = match &self.storage {
            QuantStorage::Int8 {
                k_scale, v_scale, ..
            }
            | QuantStorage::Int8KInt4V {
                k_scale, v_scale, ..
            }
            | QuantStorage::Int4KInt8V {
                k_scale, v_scale, ..
            }
            | QuantStorage::Int4 {
                k_scale, v_scale, ..
            } => (k_scale, v_scale),
            // `Kivi2Bit` stores per-channel Key scales and per-token Value
            // scales; the Value scale is still a valid dynamic-range measure
            // but the Key one is not comparable, so it is not reported here.
            QuantStorage::F32 { .. } | QuantStorage::U16 { .. } | QuantStorage::Kivi2Bit { .. } => {
                return None;
            }
        };
        if k.is_empty() || v.is_empty() {
            return None;
        }
        let mean = |s: &[f32]| {
            let denom = f64::from(u32::try_from(s.len()).unwrap_or(u32::MAX));
            s.iter().map(|&x| f64::from(x)).sum::<f64>() / denom
        };
        let max = |s: &[f32]| s.iter().fold(0.0_f64, |m, &x| m.max(f64::from(x)));
        Some((mean(k), max(k), mean(v), max(v)))
    }
    /// Direct read-only view of the stored per-token, per-head Key quantization scales
    /// (`layout: [tok * n_kv_heads + kv_h]`) for symmetric per-token quantizers.
    ///
    /// Returns `None` for precisions that do not store per-token Key scales.
    pub fn k_scales_slice(&self) -> Option<&[f32]> {
        match &self.storage {
            QuantStorage::Int8 { k_scale, .. }
            | QuantStorage::Int8KInt4V { k_scale, .. }
            | QuantStorage::Int4KInt8V { k_scale, .. }
            | QuantStorage::Int4 { k_scale, .. } => Some(k_scale.as_slice()),
            QuantStorage::F32 { .. } | QuantStorage::U16 { .. } | QuantStorage::Kivi2Bit { .. } => {
                None
            }
        }
    }

    /// Upper-tail expected shortfall (`CVaR_{1 - tail_fraction}`) of squared Key scales `s^2`
    /// over all stored `(token, kv_head)` entries, using exact fractional boundary weighting.
    ///
    /// Reads only the existing `k_scale` metadata slice with zero payload dequantization.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn kv_scale_sq_cvar(&self, tail_fraction: f64) -> Option<f64> {
        let k = self.k_scales_slice()?;
        if k.is_empty() || !tail_fraction.is_finite() || tail_fraction <= 0.0 || tail_fraction > 1.0
        {
            return None;
        }
        let mut sq: Vec<f64> = k.iter().map(|&x| f64::from(x) * f64::from(x)).collect();
        sq.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let k_mass = tail_fraction * (sq.len() as f64);
        let n_full = (k_mass.floor() as usize).min(sq.len());
        let mut sum: f64 = sq[..n_full].iter().sum();
        if n_full < sq.len() {
            sum += (k_mass - (n_full as f64)) * sq[n_full];
        }
        Some(sum / k_mass)
    }

    /// The mean of the **squared** per-token Key quantization scale.
    ///
    /// For a symmetric uniform quantizer the expected squared rounding error
    /// of a token is proportional to the **square** of that token's scale, so
    /// this statistic is proportional to the layer's accumulated quantization
    /// error - whereas [`Self::kv_range`]'s mean scale is proportional to its
    /// *worst-case* error. The two therefore answer different questions, and
    /// comparing them is what separates "which layer is worst" from "which
    /// layer loses the most energy".
    ///
    /// Returns `None` for precisions that do not store a per-token scale, or
    /// for an empty cache.
    pub fn kv_scale_sq_mean(&self) -> Option<f64> {
        let k = match &self.storage {
            QuantStorage::Int8 { k_scale, .. }
            | QuantStorage::Int8KInt4V { k_scale, .. }
            | QuantStorage::Int4KInt8V { k_scale, .. }
            | QuantStorage::Int4 { k_scale, .. } => k_scale,
            QuantStorage::F32 { .. } | QuantStorage::U16 { .. } | QuantStorage::Kivi2Bit { .. } => {
                return None;
            }
        };
        if k.is_empty() {
            return None;
        }
        let denom = f64::from(u32::try_from(k.len()).unwrap_or(u32::MAX));
        Some(k.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / denom)
    }

    /// Per-layer KV **outlier factor**: `max_abs / RMS` of the Keys and Values.
    ///
    /// The quantization scale alone confounds two different things: a layer
    /// whose values are simply *large* (so `max_abs` is large) and a layer whose
    /// values contain a few *outlier channels* riding on a small typical
    /// magnitude (so `max_abs` is large but the RMS is small). Only the second
    /// kind is predicted by the massive-activation / attention-sink mechanism,
    /// and only the second kind should make a layer fragile under a per-token
    /// symmetric quantizer, because that is what crushes the typical channels
    /// into the low bits.
    ///
    /// The RMS is computed from the **dequantized** values, so it costs a
    /// dequantization pass and stores nothing: the memory accounting of the
    /// cache is completely unchanged. For `Int8` the dequantization is exact,
    /// so the RMS is the RMS of the quantized grid points, which differs from
    /// the RMS of the original values by far less than the dynamic range.
    ///
    /// Returns `None` for precisions that do not store a per-token scale, or
    /// for an empty cache.
    pub fn kv_outlier_factor(&self) -> Result<Option<(f64, f64)>> {
        let (k_len, v_len) = match &self.storage {
            QuantStorage::Int8 { .. }
            | QuantStorage::Int8KInt4V { .. }
            | QuantStorage::Int4KInt8V { .. }
            | QuantStorage::Int4 { .. } => (
                self.seq_len * self.n_kv_heads,
                self.seq_len * self.n_kv_heads,
            ),
            QuantStorage::F32 { .. } | QuantStorage::U16 { .. } | QuantStorage::Kivi2Bit { .. } => {
                return Ok(None);
            }
        };
        if k_len == 0 || v_len == 0 {
            return Ok(None);
        }
        let hd = self.head_dim;
        let mut buf = vec![0.0_f32; hd];

        let mut k_sq = 0.0_f64;
        let mut k_max = 0.0_f64;
        for tok in 0..self.seq_len {
            for h in 0..self.n_kv_heads {
                self.dequantize_token_head_k(tok, h, &mut buf)?;
                for &x in &buf {
                    k_sq += f64::from(x) * f64::from(x);
                    k_max = k_max.max(f64::from(x.abs()));
                }
            }
        }
        let mut v_sq = 0.0_f64;
        let mut v_max = 0.0_f64;
        for tok in 0..self.seq_len {
            for h in 0..self.n_kv_heads {
                self.dequantize_token_head_v(tok, h, &mut buf)?;
                for &x in &buf {
                    v_sq += f64::from(x) * f64::from(x);
                    v_max = v_max.max(f64::from(x.abs()));
                }
            }
        }
        let n = f64::from(u32::try_from(k_len).unwrap_or(u32::MAX))
            * f64::from(u32::try_from(hd).unwrap_or(u32::MAX));
        let k_rms = (k_sq / n).sqrt();
        let v_rms = (v_sq / n).sqrt();
        if k_rms <= 0.0 || v_rms <= 0.0 {
            return Ok(None);
        }
        Ok(Some((k_max / k_rms, v_max / v_rms)))
    }
    /// Detailed byte breakdown separating payload, quantization metadata, and residual tail.
    pub fn byte_breakdown(&self) -> QuantizedKvBytes {
        storage_byte_breakdown(&self.storage)
    }

    fn sync_reservation(&mut self) -> Result<()> {
        let target = self.byte_breakdown().total();
        let cur = self.reservation.reserved_bytes();
        if target > cur {
            self.reservation.try_grow(target - cur)?;
        } else if target < cur {
            self.reservation.try_shrink_to(target)?;
        }
        Ok(())
    }

    /// Clears stored tokens and releases tracked KV bytes back to `0`.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        match &mut self.storage {
            QuantStorage::F32 { k, v } => {
                k.clear();
                v.clear();
            }
            QuantStorage::U16 { k, v, .. } => {
                k.clear();
                v.clear();
            }
            QuantStorage::Int8 {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                k_q.clear();
                k_scale.clear();
                v_q.clear();
                v_scale.clear();
            }
            QuantStorage::Int8KInt4V {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                k_q.clear();
                k_scale.clear();
                v_q.clear();
                v_scale.clear();
            }
            QuantStorage::Int4KInt8V {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                k_q.clear();
                k_scale.clear();
                v_q.clear();
                v_scale.clear();
            }
            QuantStorage::Int4 {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                k_q.clear();
                k_scale.clear();
                v_q.clear();
                v_scale.clear();
            }
            QuantStorage::Kivi2Bit {
                k_packed_groups,
                k_scales,
                k_zeros,
                v_packed,
                v_scales,
                v_zeros,
                flushed_tokens,
                k_res,
                v_res,
                res_tokens,
                ..
            } => {
                k_packed_groups.clear();
                k_scales.clear();
                k_zeros.clear();
                v_packed.clear();
                v_scales.clear();
                v_zeros.clear();
                *flushed_tokens = 0;
                k_res.clear();
                v_res.clear();
                *res_tokens = 0;
            }
        }
        let _ = self.sync_reservation();
    }

    fn additional_bytes_for_append(&self, new_len: usize) -> Result<usize> {
        let vec_elems = self.n_kv_heads * self.head_dim;
        let per_token_kv = match &self.storage {
            QuantStorage::F32 { .. } => vec_elems * 2 * 4,
            QuantStorage::U16 { .. } => vec_elems * 2 * 2,
            QuantStorage::Int8 { .. } => vec_elems * 2 + self.n_kv_heads * 2 * 4,
            QuantStorage::Int8KInt4V { .. } | QuantStorage::Int4KInt8V { .. } => {
                vec_elems + self.head_dim.div_ceil(2) * self.n_kv_heads + self.n_kv_heads * 2 * 4
            }
            QuantStorage::Int4 { .. } => {
                self.head_dim.div_ceil(2) * self.n_kv_heads * 2 + self.n_kv_heads * 2 * 4
            }
            QuantStorage::Kivi2Bit {
                residual_len,
                res_tokens,
                ..
            } => {
                // Worst case when all new tokens sit in residual before compaction or trigger flush:
                // reserve upper bound `(new_len * vec_elems * 2 * 4)` if `res_tokens + new_len < residual_len`,
                // otherwise bounded by flushed bytes + residual bytes after flush.
                let cur_total = self.byte_breakdown().total();
                let res_after_tokens = res_tokens + new_len;
                let extra_flushes = res_after_tokens / *residual_len;
                let rem_res = res_after_tokens % *residual_len;
                let g_pack = residual_len.div_ceil(4);
                let v_pack = self.head_dim.div_ceil(4);
                let flush_bytes_per_group = self.n_kv_heads * self.head_dim * g_pack
                    + self.n_kv_heads * self.head_dim * 8
                    + residual_len * (self.n_kv_heads * v_pack + self.n_kv_heads * 8);
                let new_res_bytes = rem_res * vec_elems * 2 * 4;
                let cur_res_bytes = *res_tokens * vec_elems * 2 * 4;
                let projected = (cur_total - cur_res_bytes)
                    + extra_flushes * flush_bytes_per_group
                    + new_res_bytes;
                return Ok(projected.saturating_sub(cur_total));
            }
        };
        new_len
            .checked_mul(per_token_kv)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "QuantizedLayerKvCache append bytes",
            })
    }

    /// Appends `[1, n_kv_heads, new_len, head_dim]` tensors and returns `past_len`.
    #[allow(clippy::too_many_lines)]
    pub fn append(&mut self, k_new: &Tensor, v_new: &Tensor) -> Result<usize> {
        for (t, name) in [(k_new, "k_new"), (v_new, "v_new")] {
            if t.device() != Device::Cpu {
                return Err(MnemosyneError::UnsupportedDevice {
                    device: t.device(),
                    reason: "QuantizedLayerKvCache::append requires Device::Cpu",
                });
            }
            if t.dtype() != DType::F32 {
                return Err(MnemosyneError::UnsupportedDType {
                    dtype: t.dtype(),
                    operation: "quantized_kv_append",
                });
            }
            let d = t.shape().dims();
            if d.len() != 4 || d[0] != 1 || d[1] != self.n_kv_heads || d[3] != self.head_dim {
                return Err(MnemosyneError::IncompatibleShape {
                    from: d.to_vec(),
                    to: vec![
                        1,
                        self.n_kv_heads,
                        d.get(2).copied().unwrap_or(0),
                        self.head_dim,
                    ],
                    reason: format!(
                        "{name} must have shape [1, {}, new_len, {}]",
                        self.n_kv_heads, self.head_dim
                    ),
                });
            }
        }
        let new_len = k_new.shape().dims()[2];
        if v_new.shape().dims()[2] != new_len {
            return Err(MnemosyneError::IncompatibleShape {
                from: k_new.shape().dims().to_vec(),
                to: v_new.shape().dims().to_vec(),
                reason: "quantized kv append length mismatch".to_string(),
            });
        }
        let past_len = self.seq_len;
        if new_len == 0 {
            return Ok(past_len);
        }

        let extra_bytes = self.additional_bytes_for_append(new_len)?;
        self.reservation.try_grow(extra_bytes)?;

        let kc = k_new.contiguous()?;
        let vc = v_new.contiguous()?;
        let k_data = kc.as_contiguous_f32_slice()?;
        let v_data = vc.as_contiguous_f32_slice()?;
        let n_kv = self.n_kv_heads;
        let hd = self.head_dim;

        match &mut self.storage {
            QuantStorage::F32 { k, v } => {
                for t in 0..new_len {
                    for h in 0..n_kv {
                        let off = (h * new_len + t) * hd;
                        k.extend_from_slice(&k_data[off..off + hd]);
                        v.extend_from_slice(&v_data[off..off + hd]);
                    }
                }
            }
            QuantStorage::U16 { is_bf16, k, v } => {
                for t in 0..new_len {
                    for h in 0..n_kv {
                        let off = (h * new_len + t) * hd;
                        if *is_bf16 {
                            k.extend(
                                k_data[off..off + hd]
                                    .iter()
                                    .map(|&x| bf16::from_f32(x).to_bits()),
                            );
                            v.extend(
                                v_data[off..off + hd]
                                    .iter()
                                    .map(|&x| bf16::from_f32(x).to_bits()),
                            );
                        } else {
                            k.extend(
                                k_data[off..off + hd]
                                    .iter()
                                    .map(|&x| f16::from_f32(x).to_bits()),
                            );
                            v.extend(
                                v_data[off..off + hd]
                                    .iter()
                                    .map(|&x| f16::from_f32(x).to_bits()),
                            );
                        }
                    }
                }
            }
            QuantStorage::Int8 {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                let mut tmp = vec![0_i8; hd];
                for t in 0..new_len {
                    for h in 0..n_kv {
                        let off = (h * new_len + t) * hd;
                        k_scale.push(quantize_symmetric_i8(&k_data[off..off + hd], &mut tmp));
                        k_q.extend_from_slice(&tmp);
                        v_scale.push(quantize_symmetric_i8(&v_data[off..off + hd], &mut tmp));
                        v_q.extend_from_slice(&tmp);
                    }
                }
            }
            QuantStorage::Int8KInt4V {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                let packed_len = hd.div_ceil(2);
                let mut tmp_k = vec![0_i8; hd];
                let mut tmp_v = vec![0_u8; packed_len];
                for t in 0..new_len {
                    for h in 0..n_kv {
                        let off = (h * new_len + t) * hd;
                        k_scale.push(quantize_symmetric_i8(&k_data[off..off + hd], &mut tmp_k));
                        k_q.extend_from_slice(&tmp_k);
                        v_scale.push(quantize_symmetric_i4_packed(
                            &v_data[off..off + hd],
                            &mut tmp_v,
                        ));
                        v_q.extend_from_slice(&tmp_v);
                    }
                }
            }
            QuantStorage::Int4KInt8V {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                let packed_len = hd.div_ceil(2);
                let mut tmp_k = vec![0_u8; packed_len];
                let mut tmp_v = vec![0_i8; hd];
                for t in 0..new_len {
                    for h in 0..n_kv {
                        let off = (h * new_len + t) * hd;
                        k_scale.push(quantize_symmetric_i4_packed(
                            &k_data[off..off + hd],
                            &mut tmp_k,
                        ));
                        k_q.extend_from_slice(&tmp_k);
                        v_scale.push(quantize_symmetric_i8(&v_data[off..off + hd], &mut tmp_v));
                        v_q.extend_from_slice(&tmp_v);
                    }
                }
            }
            QuantStorage::Int4 {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                let packed_len = hd.div_ceil(2);
                let mut tmp = vec![0_u8; packed_len];
                for t in 0..new_len {
                    for h in 0..n_kv {
                        let off = (h * new_len + t) * hd;
                        k_scale.push(quantize_symmetric_i4_packed(
                            &k_data[off..off + hd],
                            &mut tmp,
                        ));
                        k_q.extend_from_slice(&tmp);
                        v_scale.push(quantize_symmetric_i4_packed(
                            &v_data[off..off + hd],
                            &mut tmp,
                        ));
                        v_q.extend_from_slice(&tmp);
                    }
                }
            }
            QuantStorage::Kivi2Bit { residual_len, .. } => {
                let g = *residual_len;
                let g_pack = g.div_ceil(4);
                let v_pack = hd.div_ceil(4);
                let mut chan_vals = vec![0.0_f32; g];
                let mut k_pack_buf = vec![0_u8; g_pack];
                let mut v_pack_buf = vec![0_u8; v_pack];

                for t in 0..new_len {
                    if let QuantStorage::Kivi2Bit {
                        k_res,
                        v_res,
                        res_tokens,
                        ..
                    } = &mut self.storage
                    {
                        for h in 0..n_kv {
                            let off = (h * new_len + t) * hd;
                            k_res.extend_from_slice(&k_data[off..off + hd]);
                            v_res.extend_from_slice(&v_data[off..off + hd]);
                        }
                        *res_tokens += 1;
                    }
                    flush_kivi_group_if_full(
                        &mut self.storage,
                        n_kv,
                        hd,
                        &mut chan_vals,
                        &mut k_pack_buf,
                        &mut v_pack_buf,
                    );
                }
            }
        }

        self.seq_len += new_len;
        self.sync_reservation()?;
        Ok(past_len)
    }

    fn validate_dequant_args(&self, tok: usize, kv_h: usize, out_len: usize) -> Result<()> {
        if tok >= self.seq_len {
            return Err(MnemosyneError::InvalidParameter {
                name: "tok",
                reason: format!(
                    "token index {tok} out of bounds for seq_len {}",
                    self.seq_len
                ),
            });
        }
        if kv_h >= self.n_kv_heads {
            return Err(MnemosyneError::InvalidParameter {
                name: "kv_h",
                reason: format!(
                    "kv head index {kv_h} out of bounds for n_kv_heads {}",
                    self.n_kv_heads
                ),
            });
        }
        if out_len != self.head_dim {
            return Err(MnemosyneError::IncompatibleShape {
                from: vec![out_len],
                to: vec![self.head_dim],
                reason: format!(
                    "dequantize output slice length {out_len} != head_dim {}",
                    self.head_dim
                ),
            });
        }
        Ok(())
    }

    /// Dequantizes the Key vector for token `tok` and head `kv_h` into `out` (`len == head_dim`).
    pub fn dequantize_token_head_k(&self, tok: usize, kv_h: usize, out: &mut [f32]) -> Result<()> {
        self.validate_dequant_args(tok, kv_h, out.len())?;
        let hd = self.head_dim;
        let th_idx = tok * self.n_kv_heads + kv_h;
        match &self.storage {
            QuantStorage::F32 { k, .. } => {
                let off = th_idx * hd;
                out.copy_from_slice(&k[off..off + hd]);
            }
            QuantStorage::U16 { is_bf16, k, .. } => {
                let off = th_idx * hd;
                if *is_bf16 {
                    for (dst, &kb) in out.iter_mut().zip(&k[off..off + hd]) {
                        *dst = bf16::from_bits(kb).to_f32();
                    }
                } else {
                    for (dst, &kh) in out.iter_mut().zip(&k[off..off + hd]) {
                        *dst = f16::from_bits(kh).to_f32();
                    }
                }
            }
            QuantStorage::Int8 { k_q, k_scale, .. }
            | QuantStorage::Int8KInt4V { k_q, k_scale, .. } => {
                let off = th_idx * hd;
                dequantize_symmetric_i8(&k_q[off..off + hd], k_scale[th_idx], out);
            }
            QuantStorage::Int4 { k_q, k_scale, .. }
            | QuantStorage::Int4KInt8V { k_q, k_scale, .. } => {
                let packed_len = hd.div_ceil(2);
                let off = th_idx * packed_len;
                dequantize_symmetric_i4_packed(&k_q[off..off + packed_len], k_scale[th_idx], out);
            }
            QuantStorage::Kivi2Bit {
                residual_len,
                k_packed_groups,
                k_scales,
                k_zeros,
                flushed_tokens,
                k_res,
                ..
            } => {
                if tok < *flushed_tokens {
                    let g = *residual_len;
                    let grp_idx = tok / g;
                    let r_idx = tok % g;
                    let g_pack = g.div_ceil(4);
                    let kp = &k_packed_groups[grp_idx];
                    let ks = &k_scales[grp_idx];
                    let kz = &k_zeros[grp_idx];
                    for (d, dst) in out.iter_mut().enumerate() {
                        let ch_idx = kv_h * hd + d;
                        let p_slice = &kp[ch_idx * g_pack..(ch_idx + 1) * g_pack];
                        *dst = kz[ch_idx] + ks[ch_idx] * unpack_2bit(p_slice, r_idx);
                    }
                } else {
                    let r_idx = tok - *flushed_tokens;
                    let off = (r_idx * self.n_kv_heads + kv_h) * hd;
                    out.copy_from_slice(&k_res[off..off + hd]);
                }
            }
        }
        Ok(())
    }

    /// Dequantizes the Value vector for token `tok` and head `kv_h` into `out` (`len == head_dim`).
    pub fn dequantize_token_head_v(&self, tok: usize, kv_h: usize, out: &mut [f32]) -> Result<()> {
        self.validate_dequant_args(tok, kv_h, out.len())?;
        let hd = self.head_dim;
        let th_idx = tok * self.n_kv_heads + kv_h;
        match &self.storage {
            QuantStorage::F32 { v, .. } => {
                let off = th_idx * hd;
                out.copy_from_slice(&v[off..off + hd]);
            }
            QuantStorage::U16 { is_bf16, v, .. } => {
                let off = th_idx * hd;
                if *is_bf16 {
                    for (dst, &vb) in out.iter_mut().zip(&v[off..off + hd]) {
                        *dst = bf16::from_bits(vb).to_f32();
                    }
                } else {
                    for (dst, &vh) in out.iter_mut().zip(&v[off..off + hd]) {
                        *dst = f16::from_bits(vh).to_f32();
                    }
                }
            }
            QuantStorage::Int8 { v_q, v_scale, .. }
            | QuantStorage::Int4KInt8V { v_q, v_scale, .. } => {
                let off = th_idx * hd;
                dequantize_symmetric_i8(&v_q[off..off + hd], v_scale[th_idx], out);
            }
            QuantStorage::Int4 { v_q, v_scale, .. }
            | QuantStorage::Int8KInt4V { v_q, v_scale, .. } => {
                let packed_len = hd.div_ceil(2);
                let off = th_idx * packed_len;
                dequantize_symmetric_i4_packed(&v_q[off..off + packed_len], v_scale[th_idx], out);
            }
            QuantStorage::Kivi2Bit {
                v_packed,
                v_scales,
                v_zeros,
                flushed_tokens,
                v_res,
                ..
            } => {
                if tok < *flushed_tokens {
                    let v_pack = hd.div_ceil(4);
                    let vp = &v_packed[th_idx * v_pack..(th_idx + 1) * v_pack];
                    let zp = v_zeros[th_idx];
                    let sc = v_scales[th_idx];
                    for (d, dst) in out.iter_mut().enumerate() {
                        *dst = zp + sc * unpack_2bit(vp, d);
                    }
                } else {
                    let r_idx = tok - *flushed_tokens;
                    let off = (r_idx * self.n_kv_heads + kv_h) * hd;
                    out.copy_from_slice(&v_res[off..off + hd]);
                }
            }
        }
        Ok(())
    }

    /// Re-encodes this layer's KV entries in-place to `target` precision token-by-token
    /// using only `O(head_dim)` temporary buffers, returning `(old_bytes, new_bytes)`.
    #[allow(clippy::too_many_lines)]
    pub fn transcode_to(
        &mut self,
        target: KvPrecision,
        kivi_residual_len: usize,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<(usize, usize)> {
        if self.precision == target {
            let b = self.reservation.reserved_bytes();
            return Ok((b, b));
        }
        if target == KvPrecision::Kivi2Bit && kivi_residual_len == 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "kivi_residual_len",
                reason: "kivi_residual_len must be > 0".to_string(),
            });
        }

        let old_bytes = self.reservation.reserved_bytes();
        let projected_bytes = projected_storage_bytes(
            target,
            self.seq_len,
            self.n_kv_heads,
            self.head_dim,
            kivi_residual_len,
        )?;

        let transient_guard = if projected_bytes > old_bytes {
            self.reservation.try_grow(projected_bytes - old_bytes)?;
            None
        } else {
            Some(ledger.try_reserve(MemoryCategory::KvCache, projected_bytes)?)
        };

        let mut new_storage = empty_storage(target, kivi_residual_len);
        let n_kv = self.n_kv_heads;
        let hd = self.head_dim;
        let mut k_tmp = vec![0.0_f32; hd];
        let mut v_tmp = vec![0.0_f32; hd];

        match &mut new_storage {
            QuantStorage::F32 { k, v } => {
                k.reserve(self.seq_len * n_kv * hd);
                v.reserve(self.seq_len * n_kv * hd);
                for tok in 0..self.seq_len {
                    for h in 0..n_kv {
                        self.dequantize_token_head_k(tok, h, &mut k_tmp)?;
                        self.dequantize_token_head_v(tok, h, &mut v_tmp)?;
                        k.extend_from_slice(&k_tmp);
                        v.extend_from_slice(&v_tmp);
                    }
                }
            }
            QuantStorage::U16 { is_bf16, k, v } => {
                k.reserve(self.seq_len * n_kv * hd);
                v.reserve(self.seq_len * n_kv * hd);
                for tok in 0..self.seq_len {
                    for h in 0..n_kv {
                        self.dequantize_token_head_k(tok, h, &mut k_tmp)?;
                        self.dequantize_token_head_v(tok, h, &mut v_tmp)?;
                        if *is_bf16 {
                            k.extend(k_tmp.iter().map(|&x| bf16::from_f32(x).to_bits()));
                            v.extend(v_tmp.iter().map(|&x| bf16::from_f32(x).to_bits()));
                        } else {
                            k.extend(k_tmp.iter().map(|&x| f16::from_f32(x).to_bits()));
                            v.extend(v_tmp.iter().map(|&x| f16::from_f32(x).to_bits()));
                        }
                    }
                }
            }
            QuantStorage::Int8 {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                let mut q_buf = vec![0_i8; hd];
                k_q.reserve(self.seq_len * n_kv * hd);
                v_q.reserve(self.seq_len * n_kv * hd);
                k_scale.reserve(self.seq_len * n_kv);
                v_scale.reserve(self.seq_len * n_kv);
                for tok in 0..self.seq_len {
                    for h in 0..n_kv {
                        self.dequantize_token_head_k(tok, h, &mut k_tmp)?;
                        self.dequantize_token_head_v(tok, h, &mut v_tmp)?;
                        k_scale.push(quantize_symmetric_i8(&k_tmp, &mut q_buf));
                        k_q.extend_from_slice(&q_buf);
                        v_scale.push(quantize_symmetric_i8(&v_tmp, &mut q_buf));
                        v_q.extend_from_slice(&q_buf);
                    }
                }
            }
            QuantStorage::Int8KInt4V {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                let packed_len = hd.div_ceil(2);
                let mut key_i8_buf = vec![0_i8; hd];
                let mut val_i4_buf = vec![0_u8; packed_len];
                k_q.reserve(self.seq_len * n_kv * hd);
                v_q.reserve(self.seq_len * n_kv * packed_len);
                k_scale.reserve(self.seq_len * n_kv);
                v_scale.reserve(self.seq_len * n_kv);
                for tok in 0..self.seq_len {
                    for h in 0..n_kv {
                        self.dequantize_token_head_k(tok, h, &mut k_tmp)?;
                        self.dequantize_token_head_v(tok, h, &mut v_tmp)?;
                        k_scale.push(quantize_symmetric_i8(&k_tmp, &mut key_i8_buf));
                        k_q.extend_from_slice(&key_i8_buf);
                        v_scale.push(quantize_symmetric_i4_packed(&v_tmp, &mut val_i4_buf));
                        v_q.extend_from_slice(&val_i4_buf);
                    }
                }
            }
            QuantStorage::Int4KInt8V {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                let packed_len = hd.div_ceil(2);
                let mut key_i4_buf = vec![0_u8; packed_len];
                let mut val_i8_buf = vec![0_i8; hd];
                k_q.reserve(self.seq_len * n_kv * packed_len);
                v_q.reserve(self.seq_len * n_kv * hd);
                k_scale.reserve(self.seq_len * n_kv);
                v_scale.reserve(self.seq_len * n_kv);
                for tok in 0..self.seq_len {
                    for h in 0..n_kv {
                        self.dequantize_token_head_k(tok, h, &mut k_tmp)?;
                        self.dequantize_token_head_v(tok, h, &mut v_tmp)?;
                        k_scale.push(quantize_symmetric_i4_packed(&k_tmp, &mut key_i4_buf));
                        k_q.extend_from_slice(&key_i4_buf);
                        v_scale.push(quantize_symmetric_i8(&v_tmp, &mut val_i8_buf));
                        v_q.extend_from_slice(&val_i8_buf);
                    }
                }
            }
            QuantStorage::Int4 {
                k_q,
                k_scale,
                v_q,
                v_scale,
            } => {
                let packed_len = hd.div_ceil(2);
                let mut q_buf = vec![0_u8; packed_len];
                k_q.reserve(self.seq_len * n_kv * packed_len);
                v_q.reserve(self.seq_len * n_kv * packed_len);
                k_scale.reserve(self.seq_len * n_kv);
                v_scale.reserve(self.seq_len * n_kv);
                for tok in 0..self.seq_len {
                    for h in 0..n_kv {
                        self.dequantize_token_head_k(tok, h, &mut k_tmp)?;
                        self.dequantize_token_head_v(tok, h, &mut v_tmp)?;
                        k_scale.push(quantize_symmetric_i4_packed(&k_tmp, &mut q_buf));
                        k_q.extend_from_slice(&q_buf);
                        v_scale.push(quantize_symmetric_i4_packed(&v_tmp, &mut q_buf));
                        v_q.extend_from_slice(&q_buf);
                    }
                }
            }
            QuantStorage::Kivi2Bit { .. } => {
                let g = kivi_residual_len;
                let g_pack = g.div_ceil(4);
                let v_pack = hd.div_ceil(4);
                let mut chan_vals = vec![0.0_f32; g];
                let mut k_pack_buf = vec![0_u8; g_pack];
                let mut v_pack_buf = vec![0_u8; v_pack];

                for tok in 0..self.seq_len {
                    if let QuantStorage::Kivi2Bit {
                        k_res,
                        v_res,
                        res_tokens,
                        ..
                    } = &mut new_storage
                    {
                        for h in 0..n_kv {
                            self.dequantize_token_head_k(tok, h, &mut k_tmp)?;
                            self.dequantize_token_head_v(tok, h, &mut v_tmp)?;
                            k_res.extend_from_slice(&k_tmp);
                            v_res.extend_from_slice(&v_tmp);
                        }
                        *res_tokens += 1;
                    }
                    flush_kivi_group_if_full(
                        &mut new_storage,
                        n_kv,
                        hd,
                        &mut chan_vals,
                        &mut k_pack_buf,
                        &mut v_pack_buf,
                    );
                }
            }
        }

        let new_bytes = storage_byte_breakdown(&new_storage).total();
        let old_storage = std::mem::replace(&mut self.storage, new_storage);
        self.precision = target;
        drop(old_storage);
        drop(transient_guard);
        self.sync_reservation()?;
        Ok((old_bytes, new_bytes))
    }

    /// Executes online-softmax causal GQA attention with fused dequantization (never
    /// allocating a full `[seq_len, head_dim]` dequantized FP32 matrix).
    #[allow(
        clippy::cast_precision_loss,
        clippy::many_single_char_names,
        clippy::too_many_lines
    )]
    pub fn sdpa(
        &self,
        q: &Tensor,
        past_len: usize,
        scale: Option<f32>,
        scratch: &mut ScratchWorkspace,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        if q.device() != Device::Cpu {
            return Err(MnemosyneError::UnsupportedDevice {
                device: q.device(),
                reason: "QuantizedLayerKvCache::sdpa requires Device::Cpu",
            });
        }
        if q.dtype() != DType::F32 {
            return Err(MnemosyneError::UnsupportedDType {
                dtype: q.dtype(),
                operation: "quantized_kv_sdpa",
            });
        }
        let qd = q.shape().dims();
        if qd.len() != 4 || qd[0] != 1 || qd[3] != self.head_dim {
            return Err(MnemosyneError::IncompatibleShape {
                from: qd.to_vec(),
                to: vec![
                    1,
                    qd.get(1).copied().unwrap_or(0),
                    qd.get(2).copied().unwrap_or(0),
                    self.head_dim,
                ],
                reason: "quantized sdpa Q must have shape [1, n_q_heads, q_len, head_dim]"
                    .to_string(),
            });
        }
        let n_q_heads = qd[1];
        let q_len = qd[2];
        if n_q_heads == 0 || n_q_heads % self.n_kv_heads != 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "n_q_heads",
                reason: format!(
                    "n_q_heads ({n_q_heads}) must be divisible by n_kv_heads ({})",
                    self.n_kv_heads
                ),
            });
        }

        let total_kv = self.seq_len;
        let attn_scale = scale.unwrap_or_else(|| 1.0_f32 / (self.head_dim as f32).sqrt());
        let n_rep = n_q_heads / self.n_kv_heads;
        let q_contig = q.contiguous()?;
        let q_data = q_contig.as_contiguous_f32_slice()?;
        let n_kv = self.n_kv_heads;
        let hd = self.head_dim;
        let tier = active_kernel_tier();
        let tile_k = TILE_KEYS;
        let _ = scratch;

        Tensor::from_f32_writer(
            Shape::from([1, n_q_heads, q_len, hd]),
            category,
            ledger,
            |out| {
                if out.is_empty() {
                    return Ok(());
                }
                if total_kv == 0 {
                    out.fill(f32::NAN);
                    return Ok(());
                }

                let run_row = |row_idx: usize, out_row: &mut [f32]| {
                    let q_h = row_idx / q_len;
                    let q_pos = row_idx % q_len;
                    let kv_h = q_h / n_rep;
                    let q_vec = &q_data[(q_h * q_len + q_pos) * hd..(q_h * q_len + q_pos + 1) * hd];
                    let valid_keys = past_len
                        .saturating_add(q_pos)
                        .saturating_add(1)
                        .min(total_kv);

                    out_row.fill(0.0);
                    if valid_keys == 0 {
                        return;
                    }

                    let mut m = f32::NEG_INFINITY;
                    let mut l = 0.0_f32;
                    let mut has_nan = false;
                    let mut has_pos_inf = false;
                    let mut tile_scores = [0.0_f32; TILE_KEYS];

                    match &self.storage {
                        QuantStorage::Kivi2Bit {
                            residual_len,
                            k_packed_groups,
                            k_scales,
                            k_zeros,
                            v_packed,
                            v_scales,
                            v_zeros,
                            flushed_tokens,
                            k_res,
                            v_res,
                            ..
                        } => {
                            let g = *residual_len;
                            let g_pack = g.div_ceil(4);
                            let v_pack = hd.div_ceil(4);
                            let mut grp_scores = vec![0.0_f32; g];

                            // 1. Flushed KIVI groups (per-channel K + per-token V)
                            let mut grp_idx = 0_usize;
                            let mut tok_base = 0_usize;
                            while tok_base < (*flushed_tokens).min(valid_keys) {
                                let active_t = (valid_keys - tok_base).min(g);
                                let kp = &k_packed_groups[grp_idx];
                                let ks = &k_scales[grp_idx];
                                let kz = &k_zeros[grp_idx];

                                let mut zp_bias = 0.0_f32;
                                for (d, &qv) in q_vec.iter().enumerate() {
                                    zp_bias += qv * kz[kv_h * hd + d];
                                }
                                grp_scores[..active_t].fill(zp_bias);

                                let full_quads = active_t / 4;
                                for (d, &qv) in q_vec.iter().enumerate() {
                                    let ch_idx = kv_h * hd + d;
                                    let qa = qv * ks[ch_idx];
                                    let p_slice = &kp[ch_idx * g_pack..(ch_idx + 1) * g_pack];
                                    for (qb, &byte) in p_slice[..full_quads].iter().enumerate() {
                                        let base = qb * 4;
                                        grp_scores[base] += qa * f32::from(byte & 0x03);
                                        grp_scores[base + 1] += qa * f32::from((byte >> 2) & 0x03);
                                        grp_scores[base + 2] += qa * f32::from((byte >> 4) & 0x03);
                                        grp_scores[base + 3] += qa * f32::from((byte >> 6) & 0x03);
                                    }
                                    for (r_idx, gs) in grp_scores
                                        .iter_mut()
                                        .enumerate()
                                        .take(active_t)
                                        .skip(full_quads * 4)
                                    {
                                        *gs += qa * unpack_2bit(p_slice, r_idx);
                                    }
                                }

                                let mut tile_max = f32::NEG_INFINITY;
                                for gs in &mut grp_scores[..active_t] {
                                    *gs *= attn_scale;
                                    if gs.is_nan() {
                                        has_nan = true;
                                    } else if *gs == f32::INFINITY {
                                        has_pos_inf = true;
                                    } else if *gs > tile_max {
                                        tile_max = *gs;
                                    }
                                }
                                if has_nan || has_pos_inf {
                                    break;
                                }
                                if tile_max > f32::NEG_INFINITY {
                                    let m_new = m.max(tile_max);
                                    if m == f32::NEG_INFINITY {
                                        l = 0.0;
                                        out_row.fill(0.0);
                                    } else if tile_max > m {
                                        let alpha = (m - m_new).exp();
                                        l *= alpha;
                                        for ov in out_row.iter_mut() {
                                            *ov *= alpha;
                                        }
                                    }
                                    let mut tile_sum = 0.0_f32;
                                    for (r_idx, &s) in grp_scores[..active_t].iter().enumerate() {
                                        let w = (s - m_new).exp();
                                        if w == 0.0 {
                                            continue;
                                        }
                                        tile_sum += w;
                                        let t_abs = tok_base + r_idx;
                                        let vh_idx = t_abs * n_kv + kv_h;
                                        let vp = &v_packed[vh_idx * v_pack..(vh_idx + 1) * v_pack];
                                        let wz = w * v_zeros[vh_idx];
                                        let ws = w * v_scales[vh_idx];
                                        let full_v = hd / 4;
                                        for (qb, &byte) in vp[..full_v].iter().enumerate() {
                                            let base = qb * 4;
                                            out_row[base] += wz + ws * f32::from(byte & 0x03);
                                            out_row[base + 1] +=
                                                wz + ws * f32::from((byte >> 2) & 0x03);
                                            out_row[base + 2] +=
                                                wz + ws * f32::from((byte >> 4) & 0x03);
                                            out_row[base + 3] +=
                                                wz + ws * f32::from((byte >> 6) & 0x03);
                                        }
                                        for (d, dst) in
                                            out_row.iter_mut().enumerate().take(hd).skip(full_v * 4)
                                        {
                                            *dst += wz + ws * unpack_2bit(vp, d);
                                        }
                                    }
                                    m = m_new;
                                    l += tile_sum;
                                }
                                tok_base += g;
                                grp_idx += 1;
                            }

                            // 2. High-precision FP32 residual tail
                            if !has_nan && !has_pos_inf && valid_keys > *flushed_tokens {
                                let active_res = valid_keys - *flushed_tokens;
                                let mut tile_max = f32::NEG_INFINITY;
                                for (r_idx, slot) in grp_scores[..active_res].iter_mut().enumerate()
                                {
                                    let off = (r_idx * n_kv + kv_h) * hd;
                                    let s = dot_f32_with_tier(q_vec, &k_res[off..off + hd], tier)
                                        * attn_scale;
                                    *slot = s;
                                    if s.is_nan() {
                                        has_nan = true;
                                    } else if s == f32::INFINITY {
                                        has_pos_inf = true;
                                    } else if s > tile_max {
                                        tile_max = s;
                                    }
                                }
                                if !has_nan && !has_pos_inf && tile_max > f32::NEG_INFINITY {
                                    let m_new = m.max(tile_max);
                                    if m == f32::NEG_INFINITY {
                                        l = 0.0;
                                        out_row.fill(0.0);
                                    } else if tile_max > m {
                                        let alpha = (m - m_new).exp();
                                        l *= alpha;
                                        for ov in out_row.iter_mut() {
                                            *ov *= alpha;
                                        }
                                    }
                                    let mut tile_sum = 0.0_f32;
                                    for (r_idx, &s) in grp_scores[..active_res].iter().enumerate() {
                                        let w = (s - m_new).exp();
                                        if w == 0.0 {
                                            continue;
                                        }
                                        tile_sum += w;
                                        let off = (r_idx * n_kv + kv_h) * hd;
                                        axpy_f32_with_tier(w, &v_res[off..off + hd], out_row, tier);
                                    }
                                    m = m_new;
                                    l += tile_sum;
                                }
                            }
                        }
                        other => {
                            let mut k_start = 0_usize;
                            while k_start < valid_keys {
                                let bc = (valid_keys - k_start).min(tile_k);
                                let mut tile_max = f32::NEG_INFINITY;
                                for (c, score_slot) in tile_scores.iter_mut().enumerate().take(bc) {
                                    let k_pos = k_start + c;
                                    let th_idx = k_pos * n_kv + kv_h;
                                    let s = match other {
                                        QuantStorage::F32 { k, .. } => {
                                            let off = th_idx * hd;
                                            dot_f32_with_tier(q_vec, &k[off..off + hd], tier)
                                        }
                                        QuantStorage::U16 { is_bf16, k, .. } => {
                                            let off = th_idx * hd;
                                            let k_slice = &k[off..off + hd];
                                            if *is_bf16 {
                                                dot_f32_bf16_with_tier(q_vec, k_slice, tier)
                                            } else {
                                                dot_f32_f16_with_tier(q_vec, k_slice, tier)
                                            }
                                        }
                                        QuantStorage::Int8 { k_q, k_scale, .. }
                                        | QuantStorage::Int8KInt4V { k_q, k_scale, .. } => {
                                            let off = th_idx * hd;
                                            dot_f32_i8_with_tier(q_vec, &k_q[off..off + hd], tier)
                                                * k_scale[th_idx]
                                        }
                                        QuantStorage::Int4 { k_q, k_scale, .. }
                                        | QuantStorage::Int4KInt8V { k_q, k_scale, .. } => {
                                            let packed_len = hd.div_ceil(2);
                                            let off = th_idx * packed_len;
                                            dot_f32_i4_packed_with_tier(
                                                q_vec,
                                                &k_q[off..off + packed_len],
                                                tier,
                                            ) * k_scale[th_idx]
                                        }
                                        QuantStorage::Kivi2Bit { .. } => unreachable!(),
                                    } * attn_scale;
                                    *score_slot = s;
                                    if s.is_nan() {
                                        has_nan = true;
                                    } else if s == f32::INFINITY {
                                        has_pos_inf = true;
                                    } else if s > tile_max {
                                        tile_max = s;
                                    }
                                }
                                if has_nan || has_pos_inf {
                                    break;
                                }
                                if tile_max > f32::NEG_INFINITY {
                                    let m_new = m.max(tile_max);
                                    if m == f32::NEG_INFINITY {
                                        l = 0.0;
                                        out_row.fill(0.0);
                                    } else if tile_max > m {
                                        let alpha = (m - m_new).exp();
                                        l *= alpha;
                                        for ov in out_row.iter_mut() {
                                            *ov *= alpha;
                                        }
                                    }
                                    let mut tile_sum = 0.0_f32;
                                    for (c, &s) in tile_scores[..bc].iter().enumerate() {
                                        let w = (s - m_new).exp();
                                        if w == 0.0 {
                                            continue;
                                        }
                                        tile_sum += w;
                                        let k_pos = k_start + c;
                                        let th_idx = k_pos * n_kv + kv_h;
                                        match other {
                                            QuantStorage::F32 { v, .. } => {
                                                let off = th_idx * hd;
                                                axpy_f32_with_tier(
                                                    w,
                                                    &v[off..off + hd],
                                                    out_row,
                                                    tier,
                                                );
                                            }
                                            QuantStorage::U16 { is_bf16, v, .. } => {
                                                let off = th_idx * hd;
                                                let v_slice = &v[off..off + hd];
                                                if *is_bf16 {
                                                    axpy_f32_bf16_with_tier(
                                                        w, v_slice, out_row, tier,
                                                    );
                                                } else {
                                                    axpy_f32_f16_with_tier(
                                                        w, v_slice, out_row, tier,
                                                    );
                                                }
                                            }
                                            QuantStorage::Int8 { v_q, v_scale, .. }
                                            | QuantStorage::Int4KInt8V { v_q, v_scale, .. } => {
                                                let off = th_idx * hd;
                                                let ws = w * v_scale[th_idx];
                                                axpy_f32_i8_with_tier(
                                                    ws,
                                                    &v_q[off..off + hd],
                                                    out_row,
                                                    tier,
                                                );
                                            }
                                            QuantStorage::Int4 { v_q, v_scale, .. }
                                            | QuantStorage::Int8KInt4V { v_q, v_scale, .. } => {
                                                let packed_len = hd.div_ceil(2);
                                                let off = th_idx * packed_len;
                                                let ws = w * v_scale[th_idx];
                                                axpy_f32_i4_packed_with_tier(
                                                    ws,
                                                    &v_q[off..off + packed_len],
                                                    out_row,
                                                    tier,
                                                );
                                            }
                                            QuantStorage::Kivi2Bit { .. } => unreachable!(),
                                        }
                                    }
                                    m = m_new;
                                    l += tile_sum;
                                }
                                k_start += tile_k;
                            }
                        }
                    }

                    if has_nan || has_pos_inf {
                        out_row.fill(f32::NAN);
                    } else if m == f32::NEG_INFINITY || l == 0.0 {
                        out_row.fill(0.0);
                    } else {
                        let inv_l = 1.0_f32 / l;
                        for ov in out_row.iter_mut() {
                            *ov *= inv_l;
                        }
                    }
                };

                // Several query rows share each decoded tile, so decoding pays off for prompts.
                if q_len >= MIN_TILE_ROWS
                    && tile_kernels_available(tier, hd)
                    && self.storage.has_tile_decoder()
                {
                    let run_block = |q_h: usize, q_start: usize, rows: &mut [f32]| {
                        let queries = &q_data[(q_h * q_len + q_start) * hd..][..rows.len()];
                        self.attend_block(
                            queries,
                            q_h / n_rep,
                            past_len.saturating_add(q_start),
                            attn_scale,
                            tier,
                            rows,
                        );
                    };
                    with_execution_pool(get_execution_config(), |parallel| {
                        if parallel {
                            out.par_chunks_mut(q_len * hd)
                                .enumerate()
                                .for_each(|(q_h, head)| {
                                    head.par_chunks_mut(TILE_ROWS * hd)
                                        .enumerate()
                                        .for_each(|(i, rows)| run_block(q_h, i * TILE_ROWS, rows));
                                });
                        } else {
                            for (q_h, head) in out.chunks_mut(q_len * hd).enumerate() {
                                for (i, rows) in head.chunks_mut(TILE_ROWS * hd).enumerate() {
                                    run_block(q_h, i * TILE_ROWS, rows);
                                }
                            }
                        }
                    });
                    return Ok(());
                }

                let total_work = n_q_heads * q_len * total_kv * hd;
                with_execution_pool(get_execution_config(), |parallel| {
                    if !parallel || total_work < 8192 {
                        for (row_idx, out_row) in out.chunks_exact_mut(hd).enumerate() {
                            run_row(row_idx, out_row);
                        }
                    } else {
                        out.par_chunks_exact_mut(hd)
                            .enumerate()
                            .for_each(|(row_idx, out_row)| run_row(row_idx, out_row));
                    }
                });
                Ok(())
            },
        )
    }

    /// Causal online-softmax attention for consecutive query rows of one head.
    ///
    /// Row `i` of `queries` attends to keys `0..=first_pos + i`. Keys and Values are decoded
    /// once per tile and shared by all rows; each row then performs the same operations in the
    /// same order as the row-by-row path of [`Self::sdpa`], so the output is bit-identical.
    #[allow(clippy::too_many_lines)]
    fn attend_block(
        &self,
        queries: &[f32],
        kv_h: usize,
        first_pos: usize,
        attn_scale: f32,
        tier: KernelTier,
        out: &mut [f32],
    ) {
        #[derive(Clone, Copy)]
        struct RowState {
            max: f32,
            sum: f32,
            invalid: bool,
        }
        let hd = self.head_dim;
        let n_rows = out.len() / hd;
        let total_kv = self.seq_len;
        out.fill(0.0);
        let mut rows = vec![
            RowState {
                max: f32::NEG_INFINITY,
                sum: 0.0,
                invalid: false,
            };
            n_rows
        ];
        let mut keys = vec![0.0_f32; TILE_KEYS * hd];
        let mut values = vec![0.0_f32; TILE_KEYS * hd];
        let mut scores = [0.0_f32; TILE_KEYS];
        let mut terms: Vec<(usize, f32)> = Vec::with_capacity(TILE_KEYS);
        let last_valid = first_pos.saturating_add(n_rows).min(total_kv);

        for k_start in (0..last_valid).step_by(TILE_KEYS) {
            let n_tile = (last_valid - k_start).min(TILE_KEYS);
            let tile = k_start..k_start + n_tile;
            self.storage.decode_tile(
                true,
                tile.clone(),
                self.n_kv_heads,
                kv_h,
                tier,
                &mut keys[..n_tile * hd],
            );
            self.storage.decode_tile(
                false,
                tile,
                self.n_kv_heads,
                kv_h,
                tier,
                &mut values[..n_tile * hd],
            );
            for (i, state) in rows.iter_mut().enumerate() {
                let valid = first_pos.saturating_add(i + 1).min(total_kv);
                if state.invalid || valid <= k_start {
                    continue;
                }
                let bc = (valid - k_start).min(TILE_KEYS);
                dot_f32_tile(
                    &queries[i * hd..(i + 1) * hd],
                    &keys[..bc * hd],
                    &mut scores[..bc],
                );
                let mut tile_max = f32::NEG_INFINITY;
                for (c, slot) in scores[..bc].iter_mut().enumerate() {
                    let th_idx = (k_start + c) * self.n_kv_heads + kv_h;
                    let s = self.storage.scaled(true, th_idx, *slot) * attn_scale;
                    *slot = s;
                    if s.is_nan() || s == f32::INFINITY {
                        state.invalid = true;
                    } else if s > tile_max {
                        tile_max = s;
                    }
                }
                if state.invalid || tile_max == f32::NEG_INFINITY {
                    continue;
                }
                let out_row = &mut out[i * hd..(i + 1) * hd];
                let max = state.max.max(tile_max);
                if state.max != f32::NEG_INFINITY && tile_max > state.max {
                    let alpha = (state.max - max).exp();
                    state.sum *= alpha;
                    for v in out_row.iter_mut() {
                        *v *= alpha;
                    }
                }
                let mut tile_sum = 0.0_f32;
                terms.clear();
                for (c, &s) in scores[..bc].iter().enumerate() {
                    let w = (s - max).exp();
                    if w == 0.0 {
                        continue;
                    }
                    tile_sum += w;
                    let th_idx = (k_start + c) * self.n_kv_heads + kv_h;
                    terms.push((c, self.storage.scaled(false, th_idx, w)));
                }
                axpy_f32_tile(&terms, &values, out_row);
                state.max = max;
                state.sum += tile_sum;
            }
        }
        for (state, out_row) in rows.iter().zip(out.chunks_exact_mut(hd)) {
            if state.invalid {
                out_row.fill(f32::NAN);
            } else if state.max == f32::NEG_INFINITY || state.sum == 0.0 {
                out_row.fill(0.0);
            } else {
                let inv = 1.0_f32 / state.sum;
                for v in out_row.iter_mut() {
                    *v *= inv;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mnemosyne_core::MemoryBudget;

    fn make_tensor(dims: [usize; 4], offset: f32, ledger: &Arc<MemoryLedger>) -> Tensor {
        let count: usize = dims.iter().product();
        let data: Vec<f32> = (0..count)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let x = ((i % 23) as f32 - 11.0) * 0.1 + offset;
                x
            })
            .collect();
        Tensor::from_vec(data, Shape::from(dims), MemoryCategory::Activations, ledger)
            .expect("tensor")
    }

    #[test]
    fn precision_parse_rank_and_byte_estimates() {
        assert_eq!(
            KvPrecision::parse("int8k4v").expect("int8k4v"),
            KvPrecision::Int8KInt4V
        );
        assert_eq!(
            KvPrecision::parse("i8k4v").expect("i8k4v"),
            KvPrecision::Int8KInt4V
        );
        assert_eq!(
            KvPrecision::parse("k8v4").expect("k8v4"),
            KvPrecision::Int8KInt4V
        );
        assert_eq!(
            KvPrecision::parse("mixed_8_4").expect("mixed_8_4"),
            KvPrecision::Int8KInt4V
        );
        assert_eq!(KvPrecision::Int8KInt4V.as_str(), "int8k4v");

        let precs = [
            KvPrecision::F32,
            KvPrecision::F16,
            KvPrecision::Int8,
            KvPrecision::Int8KInt4V,
            KvPrecision::Int4,
            KvPrecision::Kivi2Bit,
        ];
        for win in precs.windows(2) {
            assert!(win[0].compression_rank() < win[1].compression_rank());
            let b0 = win[0].estimated_bytes_per_token_per_layer(8, 64, 32);
            let b1 = win[1].estimated_bytes_per_token_per_layer(8, 64, 32);
            assert!(
                b0 > b1,
                "expected {b0} > {b1} for {:?} vs {:?}",
                win[0],
                win[1]
            );
        }
        assert_eq!(
            KvPrecision::F16.compression_rank(),
            KvPrecision::Bf16.compression_rank()
        );
    }

    #[test]
    fn dequantize_and_transcode_across_all_variants() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let n_kv = 2;
        let hd = 7; // odd head_dim exercises odd packed 4-bit / 2-bit tails
        let k_t = make_tensor([1, n_kv, 6, hd], 0.05, &ledger);
        let v_t = make_tensor([1, n_kv, 6, hd], -0.03, &ledger);
        let q_t = make_tensor([1, 4, 2, hd], 0.02, &ledger);

        let mut base =
            QuantizedLayerKvCache::new(KvPrecision::F32, n_kv, hd, 4, &ledger).expect("base f32");
        base.append(&k_t, &v_t).expect("append base");
        assert_eq!(base.total_reserved_bytes(), base.byte_breakdown().total());

        let mut scratch = ScratchWorkspace::new(&ledger).expect("scratch");
        let ref_out = base
            .sdpa(
                &q_t,
                4,
                None,
                &mut scratch,
                MemoryCategory::Activations,
                &ledger,
            )
            .expect("ref sdpa")
            .to_vec_f32()
            .expect("vec");

        for target in [
            KvPrecision::F16,
            KvPrecision::Bf16,
            KvPrecision::Int8,
            KvPrecision::Int8KInt4V,
            KvPrecision::Int4,
            KvPrecision::Kivi2Bit,
        ] {
            let mut cache =
                QuantizedLayerKvCache::new(KvPrecision::F32, n_kv, hd, 4, &ledger).expect("f32");
            cache.append(&k_t, &v_t).expect("append");
            let (old_b, new_b) = cache.transcode_to(target, 4, &ledger).expect("transcode");
            assert!(old_b > new_b);
            assert_eq!(cache.precision(), target);
            assert_eq!(cache.total_reserved_bytes(), new_b);
            assert_eq!(cache.byte_breakdown().total(), new_b);

            let out = cache
                .sdpa(
                    &q_t,
                    4,
                    None,
                    &mut scratch,
                    MemoryCategory::Activations,
                    &ledger,
                )
                .expect("sdpa")
                .to_vec_f32()
                .expect("vec");
            assert_eq!(out.len(), ref_out.len());
            assert!(out.iter().all(|x| x.is_finite()));

            // Verify dequantize_token_head_k/v on flushed and residual tokens
            let mut k_buf = vec![0.0_f32; hd];
            let mut v_buf = vec![0.0_f32; hd];
            for tok in [0, 3, 4, 5] {
                cache
                    .dequantize_token_head_k(tok, 1, &mut k_buf)
                    .expect("deq k");
                cache
                    .dequantize_token_head_v(tok, 1, &mut v_buf)
                    .expect("deq v");
                assert!(k_buf.iter().all(|x| x.is_finite()));
                assert!(v_buf.iter().all(|x| x.is_finite()));
            }
        }
    }

    #[test]
    fn int8k4v_matches_int8_keys_and_int4_values_exactly() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let n_kv = 2;
        let hd = 7; // odd head_dim exercises the packed 4-bit tail
        let k_t = make_tensor([1, n_kv, 5, hd], 0.07, &ledger);
        let v_t = make_tensor([1, n_kv, 5, hd], -0.04, &ledger);

        let mut mixed = QuantizedLayerKvCache::new(KvPrecision::Int8KInt4V, n_kv, hd, 4, &ledger)
            .expect("mixed");
        mixed.append(&k_t, &v_t).expect("append mixed");
        let mut k8 =
            QuantizedLayerKvCache::new(KvPrecision::Int8, n_kv, hd, 4, &ledger).expect("k8");
        k8.append(&k_t, &v_t).expect("append k8");
        let mut v4 =
            QuantizedLayerKvCache::new(KvPrecision::Int4, n_kv, hd, 4, &ledger).expect("v4");
        v4.append(&k_t, &v_t).expect("append v4");

        let mut got = vec![0.0_f32; hd];
        let mut expected = vec![0.0_f32; hd];
        for tok in 0..5 {
            for h in 0..n_kv {
                mixed
                    .dequantize_token_head_k(tok, h, &mut got)
                    .expect("mixed k");
                k8.dequantize_token_head_k(tok, h, &mut expected)
                    .expect("i8 k");
                assert_eq!(
                    got, expected,
                    "mixed K must match Int8 K at tok={tok} h={h}"
                );

                mixed
                    .dequantize_token_head_v(tok, h, &mut got)
                    .expect("mixed v");
                v4.dequantize_token_head_v(tok, h, &mut expected)
                    .expect("i4 v");
                assert_eq!(
                    got, expected,
                    "mixed V must match Int4 V at tok={tok} h={h}"
                );
            }
        }
    }

    #[test]
    fn transcode_propagates_budget_exceeded_under_tight_limit() {
        let n_kv = 2;
        let hd = 8;
        let f32_bytes = 4 * n_kv * hd * 8;
        // Room for the initial F32 allocation + tensors, but NOT enough for transient copy during transcode.
        let tight = MemoryLedger::new_shared(MemoryBudget::new(f32_bytes + 4096));
        let k_t = make_tensor([1, n_kv, 4, hd], 0.1, &tight);
        let v_t = make_tensor([1, n_kv, 4, hd], -0.1, &tight);

        let mut cache =
            QuantizedLayerKvCache::new(KvPrecision::F32, n_kv, hd, 4, &tight).expect("f32");
        cache.append(&k_t, &v_t).expect("append");
        drop(k_t);
        drop(v_t);

        let cur = tight.snapshot().expect("snap").total_bytes;
        let filler = tight
            .try_reserve(MemoryCategory::Other, (f32_bytes + 4096) - cur)
            .expect("fill remaining headroom");
        let err = cache
            .transcode_to(KvPrecision::Int8, 4, &tight)
            .expect_err("tight budget rejects transient double-buffer");
        assert!(matches!(err, MnemosyneError::MemoryBudgetExceeded { .. }));
        assert_eq!(cache.precision(), KvPrecision::F32);
        drop(filler);

        let (_old, new_b) = cache
            .transcode_to(KvPrecision::Int8, 4, &tight)
            .expect("succeeds once headroom available");
        assert_eq!(cache.precision(), KvPrecision::Int8);
        assert_eq!(cache.total_reserved_bytes(), new_b);
    }

    #[test]
    fn int4k8v_matches_int4_keys_int8_values_and_cvar10_exact() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let n_kv = 2;
        let hd = 8;
        let k_t = make_tensor([1, n_kv, 6, hd], 0.09, &ledger);
        let v_t = make_tensor([1, n_kv, 6, hd], -0.05, &ledger);

        let mut k4v8 = QuantizedLayerKvCache::new(KvPrecision::Int4KInt8V, n_kv, hd, 4, &ledger)
            .expect("k4v8");
        k4v8.append(&k_t, &v_t).expect("append k4v8");
        let mut k8v4 = QuantizedLayerKvCache::new(KvPrecision::Int8KInt4V, n_kv, hd, 4, &ledger)
            .expect("k8v4");
        k8v4.append(&k_t, &v_t).expect("append k8v4");
        let mut k4 =
            QuantizedLayerKvCache::new(KvPrecision::Int4, n_kv, hd, 4, &ledger).expect("k4");
        k4.append(&k_t, &v_t).expect("append k4");
        let mut v8 =
            QuantizedLayerKvCache::new(KvPrecision::Int8, n_kv, hd, 4, &ledger).expect("v8");
        v8.append(&k_t, &v_t).expect("append v8");

        // Exact managed byte equality between K4V8 and K8V4.
        assert_eq!(k4v8.byte_breakdown(), k8v4.byte_breakdown());
        assert_eq!(k4v8.total_reserved_bytes(), k8v4.total_reserved_bytes());

        let mut got = vec![0.0_f32; hd];
        let mut expected = vec![0.0_f32; hd];
        for tok in 0..6 {
            for h in 0..n_kv {
                k4v8.dequantize_token_head_k(tok, h, &mut got)
                    .expect("k4v8 k");
                k4.dequantize_token_head_k(tok, h, &mut expected)
                    .expect("k4 k");
                assert_eq!(got, expected);

                k4v8.dequantize_token_head_v(tok, h, &mut got)
                    .expect("k4v8 v");
                v8.dequantize_token_head_v(tok, h, &mut expected)
                    .expect("v8 v");
                assert_eq!(got, expected);
            }
        }

        // Verify fractional-boundary CVaR_0.9(s^2) on 12 scales (top 1.2 entries = 1 full + 0.2 of #2).
        let scales = k8v4.k_scales_slice().expect("k_scales");
        assert_eq!(scales.len(), 12);
        let mut sq: Vec<f64> = scales
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .collect();
        sq.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let expected_cvar10 = (sq[0] + 0.2 * sq[1]) / 1.2;
        let got_cvar10 = k8v4.kv_scale_sq_cvar(0.1).expect("cvar10");
        assert!((got_cvar10 - expected_cvar10).abs() < 1e-12);
    }

    /// Prompt chunks share decoded tiles; single queries use the row path. Both must agree
    /// bit for bit for every storage precision.
    #[test]
    fn shared_tile_attention_matches_row_attention_bits() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let (n_q, n_kv, hd, total) = (4, 2, 32, 150);
        let wave = |heads: usize, seed: usize| {
            let data = (0..heads * total * hd)
                .map(|i| {
                    let x = u16::try_from((i * 7919 + seed) % 2003).expect("small");
                    (f32::from(x) - 1001.0) * 0.003
                })
                .collect::<Vec<_>>();
            Tensor::from_vec(
                data,
                [1, heads, total, hd],
                MemoryCategory::Activations,
                &ledger,
            )
            .expect("tensor")
        };
        let (q, k, v) = (wave(n_q, 5), wave(n_kv, 11), wave(n_kv, 23));
        for precision in [
            KvPrecision::F16,
            KvPrecision::Bf16,
            KvPrecision::Int8,
            KvPrecision::Int8KInt4V,
            KvPrecision::Int4KInt8V,
            KvPrecision::Int4,
        ] {
            let mut cache =
                QuantizedLayerKvCache::new(precision, n_kv, hd, total, &ledger).expect("cache");
            cache.append(&k, &v).expect("append");
            let mut scratch = ScratchWorkspace::new(&ledger).expect("scratch");
            let mut attend = |q: &Tensor, past: usize| {
                cache
                    .sdpa(
                        q,
                        past,
                        None,
                        &mut scratch,
                        MemoryCategory::Activations,
                        &ledger,
                    )
                    .expect("sdpa")
                    .contiguous()
                    .expect("contiguous")
                    .as_contiguous_f32_slice()
                    .expect("slice")
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
            };
            let block = attend(&q, 0);
            for pos in [0, 1, 15, 16, 63, 64, 65, 128, total - 1] {
                let one = q.narrow(2, pos, 1).expect("query row");
                let row = attend(&one, pos);
                for h in 0..n_q {
                    assert_eq!(
                        block[(h * total + pos) * hd..(h * total + pos + 1) * hd],
                        row[h * hd..(h + 1) * hd],
                        "{precision:?} head {h} position {pos}"
                    );
                }
            }
        }
    }
}
