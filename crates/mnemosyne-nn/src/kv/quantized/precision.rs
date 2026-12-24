//! Storage precisions of the quantized KV cache.

use mnemosyne_core::{MnemosyneError, Result};
use serde::{Deserialize, Serialize};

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
