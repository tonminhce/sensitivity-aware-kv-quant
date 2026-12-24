//! Storage mode and configuration of a [`super::ManagedKvCache`].

use mnemosyne_core::{MnemosyneError, Result};

use super::{KvPrecision, KvPrecisionSchedule, SnapKvConfig};
use crate::kv_cache::AttentionMode;

/// High-level KV cache management policy for [`super::ManagedKvCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KvMode {
    /// Pre-allocated contiguous FP32 K/V buffer per layer (exact baseline).
    #[default]
    Contiguous,
    /// Dynamic fixed-size physical KV blocks with reference counting and COW.
    Paged,
    /// Native low-precision or block-quantized KV (`F16`, `Bf16`, `Int8`, `Int4`, `Kivi2Bit`).
    Quantized,
    /// Experimental `SnapKV` importance-based context compression with original `RoPE` tracking.
    SnapKv,
}

impl KvMode {
    /// Parses a CLI/config KV mode identifier.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "contiguous" | "contig" => Ok(Self::Contiguous),
            "paged" => Ok(Self::Paged),
            "quantized" | "quant" => Ok(Self::Quantized),
            "snapkv" | "snap" => Ok(Self::SnapKv),
            _ => Err(MnemosyneError::InvalidParameter {
                name: "kv_mode",
                reason: format!(
                    "unknown KV mode '{raw}' (expected contiguous, paged, quantized, or snapkv)"
                ),
            }),
        }
    }

    /// Canonical lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Contiguous => "contiguous",
            Self::Paged => "paged",
            Self::Quantized => "quantized",
            Self::SnapKv => "snapkv",
        }
    }
}

/// Complete configuration for constructing a [`super::ManagedKvCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheConfig {
    /// Storage topology (`Contiguous`, `Paged`, `Quantized`, `SnapKv`).
    pub mode: KvMode,
    /// Numerical precision used when `mode == KvMode::Quantized` (or `F32` baseline).
    pub precision: KvPrecision,
    /// Per-layer precision schedule (`Uniform` or `Pyramid`) for `mode == KvMode::Quantized`.
    pub precision_schedule: KvPrecisionSchedule,
    /// Attention kernel variant (`StandardSdpa` vs `TiledOnlineSoftmax`).
    pub attention_mode: AttentionMode,
    /// Pre-allocated capacity (contiguous) or logical ceiling.
    pub max_seq_len: usize,
    /// Tokens per physical block when `mode == KvMode::Paged`.
    pub page_block_size: usize,
    /// Residual FP32 tail window for `KvPrecision::Kivi2Bit` (default `32`).
    pub kivi_residual_len: usize,
    /// Experimental compression settings when `mode == KvMode::SnapKv`.
    pub snapkv: Option<SnapKvConfig>,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            mode: KvMode::Contiguous,
            precision: KvPrecision::F32,
            precision_schedule: KvPrecisionSchedule::Uniform,
            attention_mode: AttentionMode::StandardSdpa,
            max_seq_len: 512,
            page_block_size: 16,
            kivi_residual_len: 32,
            snapkv: None,
        }
    }
}
