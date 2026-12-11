//! Unified Phase 9 KV-cache subsystem (`Contiguous`, `Paged`, `Prefix`, `Quantized`/`KIVI`, `SnapKV`).

pub mod paged;
pub mod prefix;
pub mod quantized;
pub mod snapkv;

use std::sync::{Arc, Mutex};

use mnemosyne_core::{MemoryCategory, MemoryLedger, MnemosyneError, Result, Tensor};
use mnemosyne_cpu::ScratchWorkspace;

use crate::config::TransformerConfig;
use crate::kv_cache::{AttentionMode, KvCache};

pub use paged::{BlockPool, BlockPoolConfig, PagedKvSession, SequenceBlockTable};
pub use prefix::{PrefixCache, PrefixCacheStats};
pub use quantized::{KvPrecision, QuantizedKvBytes, QuantizedLayerKvCache};
pub use snapkv::{CompressionTelemetry, SnapKvConfig, SnapKvLayerKvCache};

/// High-level KV cache management policy for [`ManagedKvCache`].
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

/// Complete configuration for constructing a [`ManagedKvCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheConfig {
    /// Storage topology (`Contiguous`, `Paged`, `Quantized`, `SnapKv`).
    pub mode: KvMode,
    /// Numerical precision used when `mode == KvMode::Quantized` (or `F32` baseline).
    pub precision: KvPrecision,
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
            attention_mode: AttentionMode::StandardSdpa,
            max_seq_len: 512,
            page_block_size: 16,
            kivi_residual_len: 32,
            snapkv: None,
        }
    }
}

/// Point-in-time memory & compression telemetry from a [`ManagedKvCache`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvRuntimeStats {
    /// Active cache topology.
    pub mode: KvMode,
    /// Active numerical storage precision.
    pub precision: KvPrecision,
    /// Active attention execution mode.
    pub attention_mode: AttentionMode,
    /// Logical tokens processed (`== rope_position()`).
    pub logical_tokens: usize,
    /// Physically stored KV token slots.
    pub physical_tokens: usize,
    /// Primary KV payload bytes across all layers.
    pub payload_bytes: usize,
    /// Metadata bytes across all layers (quantization scales, zeros, position maps).
    pub metadata_bytes: usize,
    /// High-precision residual tail bytes (`Kivi2Bit`).
    pub residual_bytes: usize,
    /// Total managed KV bytes reserved in [`MemoryLedger`].
    pub total_reserved_bytes: usize,
    /// Cumulative tokens evicted (`SnapKV`; `0` for lossless backends).
    pub evicted_tokens: usize,
    /// Effective reserved bytes divided by `max(logical_tokens, 1)`.
    pub kv_bytes_per_logical_token: f64,
}

#[derive(Debug)]
enum CacheBackend {
    Contiguous(KvCache),
    Paged {
        session: PagedKvSession,
        scratch: ScratchWorkspace,
    },
    Quantized {
        layers: Vec<QuantizedLayerKvCache>,
        scratch: ScratchWorkspace,
        precision: KvPrecision,
    },
    SnapKv {
        layers: Vec<SnapKvLayerKvCache>,
        scratch: ScratchWorkspace,
    },
}

/// Unified multi-layer KV cache coordinating exact contiguous, paged, quantized/KIVI,
/// and opt-in `SnapKV` backends under strict [`MemoryLedger`] accounting.
#[derive(Debug)]
pub struct ManagedKvCache {
    cfg: KvCacheConfig,
    num_layers: usize,
    backend: CacheBackend,
}

impl ManagedKvCache {
    /// Constructs a [`ManagedKvCache`] matching `model_cfg` and `cfg` under `ledger`.
    pub fn new(
        model_cfg: &TransformerConfig,
        mut cfg: KvCacheConfig,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        model_cfg.validate()?;
        if cfg.precision != KvPrecision::F32 && cfg.mode == KvMode::Contiguous {
            cfg.mode = KvMode::Quantized;
        }
        let backend = match cfg.mode {
            KvMode::Contiguous => {
                let mut kv = KvCache::new(model_cfg, cfg.max_seq_len, ledger)?;
                kv.set_attention_mode(cfg.attention_mode);
                CacheBackend::Contiguous(kv)
            }
            KvMode::Paged => {
                let pool_cfg = BlockPoolConfig {
                    block_size: cfg.page_block_size,
                    n_kv_heads: model_cfg.num_key_value_heads,
                    head_dim: model_cfg.head_dim,
                    max_blocks: None,
                };
                let mut pools = Vec::with_capacity(model_cfg.num_hidden_layers);
                for _ in 0..model_cfg.num_hidden_layers {
                    pools.push(Arc::new(Mutex::new(BlockPool::new(pool_cfg, ledger)?)));
                }
                CacheBackend::Paged {
                    session: PagedKvSession::new(0, pools)?,
                    scratch: ScratchWorkspace::new(ledger)?,
                }
            }
            KvMode::Quantized => {
                let mut layers = Vec::with_capacity(model_cfg.num_hidden_layers);
                for _ in 0..model_cfg.num_hidden_layers {
                    layers.push(QuantizedLayerKvCache::new(
                        cfg.precision,
                        model_cfg.num_key_value_heads,
                        model_cfg.head_dim,
                        cfg.kivi_residual_len,
                        ledger,
                    )?);
                }
                CacheBackend::Quantized {
                    layers,
                    scratch: ScratchWorkspace::new(ledger)?,
                    precision: cfg.precision,
                }
            }
            KvMode::SnapKv => {
                let snap_cfg = cfg.snapkv.unwrap_or_default();
                let mut layers = Vec::with_capacity(model_cfg.num_hidden_layers);
                for _ in 0..model_cfg.num_hidden_layers {
                    layers.push(SnapKvLayerKvCache::new(
                        snap_cfg,
                        model_cfg.num_key_value_heads,
                        model_cfg.head_dim,
                        ledger,
                    )?);
                }
                CacheBackend::SnapKv {
                    layers,
                    scratch: ScratchWorkspace::new(ledger)?,
                }
            }
        };
        Ok(Self {
            cfg,
            num_layers: model_cfg.num_hidden_layers,
            backend,
        })
    }

    /// Wraps an existing [`PagedKvSession`] into a [`ManagedKvCache`] for running
    /// model inference directly on shared/prefix-cached block pools.
    pub fn from_paged_session(
        session: PagedKvSession,
        cfg: KvCacheConfig,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let num_layers = session.tables().len();
        Ok(Self {
            cfg: KvCacheConfig {
                mode: KvMode::Paged,
                ..cfg
            },
            num_layers,
            backend: CacheBackend::Paged {
                session,
                scratch: ScratchWorkspace::new(ledger)?,
            },
        })
    }

    /// Monotonic logical `RoPE` position for the next incoming token at `layer_idx`.
    pub fn layer_rope_position(&self, layer_idx: usize) -> usize {
        match &self.backend {
            CacheBackend::Contiguous(kv) => kv.layer_seq_len(layer_idx),
            CacheBackend::Paged { session, .. } => session
                .tables()
                .get(layer_idx)
                .map_or(0, SequenceBlockTable::seq_len),
            CacheBackend::Quantized { layers, .. } => layers
                .get(layer_idx)
                .map_or(0, QuantizedLayerKvCache::seq_len),
            CacheBackend::SnapKv { layers, .. } => layers
                .get(layer_idx)
                .map_or(0, SnapKvLayerKvCache::next_rope_position),
        }
    }

    /// Monotonic logical `RoPE` position for the next incoming token (layer 0 summary).
    pub fn rope_position(&self) -> usize {
        self.layer_rope_position(0)
    }

    /// Physical token count retained in layer 0.
    pub fn retained_len(&self) -> usize {
        match &self.backend {
            CacheBackend::Contiguous(kv) => kv.current_len(),
            CacheBackend::Paged { session, .. } => session.seq_len(),
            CacheBackend::Quantized { layers, .. } => {
                layers.first().map_or(0, QuantizedLayerKvCache::seq_len)
            }
            CacheBackend::SnapKv { layers, .. } => {
                layers.first().map_or(0, SnapKvLayerKvCache::retained_len)
            }
        }
    }

    /// Number of Transformer layers.
    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Configured cache mode.
    pub const fn mode(&self) -> KvMode {
        self.cfg.mode
    }

    /// Configured precision.
    pub const fn precision(&self) -> KvPrecision {
        self.cfg.precision
    }

    /// Configured attention kernel mode.
    pub const fn attention_mode(&self) -> AttentionMode {
        self.cfg.attention_mode
    }

    /// Resets cached tokens across all layers while keeping configuration.
    pub fn reset(&mut self) -> Result<()> {
        match &mut self.backend {
            CacheBackend::Contiguous(kv) => kv.reset(),
            CacheBackend::Paged { session, .. } => session.reset()?,
            CacheBackend::Quantized { layers, .. } => {
                for l in layers {
                    l.reset();
                }
            }
            CacheBackend::SnapKv { layers, .. } => {
                for l in layers {
                    l.reset();
                }
            }
        }
        Ok(())
    }

    /// Appends `(k_rot, v)` and computes causal GQA attention for `layer_idx`.
    pub fn append_and_attend_layer(
        &mut self,
        layer_idx: usize,
        q_rot: &Tensor,
        k_rot: &Tensor,
        v: &Tensor,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        match &mut self.backend {
            CacheBackend::Contiguous(kv) => {
                let (layer, scratch) = kv.layer_and_scratch_mut(layer_idx).ok_or(
                    MnemosyneError::InvalidParameter {
                        name: "layer_idx",
                        reason: format!("missing contiguous KV layer {layer_idx}"),
                    },
                )?;
                let past_len = layer.append(k_rot, v)?;
                layer.sdpa_with_scratch(q_rot, past_len, None, scratch, category, ledger)
            }
            CacheBackend::Paged { session, scratch } => {
                session.append_and_sdpa(layer_idx, q_rot, k_rot, v, scratch, category, ledger)
            }
            CacheBackend::Quantized {
                layers, scratch, ..
            } => {
                let layer = layers
                    .get_mut(layer_idx)
                    .ok_or(MnemosyneError::InvalidParameter {
                        name: "layer_idx",
                        reason: format!("missing quantized KV layer {layer_idx}"),
                    })?;
                let past_len = layer.append(k_rot, v)?;
                layer.sdpa(q_rot, past_len, None, scratch, category, ledger)
            }
            CacheBackend::SnapKv { layers, scratch } => {
                let layer = layers
                    .get_mut(layer_idx)
                    .ok_or(MnemosyneError::InvalidParameter {
                        name: "layer_idx",
                        reason: format!("missing SnapKV layer {layer_idx}"),
                    })?;
                layer.append_and_sdpa(q_rot, k_rot, v, None, scratch, category, ledger)
            }
        }
    }

    /// Aggregates memory, eviction, and byte-per-token telemetry across all layers.
    #[allow(clippy::cast_precision_loss)]
    pub fn stats(&self) -> KvRuntimeStats {
        let logical = self.rope_position();
        let physical = self.retained_len();
        let denom = logical.max(1) as f64;
        match &self.backend {
            CacheBackend::Contiguous(kv) => {
                let total = kv.total_bytes();
                KvRuntimeStats {
                    mode: KvMode::Contiguous,
                    precision: KvPrecision::F32,
                    attention_mode: kv.attention_mode(),
                    logical_tokens: logical,
                    physical_tokens: physical,
                    payload_bytes: total,
                    metadata_bytes: 0,
                    residual_bytes: 0,
                    total_reserved_bytes: total,
                    evicted_tokens: 0,
                    kv_bytes_per_logical_token: (total as f64) / denom,
                }
            }
            CacheBackend::Paged { session, .. } => {
                let total = session.total_pool_reserved_bytes();
                KvRuntimeStats {
                    mode: KvMode::Paged,
                    precision: KvPrecision::F32,
                    attention_mode: self.cfg.attention_mode,
                    logical_tokens: logical,
                    physical_tokens: physical,
                    payload_bytes: total,
                    metadata_bytes: 0,
                    residual_bytes: 0,
                    total_reserved_bytes: total,
                    evicted_tokens: 0,
                    kv_bytes_per_logical_token: (total as f64) / denom,
                }
            }
            CacheBackend::Quantized {
                layers, precision, ..
            } => {
                let mut payload = 0_usize;
                let mut metadata = 0_usize;
                let mut residual = 0_usize;
                for l in layers {
                    let b = l.byte_breakdown();
                    payload += b.payload_bytes;
                    metadata += b.metadata_bytes;
                    residual += b.residual_bytes;
                }
                let total = payload + metadata + residual;
                KvRuntimeStats {
                    mode: KvMode::Quantized,
                    precision: *precision,
                    attention_mode: self.cfg.attention_mode,
                    logical_tokens: logical,
                    physical_tokens: physical,
                    payload_bytes: payload,
                    metadata_bytes: metadata,
                    residual_bytes: residual,
                    total_reserved_bytes: total,
                    evicted_tokens: 0,
                    kv_bytes_per_logical_token: (total as f64) / denom,
                }
            }
            CacheBackend::SnapKv { layers, .. } => {
                let total: usize = layers.iter().map(SnapKvLayerKvCache::reserved_bytes).sum();
                let meta: usize = layers
                    .iter()
                    .map(|l| l.retained_len() * std::mem::size_of::<usize>())
                    .sum();
                let evicted = layers.first().map_or(0, |l| l.telemetry().evicted_tokens);
                KvRuntimeStats {
                    mode: KvMode::SnapKv,
                    precision: KvPrecision::F32,
                    attention_mode: self.cfg.attention_mode,
                    logical_tokens: logical,
                    physical_tokens: physical,
                    payload_bytes: total.saturating_sub(meta),
                    metadata_bytes: meta,
                    residual_bytes: 0,
                    total_reserved_bytes: total,
                    evicted_tokens: evicted,
                    kv_bytes_per_logical_token: (total as f64) / denom,
                }
            }
        }
    }
}
