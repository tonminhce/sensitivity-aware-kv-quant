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
pub mod range;
pub use prefix::{PrefixCache, PrefixCacheStats};
pub use quantized::{KvPrecision, QuantizedKvBytes, QuantizedLayerKvCache};
pub use range::{
    KvSelectionStatistic, LayerKvRange, schedule_from_dynamic_range, schedule_from_statistic,
    selected_layers,
};
pub use snapkv::{CompressionTelemetry, SnapKvConfig, SnapKvLayerKvCache};

/// Maximum number of layers a [`KvPrecisionSchedule::LayerList`] can describe.
///
/// The list is stored inline so that the schedule enum stays `Copy`.
pub const MAX_TRACKED_LAYERS: usize = 64;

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

/// Per-layer KV precision schedule across Transformer depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KvPrecisionSchedule {
    /// Apply the configured [`KvPrecision`] uniformly across all layers.
    #[default]
    Uniform,
    /// Pyramid-style allocation: `edge` precision for first and last layers
    /// (`layer_idx == 0 || layer_idx + 1 == num_layers`), and `interior`
    /// precision for intermediate layers.
    Pyramid {
        /// Precision assigned to the first and last Transformer layers.
        edge: KvPrecision,
        /// Precision assigned to intermediate Transformer layers.
        interior: KvPrecision,
    },
    /// Balanced interleaved allocation: `even` precision for even-indexed layers
    /// and `odd` precision for odd-indexed layers.
    ///
    /// This schedule exists to make an **iso-byte** comparison possible. Mixing
    /// a full-precision format on half the layers with a cheaper format on the
    /// other half gives a per-token byte cost that no uniform format has, so it
    /// can be compared against the asymmetric single-format rungs at identical
    /// managed bytes. It is a *measurement* schedule, not a tuned policy.
    Interleaved {
        /// Precision assigned to even-indexed layers (0, 2, 4, ...).
        even: KvPrecision,
        /// Precision assigned to odd-indexed layers (1, 3, 5, ...).
        odd: KvPrecision,
    },
    /// Single-layer override: exactly one layer uses `precision` and every
    /// other layer uses the base precision.
    ///
    /// This schedule exists to make a **per-layer sensitivity sweep**
    /// possible: run the model once with a single layer degraded and measure the
    /// resulting logit divergence. The divergence attributable to layer `k` is
    /// then a direct measurement of how much that layer contributes to the
    /// error budget, which is what RQ4 asks about and what the fixed
    /// edge-protected `Pyramid` schedule assumes without evidence.
    Single {
        /// Index of the layer that uses the override precision.
        layer: usize,
        /// Precision used for that one layer.
        precision: KvPrecision,
    },
    /// An explicit per-layer precision list.
    ///
    /// This schedule exists so that a schedule **derived from a measured
    /// sensitivity profile** can be compared against the fixed hand-designed
    /// schedules at a controlled byte budget. The list is indexed by layer;
    /// if it is shorter than the model's layer count the remaining layers
    /// use the base precision.
    LayerList {
        /// One entry per layer, in layer order. Fixed-size so that the enum
        /// stays `Copy`.
        list: [KvPrecision; MAX_TRACKED_LAYERS],
        /// Number of entries actually used in `list`.
        len: usize,
    },
}

impl KvPrecisionSchedule {
    /// Parses a CLI/config KV precision schedule identifier.
    #[allow(clippy::too_many_lines)]
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "uniform" => Ok(Self::Uniform),
            "pyramid-int8-4v" => Ok(Self::Pyramid {
                edge: KvPrecision::Int8,
                interior: KvPrecision::Int8KInt4V,
            }),
            "pyramid-int8-4" => Ok(Self::Pyramid {
                edge: KvPrecision::Int8,
                interior: KvPrecision::Int4,
            }),
            "pyramid-int8-kivi2" => Ok(Self::Pyramid {
                edge: KvPrecision::Int8,
                interior: KvPrecision::Kivi2Bit,
            }),
            "interleaved-int8-int4" => Ok(Self::Interleaved {
                even: KvPrecision::Int8,
                odd: KvPrecision::Int4,
            }),
            "interleaved-int4-int8" => Ok(Self::Interleaved {
                even: KvPrecision::Int4,
                odd: KvPrecision::Int8,
            }),
            // `layers-<p0>,<p1>,...`: an explicit per-layer precision list.
            // Used to compare a measured sensitivity profile against the
            // hand-designed schedules at a controlled byte budget.
            raw if raw.starts_with("layers-") => {
                let body = raw.trim_start_matches("layers-");
                if body.is_empty() {
                    return Err(MnemosyneError::InvalidParameter {
                        name: "kv_precision_schedule",
                        reason: "layer-list schedule 'layers-' has no entries".to_string(),
                    });
                }
                let mut list = [KvPrecision::Int8; MAX_TRACKED_LAYERS];
                let mut len = 0usize;
                for tag in body.split(',') {
                    let tag = tag.trim();
                    if len >= MAX_TRACKED_LAYERS {
                        return Err(MnemosyneError::InvalidParameter {
                            name: "kv_precision_schedule",
                            reason: format!(
                                "layer-list schedule has more than {MAX_TRACKED_LAYERS} entries"
                            ),
                        });
                    }
                    list[len] = match tag {
                        "int4" => KvPrecision::Int4,
                        "int8k4v" => KvPrecision::Int8KInt4V,
                        "int4k8v" => KvPrecision::Int4KInt8V,
                        "int8" => KvPrecision::Int8,
                        "f16" => KvPrecision::F16,
                        "f32" => KvPrecision::F32,
                        "kivi2" => KvPrecision::Kivi2Bit,
                        _ => {
                            return Err(MnemosyneError::InvalidParameter {
                                name: "kv_precision_schedule",
                                reason: format!("unknown layer-list precision '{tag}'"),
                            });
                        }
                    };
                    len += 1;
                }
                Ok(Self::LayerList { list, len })
            }
            // `single-<precision>@<layer>`: one layer uses <precision> and the
            // rest use the base precision. Used by the per-layer sensitivity
            // sweep (H6 / RQ4).
            raw if raw.starts_with("single-") => {
                let body = raw.trim_start_matches("single-");
                let (tag, layer) = body.split_once('@').ok_or_else(|| {
                    MnemosyneError::InvalidParameter {
                        name: "kv_precision_schedule",
                        reason: format!(
                            "single-layer schedule '{raw}' must be written as single-{{precision}}@{{layer}}"
                        ),
                    }
                })?;
                let precision = match tag {
                    "int4" => KvPrecision::Int4,
                    "int8k4v" => KvPrecision::Int8KInt4V,
                    "int4k8v" => KvPrecision::Int4KInt8V,
                    "kivi2" => KvPrecision::Kivi2Bit,
                    "int8" => KvPrecision::Int8,
                    _ => {
                        return Err(MnemosyneError::InvalidParameter {
                            name: "kv_precision_schedule",
                            reason: format!(
                                "unknown single-layer precision '{tag}' (expected int4, int8, int8k4v or kivi2)"
                            ),
                        });
                    }
                };
                let layer: usize = layer
                    .parse()
                    .map_err(|_| MnemosyneError::InvalidParameter {
                        name: "kv_precision_schedule",
                        reason: format!("layer index '{layer}' in '{raw}' is not a number"),
                    })?;
                Ok(Self::Single { layer, precision })
            }
            _ => Err(MnemosyneError::InvalidParameter {
                name: "kv_precision_schedule",
                reason: format!(
                    "unknown KV precision schedule '{raw}' (expected uniform, pyramid-int8-4v, pyramid-int8-4, pyramid-int8-kivi2, interleaved-int8-int4, interleaved-int4-int8, or single-{{precision}}@{{layer}})"
                ),
            }),
        }
    }

    /// Canonical lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Pyramid {
                edge: KvPrecision::Int8,
                interior: KvPrecision::Int8KInt4V,
            } => "pyramid-int8-4v",
            Self::Pyramid {
                edge: KvPrecision::Int8,
                interior: KvPrecision::Int4,
            } => "pyramid-int8-4",
            Self::Pyramid {
                edge: KvPrecision::Int8,
                interior: KvPrecision::Kivi2Bit,
            } => "pyramid-int8-kivi2",
            Self::Pyramid { .. } => "pyramid-custom",
            Self::Interleaved { even, odd } => match (even, odd) {
                (KvPrecision::Int8, KvPrecision::Int4) => "interleaved-int8-int4",
                (KvPrecision::Int4, KvPrecision::Int8) => "interleaved-int4-int8",
                _ => "interleaved-custom",
            },
            Self::Single { .. } => "single-layer",
            Self::LayerList { .. } => "layer-list",
        }
    }

    /// A human-readable identity for the schedule, including the layer index
    /// for the single-layer override.
    ///
    /// [`Self::as_str`] is a `const fn` returning a static label, so it cannot
    /// carry the layer index; this method can, and is used wherever the exact
    /// schedule identity has to be recorded.
    pub fn describe(self) -> String {
        match self {
            Self::Single { layer, precision } => {
                format!("single-{}@{layer}", precision.as_str())
            }
            other => other.as_str().to_string(),
        }
    }

    /// Resolves the [`KvPrecision`] for `layer_idx` out of `num_layers`.
    pub const fn precision_for_layer(
        self,
        default_precision: KvPrecision,
        layer_idx: usize,
        num_layers: usize,
    ) -> KvPrecision {
        match self {
            Self::Uniform => default_precision,
            Self::Pyramid { edge, interior } => {
                if layer_idx == 0 || (num_layers > 0 && layer_idx + 1 == num_layers) {
                    edge
                } else {
                    interior
                }
            }
            Self::Interleaved { even, odd } => {
                if layer_idx % 2 == 0 {
                    even
                } else {
                    odd
                }
            }
            Self::Single { layer, precision } => {
                if layer_idx == layer {
                    precision
                } else {
                    default_precision
                }
            }
            Self::LayerList { list, len } => {
                if layer_idx < len {
                    list[layer_idx]
                } else {
                    default_precision
                }
            }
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

/// Per-layer running scalar accumulator for zero-`O(T^2)` Query-aware calibration (`P2`, `P3`, `P4`, causal prefix).
#[derive(Debug, Clone, Default)]
struct LayerQueryAcc {
    q_sq_sum: f64,
    q_elems: usize,
    scale_sq_q_sq_sum: f64,
    scale_sq_q_sq_count: usize,
    k_scale_sq_prefix: Vec<f64>,
    causal_sum: f64,
    causal_count: usize,
}

impl LayerQueryAcc {
    #[allow(clippy::cast_precision_loss)]
    fn q_rms(&self) -> f64 {
        if self.q_elems == 0 {
            0.0
        } else {
            (self.q_sq_sum / (self.q_elems as f64)).sqrt()
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn scale_sq_q_sq_mean(&self) -> f64 {
        if self.scale_sq_q_sq_count == 0 {
            0.0
        } else {
            self.scale_sq_q_sq_sum / (self.scale_sq_q_sq_count as f64)
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn scale_sq_q_sq_causal_mean(&self) -> f64 {
        if self.causal_count == 0 {
            0.0
        } else {
            self.causal_sum / (self.causal_count as f64)
        }
    }
}

/// Unified multi-layer KV cache coordinating exact contiguous, paged, quantized/KIVI,
/// and opt-in `SnapKV` backends under strict [`MemoryLedger`] accounting.
#[derive(Debug)]
pub struct ManagedKvCache {
    cfg: KvCacheConfig,
    num_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    record_query_stats: bool,
    query_acc: Vec<LayerQueryAcc>,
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
        if (cfg.precision != KvPrecision::F32
            || cfg.precision_schedule != KvPrecisionSchedule::Uniform)
            && cfg.mode == KvMode::Contiguous
        {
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
                for layer_idx in 0..model_cfg.num_hidden_layers {
                    let layer_precision = cfg.precision_schedule.precision_for_layer(
                        cfg.precision,
                        layer_idx,
                        model_cfg.num_hidden_layers,
                    );
                    layers.push(QuantizedLayerKvCache::new(
                        layer_precision,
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
            n_kv_heads: model_cfg.num_key_value_heads,
            head_dim: model_cfg.head_dim,
            record_query_stats: false,
            query_acc: vec![LayerQueryAcc::default(); model_cfg.num_hidden_layers],
            backend,
        })
    }

    /// Enables or disables lightweight per-layer Query-norm and GQA-aligned `P4`
    /// (`E[s_{l,t,h}^2 * mean_g ||Q_{l,t,g}||_2^2]`) accumulation during prefill.
    ///
    /// Disabled by default so normal inference incurs zero overhead.
    pub fn set_record_query_stats(&mut self, enabled: bool) {
        self.record_query_stats = enabled;
    }

    /// Wraps an existing [`PagedKvSession`] into a [`ManagedKvCache`] for running
    /// model inference directly on shared/prefix-cached block pools.
    pub fn from_paged_session(
        session: PagedKvSession,
        cfg: KvCacheConfig,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let num_layers = session.tables().len();
        let (n_kv_heads, head_dim) = if let Some(first_pool) = session.pools().first() {
            let guard = first_pool
                .lock()
                .map_err(|_| MnemosyneError::InternalStatePoisoned {
                    context: "ManagedKvCache::from_paged_session",
                })?;
            let pcfg = guard.config();
            (pcfg.n_kv_heads, pcfg.head_dim)
        } else {
            (0, 0)
        };
        Ok(Self {
            cfg: KvCacheConfig {
                mode: KvMode::Paged,
                ..cfg
            },
            num_layers,
            n_kv_heads,
            head_dim,
            record_query_stats: false,
            query_acc: vec![LayerQueryAcc::default(); num_layers],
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

    /// Updates the attention kernel mode (`StandardSdpa` vs `TiledOnlineSoftmax`).
    pub fn set_attention_mode(&mut self, mode: AttentionMode) {
        self.cfg.attention_mode = mode;
        if let CacheBackend::Contiguous(kv) = &mut self.backend {
            kv.set_attention_mode(mode);
        }
    }

    /// Returns the active [`KvPrecision`] for each Transformer layer.
    pub fn layer_precisions(&self) -> Vec<KvPrecision> {
        match &self.backend {
            CacheBackend::Contiguous(_)
            | CacheBackend::Paged { .. }
            | CacheBackend::SnapKv { .. } => vec![KvPrecision::F32; self.num_layers],
            CacheBackend::Quantized { layers, .. } => layers
                .iter()
                .map(QuantizedLayerKvCache::precision)
                .collect(),
        }
    }

    /// Per-layer KV dynamic-range summary for every layer.
    ///
    /// See [`QuantizedLayerKvCache::kv_range`]. Layers whose precision does
    /// not store a per-token scale are reported with a zero dynamic range
    /// rather than being omitted, so the vector always has one entry per
    /// layer and can be indexed by layer number.
    pub fn layer_kv_ranges(&self) -> Vec<LayerKvRange> {
        match &self.backend {
            CacheBackend::Contiguous(_)
            | CacheBackend::Paged { .. }
            | CacheBackend::SnapKv { .. } => (0..self.num_layers)
                .map(|layer| LayerKvRange {
                    layer,
                    precision: KvPrecision::F32,
                    k_scale_mean: 0.0,
                    k_scale_sq_mean: 0.0,
                    k_scale_sq_cvar10: 0.0,
                    k_scale_max: 0.0,
                    v_scale_mean: 0.0,
                    v_scale_max: 0.0,
                    k_outlier_factor: 0.0,
                    v_outlier_factor: 0.0,
                    k_rms: 0.0,
                    k_trimmed_max: 0.0,
                    k_p90_max: 0.0,
                    v_rms: 0.0,
                    v_trimmed_max: 0.0,
                    v_p90_max: 0.0,
                    q_rms: self.query_acc.get(layer).map_or(0.0, LayerQueryAcc::q_rms),
                    scale_q_rms: 0.0,
                    scale_sq_q_sq_mean: self
                        .query_acc
                        .get(layer)
                        .map_or(0.0, LayerQueryAcc::scale_sq_q_sq_mean),
                    scale_sq_q_sq_causal_mean: self
                        .query_acc
                        .get(layer)
                        .map_or(0.0, LayerQueryAcc::scale_sq_q_sq_causal_mean),
                })
                .collect(),
            CacheBackend::Quantized { layers, .. } => layers
                .iter()
                .enumerate()
                .map(|(layer, l)| {
                    let (k_mean, k_max, v_mean, v_max) =
                        l.kv_range().unwrap_or((0.0, 0.0, 0.0, 0.0));
                    let (k_of, v_of) = l.kv_outlier_factor().ok().flatten().unwrap_or((0.0, 0.0));
                    let k_sq = l.kv_scale_sq_mean().unwrap_or(0.0);
                    let k_cvar10 = l.kv_scale_sq_cvar(0.1).unwrap_or(0.0);
                    let profile = l.kv_channel_profile().ok().flatten().unwrap_or_default();
                    let q_acc = self.query_acc.get(layer);
                    let q_rms = q_acc.map_or(0.0, LayerQueryAcc::q_rms);
                    LayerKvRange {
                        layer,
                        precision: l.precision(),
                        k_scale_mean: k_mean,
                        k_scale_sq_mean: k_sq,
                        k_scale_sq_cvar10: k_cvar10,
                        k_scale_max: k_max,
                        v_scale_mean: v_mean,
                        v_scale_max: v_max,
                        k_outlier_factor: k_of,
                        v_outlier_factor: v_of,
                        k_rms: profile.k_rms,
                        k_trimmed_max: profile.k_trimmed_max,
                        k_p90_max: profile.k_p90_max,
                        v_rms: profile.v_rms,
                        v_trimmed_max: profile.v_trimmed_max,
                        v_p90_max: profile.v_p90_max,
                        q_rms,
                        scale_q_rms: k_mean * q_rms,
                        scale_sq_q_sq_mean: q_acc.map_or(0.0, LayerQueryAcc::scale_sq_q_sq_mean),
                        scale_sq_q_sq_causal_mean: q_acc
                            .map_or(0.0, LayerQueryAcc::scale_sq_q_sq_causal_mean),
                    }
                })
                .collect(),
        }
    }

    /// Fast metadata-only reader for per-layer KV quantization scales.
    ///
    /// Unlike [`Self::layer_kv_ranges`], this skips `kv_outlier_factor` and
    /// `kv_channel_profile` (which dequantize stored K/V payloads) and reads
    /// **only** the stored per-token, per-head scale metadata (`k_scale_mean`,
    /// `k_scale_sq_mean`, `k_scale_sq_cvar10`, `k_scale_max`, `v_scale_mean`, `v_scale_max`)
    /// plus any opt-in Query-aware accumulators (`q_rms`, `scale_q_rms`,
    /// `scale_sq_q_sq_mean`, `scale_sq_q_sq_causal_mean`).
    pub fn layer_kv_scales_only(&self) -> Vec<LayerKvRange> {
        match &self.backend {
            CacheBackend::Contiguous(_)
            | CacheBackend::Paged { .. }
            | CacheBackend::SnapKv { .. } => (0..self.num_layers)
                .map(|layer| LayerKvRange {
                    layer,
                    precision: KvPrecision::F32,
                    k_scale_mean: 0.0,
                    k_scale_sq_mean: 0.0,
                    k_scale_sq_cvar10: 0.0,
                    k_scale_max: 0.0,
                    v_scale_mean: 0.0,
                    v_scale_max: 0.0,
                    k_outlier_factor: 0.0,
                    v_outlier_factor: 0.0,
                    k_rms: 0.0,
                    k_trimmed_max: 0.0,
                    k_p90_max: 0.0,
                    v_rms: 0.0,
                    v_trimmed_max: 0.0,
                    v_p90_max: 0.0,
                    q_rms: self.query_acc.get(layer).map_or(0.0, LayerQueryAcc::q_rms),
                    scale_q_rms: 0.0,
                    scale_sq_q_sq_mean: self
                        .query_acc
                        .get(layer)
                        .map_or(0.0, LayerQueryAcc::scale_sq_q_sq_mean),
                    scale_sq_q_sq_causal_mean: self
                        .query_acc
                        .get(layer)
                        .map_or(0.0, LayerQueryAcc::scale_sq_q_sq_causal_mean),
                })
                .collect(),
            CacheBackend::Quantized { layers, .. } => layers
                .iter()
                .enumerate()
                .map(|(layer, l)| {
                    let (k_mean, k_max, v_mean, v_max) =
                        l.kv_range().unwrap_or((0.0, 0.0, 0.0, 0.0));
                    let k_sq = l.kv_scale_sq_mean().unwrap_or(0.0);
                    let k_cvar10 = l.kv_scale_sq_cvar(0.1).unwrap_or(0.0);
                    let q_acc = self.query_acc.get(layer);
                    let q_rms = q_acc.map_or(0.0, LayerQueryAcc::q_rms);
                    LayerKvRange {
                        layer,
                        precision: l.precision(),
                        k_scale_mean: k_mean,
                        k_scale_sq_mean: k_sq,
                        k_scale_sq_cvar10: k_cvar10,
                        k_scale_max: k_max,
                        v_scale_mean: v_mean,
                        v_scale_max: v_max,
                        k_outlier_factor: 0.0,
                        v_outlier_factor: 0.0,
                        k_rms: 0.0,
                        k_trimmed_max: 0.0,
                        k_p90_max: 0.0,
                        v_rms: 0.0,
                        v_trimmed_max: 0.0,
                        v_p90_max: 0.0,
                        q_rms,
                        scale_q_rms: k_mean * q_rms,
                        scale_sq_q_sq_mean: q_acc.map_or(0.0, LayerQueryAcc::scale_sq_q_sq_mean),
                        scale_sq_q_sq_causal_mean: q_acc
                            .map_or(0.0, LayerQueryAcc::scale_sq_q_sq_causal_mean),
                    }
                })
                .collect(),
        }
    }
    /// Reclaims idle physical blocks from `Paged` block pools back to [`MemoryLedger`].
    ///
    /// Returns the total number of reclaimed blocks across all layers (`0` for non-paged modes).
    pub fn reclaim_free_blocks(&mut self) -> Result<usize> {
        match &mut self.backend {
            CacheBackend::Paged { session, .. } => {
                let mut reclaimed = 0_usize;
                for pool in session.pools() {
                    let mut guard =
                        pool.lock()
                            .map_err(|_| MnemosyneError::InternalStatePoisoned {
                                context: "ManagedKvCache::reclaim_free_blocks",
                            })?;
                    reclaimed += guard.reclaim_free_blocks();
                }
                Ok(reclaimed)
            }
            CacheBackend::Contiguous(_)
            | CacheBackend::Quantized { .. }
            | CacheBackend::SnapKv { .. } => Ok(0),
        }
    }

    /// Tightens the `SnapKV` per-layer retained token budget and immediately compacts
    /// all layers, returning `(old_bytes, new_bytes)`.
    pub fn tighten_snapkv_budget(
        &mut self,
        new_max_tokens: usize,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<(usize, usize)> {
        match &mut self.backend {
            CacheBackend::SnapKv { layers, .. } => {
                let mut old_total = 0_usize;
                let mut new_total = 0_usize;
                for layer in layers {
                    let (old_b, new_b) = layer.tighten_budget(new_max_tokens, ledger)?;
                    old_total += old_b;
                    new_total += new_b;
                }
                if let Some(ref mut snap) = self.cfg.snapkv {
                    snap.max_cache_tokens = new_max_tokens;
                    snap.enabled = true;
                } else {
                    self.cfg.snapkv = Some(SnapKvConfig {
                        max_cache_tokens: new_max_tokens,
                        enabled: true,
                        ..SnapKvConfig::default()
                    });
                }
                Ok((old_total, new_total))
            }
            CacheBackend::Contiguous(_)
            | CacheBackend::Paged { .. }
            | CacheBackend::Quantized { .. } => Err(MnemosyneError::InvalidParameter {
                name: "kv_mode",
                reason: format!(
                    "tighten_snapkv_budget requires KvMode::SnapKv (active mode: {})",
                    self.cfg.mode.as_str()
                ),
            }),
        }
    }

    /// Dynamically transcodes all layers to `target_precision` under `schedule`,
    /// returning `(old_bytes, new_bytes)`.
    pub fn downgrade_precision_schedule(
        &mut self,
        target_precision: KvPrecision,
        schedule: KvPrecisionSchedule,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<(usize, usize)> {
        let num_layers = self.num_layers;
        for l_idx in 0..num_layers {
            if schedule.precision_for_layer(target_precision, l_idx, num_layers)
                == KvPrecision::Kivi2Bit
                && self.cfg.kivi_residual_len == 0
            {
                return Err(MnemosyneError::InvalidParameter {
                    name: "kivi_residual_len",
                    reason: "kivi_residual_len must be > 0".to_string(),
                });
            }
        }

        match &mut self.backend {
            CacheBackend::Quantized {
                layers, precision, ..
            } => {
                let mut old_total = 0_usize;
                let mut new_total = 0_usize;
                for (l_idx, layer) in layers.iter_mut().enumerate() {
                    let layer_target =
                        schedule.precision_for_layer(target_precision, l_idx, num_layers);
                    let (old_b, new_b) =
                        layer.transcode_to(layer_target, self.cfg.kivi_residual_len, ledger)?;
                    old_total += old_b;
                    new_total += new_b;
                }
                *precision = target_precision;
                self.cfg.precision = target_precision;
                self.cfg.precision_schedule = schedule;
                Ok((old_total, new_total))
            }
            CacheBackend::Contiguous(kv) => {
                if kv.current_len() > 0 {
                    return Err(MnemosyneError::InvalidParameter {
                        name: "kv_mode",
                        reason: "cannot transcode populated Contiguous KV cache; initialize with KvMode::Quantized (KvPrecision::F32) to support live precision downgrades".to_string(),
                    });
                }
                let old_bytes = kv.total_bytes();
                let mut new_layers = Vec::with_capacity(num_layers);
                for l_idx in 0..num_layers {
                    let layer_target =
                        schedule.precision_for_layer(target_precision, l_idx, num_layers);
                    new_layers.push(QuantizedLayerKvCache::new(
                        layer_target,
                        self.n_kv_heads,
                        self.head_dim,
                        self.cfg.kivi_residual_len,
                        ledger,
                    )?);
                }
                let new_scratch = ScratchWorkspace::new(ledger)?;
                self.backend = CacheBackend::Quantized {
                    layers: new_layers,
                    scratch: new_scratch,
                    precision: target_precision,
                };
                self.cfg.mode = KvMode::Quantized;
                self.cfg.precision = target_precision;
                self.cfg.precision_schedule = schedule;
                Ok((old_bytes, 0))
            }
            CacheBackend::Paged { .. } | CacheBackend::SnapKv { .. } => {
                Err(MnemosyneError::InvalidParameter {
                    name: "kv_mode",
                    reason: format!(
                        "downgrade_precision_schedule is not supported for KvMode::{}",
                        self.cfg.mode.as_str()
                    ),
                })
            }
        }
    }

    /// Resets cached tokens across all layers while keeping configuration.
    pub fn reset(&mut self) -> Result<()> {
        for acc in &mut self.query_acc {
            *acc = LayerQueryAcc::default();
        }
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
                if self.record_query_stats
                    && let Some(acc) = self.query_acc.get_mut(layer_idx)
                {
                    let q_contig = q_rot.contiguous()?;
                    let q_dims = q_contig.shape().dims();
                    if q_dims.len() == 4 && q_dims[0] == 1 && self.n_kv_heads > 0 {
                        let n_q = q_dims[1];
                        let new_len = q_dims[2];
                        let hd = q_dims[3];
                        let g_size = n_q / self.n_kv_heads;
                        if g_size > 0
                            && n_q % self.n_kv_heads == 0
                            && let Ok(q_data) = q_contig.as_contiguous_f32_slice()
                        {
                            let k_scales = layer.k_scales_slice();
                            let g_f64 = f64::from(u32::try_from(g_size).unwrap_or(u32::MAX));
                            let hd_f64 = f64::from(u32::try_from(hd).unwrap_or(u32::MAX));
                            if acc.k_scale_sq_prefix.len() != self.n_kv_heads {
                                acc.k_scale_sq_prefix.resize(self.n_kv_heads, 0.0);
                            }
                            for s in 0..new_len {
                                let tok = past_len + s;
                                let visible = f64::from(u32::try_from(tok + 1).unwrap_or(u32::MAX));
                                for kv_h in 0..self.n_kv_heads {
                                    let mut group_q_sq = 0.0_f64;
                                    for g in 0..g_size {
                                        let q_h = kv_h * g_size + g;
                                        let base = (q_h * new_len + s) * hd;
                                        for &val in &q_data[base..base + hd] {
                                            let vf = f64::from(val);
                                            group_q_sq += vf * vf;
                                        }
                                    }
                                    let mean_q_sq = group_q_sq / g_f64;
                                    acc.q_sq_sum += group_q_sq;
                                    acc.q_elems += g_size * hd;
                                    if let Some(scales) = k_scales
                                        && let Some(&sc) = scales.get(tok * self.n_kv_heads + kv_h)
                                    {
                                        let sc_sq = f64::from(sc) * f64::from(sc);
                                        acc.scale_sq_q_sq_sum += sc_sq * mean_q_sq;
                                        acc.scale_sq_q_sq_count += 1;
                                        acc.k_scale_sq_prefix[kv_h] += sc_sq;
                                        acc.causal_sum += mean_q_sq
                                            * (acc.k_scale_sq_prefix[kv_h] / (hd_f64 * visible));
                                        acc.causal_count += 1;
                                    }
                                }
                            }
                        }
                    }
                }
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
                let reported_precision = layers
                    .iter()
                    .map(QuantizedLayerKvCache::precision)
                    .max_by_key(|p| p.compression_rank())
                    .unwrap_or(*precision);
                KvRuntimeStats {
                    mode: KvMode::Quantized,
                    precision: reported_precision,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelArchitecture;
    use mnemosyne_core::{MemoryBudget, Shape};

    fn tiny_model_cfg(num_layers: usize) -> TransformerConfig {
        TransformerConfig {
            architecture: ModelArchitecture::Llama,
            vocab_size: 32,
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: num_layers,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 4,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_position_embeddings: 64,
            tie_word_embeddings: true,
            attention_bias: false,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            rotary_dim: 4,
            qk_norm: false,
            no_rope_layers: Vec::new(),
            rope_attention_scaling: 1.0,
        }
    }

    #[test]
    fn precision_schedule_parse_and_layer_mapping() {
        assert_eq!(
            KvPrecisionSchedule::parse("uniform").expect("uniform"),
            KvPrecisionSchedule::Uniform
        );
        assert_eq!(
            KvPrecisionSchedule::parse("pyramid-int8-4v").expect("4v"),
            KvPrecisionSchedule::Pyramid {
                edge: KvPrecision::Int8,
                interior: KvPrecision::Int8KInt4V,
            }
        );
        assert_eq!(
            KvPrecisionSchedule::parse("pyramid-int8-4").expect("4"),
            KvPrecisionSchedule::Pyramid {
                edge: KvPrecision::Int8,
                interior: KvPrecision::Int4,
            }
        );
        let kivi_sched =
            KvPrecisionSchedule::parse("pyramid-int8-kivi2").expect("pyramid-int8-kivi2");
        assert_eq!(kivi_sched.as_str(), "pyramid-int8-kivi2");

        let precs: Vec<_> = (0..4)
            .map(|l| kivi_sched.precision_for_layer(KvPrecision::F32, l, 4))
            .collect();
        assert_eq!(
            precs,
            vec![
                KvPrecision::Int8,
                KvPrecision::Kivi2Bit,
                KvPrecision::Kivi2Bit,
                KvPrecision::Int8,
            ]
        );
    }

    #[test]
    fn managed_kv_pyramid_downgrade_and_reclaim() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let m_cfg = tiny_model_cfg(4);

        // Start in Quantized F32 and append 4 tokens across all 4 layers
        let mut mkv = ManagedKvCache::new(
            &m_cfg,
            KvCacheConfig {
                mode: KvMode::Quantized,
                precision: KvPrecision::F32,
                kivi_residual_len: 4,
                ..KvCacheConfig::default()
            },
            &ledger,
        )
        .expect("mkv");
        assert_eq!(mkv.layer_precisions(), vec![KvPrecision::F32; 4]);

        let q = Tensor::from_vec(
            vec![0.1_f32; 64],
            Shape::from([1, 4, 4, 4]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("q");
        let k = Tensor::from_vec(
            vec![0.2_f32; 32],
            Shape::from([1, 2, 4, 4]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("k");
        let v = Tensor::from_vec(
            vec![0.3_f32; 32],
            Shape::from([1, 2, 4, 4]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("v");
        for l in 0..4 {
            let _ = mkv
                .append_and_attend_layer(l, &q, &k, &v, MemoryCategory::Activations, &ledger)
                .expect("append");
        }

        let sched = KvPrecisionSchedule::parse("pyramid-int8-4v").expect("sched");
        let (old_b, new_b) = mkv
            .downgrade_precision_schedule(KvPrecision::Int8, sched, &ledger)
            .expect("downgrade");
        assert!(old_b > new_b);
        assert_eq!(
            mkv.layer_precisions(),
            vec![
                KvPrecision::Int8,
                KvPrecision::Int8KInt4V,
                KvPrecision::Int8KInt4V,
                KvPrecision::Int8,
            ]
        );
        assert_eq!(mkv.stats().precision, KvPrecision::Int8KInt4V);
        assert_eq!(mkv.stats().total_reserved_bytes, new_b);
        assert_eq!(mkv.reclaim_free_blocks().expect("reclaim"), 0);

        // Empty Contiguous -> Quantized swap + set_attention_mode
        let mut contig =
            ManagedKvCache::new(&m_cfg, KvCacheConfig::default(), &ledger).expect("contig");
        contig.set_attention_mode(AttentionMode::TiledOnlineSoftmax);
        assert_eq!(contig.attention_mode(), AttentionMode::TiledOnlineSoftmax);
        let (c_old, c_new) = contig
            .downgrade_precision_schedule(KvPrecision::Int8, KvPrecisionSchedule::Uniform, &ledger)
            .expect("empty contig downgrade");
        assert!(c_old > 0);
        assert_eq!(c_new, 0);
        assert_eq!(contig.mode(), KvMode::Quantized);
        assert_eq!(contig.layer_precisions(), vec![KvPrecision::Int8; 4]);
    }

    #[test]
    fn layer_kv_scales_only_matches_full_ranges_without_dequantization() {
        let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
        let m_cfg = tiny_model_cfg(4);
        let mut mkv = ManagedKvCache::new(
            &m_cfg,
            KvCacheConfig {
                mode: KvMode::Quantized,
                precision: KvPrecision::Int8KInt4V,
                ..KvCacheConfig::default()
            },
            &ledger,
        )
        .expect("mkv");
        let q = Tensor::from_vec(
            vec![0.1_f32; 64],
            Shape::from([1, 4, 4, 4]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("q");
        for l in 0..4_u8 {
            let amp = (f32::from(l) + 1.0) * 1.5;
            let k_data: Vec<f32> = (0_u8..32).map(|i| amp * (f32::from(i % 7) - 3.0)).collect();
            let v_data: Vec<f32> = (0_u8..32)
                .map(|i| 0.25 * (f32::from(i % 5) - 2.0))
                .collect();
            let k = Tensor::from_vec(
                k_data,
                Shape::from([1, 2, 4, 4]),
                MemoryCategory::Activations,
                &ledger,
            )
            .expect("k");
            let v = Tensor::from_vec(
                v_data,
                Shape::from([1, 2, 4, 4]),
                MemoryCategory::Activations,
                &ledger,
            )
            .expect("v");
            let _ = mkv
                .append_and_attend_layer(
                    usize::from(l),
                    &q,
                    &k,
                    &v,
                    MemoryCategory::Activations,
                    &ledger,
                )
                .expect("append");
        }
        let full = mkv.layer_kv_ranges();
        let fast = mkv.layer_kv_scales_only();
        assert_eq!(full.len(), fast.len());
        for (a, b) in full.iter().zip(fast.iter()) {
            assert_eq!(a.layer, b.layer);
            assert_eq!(a.precision, b.precision);
            assert_eq!(a.k_scale_mean.to_bits(), b.k_scale_mean.to_bits());
            assert_eq!(a.k_scale_sq_mean.to_bits(), b.k_scale_sq_mean.to_bits());
            assert_eq!(a.k_scale_max.to_bits(), b.k_scale_max.to_bits());
            assert_eq!(a.v_scale_mean.to_bits(), b.v_scale_mean.to_bits());
            assert_eq!(a.v_scale_max.to_bits(), b.v_scale_max.to_bits());
            assert_eq!(b.k_rms.to_bits(), 0.0_f64.to_bits());
            assert_eq!(b.k_outlier_factor.to_bits(), 0.0_f64.to_bits());
        }
    }

    #[test]
    fn query_aware_p2_p3_p4_match_gqa_reference() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let m_cfg = tiny_model_cfg(2); // 4 Q heads, 2 KV heads (group size 2), head_dim 4
        let mut mkv = ManagedKvCache::new(
            &m_cfg,
            KvCacheConfig {
                mode: KvMode::Quantized,
                precision: KvPrecision::Int8KInt4V,
                ..KvCacheConfig::default()
            },
            &ledger,
        )
        .expect("mkv");
        mkv.set_record_query_stats(true);

        // Layer 0: Q head group 0 has norm^2 = 4.0 (all 1s), Q head group 1 has norm^2 = 16.0 (all 2s)
        // K head 0 has max_abs = 127.0 (scale = 1.0), K head 1 has max_abs = 254.0 (scale = 2.0)
        // seq_len = 1 -> expected q_rms = sqrt((2*4 + 2*16)/16) = sqrt(40/16) = sqrt(2.5)
        // expected S_0 = (1.0 + 2.0)/2 = 1.5, P3 = 1.5 * sqrt(2.5)
        // expected P4 = (1^2 * 4.0 + 2^2 * 16.0) / 2 = (4 + 64)/2 = 34.0
        let mut q0 = vec![1.0_f32; 16];
        for v in &mut q0[8..16] {
            *v = 2.0_f32;
        }
        let mut k0 = vec![0.0_f32; 8];
        k0[0] = 127.0;
        k0[4] = 254.0;
        let v0 = vec![1.0_f32; 8];
        let qt = Tensor::from_vec(
            q0,
            Shape::from([1, 4, 1, 4]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("q");
        let kt = Tensor::from_vec(
            k0,
            Shape::from([1, 2, 1, 4]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("k");
        let vt = Tensor::from_vec(
            v0,
            Shape::from([1, 2, 1, 4]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("v");
        let _ = mkv
            .append_and_attend_layer(0, &qt, &kt, &vt, MemoryCategory::Activations, &ledger)
            .expect("l0");

        let fast = mkv.layer_kv_scales_only();
        let r0 = fast[0];
        let expected_q_rms = 2.5_f64.sqrt();
        assert!((r0.k_scale_mean - 1.5).abs() < 1e-6);
        assert!((r0.q_rms - expected_q_rms).abs() < 1e-6);
        assert!((r0.scale_q_rms - 1.5 * expected_q_rms).abs() < 1e-6);
        assert!((r0.scale_sq_q_sq_mean - 34.0).abs() < 1e-5);
        assert_eq!(
            KvSelectionStatistic::parse("p4").expect("p4"),
            KvSelectionStatistic::ScaleSqQuerySq
        );
        assert_eq!(
            KvSelectionStatistic::parse("p3").expect("p3"),
            KvSelectionStatistic::ScaleQueryRms
        );
        assert_eq!(
            KvSelectionStatistic::parse("p2").expect("p2"),
            KvSelectionStatistic::QueryRms
        );
    }

    #[test]
    fn causal_prefix_query_and_rrf_pareto_match_reference() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        // 1 layer, 1 Q head, 1 KV head, head_dim = 2
        let mut m_cfg = tiny_model_cfg(1);
        m_cfg.num_attention_heads = 1;
        m_cfg.num_key_value_heads = 1;
        m_cfg.head_dim = 2;
        m_cfg.rotary_dim = 2;
        m_cfg.hidden_size = 2;
        let mut mkv = ManagedKvCache::new(
            &m_cfg,
            KvCacheConfig {
                mode: KvMode::Quantized,
                precision: KvPrecision::Int8KInt4V,
                ..KvCacheConfig::default()
            },
            &ledger,
        )
        .expect("mkv");
        mkv.set_record_query_stats(true);

        // 3 tokens with K scales [1, 2, 3] (max_abs = [127, 254, 381]) and ||Q_t||^2 = [4, 5, 6]
        // Matches revision_helpers.py::causal_uniform_score([1,2,3], [4,5,6], head_dim=2)
        // = (4*1/2 + 5*2.5/2 + 6*(14/3)/2) / 3 = (4 + 12.5 + 28) / 6 = 44.5 / 6 = 7.416666...
        let q_data = vec![2.0_f32, 0.0, 2.0, 1.0, 2.0, 2.0_f32.sqrt()];
        let k_data = vec![127.0_f32, 0.0, 254.0, 0.0, 381.0, 0.0];
        let v_data = vec![1.0_f32; 6];
        let qt = Tensor::from_vec(
            q_data,
            Shape::from([1, 1, 3, 2]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("q");
        let kt = Tensor::from_vec(
            k_data,
            Shape::from([1, 1, 3, 2]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("k");
        let vt = Tensor::from_vec(
            v_data,
            Shape::from([1, 1, 3, 2]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("v");
        let _ = mkv
            .append_and_attend_layer(0, &qt, &kt, &vt, MemoryCategory::Activations, &ledger)
            .expect("l0");

        let fast = mkv.layer_kv_scales_only();
        let expected_causal = (4.0 + 5.0 * 2.5 + 6.0 * (14.0 / 3.0)) / 6.0;
        assert!(
            (fast[0].scale_sq_q_sq_causal_mean - expected_causal).abs() < 1e-5,
            "got {} expected {}",
            fast[0].scale_sq_q_sq_causal_mean,
            expected_causal
        );

        // Check RRF & Pareto schedule determinism on 4 synthetic layers
        let ranges = vec![
            LayerKvRange {
                layer: 0,
                k_scale_mean: 1.0,
                ..LayerKvRange::default()
            },
            LayerKvRange {
                layer: 1,
                k_scale_mean: 3.0,
                ..LayerKvRange::default()
            },
            LayerKvRange {
                layer: 2,
                k_scale_mean: 2.0,
                ..LayerKvRange::default()
            },
            LayerKvRange {
                layer: 3,
                k_scale_mean: 4.0,
                ..LayerKvRange::default()
            },
        ];
        let rrf_sched = schedule_from_statistic(
            &ranges,
            KvSelectionStatistic::Rrf,
            KvPrecision::Int8KInt4V,
            KvPrecision::Int4,
            0.5,
        )
        .expect("rrf");
        assert_eq!(
            selected_layers(&rrf_sched, KvPrecision::Int8KInt4V),
            vec![0, 3]
        );

        let pareto_sched = schedule_from_statistic(
            &ranges,
            KvSelectionStatistic::Pareto,
            KvPrecision::Int8KInt4V,
            KvPrecision::Int4,
            0.5,
        )
        .expect("pareto");
        // Non-dominated front 1 is {L0 (1.0), L1 (3.0), L3 (4.0)}; top 2 by scale in front 1 are L3 and L1.
        assert_eq!(
            selected_layers(&pareto_sched, KvPrecision::Int8KInt4V),
            vec![1, 3]
        );
    }
}
