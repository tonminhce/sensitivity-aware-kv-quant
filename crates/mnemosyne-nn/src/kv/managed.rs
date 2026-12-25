//! [`ManagedKvCache`]: one interface over all KV storage backends.

use std::sync::{Arc, Mutex};

use mnemosyne_core::{MemoryCategory, MemoryLedger, MnemosyneError, Result, Tensor};
use mnemosyne_cpu::ScratchWorkspace;

use super::query_stats::LayerQueryStats;
use super::{
    BlockPool, BlockPoolConfig, KvCacheConfig, KvConditioner, KvMode, KvPrecision,
    KvPrecisionSchedule, LayerKvRange, PagedKvSession, QuantizedKvBytes, QuantizedLayerKvCache,
    SequenceBlockTable, SnapKvLayerKvCache,
};
use crate::config::TransformerConfig;
use crate::kv_cache::{AttentionMode, KvCache};

#[cfg(test)]
mod tests;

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
    n_kv_heads: usize,
    head_dim: usize,
    record_query_stats: bool,
    query_stats: Vec<LayerQueryStats>,
    backend: CacheBackend,
}

fn invalid_mode(reason: String) -> MnemosyneError {
    MnemosyneError::InvalidParameter {
        name: "kv_mode",
        reason,
    }
}

fn missing_layer(kind: &str, layer_idx: usize) -> MnemosyneError {
    MnemosyneError::InvalidParameter {
        name: "layer_idx",
        reason: format!("missing {kind} KV layer {layer_idx}"),
    }
}

/// Empty quantized caches for all layers, with the precisions given by the schedule in `cfg`.
fn quantized_layers(
    cfg: &KvCacheConfig,
    num_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    ledger: &Arc<MemoryLedger>,
) -> Result<Vec<QuantizedLayerKvCache>> {
    (0..num_layers)
        .map(|layer_idx| {
            QuantizedLayerKvCache::new(
                cfg.precision_schedule
                    .precision_for_layer(cfg.precision, layer_idx, num_layers),
                n_kv_heads,
                head_dim,
                cfg.kivi_residual_len,
                ledger,
            )
        })
        .collect()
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
        let num_layers = model_cfg.num_hidden_layers;
        let n_kv_heads = model_cfg.num_key_value_heads;
        let head_dim = model_cfg.head_dim;
        let backend = match cfg.mode {
            KvMode::Contiguous => {
                let mut kv = KvCache::new(model_cfg, cfg.max_seq_len, ledger)?;
                kv.set_attention_mode(cfg.attention_mode);
                CacheBackend::Contiguous(kv)
            }
            KvMode::Paged => {
                let pool_cfg = BlockPoolConfig {
                    block_size: cfg.page_block_size,
                    n_kv_heads,
                    head_dim,
                    max_blocks: None,
                };
                let pools = (0..num_layers)
                    .map(|_| Ok(Arc::new(Mutex::new(BlockPool::new(pool_cfg, ledger)?))))
                    .collect::<Result<_>>()?;
                CacheBackend::Paged {
                    session: PagedKvSession::new(0, pools)?,
                    scratch: ScratchWorkspace::new(ledger)?,
                }
            }
            KvMode::Quantized => CacheBackend::Quantized {
                layers: quantized_layers(&cfg, num_layers, n_kv_heads, head_dim, ledger)?,
                scratch: ScratchWorkspace::new(ledger)?,
            },
            KvMode::SnapKv => {
                let snap_cfg = cfg.snapkv.unwrap_or_default();
                CacheBackend::SnapKv {
                    layers: (0..num_layers)
                        .map(|_| SnapKvLayerKvCache::new(snap_cfg, n_kv_heads, head_dim, ledger))
                        .collect::<Result<_>>()?,
                    scratch: ScratchWorkspace::new(ledger)?,
                }
            }
        };
        Ok(Self {
            cfg,
            num_layers,
            n_kv_heads,
            head_dim,
            record_query_stats: false,
            query_stats: vec![LayerQueryStats::default(); num_layers],
            backend,
        })
    }

    /// Stores all layers through the maps in `conditioner`; see
    /// [`QuantizedLayerKvCache::set_conditioner`]. Needs an empty quantized cache.
    pub fn set_conditioner(&mut self, conditioner: &Arc<KvConditioner>) -> Result<()> {
        let CacheBackend::Quantized { layers, .. } = &mut self.backend else {
            return Err(invalid_mode(
                "a conditioner needs a quantized cache".to_string(),
            ));
        };
        if conditioner.dims().0 != layers.len() {
            return Err(invalid_mode(format!(
                "conditioner has {} layers, the cache {}",
                conditioner.dims().0,
                layers.len()
            )));
        }
        for (i, layer) in layers.iter_mut().enumerate() {
            layer.set_conditioner(Arc::clone(conditioner), i)?;
        }
        Ok(())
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
            query_stats: vec![LayerQueryStats::default(); num_layers],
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
        let mut ranges = self.layer_kv_scales_only();
        if let CacheBackend::Quantized { layers, .. } = &self.backend {
            for (range, layer) in ranges.iter_mut().zip(layers) {
                (range.k_outlier_factor, range.v_outlier_factor) = layer
                    .kv_outlier_factor()
                    .ok()
                    .flatten()
                    .unwrap_or((0.0, 0.0));
                let profile = layer
                    .kv_channel_profile()
                    .ok()
                    .flatten()
                    .unwrap_or_default();
                range.k_rms = profile.k_rms;
                range.k_trimmed_max = profile.k_trimmed_max;
                range.k_p90_max = profile.k_p90_max;
                range.v_rms = profile.v_rms;
                range.v_trimmed_max = profile.v_trimmed_max;
                range.v_p90_max = profile.v_p90_max;
            }
        }
        ranges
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
        let mut ranges: Vec<LayerKvRange> = self
            .layer_precisions()
            .into_iter()
            .zip(&self.query_stats)
            .enumerate()
            .map(|(layer, (precision, query))| LayerKvRange {
                layer,
                precision,
                q_rms: query.q_rms(),
                scale_sq_q_sq_mean: query.scale_sq_q_sq_mean(),
                scale_sq_q_sq_causal_mean: query.scale_sq_q_sq_causal_mean(),
                ..LayerKvRange::default()
            })
            .collect();
        if let CacheBackend::Quantized { layers, .. } = &self.backend {
            for (range, layer) in ranges.iter_mut().zip(layers) {
                (
                    range.k_scale_mean,
                    range.k_scale_max,
                    range.v_scale_mean,
                    range.v_scale_max,
                ) = layer.kv_range().unwrap_or((0.0, 0.0, 0.0, 0.0));
                range.k_scale_sq_mean = layer.kv_scale_sq_mean().unwrap_or(0.0);
                range.k_scale_sq_cvar10 = layer.kv_scale_sq_cvar(0.1).unwrap_or(0.0);
                range.scale_q_rms = range.k_scale_mean * range.q_rms;
            }
        }
        ranges
    }

    /// Reclaims idle physical blocks from `Paged` block pools back to [`MemoryLedger`].
    ///
    /// Returns the total number of reclaimed blocks across all layers (`0` for non-paged modes).
    pub fn reclaim_free_blocks(&mut self) -> Result<usize> {
        let CacheBackend::Paged { session, .. } = &mut self.backend else {
            return Ok(0);
        };
        let mut reclaimed = 0_usize;
        for pool in session.pools() {
            reclaimed += pool
                .lock()
                .map_err(|_| MnemosyneError::InternalStatePoisoned {
                    context: "ManagedKvCache::reclaim_free_blocks",
                })?
                .reclaim_free_blocks();
        }
        Ok(reclaimed)
    }

    /// Tightens the `SnapKV` per-layer retained token budget and immediately compacts
    /// all layers, returning `(old_bytes, new_bytes)`.
    pub fn tighten_snapkv_budget(
        &mut self,
        new_max_tokens: usize,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<(usize, usize)> {
        let CacheBackend::SnapKv { layers, .. } = &mut self.backend else {
            return Err(invalid_mode(format!(
                "tighten_snapkv_budget requires KvMode::SnapKv (active mode: {})",
                self.cfg.mode.as_str()
            )));
        };
        let (mut old_total, mut new_total) = (0_usize, 0_usize);
        for layer in layers {
            let (old_bytes, new_bytes) = layer.tighten_budget(new_max_tokens, ledger)?;
            old_total += old_bytes;
            new_total += new_bytes;
        }
        let snap = self.cfg.snapkv.get_or_insert_default();
        snap.max_cache_tokens = new_max_tokens;
        snap.enabled = true;
        Ok((old_total, new_total))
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
        let layer_target =
            |layer_idx| schedule.precision_for_layer(target_precision, layer_idx, num_layers);
        let conditioned = matches!(&self.backend, CacheBackend::Quantized { layers, .. }
            if layers.iter().any(QuantizedLayerKvCache::is_conditioned));
        if (self.cfg.kivi_residual_len == 0 || conditioned)
            && (0..num_layers).any(|l| layer_target(l) == KvPrecision::Kivi2Bit)
        {
            return Err(MnemosyneError::InvalidParameter {
                name: "kivi_residual_len",
                reason: "kivi_residual_len must be > 0 and no conditioner may be set".to_string(),
            });
        }
        let new_cfg = KvCacheConfig {
            mode: KvMode::Quantized,
            precision: target_precision,
            precision_schedule: schedule,
            ..self.cfg
        };

        let bytes = match &mut self.backend {
            CacheBackend::Quantized { layers, .. } => {
                let (mut old_total, mut new_total) = (0_usize, 0_usize);
                for (layer_idx, layer) in layers.iter_mut().enumerate() {
                    let (old_bytes, new_bytes) = layer.transcode_to(
                        layer_target(layer_idx),
                        self.cfg.kivi_residual_len,
                        ledger,
                    )?;
                    old_total += old_bytes;
                    new_total += new_bytes;
                }
                (old_total, new_total)
            }
            CacheBackend::Contiguous(kv) => {
                if kv.current_len() > 0 {
                    return Err(invalid_mode(
                        "cannot transcode populated Contiguous KV cache; initialize with KvMode::Quantized (KvPrecision::F32) to support live precision downgrades".to_string(),
                    ));
                }
                let old_bytes = kv.total_bytes();
                self.backend = CacheBackend::Quantized {
                    layers: quantized_layers(
                        &new_cfg,
                        num_layers,
                        self.n_kv_heads,
                        self.head_dim,
                        ledger,
                    )?,
                    scratch: ScratchWorkspace::new(ledger)?,
                };
                (old_bytes, 0)
            }
            CacheBackend::Paged { .. } | CacheBackend::SnapKv { .. } => {
                return Err(invalid_mode(format!(
                    "downgrade_precision_schedule is not supported for KvMode::{}",
                    self.cfg.mode.as_str()
                )));
            }
        };
        self.cfg = new_cfg;
        Ok(bytes)
    }

    /// Resets cached tokens across all layers while keeping configuration.
    pub fn reset(&mut self) -> Result<()> {
        self.query_stats.fill(LayerQueryStats::default());
        match &mut self.backend {
            CacheBackend::Contiguous(kv) => kv.reset(),
            CacheBackend::Paged { session, .. } => session.reset()?,
            CacheBackend::Quantized { layers, .. } => {
                layers.iter_mut().for_each(QuantizedLayerKvCache::reset);
            }
            CacheBackend::SnapKv { layers, .. } => {
                layers.iter_mut().for_each(SnapKvLayerKvCache::reset);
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
                let (layer, scratch) = kv
                    .layer_and_scratch_mut(layer_idx)
                    .ok_or_else(|| missing_layer("contiguous", layer_idx))?;
                let past_len = layer.append(k_rot, v)?;
                layer.sdpa_with_scratch(q_rot, past_len, None, scratch, category, ledger)
            }
            CacheBackend::Paged { session, scratch } => {
                session.append_and_sdpa(layer_idx, q_rot, k_rot, v, scratch, category, ledger)
            }
            CacheBackend::Quantized { layers, scratch } => {
                let layer = layers
                    .get_mut(layer_idx)
                    .ok_or_else(|| missing_layer("quantized", layer_idx))?;
                if self.record_query_stats && layer.is_conditioned() {
                    return Err(invalid_mode(
                        "query statistics compare raw Queries with mapped Key scales".to_string(),
                    ));
                }
                let past_len = layer.append(k_rot, v)?;
                if self.record_query_stats {
                    self.query_stats[layer_idx].record(
                        q_rot,
                        layer.k_scales_slice(),
                        self.n_kv_heads,
                        past_len,
                    )?;
                }
                layer.sdpa(q_rot, past_len, None, scratch, category, ledger)
            }
            CacheBackend::SnapKv { layers, scratch } => layers
                .get_mut(layer_idx)
                .ok_or_else(|| missing_layer("SnapKV", layer_idx))?
                .append_and_sdpa(q_rot, k_rot, v, None, scratch, category, ledger),
        }
    }

    /// Aggregates memory, eviction, and byte-per-token telemetry across all layers.
    #[allow(clippy::cast_precision_loss)]
    pub fn stats(&self) -> KvRuntimeStats {
        let mut precision = KvPrecision::F32;
        let mut bytes = QuantizedKvBytes::default();
        let mut evicted_tokens = 0;
        match &self.backend {
            CacheBackend::Contiguous(kv) => bytes.payload_bytes = kv.total_bytes(),
            CacheBackend::Paged { session, .. } => {
                bytes.payload_bytes = session.total_pool_reserved_bytes();
            }
            CacheBackend::Quantized { layers, .. } => {
                for layer in layers {
                    let layer_bytes = layer.byte_breakdown();
                    bytes.payload_bytes += layer_bytes.payload_bytes;
                    bytes.metadata_bytes += layer_bytes.metadata_bytes;
                    bytes.residual_bytes += layer_bytes.residual_bytes;
                }
                precision = layers
                    .iter()
                    .map(QuantizedLayerKvCache::precision)
                    .max_by_key(|p| p.compression_rank())
                    .unwrap_or(self.cfg.precision);
            }
            CacheBackend::SnapKv { layers, .. } => {
                for layer in layers {
                    let metadata = layer.retained_len() * std::mem::size_of::<usize>();
                    bytes.metadata_bytes += metadata;
                    bytes.payload_bytes += layer.reserved_bytes().saturating_sub(metadata);
                }
                evicted_tokens = layers.first().map_or(0, |l| l.telemetry().evicted_tokens);
            }
        }
        let logical_tokens = self.rope_position();
        let total_reserved_bytes = bytes.total();
        KvRuntimeStats {
            mode: self.cfg.mode,
            precision,
            attention_mode: self.cfg.attention_mode,
            logical_tokens,
            physical_tokens: self.retained_len(),
            payload_bytes: bytes.payload_bytes,
            metadata_bytes: bytes.metadata_bytes,
            residual_bytes: bytes.residual_bytes,
            total_reserved_bytes,
            evicted_tokens,
            kv_bytes_per_logical_token: (total_reserved_bytes as f64)
                / (logical_tokens.max(1) as f64),
        }
    }
}
