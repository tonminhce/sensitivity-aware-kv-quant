//! Phase 9D: `SnapKV`-style context compression with explicit original `RoPE`
//! position tracking and opt-in reversible eviction policies.
//!
//! Important architectural invariant: evicted tokens MUST NEVER reset or alter the
//! model's logical sequence cursor. [`SnapKvLayerKvCache`] tracks:
//! - `next_rope_position`: total logical tokens ingested (strictly monotonic), so
//!   all future `RoPE` rotations apply their true absolute position IDs.
//! - `original_positions[slot]`: absolute logical sequence position of each retained
//!   KV entry so causal masking tests `original_positions[slot] <= query_rope_pos`.

use std::sync::Arc;

use mnemosyne_core::{
    DType, Device, MemoryCategory, MemoryLedger, MemoryReservation, MnemosyneError, Result, Shape,
    Tensor,
};
use mnemosyne_cpu::{ScratchWorkspace, active_kernel_tier, axpy_f32_with_tier, dot_f32_with_tier};

/// Experimental `SnapKV`-style KV cache compression configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SnapKvConfig {
    /// Target maximum retained KV slots per layer after eviction (`max_cache_tokens > 0`).
    pub max_cache_tokens: usize,
    /// Trailing local observation window always protected from eviction.
    pub window_size: usize,
    /// Leading attention-sink tokens always protected from eviction.
    pub sink_tokens: usize,
    /// Symmetric 1D max-pooling kernel width applied to prefix attention importance scores.
    pub pool_kernel_size: usize,
    /// When `false`, eviction is disabled and this cache behaves reversibly (exact lossless).
    pub enabled: bool,
}

impl Default for SnapKvConfig {
    fn default() -> Self {
        Self {
            max_cache_tokens: 512,
            window_size: 32,
            sink_tokens: 4,
            pool_kernel_size: 5,
            enabled: true,
        }
    }
}

impl SnapKvConfig {
    /// Validates `SnapKV` parameters (`max_cache_tokens > sink_tokens + window_size`).
    pub fn validate(self) -> Result<()> {
        if self.max_cache_tokens == 0 || self.pool_kernel_size == 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "snapkv_config",
                reason: "max_cache_tokens and pool_kernel_size must be > 0".to_string(),
            });
        }
        let protected = self.sink_tokens.saturating_add(self.window_size);
        if self.enabled && protected > self.max_cache_tokens {
            return Err(MnemosyneError::InvalidParameter {
                name: "snapkv_config",
                reason: format!(
                    "sink_tokens ({}) + window_size ({}) = {protected} exceeds max_cache_tokens ({})",
                    self.sink_tokens, self.window_size, self.max_cache_tokens
                ),
            });
        }
        Ok(())
    }
}

/// Telemetry emitted by [`SnapKvLayerKvCache`] describing eviction behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompressionTelemetry {
    /// Monotonic logical sequence position (`total_tokens_seen`).
    pub total_tokens_seen: usize,
    /// Physical KV slots currently retained in this layer.
    pub retained_tokens: usize,
    /// Total tokens evicted across all compression events.
    pub evicted_tokens: usize,
    /// Number of compaction passes executed.
    pub compression_events: usize,
    /// Whether eviction is enabled (disabling provides exact lossless baseline comparison).
    pub compression_enabled: bool,
}

/// `SnapKV` per-layer KV cache preserving exact `original_positions` per retained slot
/// and monotonic `next_rope_position`.
#[derive(Debug)]
pub struct SnapKvLayerKvCache {
    cfg: SnapKvConfig,
    n_kv_heads: usize,
    head_dim: usize,
    k_slots: Vec<f32>,
    v_slots: Vec<f32>,
    original_positions: Vec<usize>,
    next_rope_position: usize,
    evicted_tokens: usize,
    compression_events: usize,
    reservation: MemoryReservation,
}

impl SnapKvLayerKvCache {
    /// Allocates an empty `SnapKV` layer cache tracked in `MemoryLedger`.
    pub fn new(
        cfg: SnapKvConfig,
        n_kv_heads: usize,
        head_dim: usize,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        cfg.validate()?;
        if n_kv_heads == 0 || head_dim == 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "snapkv_layer",
                reason: "n_kv_heads and head_dim must be > 0".to_string(),
            });
        }
        let reservation = ledger.try_reserve(MemoryCategory::KvCache, 0)?;
        Ok(Self {
            cfg,
            n_kv_heads,
            head_dim,
            k_slots: Vec::new(),
            v_slots: Vec::new(),
            original_positions: Vec::new(),
            next_rope_position: 0,
            evicted_tokens: 0,
            compression_events: 0,
            reservation,
        })
    }

    /// Monotonic logical `RoPE` position for the next incoming token.
    pub const fn next_rope_position(&self) -> usize {
        self.next_rope_position
    }

    /// Current physically retained token count.
    pub fn retained_len(&self) -> usize {
        self.original_positions.len()
    }

    /// Retained absolute `RoPE` positions ordered chronologically.
    pub fn original_positions(&self) -> &[usize] {
        &self.original_positions
    }

    /// Current compression telemetry.
    pub fn telemetry(&self) -> CompressionTelemetry {
        CompressionTelemetry {
            total_tokens_seen: self.next_rope_position,
            retained_tokens: self.original_positions.len(),
            evicted_tokens: self.evicted_tokens,
            compression_events: self.compression_events,
            compression_enabled: self.cfg.enabled,
        }
    }

    /// Byte count of retained K/V slots + position index metadata.
    pub fn reserved_bytes(&self) -> usize {
        self.reservation.reserved_bytes()
    }

    fn current_bytes(&self) -> usize {
        (self.k_slots.len() + self.v_slots.len()) * std::mem::size_of::<f32>()
            + self.original_positions.len() * std::mem::size_of::<usize>()
    }

    fn sync_reservation(&mut self) -> Result<()> {
        let target = self.current_bytes();
        let cur = self.reservation.reserved_bytes();
        if target > cur {
            self.reservation.try_grow(target - cur)?;
        } else if target < cur {
            self.reservation.try_shrink_to(target)?;
        }
        Ok(())
    }

    /// Enables or disables eviction dynamically (reversible policy support).
    pub fn set_enabled(&mut self, enabled: bool) -> Result<()> {
        let mut next = self.cfg;
        next.enabled = enabled;
        next.validate()?;
        self.cfg = next;
        Ok(())
    }

    /// Tightens the `SnapKV` retained token budget to `new_max_cache_tokens`,
    /// immediately compacting retained slots (preserving `sink_tokens`, the
    /// most-recent middle slots up to budget, and trailing `window_size`,
    /// keeping `original_positions` sorted and `next_rope_position` intact)
    /// and releasing freed capacity back to [`MemoryLedger`].
    pub fn tighten_budget(
        &mut self,
        new_max_cache_tokens: usize,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<(usize, usize)> {
        let _ = ledger;
        let mut next_cfg = self.cfg;
        next_cfg.max_cache_tokens = new_max_cache_tokens;
        next_cfg.enabled = true;
        next_cfg.validate()?;
        self.cfg = next_cfg;

        let old_bytes = self.reservation.reserved_bytes();
        let total = self.original_positions.len();
        if total > new_max_cache_tokens {
            let sinks = self.cfg.sink_tokens.min(total);
            let window = self.cfg.window_size.min(total.saturating_sub(sinks));
            let win_start = total - window;
            let middle_count = win_start.saturating_sub(sinks);
            let keep_middle = new_max_cache_tokens
                .saturating_sub(sinks + window)
                .min(middle_count);
            let mid_start = win_start - keep_middle;
            let kept_count = sinks + keep_middle + window;
            let stride = self.n_kv_heads * self.head_dim;

            let mut new_k = Vec::with_capacity(kept_count * stride);
            let mut new_v = Vec::with_capacity(kept_count * stride);
            let mut new_pos = Vec::with_capacity(kept_count);

            if sinks > 0 {
                new_k.extend_from_slice(&self.k_slots[..sinks * stride]);
                new_v.extend_from_slice(&self.v_slots[..sinks * stride]);
                new_pos.extend_from_slice(&self.original_positions[..sinks]);
            }
            if keep_middle > 0 {
                new_k.extend_from_slice(&self.k_slots[mid_start * stride..win_start * stride]);
                new_v.extend_from_slice(&self.v_slots[mid_start * stride..win_start * stride]);
                new_pos.extend_from_slice(&self.original_positions[mid_start..win_start]);
            }
            if window > 0 {
                new_k.extend_from_slice(&self.k_slots[win_start * stride..total * stride]);
                new_v.extend_from_slice(&self.v_slots[win_start * stride..total * stride]);
                new_pos.extend_from_slice(&self.original_positions[win_start..total]);
            }

            let evicted = total.saturating_sub(new_pos.len());
            self.k_slots = new_k;
            self.v_slots = new_v;
            self.original_positions = new_pos;
            self.evicted_tokens += evicted;
            self.compression_events += 1;
        }

        self.k_slots.shrink_to_fit();
        self.v_slots.shrink_to_fit();
        self.original_positions.shrink_to_fit();

        let new_bytes = self.current_bytes();
        self.reservation.try_shrink_to(new_bytes)?;
        Ok((old_bytes, new_bytes))
    }

    /// Clears retained tokens and resets monotonic cursor back to `0`.
    pub fn reset(&mut self) {
        self.k_slots.clear();
        self.v_slots.clear();
        self.original_positions.clear();
        self.next_rope_position = 0;
        self.evicted_tokens = 0;
        self.compression_events = 0;
        let _ = self.sync_reservation();
    }

    /// Appends `[1, n_kv_heads, new_len, head_dim]`, runs attention using `q_rot`,
    /// and then compresses retained KV entries via `SnapKV` observation-window scoring
    /// whenever `enabled && retained_len() > max_cache_tokens`.
    #[allow(
        clippy::cast_precision_loss,
        clippy::too_many_arguments,
        clippy::too_many_lines
    )]
    pub fn append_and_sdpa(
        &mut self,
        q: &Tensor,
        k_new: &Tensor,
        v_new: &Tensor,
        scale: Option<f32>,
        scratch: &mut ScratchWorkspace,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        for (t, name) in [(q, "q"), (k_new, "k_new"), (v_new, "v_new")] {
            if t.device() != Device::Cpu {
                return Err(MnemosyneError::UnsupportedDevice {
                    device: t.device(),
                    reason: "SnapKvLayerKvCache requires Device::Cpu",
                });
            }
            if t.dtype() != DType::F32 {
                return Err(MnemosyneError::UnsupportedDType {
                    dtype: t.dtype(),
                    operation: "snapkv_append_and_sdpa",
                });
            }
            let d = t.shape().dims();
            let expected_heads = if name == "q" {
                d.get(1).copied().unwrap_or(0)
            } else {
                self.n_kv_heads
            };
            if d.len() != 4 || d[0] != 1 || d[1] != expected_heads || d[3] != self.head_dim {
                return Err(MnemosyneError::IncompatibleShape {
                    from: d.to_vec(),
                    to: vec![
                        1,
                        expected_heads,
                        d.get(2).copied().unwrap_or(0),
                        self.head_dim,
                    ],
                    reason: format!("SnapKV {name} invalid shape"),
                });
            }
        }
        let n_q_heads = q.shape().dims()[1];
        let q_len = q.shape().dims()[2];
        let new_len = k_new.shape().dims()[2];
        if new_len != v_new.shape().dims()[2] || (new_len > 0 && q_len != new_len) {
            return Err(MnemosyneError::IncompatibleShape {
                from: q.shape().dims().to_vec(),
                to: k_new.shape().dims().to_vec(),
                reason: "SnapKV q/k_new/v_new sequence lengths must agree".to_string(),
            });
        }
        if n_q_heads == 0 || n_q_heads % self.n_kv_heads != 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "n_q_heads",
                reason: "n_q_heads must be divisible by n_kv_heads".to_string(),
            });
        }

        let past_rope_pos = self.next_rope_position;
        if new_len > 0 {
            let add_bytes =
                new_len * (self.n_kv_heads * self.head_dim * 2 * 4 + std::mem::size_of::<usize>());
            self.reservation.try_grow(add_bytes)?;
            let kc = k_new.contiguous()?;
            let vc = v_new.contiguous()?;
            let k_data = kc.as_contiguous_f32_slice()?;
            let v_data = vc.as_contiguous_f32_slice()?;
            for s in 0..new_len {
                for h in 0..self.n_kv_heads {
                    let off = (h * new_len + s) * self.head_dim;
                    self.k_slots
                        .extend_from_slice(&k_data[off..off + self.head_dim]);
                    self.v_slots
                        .extend_from_slice(&v_data[off..off + self.head_dim]);
                }
                self.original_positions.push(past_rope_pos + s);
            }
            self.next_rope_position += new_len;
        }

        // Execute causal attention BEFORE evicting so current step observes full unpruned context,
        // and track aggregated attention importance over the observation tail if compression is needed!
        let retained_now = self.original_positions.len();
        let need_compress = self.cfg.enabled && retained_now > self.cfg.max_cache_tokens;
        let obs_count = if need_compress {
            q_len.min(self.cfg.window_size).max(1)
        } else {
            0
        };
        let obs_q_start = q_len.saturating_sub(obs_count);
        let mut importance = if need_compress {
            vec![0.0_f32; retained_now]
        } else {
            Vec::new()
        };

        let attn_scale = scale.unwrap_or_else(|| 1.0_f32 / (self.head_dim as f32).sqrt());
        let n_rep = n_q_heads / self.n_kv_heads;
        let qc = q.contiguous()?;
        let q_data = qc.as_contiguous_f32_slice()?;
        let scores = scratch.as_mut_slice(retained_now)?;
        let tier = active_kernel_tier();

        let out_tensor = Tensor::from_f32_writer(
            Shape::from([1, n_q_heads, q_len, self.head_dim]),
            category,
            ledger,
            |out| {
                if out.is_empty() {
                    return Ok(());
                }
                if retained_now == 0 {
                    out.fill(f32::NAN);
                    return Ok(());
                }
                for q_h in 0..n_q_heads {
                    let kv_h = q_h / n_rep;
                    for q_pos in 0..q_len {
                        let q_vec = &q_data[(q_h * q_len + q_pos) * self.head_dim
                            ..(q_h * q_len + q_pos + 1) * self.head_dim];
                        let q_abs_pos = past_rope_pos + q_pos;
                        let mut max_score = f32::NEG_INFINITY;
                        let mut has_nan = false;

                        for (slot, slot_score) in scores[..retained_now].iter_mut().enumerate() {
                            if self.original_positions[slot] > q_abs_pos {
                                *slot_score = f32::NEG_INFINITY;
                            } else {
                                let k_off = (slot * self.n_kv_heads + kv_h) * self.head_dim;
                                let s = dot_f32_with_tier(
                                    q_vec,
                                    &self.k_slots[k_off..k_off + self.head_dim],
                                    tier,
                                ) * attn_scale;
                                *slot_score = s;
                                if s.is_nan() {
                                    has_nan = true;
                                } else if s > max_score {
                                    max_score = s;
                                }
                            }
                        }

                        let out_row = &mut out[(q_h * q_len + q_pos) * self.head_dim
                            ..(q_h * q_len + q_pos + 1) * self.head_dim];
                        if has_nan || max_score == f32::INFINITY {
                            out_row.fill(f32::NAN);
                            continue;
                        }
                        if max_score == f32::NEG_INFINITY {
                            out_row.fill(0.0);
                            continue;
                        }

                        let mut exp_sum = 0.0_f32;
                        for sc in &mut scores[..retained_now] {
                            let e = (*sc - max_score).exp();
                            *sc = e;
                            exp_sum += e;
                        }
                        let inv_sum = 1.0_f32 / exp_sum;
                        out_row.fill(0.0);

                        let collect_imp = need_compress && q_pos >= obs_q_start;
                        for (slot, &w) in scores[..retained_now].iter().enumerate() {
                            let prob = w * inv_sum;
                            if collect_imp {
                                importance[slot] += prob;
                            }
                            if prob == 0.0 {
                                continue;
                            }
                            let v_off = (slot * self.n_kv_heads + kv_h) * self.head_dim;
                            axpy_f32_with_tier(
                                prob,
                                &self.v_slots[v_off..v_off + self.head_dim],
                                out_row,
                                tier,
                            );
                        }
                    }
                }
                Ok(())
            },
        )?;

        if need_compress {
            self.compress_with_scores(&importance)?;
        }

        Ok(out_tensor)
    }

    fn compress_with_scores(&mut self, importance: &[f32]) -> Result<()> {
        let total = self.original_positions.len();
        if total <= self.cfg.max_cache_tokens {
            return Ok(());
        }

        let sinks = self.cfg.sink_tokens.min(total);
        let window = self.cfg.window_size.min(total.saturating_sub(sinks));
        let win_start = total - window;
        let middle_count = win_start.saturating_sub(sinks);
        let keep_middle = self
            .cfg
            .max_cache_tokens
            .saturating_sub(sinks + window)
            .min(middle_count);

        let mut keep_indices = Vec::with_capacity(self.cfg.max_cache_tokens);
        keep_indices.extend(0..sinks);

        if keep_middle > 0 && middle_count > 0 {
            let radius = self.cfg.pool_kernel_size / 2;
            let mut pooled: Vec<(usize, f32)> = (sinks..win_start)
                .map(|idx| {
                    let lo = idx.saturating_sub(radius).max(sinks);
                    let hi = (idx + radius + 1).min(win_start);
                    let m = importance[lo..hi]
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    (idx, m)
                })
                .collect();
            pooled.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(idx, _) in pooled.iter().take(keep_middle) {
                keep_indices.push(idx);
            }
        }
        keep_indices.extend(win_start..total);
        keep_indices.sort_unstable();
        keep_indices.dedup();

        let stride = self.n_kv_heads * self.head_dim;
        let mut new_k = Vec::with_capacity(keep_indices.len() * stride);
        let mut new_v = Vec::with_capacity(keep_indices.len() * stride);
        let mut new_pos = Vec::with_capacity(keep_indices.len());
        for &slot in &keep_indices {
            let off = slot * stride;
            new_k.extend_from_slice(&self.k_slots[off..off + stride]);
            new_v.extend_from_slice(&self.v_slots[off..off + stride]);
            new_pos.push(self.original_positions[slot]);
        }

        let evicted = total.saturating_sub(new_pos.len());
        self.k_slots = new_k;
        self.v_slots = new_v;
        self.original_positions = new_pos;
        self.evicted_tokens += evicted;
        self.compression_events += 1;
        self.sync_reservation()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mnemosyne_core::MemoryBudget;

    #[test]
    fn tighten_budget_preserves_sinks_recent_middle_window_and_rope_pos() {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let cfg = SnapKvConfig {
            max_cache_tokens: 16,
            window_size: 2,
            sink_tokens: 2,
            pool_kernel_size: 3,
            enabled: false,
        };
        let mut cache = SnapKvLayerKvCache::new(cfg, 2, 4, &ledger).expect("snapkv");
        let mut scratch = ScratchWorkspace::new(&ledger).expect("scratch");
        let q = Tensor::from_vec(
            vec![0.1_f32; 80],
            Shape::from([1, 2, 10, 4]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("q");
        let k = Tensor::from_vec(
            vec![0.2_f32; 80],
            Shape::from([1, 2, 10, 4]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("k");
        let v = Tensor::from_vec(
            vec![0.3_f32; 80],
            Shape::from([1, 2, 10, 4]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("v");

        let _ = cache
            .append_and_sdpa(
                &q,
                &k,
                &v,
                None,
                &mut scratch,
                MemoryCategory::Activations,
                &ledger,
            )
            .expect("append");
        assert_eq!(cache.retained_len(), 10);
        assert_eq!(cache.next_rope_position(), 10);

        // Invalid tighten below sink + window (= 4) must fail cleanly
        let err = cache
            .tighten_budget(3, &ledger)
            .expect_err("below sink+window");
        assert!(matches!(err, MnemosyneError::InvalidParameter { .. }));

        // Tighten from 10 retained down to 6: 2 sinks [0, 1] + 2 most-recent middle [6, 7] + 2 window [8, 9]
        let (old_b, new_b) = cache.tighten_budget(6, &ledger).expect("tighten");
        assert!(old_b > new_b);
        assert_eq!(cache.retained_len(), 6);
        assert_eq!(cache.reserved_bytes(), new_b);
        assert_eq!(cache.next_rope_position(), 10);
        assert_eq!(cache.original_positions(), &[0, 1, 6, 7, 8, 9]);
        assert_eq!(cache.telemetry().evicted_tokens, 4);
        assert!(cache.telemetry().compression_enabled);
    }
}
