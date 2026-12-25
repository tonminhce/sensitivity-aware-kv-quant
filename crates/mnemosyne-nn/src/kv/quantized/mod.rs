//! Phase 9C: Native low-precision and `KIVI`-style quantized KV cache with
//! fused dequantized online-softmax attention and explicit metadata accounting.
//!
//! - `precision`: the storage precisions and their size estimates.
//! - `codec`: scalar encoders and decoders for one vector.
//! - `payload`: Keys or Values stored vector by vector in one encoding.
//! - `kivi`: the 2-bit grouped store.
//! - `storage`: the Key/Value pair behind the cache and its byte accounting.
//! - `attention`: causal attention that reads the stored encoding.
//! - `stats`: range statistics for ranking layers.

mod attention;
mod codec;
mod kivi;
mod payload;
mod precision;
mod stats;
mod storage;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use mnemosyne_core::{
    DType, Device, MemoryCategory, MemoryLedger, MemoryReservation, MnemosyneError, Result, Tensor,
};

use super::conditioner::{ConditionerMap, KvConditioner};
pub use precision::{KvPrecision, MidBits};
use storage::QuantStorage;
pub use storage::QuantizedKvBytes;

/// Single-layer quantized / low-precision KV cache with fused dequantized online-softmax
/// attention (zero full `[seq_len, head_dim]` dequantization materializations).
#[derive(Debug)]
pub struct QuantizedLayerKvCache {
    precision: KvPrecision,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    storage: QuantStorage,
    /// Maps of the whole model and the index of this layer.
    conditioner: Option<(Arc<KvConditioner>, usize)>,
    reservation: MemoryReservation,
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
        Ok(Self {
            precision,
            n_kv_heads,
            head_dim,
            seq_len: 0,
            storage: QuantStorage::empty(precision, kivi_residual_len),
            conditioner: None,
            reservation: ledger.try_reserve(MemoryCategory::KvCache, 0)?,
        })
    }

    /// Stores all tokens through the maps of layer `layer` of `conditioner`. The cache must be
    /// empty and use one scale per token (or no scale).
    ///
    /// Range statistics then describe the mapped vectors.
    pub fn set_conditioner(&mut self, conditioner: Arc<KvConditioner>, layer: usize) -> Result<()> {
        let (layers, n_kv, hd) = conditioner.dims();
        let fits = layer < layers && (n_kv, hd) == (self.n_kv_heads, self.head_dim);
        if !fits || self.seq_len != 0 || self.precision == KvPrecision::Kivi2Bit {
            return Err(MnemosyneError::InvalidParameter {
                name: "kv_conditioner",
                reason: format!(
                    "maps for {layers} layers, {n_kv} KV heads and head_dim {hd} do not fit layer {layer} with {} KV heads, head_dim {}, {} stored tokens and precision {}",
                    self.n_kv_heads,
                    self.head_dim,
                    self.seq_len,
                    self.precision.as_str()
                ),
            });
        }
        self.conditioner = Some((conditioner, layer));
        Ok(())
    }

    /// Whether tokens are stored through a [`KvConditioner`].
    pub const fn is_conditioned(&self) -> bool {
        self.conditioner.is_some()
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

    /// Detailed byte breakdown separating payload, quantization metadata, and residual tail.
    pub fn byte_breakdown(&self) -> QuantizedKvBytes {
        self.storage.byte_breakdown()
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
        self.storage.clear();
        let _ = self.sync_reservation();
    }

    /// Appends `[1, n_kv_heads, new_len, head_dim]` tensors and returns `past_len`.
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

        let kc = k_new.contiguous()?;
        let vc = v_new.contiguous()?;
        let mut k_data = kc.as_contiguous_f32_slice()?;
        let mut v_data = vc.as_contiguous_f32_slice()?;
        let n_kv = self.n_kv_heads;
        let mapped = self.conditioner.as_ref().map(|(c, layer)| {
            (
                c.apply_all(*layer, ConditionerMap::KeyStore, n_kv, k_data),
                c.apply_all(*layer, ConditionerMap::ValueStore, n_kv, v_data),
            )
        });
        if let Some((k, v)) = &mapped {
            (k_data, v_data) = (k, v);
        }
        if k_data.iter().chain(v_data).any(|x| !x.is_finite()) {
            return Err(MnemosyneError::InvalidParameter {
                name: "quantized_kv_append",
                reason: "Keys and Values must be finite".to_string(),
            });
        }
        let projected =
            self.storage
                .projected_bytes(past_len + new_len, self.n_kv_heads, self.head_dim)?;
        let extra = projected.saturating_sub(self.byte_breakdown().total());
        self.reservation.try_grow(extra)?;
        let hd = self.head_dim;

        for t in 0..new_len {
            for h in 0..n_kv {
                let off = (h * new_len + t) * hd;
                self.storage
                    .push_head(&k_data[off..off + hd], &v_data[off..off + hd]);
            }
            self.storage.end_token(n_kv, hd);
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
        self.storage.decode_key(tok, kv_h, self.n_kv_heads, out);
        if let Some((c, layer)) = &self.conditioner {
            c.unmap_key(*layer, kv_h, out);
        }
        Ok(())
    }

    /// Dequantizes the Value vector for token `tok` and head `kv_h` into `out` (`len == head_dim`).
    pub fn dequantize_token_head_v(&self, tok: usize, kv_h: usize, out: &mut [f32]) -> Result<()> {
        self.validate_dequant_args(tok, kv_h, out.len())?;
        self.storage.decode_value(tok, kv_h, self.n_kv_heads, out);
        if let Some((c, layer)) = &self.conditioner {
            let stored = out.to_vec();
            c.apply(*layer, ConditionerMap::OutputRead, kv_h, &stored, out);
        }
        Ok(())
    }

    /// Re-encodes this layer's KV entries in-place to `target` precision token-by-token
    /// using only `O(head_dim)` temporary buffers, returning `(old_bytes, new_bytes)`.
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
        if target == KvPrecision::Kivi2Bit && (kivi_residual_len == 0 || self.conditioner.is_some())
        {
            return Err(MnemosyneError::InvalidParameter {
                name: "kivi_residual_len",
                reason: "kivi_residual_len must be > 0 and no conditioner may be set".to_string(),
            });
        }

        let old_bytes = self.reservation.reserved_bytes();
        let (n_kv, hd) = (self.n_kv_heads, self.head_dim);
        let mut new_storage = QuantStorage::empty(target, kivi_residual_len);
        let projected_bytes = new_storage.projected_bytes(self.seq_len, n_kv, hd)?;

        let transient_guard = if projected_bytes > old_bytes {
            self.reservation.try_grow(projected_bytes - old_bytes)?;
            None
        } else {
            Some(ledger.try_reserve(MemoryCategory::KvCache, projected_bytes)?)
        };

        new_storage.reserve(self.seq_len * n_kv, hd);
        let mut k_tmp = vec![0.0_f32; hd];
        let mut v_tmp = vec![0.0_f32; hd];
        for tok in 0..self.seq_len {
            for h in 0..n_kv {
                self.storage.decode_key(tok, h, n_kv, &mut k_tmp);
                self.storage.decode_value(tok, h, n_kv, &mut v_tmp);
                new_storage.push_head(&k_tmp, &v_tmp);
            }
            new_storage.end_token(n_kv, hd);
        }

        let new_bytes = new_storage.byte_breakdown().total();
        self.storage = new_storage;
        self.precision = target;
        drop(transient_guard);
        self.sync_reservation()?;
        Ok((old_bytes, new_bytes))
    }
}
