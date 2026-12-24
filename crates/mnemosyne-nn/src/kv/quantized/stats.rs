//! Range and magnitude statistics used by the layer-ranking rules.

use mnemosyne_core::Result;

use super::QuantizedLayerKvCache;
use super::payload::Payload;
use crate::kv::range::{KvChannelProfile, percentile};

fn count(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |m, &x| m.max(x))
}

impl QuantizedLayerKvCache {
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
        let Some((k, v)) = self.storage.scaled_payloads() else {
            return Ok(None);
        };
        if self.seq_len == 0 {
            return Ok(None);
        }
        let (mut k_max, k_rms) = self.channel_scan(k);
        let (mut v_max, v_rms) = self.channel_scan(v);
        Ok(Some(KvChannelProfile {
            k_rms,
            v_rms,
            k_trimmed_max: percentile(&mut k_max, 0.5),
            v_trimmed_max: percentile(&mut v_max, 0.5),
            k_p90_max: percentile(&mut k_max, 0.9),
            v_p90_max: percentile(&mut v_max, 0.9),
            k_channel_max: largest(&k_max),
            v_channel_max: largest(&v_max),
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
        let (k, v) = self.storage.scaled_payloads()?;
        let (k, v) = (k.scales()?, v.scales()?);
        if k.is_empty() || v.is_empty() {
            return None;
        }
        let mean = |s: &[f32]| s.iter().map(|&x| f64::from(x)).sum::<f64>() / count(s.len());
        let max = |s: &[f32]| s.iter().fold(0.0_f64, |m, &x| m.max(f64::from(x)));
        Some((mean(k), max(k), mean(v), max(v)))
    }

    /// Direct read-only view of the stored per-token, per-head Key quantization scales
    /// (`layout: [tok * n_kv_heads + kv_h]`) for symmetric per-token quantizers.
    ///
    /// Returns `None` for precisions that do not store per-token Key scales.
    pub fn k_scales_slice(&self) -> Option<&[f32]> {
        self.storage.scaled_payloads()?.0.scales()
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
        let k = self.k_scales_slice()?;
        if k.is_empty() {
            return None;
        }
        let sum: f64 = k.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        Some(sum / count(k.len()))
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
        let Some((k, v)) = self.storage.scaled_payloads() else {
            return Ok(None);
        };
        if self.seq_len == 0 {
            return Ok(None);
        }
        let (k_max, k_rms) = self.channel_scan(k);
        let (v_max, v_rms) = self.channel_scan(v);
        if k_rms <= 0.0 || v_rms <= 0.0 {
            return Ok(None);
        }
        Ok(Some((largest(&k_max) / k_rms, largest(&v_max) / v_rms)))
    }

    /// Per-channel maximum magnitude and RMS over all dequantized vectors of one side.
    fn channel_scan(&self, side: &Payload) -> (Vec<f64>, f64) {
        let vectors = self.seq_len * self.n_kv_heads;
        let mut row = vec![0.0_f32; self.head_dim];
        let mut channel_max = vec![0.0_f64; self.head_dim];
        let mut sum_sq = 0.0_f64;
        for idx in 0..vectors {
            side.decode(idx, &mut row);
            for (max, &x) in channel_max.iter_mut().zip(&row) {
                *max = max.max(f64::from(x.abs()));
                sum_sq += f64::from(x) * f64::from(x);
            }
        }
        let rms = (sum_sq / (count(vectors) * count(self.head_dim))).sqrt();
        (channel_max, rms)
    }
}
