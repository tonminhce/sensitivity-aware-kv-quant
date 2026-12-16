//! Per-layer KV dynamic-range statistics.
//!
//! See [`super::quantized::QuantizedLayerKvCache::kv_range`] for why the
//! quantization scale is a valid measure of a layer's KV dynamic range.

use serde::Serialize;

use super::quantized::KvPrecision;
use super::{KvPrecisionSchedule, MAX_TRACKED_LAYERS};

/// Per-layer KV dynamic-range summary.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize)]
pub struct LayerKvRange {
    /// Transformer layer index.
    pub layer: usize,
    /// Active precision for this layer.
    pub precision: KvPrecision,
    /// Mean quantization scale over all Key tokens and heads.
    pub k_scale_mean: f64,
    /// Maximum quantization scale over all Key tokens and heads.
    pub k_scale_max: f64,
    /// Mean quantization scale over all Value tokens and heads.
    pub v_scale_mean: f64,
    /// Maximum quantization scale over all Value tokens and heads.
    pub v_scale_max: f64,
    /// `max_abs / RMS` of the Keys - the **outlier factor**.
    ///
    /// A value near 1 means the layer has no outliers (its largest element is
    /// close to its RMS); a large value means a few channels ride far above the
    /// typical magnitude, which is the structure the massive-activation
    /// literature describes.
    pub k_outlier_factor: f64,
    /// `max_abs / RMS` of the Values - the **outlier factor**.
    pub v_outlier_factor: f64,
    /// RMS of the Keys - a pure **magnitude** measure with no maximum in it.
    pub k_rms: f64,
    /// Median over channels of the per-channel maximum absolute Key value.
    ///
    /// This is the **trimmed** magnitude: it is computed from the same
    /// per-channel maxima as the quantization scale, but the few outlier
    /// channels that dominate the maximum are discarded. Comparing it with
    /// [`Self::k_scale_mean`] and [`Self::k_outlier_factor`] is what separates
    /// the *magnitude* explanation of layer fragility from the *outlier
    /// structure* explanation.
    pub k_trimmed_max: f64,
    /// 90th percentile over channels of the per-channel maximum absolute Key
    /// value - magnitude with mild outlier influence.
    pub k_p90_max: f64,
    /// RMS of the Values - a pure **magnitude** measure.
    pub v_rms: f64,
    /// Median over channels of the per-channel maximum absolute Value value.
    pub v_trimmed_max: f64,
    /// 90th percentile over channels of the per-channel maximum absolute Value
    /// value.
    pub v_p90_max: f64,
}

/// A percentile of a slice of values, computed in place on a sorted copy.
///
/// The percentile is the **nearest-rank** definition: the smallest value that
/// is at least `p` of the way up the sorted order. It is used to summarise a
/// per-channel maximum vector, so the arithmetic is deliberately simple and
/// free of float-to-integer conversions.
pub fn percentile(values: &mut [f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = f64::from(u32::try_from(values.len()).unwrap_or(u32::MAX));
    let cutoff = p * n;
    let idx = values.partition_point(|&x| x < cutoff);
    values[idx.min(values.len() - 1)]
}

/// Per-layer **channel-magnitude profile**.
///
/// See [`super::quantized::QuantizedLayerKvCache::kv_channel_profile`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize)]
pub struct KvChannelProfile {
    /// RMS of the Keys - pure magnitude, no maximum in it.
    pub k_rms: f64,
    /// Median over channels of the per-channel maximum absolute Key value.
    pub k_trimmed_max: f64,
    /// 90th percentile over channels of the per-channel maximum absolute Key
    /// value.
    pub k_p90_max: f64,
    /// Largest per-channel maximum absolute Key value - the outlier channel.
    pub k_channel_max: f64,
    /// RMS of the Values.
    pub v_rms: f64,
    /// Median over channels of the per-channel maximum absolute Value value.
    pub v_trimmed_max: f64,
    /// 90th percentile over channels of the per-channel maximum absolute Value
    /// value.
    pub v_p90_max: f64,
    /// Largest per-channel maximum absolute Value value.
    pub v_channel_max: f64,
}

/// Builds a per-layer precision schedule from the measured Key dynamic range.
///
/// The layers with the **largest Key dynamic range** are the ones that are
/// most sensitive to KV quantization, so they are the ones worth spending the
/// precision budget on. The selection uses only the quantization scale, which
/// is available after a single forward pass with no labels and no model
/// evaluation.
///
/// `protected_fraction` is the fraction of layers that receive `protected`
/// precision; the remainder receive `base`. A fraction of `0.0` returns a
/// uniform schedule, and a fraction of `1.0` returns a uniform `protected`
/// schedule.
///
/// The returned schedule is [`KvPrecisionSchedule::LayerList`], so it can be
/// compared byte-for-byte against a hand-written schedule at the same budget.
pub fn schedule_from_dynamic_range(
    ranges: &[LayerKvRange],
    protected: KvPrecision,
    base: KvPrecision,
    protected_fraction: f64,
) -> Result<KvPrecisionSchedule, String> {
    if ranges.is_empty() {
        return Err("no layer statistics were measured".to_string());
    }
    if ranges.len() > MAX_TRACKED_LAYERS {
        return Err(format!(
            "model has {} layers, more than the {MAX_TRACKED_LAYERS} a schedule can hold",
            ranges.len()
        ));
    }
    if !(0.0..=1.0).contains(&protected_fraction) {
        return Err(format!(
            "protected_fraction must be in [0, 1], got {protected_fraction}"
        ));
    }

    let mut ordered: Vec<&LayerKvRange> = ranges.iter().collect();
    // Descending by the Key dynamic range. Ties are broken by layer index so
    // the selection is deterministic.
    ordered.sort_by(|a, b| {
        b.k_scale_mean
            .partial_cmp(&a.k_scale_mean)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.layer.cmp(&b.layer))
    });

    // The protected count is derived in floating point **without any
    // float-to-integer conversion**, so no value can be truncated or
    // sign-flipped on the way in. The rule "keep the layer while its
    // 1-based rank is at most `fraction * depth`, with the comparison made
    // against the midpoint" reproduces `round(fraction * depth)` exactly,
    // including the half-way case.
    let depth = f64::from(
        u32::try_from(ranges.len())
            .map_err(|_| "the layer count does not fit in a u32".to_string())?,
    );
    let threshold = protected_fraction * depth;
    let mut selected: Vec<usize> = Vec::new();
    let mut rank = 0.0_f64;
    for r in &ordered {
        rank += 1.0;
        if rank - 0.5 <= threshold {
            selected.push(r.layer);
        }
    }

    let mut list = [base; MAX_TRACKED_LAYERS];
    for layer in selected {
        list[layer] = protected;
    }
    Ok(KvPrecisionSchedule::LayerList {
        list,
        len: ranges.len(),
    })
}

/// The layer indices that a [`schedule_from_dynamic_range`] selection protects.
///
/// Provided so that a caller can report or verify the selection without
/// re-deriving it.
pub fn selected_layers(schedule: &KvPrecisionSchedule, protected: KvPrecision) -> Vec<usize> {
    match schedule {
        KvPrecisionSchedule::LayerList { list, len } => {
            (0..*len).filter(|i| list[*i] == protected).collect()
        }
        _ => Vec::new(),
    }
}
