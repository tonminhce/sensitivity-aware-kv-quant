//! Per-layer KV dynamic-range statistics.
//!
//! See [`super::quantized::QuantizedLayerKvCache::kv_range`] for why the
//! quantization scale is a valid measure of a layer's KV dynamic range.

use serde::Serialize;

use super::quantized::KvPrecision;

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
}
