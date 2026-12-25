//! Per-layer precision schedules.

use mnemosyne_core::{MnemosyneError, Result};

use super::KvPrecision;

/// Maximum number of layers a [`KvPrecisionSchedule::LayerList`] can describe.
///
/// The list is stored inline so that the schedule enum stays `Copy`.
pub const MAX_TRACKED_LAYERS: usize = 64;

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

fn invalid_schedule(reason: String) -> MnemosyneError {
    MnemosyneError::InvalidParameter {
        name: "kv_precision_schedule",
        reason,
    }
}

/// Parses a precision tag inside a `layers-…` or `single-…` schedule.
fn parse_layer_precision(tag: &str) -> Option<KvPrecision> {
    match tag {
        "int4" => Some(KvPrecision::Int4),
        "int8k4v" => Some(KvPrecision::Int8KInt4V),
        "int4k8v" => Some(KvPrecision::Int4KInt8V),
        "int8" => Some(KvPrecision::Int8),
        "f16" => Some(KvPrecision::F16),
        "f32" => Some(KvPrecision::F32),
        "kivi2" => Some(KvPrecision::Kivi2Bit),
        _ => KvPrecision::parse_mid(tag),
    }
}

impl KvPrecisionSchedule {
    /// Parses a CLI/config KV precision schedule identifier.
    pub fn parse(raw: &str) -> Result<Self> {
        let name = raw.trim().to_ascii_lowercase();
        if let Some(tags) = name.strip_prefix("layers-") {
            return Self::parse_layer_list(tags);
        }
        if let Some(spec) = name.strip_prefix("single-") {
            return Self::parse_single(spec);
        }
        let pyramid = |interior| Self::Pyramid {
            edge: KvPrecision::Int8,
            interior,
        };
        match name.as_str() {
            "uniform" => Ok(Self::Uniform),
            "pyramid-int8-4v" => Ok(pyramid(KvPrecision::Int8KInt4V)),
            "pyramid-int8-4" => Ok(pyramid(KvPrecision::Int4)),
            "pyramid-int8-kivi2" => Ok(pyramid(KvPrecision::Kivi2Bit)),
            "interleaved-int8-int4" => Ok(Self::Interleaved {
                even: KvPrecision::Int8,
                odd: KvPrecision::Int4,
            }),
            "interleaved-int4-int8" => Ok(Self::Interleaved {
                even: KvPrecision::Int4,
                odd: KvPrecision::Int8,
            }),
            _ => Err(invalid_schedule(format!(
                "unknown KV precision schedule '{name}' (expected uniform, pyramid-int8-4v, \
                 pyramid-int8-4, pyramid-int8-kivi2, interleaved-int8-int4, \
                 interleaved-int4-int8, layers-{{p0}},{{p1}},..., or single-{{precision}}@{{layer}})"
            ))),
        }
    }

    /// Parses the body of `layers-<p0>,<p1>,...`: one precision per layer.
    fn parse_layer_list(tags: &str) -> Result<Self> {
        if tags.is_empty() {
            return Err(invalid_schedule(
                "layer-list schedule 'layers-' has no entries".to_string(),
            ));
        }
        let mut list = [KvPrecision::Int8; MAX_TRACKED_LAYERS];
        let mut len = 0_usize;
        for tag in tags.split(',').map(str::trim) {
            let Some(slot) = list.get_mut(len) else {
                return Err(invalid_schedule(format!(
                    "layer-list schedule has more than {MAX_TRACKED_LAYERS} entries"
                )));
            };
            *slot = parse_layer_precision(tag)
                .ok_or_else(|| invalid_schedule(format!("unknown layer-list precision '{tag}'")))?;
            len += 1;
        }
        Ok(Self::LayerList { list, len })
    }

    /// Parses the body of `single-<precision>@<layer>`: one layer uses `<precision>` and the
    /// rest use the base precision.
    fn parse_single(spec: &str) -> Result<Self> {
        let (tag, layer) = spec.split_once('@').ok_or_else(|| {
            invalid_schedule(format!(
                "single-layer schedule 'single-{spec}' must be written as single-{{precision}}@{{layer}}"
            ))
        })?;
        let precision = parse_layer_precision(tag)
            .filter(|p| !matches!(p, KvPrecision::F16 | KvPrecision::F32))
            .ok_or_else(|| {
                invalid_schedule(format!(
                    "unknown single-layer precision '{tag}' (expected int4, int8, int8k4v, int4k8v or kivi2)"
                ))
            })?;
        let layer = layer.parse().map_err(|_| {
            invalid_schedule(format!(
                "layer index '{layer}' in 'single-{spec}' is not a number"
            ))
        })?;
        Ok(Self::Single { layer, precision })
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

#[cfg(test)]
mod tests {
    use super::*;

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
    fn parses_layer_lists_and_single_layers() {
        let list = KvPrecisionSchedule::parse("layers-int8, int8k4v,f16").expect("layer list");
        let at = |layer| list.precision_for_layer(KvPrecision::Int4, layer, 4);
        assert_eq!(
            [at(0), at(1), at(2), at(3)],
            [
                KvPrecision::Int8,
                KvPrecision::Int8KInt4V,
                KvPrecision::F16,
                KvPrecision::Int4,
            ]
        );
        assert_eq!(
            KvPrecisionSchedule::parse("single-int4k8v@7").expect("single layer"),
            KvPrecisionSchedule::Single {
                layer: 7,
                precision: KvPrecision::Int4KInt8V,
            }
        );
        let too_long = format!("layers-{}", vec!["int8"; MAX_TRACKED_LAYERS + 1].join(","));
        for bad in [
            "layers-",
            "layers-int9",
            "single-int4",
            "single-f16@1",
            "single-int4@x",
            "pyramid",
            too_long.as_str(),
        ] {
            assert!(KvPrecisionSchedule::parse(bad).is_err(), "{bad}");
        }
    }
}
