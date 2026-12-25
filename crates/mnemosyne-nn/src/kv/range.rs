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
    /// Mean of the **squared** quantization scale over all Key tokens and heads.
    pub k_scale_sq_mean: f64,
    /// Upper-10% expected shortfall (`CVaR_0.9(s^2)`) of squared Key scales across `(token, kv_head)`.
    pub k_scale_sq_cvar10: f64,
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
    /// Layer-level Query RMS (`P2`), populated when query-aware calibration is enabled.
    pub q_rms: f64,
    /// Product of mean Key scale and Query RMS (`P3`).
    pub scale_q_rms: f64,
    /// GQA head-aligned expected squared Key scale times squared Query L2 norm (`P4`).
    pub scale_sq_q_sq_mean: f64,
    /// Causal-prefix aligned `E[ (1/(d*(t+1))) * ||Q_t||^2 * sum_{u<=t} s_u^2 ]` across KV heads.
    pub scale_sq_q_sq_causal_mean: f64,
}

/// A percentile of a slice of values, sorted in place.
///
/// The definition is **nearest-rank**: the value at the 1-based position
/// `ceil(p * n)` of the sorted order. For `p = 0.5` and an even `n` this is
/// the **lower median**.
///
/// It is used to summarise a per-channel maximum vector, so the arithmetic is
/// deliberately simple, free of float-to-integer conversions, and - importantly -
/// free of any comparison between a **value** and a **rank**. An earlier
/// version used `partition_point(|&x| x < p * n)`, which compared each
/// element's *value* against a *rank threshold* and therefore returned the
/// first element above that threshold rather than the element at that rank.
/// That bug silently made every percentile statistic equal to the raw maximum
/// whenever the maximum was below the threshold. The unit test
/// `percentile_is_a_rank_not_a_value_threshold` pins the correct behaviour.
pub fn percentile(values: &mut [f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = f64::from(u32::try_from(values.len()).unwrap_or(u32::MAX));
    let p = if p.is_finite() {
        p.clamp(0.0, 1.0)
    } else {
        0.0
    };
    // The 1-based position of the requested rank.
    let target = (p * n).ceil().max(1.0);
    // Walk to that position. The comparison is between a **counter** and the
    // target position, never between a value and a rank.
    let mut position = 1.0_f64;
    for &x in values.iter() {
        if position >= target {
            return x;
        }
        position += 1.0;
    }
    values[values.len() - 1]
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

/// Which per-layer statistic decides which layers are protected.
///
/// The default is [`KvSelectionStatistic::Scale`]. The mechanism experiment
/// (`research/RESULTS.md` §3.6.25) measured alternatives against the *measured*
/// per-layer sensitivity and found that:
///
/// * `Scale` - the mean per-token quantization scale - identifies the single most
///   sensitive layer in **4 of 4** models, because it is exactly the scale a
///   real per-token symmetric quantizer would use;
/// * `Rms` - the RMS of the Keys - contains **no maximum** and therefore no
///   outlier information, and ranks the whole profile at least as well
///   (**+0.490 to +0.547**), and is the best statistic on the 7B, but it picks
///   the **second** most sensitive layer on the 7B;
/// * `TrimmedMax` - the median of the per-channel maxima - discards the outlier
///   channels entirely and is the weakest of the three.
///
/// The variants exist so the choice can be **measured** rather than assumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KvSelectionStatistic {
    /// The mean per-token quantization scale (`max_abs / qmax`). The default:
    /// it is the scale a real quantizer would use, so the layer it selects is
    /// the layer the quantizer actually spends its bits on.
    #[default]
    Scale,
    /// The RMS of the Keys. A pure magnitude measure with no maximum in it.
    Rms,
    /// The median of the per-channel maxima: magnitude with the outlier
    /// channels discarded.
    TrimmedMax,
    /// The mean of the **squared** per-token scale: proportional to the
    /// expected squared quantization error of the layer under a symmetric
    /// uniform quantizer.
    ScaleSq,
    /// Upper-10% expected shortfall (`CVaR_0.9(s^2)`) of squared Key scales (`scale_tail`).
    ScaleSqCvar10,
    /// Mean plus standard deviation of Key scale: `E[s] + sqrt(max(E[s^2] - E[s]^2, 0))`.
    MeanPlusSd,
    /// Reciprocal Rank Fusion combining Key-scale rank and early-depth rank (`c = ceil(L/10)`).
    Rrf,
    /// Non-dominated Pareto fronts over `(high scale, early depth)`, breaking ties by scale.
    Pareto,
    /// Layer-level Query RMS (`P2`).
    QueryRms,
    /// Product of mean Key scale and Query RMS (`P3`).
    ScaleQueryRms,
    /// GQA head-aligned expected squared Key scale times squared Query L2 norm (`P4`).
    ScaleSqQuerySq,
    /// Causal-prefix aligned GQA Query-norm squared times rolling mean of visible squared Key scales.
    CausalPrefixQuery,
}

impl KvSelectionStatistic {
    /// The value of this statistic for one layer (for single-layer statistics).
    pub fn value(self, range: &LayerKvRange) -> f64 {
        match self {
            Self::Scale | Self::Rrf | Self::Pareto => range.k_scale_mean,
            Self::Rms => range.k_rms,
            Self::TrimmedMax => range.k_trimmed_max,
            Self::ScaleSq => range.k_scale_sq_mean,
            Self::ScaleSqCvar10 => range.k_scale_sq_cvar10,
            Self::MeanPlusSd => {
                let var =
                    (range.k_scale_sq_mean - range.k_scale_mean * range.k_scale_mean).max(0.0);
                range.k_scale_mean + var.sqrt()
            }
            Self::QueryRms => range.q_rms,
            Self::ScaleQueryRms => range.scale_q_rms,
            Self::ScaleSqQuerySq => range.scale_sq_q_sq_mean,
            Self::CausalPrefixQuery => range.scale_sq_q_sq_causal_mean,
        }
    }

    /// Returns `true` when this statistic requires Query norms accumulated during calibration prefill.
    pub const fn needs_query_stats(self) -> bool {
        matches!(
            self,
            Self::QueryRms | Self::ScaleQueryRms | Self::ScaleSqQuerySq | Self::CausalPrefixQuery
        )
    }

    /// The command-line identifier for this statistic.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scale => "scale",
            Self::Rms => "rms",
            Self::TrimmedMax => "trimmed-max",
            Self::ScaleSq => "scale-sq",
            Self::ScaleSqCvar10 => "scale-tail",
            Self::MeanPlusSd => "mean-plus-sd",
            Self::Rrf => "rrf",
            Self::Pareto => "pareto",
            Self::QueryRms => "q-rms",
            Self::ScaleQueryRms => "scale-q-rms",
            Self::ScaleSqQuerySq => "scale-sq-q-sq",
            Self::CausalPrefixQuery => "p4-causal",
        }
    }

    /// Parses a command-line identifier for this statistic.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "scale" | "k-scale" | "p1" => Ok(Self::Scale),
            "rms" | "k-rms" => Ok(Self::Rms),
            "trimmed-max" | "k-trimmed-max" | "trimmed" => Ok(Self::TrimmedMax),
            "scale-sq" | "k-scale-sq" | "scale-sq-mean" | "m2" => Ok(Self::ScaleSq),
            "scale-tail" | "cvar10" | "scale-sq-cvar10" => Ok(Self::ScaleSqCvar10),
            "mean-plus-sd" | "mean_plus_sd" => Ok(Self::MeanPlusSd),
            "rrf" => Ok(Self::Rrf),
            "pareto" => Ok(Self::Pareto),
            "q-rms" | "p2" => Ok(Self::QueryRms),
            "scale-q-rms" | "s-q-rms" | "p3" => Ok(Self::ScaleQueryRms),
            "scale-sq-q-sq" | "s2-q2" | "p4" => Ok(Self::ScaleSqQuerySq),
            "p4-causal" | "causal-q" | "causal-prefix" => Ok(Self::CausalPrefixQuery),
            other => Err(format!(
                "unknown KV selection statistic `{other}`; expected scale, scale-sq, scale-tail, mean-plus-sd, rrf, pareto, rms, trimmed-max, q-rms, scale-q-rms, scale-sq-q-sq, or p4-causal"
            )),
        }
    }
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
    schedule_from_statistic(
        ranges,
        KvSelectionStatistic::Scale,
        protected,
        base,
        protected_fraction,
    )
}

/// Builds a per-layer precision schedule using an explicit selection statistic.
///
/// See [`KvSelectionStatistic`] for what the alternatives measure and why the
/// default is the scale.
pub fn schedule_from_statistic(
    ranges: &[LayerKvRange],
    statistic: KvSelectionStatistic,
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

    // Compute cross-layer composite scores for RRF and Pareto when requested,
    // matching `candidates.py::metadata_scores` with deterministic layer-index tie-breaks.
    let scores: Vec<(usize, f64)> = match statistic {
        KvSelectionStatistic::Rrf | KvSelectionStatistic::Pareto => {
            let mut by_layer: Vec<&LayerKvRange> = ranges.iter().collect();
            by_layer.sort_by_key(|r| r.layer);
            let n = by_layer.len();
            let mut scale_order: Vec<usize> = (0..n).collect();
            scale_order.sort_by(|&a, &b| {
                by_layer[b]
                    .k_scale_mean
                    .partial_cmp(&by_layer[a].k_scale_mean)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(by_layer[a].layer.cmp(&by_layer[b].layer))
            });
            let mut rank_scale = vec![0_usize; n];
            for (pos, &idx) in scale_order.iter().enumerate() {
                rank_scale[idx] = pos + 1;
            }
            if statistic == KvSelectionStatistic::Rrf {
                let c = (n.div_ceil(10)).max(1);
                #[allow(clippy::cast_precision_loss)]
                (0..n)
                    .map(|i| {
                        let rs = rank_scale[i];
                        let rd = i + 1;
                        let score = 1.0 / ((c + rs) as f64) + 1.0 / ((c + rd) as f64);
                        (by_layer[i].layer, score)
                    })
                    .collect()
            } else {
                let mut front = vec![1_usize; n];
                for i in 1..n {
                    let mut max_dom = 0_usize;
                    for j in 0..i {
                        if by_layer[j].k_scale_mean >= by_layer[i].k_scale_mean {
                            max_dom = max_dom.max(front[j]);
                        }
                    }
                    if max_dom > 0 {
                        front[i] = 1 + max_dom;
                    }
                }
                #[allow(clippy::cast_precision_loss)]
                (0..n)
                    .map(|i| {
                        let key = -((front[i] * (n + 1) + rank_scale[i]) as f64);
                        (by_layer[i].layer, key)
                    })
                    .collect()
            }
        }
        other => ranges.iter().map(|r| (r.layer, other.value(r))).collect(),
    };

    if ranges.len() > 1 && ranges.iter().all(|r| r.k_scale_mean == 0.0) {
        return Err("the calibration precision stores no max-abs scales".to_string());
    }

    let mut ordered = scores;
    // Descending by the selected score. Ties are broken by layer index so
    // the selection is deterministic.
    ordered.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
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
    for &(layer_idx, _) in &ordered {
        rank += 1.0;
        if rank - 0.5 <= threshold {
            selected.push(layer_idx);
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

#[cfg(test)]
mod tests {
    use super::percentile;

    /// The bug this pins: an earlier implementation compared each element's
    /// **value** against a **rank threshold** (`p * n`) instead of taking the
    /// element at that **rank**. When every value was below the threshold it
    /// returned the raw **maximum** instead of the median - and the values of
    /// a per-channel maximum vector are routinely far below `p * head_dim`,
    /// which is exactly the case that produced the wrong statistic.
    #[test]
    fn percentile_is_a_rank_not_a_value_threshold() {
        // Eight small values, all well below the rank threshold
        // `0.5 * 8 = 4.0`. The old implementation returned 0.8 (the maximum);
        // the correct lower median is 0.4.
        let mut values: Vec<f64> = (1..=8).map(|v| f64::from(v) / 10.0).collect();
        assert_eq!(percentile(&mut values, 0.5), 0.4);
        assert_eq!(percentile(&mut values, 0.9), 0.8);
        // Explicitly: the median must not be the maximum.
        assert!(percentile(&mut values, 0.5) < 0.8);
    }

    #[test]
    fn percentile_on_a_unit_sequence_matches_the_rank_definition() {
        // With values equal to their ranks the two implementations agree,
        // so this pins the *definition* rather than the bug.
        let mut values: Vec<f64> = (1..=64).map(f64::from).collect();
        assert_eq!(percentile(&mut values, 0.5), 32.0);
        assert_eq!(percentile(&mut values, 0.9), 58.0);
        assert_eq!(percentile(&mut values, 1.0), 64.0);
        assert_eq!(percentile(&mut values, 0.0), 1.0);
    }

    #[test]
    fn percentile_matches_a_reference_implementation() {
        // Reference: sort, then take the 1-based position `ceil(p * n)`.
        let cases: [(f64, f64); 6] = [
            (0.1, 0.2),
            (0.2, 0.1),
            (5.0, 100.0),
            (100.0, 5.0),
            (0.0, 0.0),
            (-3.0, 2.0),
        ];
        for (a, b) in cases {
            let mut values = vec![a, b, 0.5, 0.05, 9.0];
            let mut sorted = values.clone();
            sorted.sort_by(|x, y| x.partial_cmp(y).unwrap());
            // Five values, p = 0.5 -> the 1-based position `ceil(0.5 * 5) = 3`,
            // which is index 2. Written out rather than cast, so the test has
            // no float-to-integer conversion of its own to get wrong.
            let expected = sorted[2];
            assert_eq!(percentile(&mut values, 0.5), expected);
        }
    }

    #[test]
    fn percentile_handles_degenerate_inputs() {
        let mut empty: Vec<f64> = Vec::new();
        assert_eq!(percentile(&mut empty, 0.5), 0.0);
        let mut single = vec![7.5_f64];
        assert_eq!(percentile(&mut single, 0.5), 7.5);
        assert_eq!(percentile(&mut single, 0.9), 7.5);
        // An out-of-range or non-finite fraction is clamped rather than
        // panicking or producing a nonsense index.
        let mut values: Vec<f64> = (1..=4).map(f64::from).collect();
        assert_eq!(percentile(&mut values, 1.5), 4.0);
        assert_eq!(percentile(&mut values, -0.5), 1.0);
        assert_eq!(percentile(&mut values, f64::NAN), 1.0);
    }

    #[test]
    fn percentile_sorts_in_place_and_ignores_input_order() {
        let mut a: Vec<f64> = vec![0.9, 0.1, 0.7, 0.3, 0.5];
        let mut b: Vec<f64> = vec![0.1, 0.3, 0.5, 0.7, 0.9];
        assert_eq!(percentile(&mut a, 0.5), percentile(&mut b, 0.5));
        assert_eq!(percentile(&mut a, 0.5), 0.5);
    }
}

#[test]
fn selection_statistic_parses_and_round_trips() {
    for (raw, expected) in [
        ("scale", KvSelectionStatistic::Scale),
        ("k-scale", KvSelectionStatistic::Scale),
        ("rms", KvSelectionStatistic::Rms),
        ("k-rms", KvSelectionStatistic::Rms),
        ("trimmed-max", KvSelectionStatistic::TrimmedMax),
        ("TRIMMED", KvSelectionStatistic::TrimmedMax),
    ] {
        let parsed = KvSelectionStatistic::parse(raw).expect("parses");
        assert_eq!(parsed, expected);
        assert_eq!(KvSelectionStatistic::parse(parsed.as_str()), Ok(expected));
    }
    assert!(KvSelectionStatistic::parse("bogus").is_err());
}

#[test]
fn selection_statistic_can_change_which_layers_are_protected() {
    // Two layers where the ranking by scale and the ranking by RMS
    // disagree: layer 0 has the largest scale but a smaller RMS than
    // layer 1.
    let ranges = vec![
        LayerKvRange {
            layer: 0,
            precision: KvPrecision::Int8,
            k_scale_mean: 10.0,
            k_rms: 1.0,
            ..LayerKvRange::default()
        },
        LayerKvRange {
            layer: 1,
            precision: KvPrecision::Int8,
            k_scale_mean: 2.0,
            k_rms: 5.0,
            ..LayerKvRange::default()
        },
        LayerKvRange {
            layer: 2,
            precision: KvPrecision::Int8,
            k_scale_mean: 1.0,
            k_rms: 1.0,
            ..LayerKvRange::default()
        },
        LayerKvRange {
            layer: 3,
            precision: KvPrecision::Int8,
            k_scale_mean: 0.5,
            k_rms: 0.5,
            ..LayerKvRange::default()
        },
    ];
    let by_scale = schedule_from_statistic(
        &ranges,
        KvSelectionStatistic::Scale,
        KvPrecision::Int8,
        KvPrecision::Int4,
        0.25,
    )
    .expect("schedule");
    let by_rms = schedule_from_statistic(
        &ranges,
        KvSelectionStatistic::Rms,
        KvPrecision::Int8,
        KvPrecision::Int4,
        0.25,
    )
    .expect("schedule");
    assert_eq!(selected_layers(&by_scale, KvPrecision::Int8), vec![0]);
    assert_eq!(selected_layers(&by_rms, KvPrecision::Int8), vec![1]);
}

#[test]
fn the_default_schedule_uses_the_scale_statistic() {
    let ranges: Vec<LayerKvRange> = (0..8)
        .map(|layer| LayerKvRange {
            layer,
            precision: KvPrecision::Int8,
            k_scale_mean: f64::from(u32::try_from(layer).expect("fits u32")),
            k_rms: 100.0 - f64::from(u32::try_from(layer).expect("fits u32")),
            ..LayerKvRange::default()
        })
        .collect();
    let default = schedule_from_dynamic_range(&ranges, KvPrecision::Int8, KvPrecision::Int4, 0.25)
        .expect("schedule");
    let explicit = schedule_from_statistic(
        &ranges,
        KvSelectionStatistic::Scale,
        KvPrecision::Int8,
        KvPrecision::Int4,
        0.25,
    )
    .expect("schedule");
    assert_eq!(
        selected_layers(&default, KvPrecision::Int8),
        selected_layers(&explicit, KvPrecision::Int8)
    );
}

#[test]
fn scale_sq_statistic_is_the_mean_of_the_squared_scales() {
    // The squared-scale statistic must rank by the mean of the SQUARES, not
    // by the square of the mean: the two differ whenever the scales vary.
    let ranges = vec![
        LayerKvRange {
            layer: 0,
            precision: KvPrecision::Int8,
            k_scale_mean: 1.0,
            k_scale_sq_mean: 1.0,
            ..LayerKvRange::default()
        },
        LayerKvRange {
            layer: 1,
            precision: KvPrecision::Int8,
            k_scale_mean: 2.0,
            k_scale_sq_mean: 9.0,
            ..LayerKvRange::default()
        },
    ];
    let by_sq = schedule_from_statistic(
        &ranges,
        KvSelectionStatistic::ScaleSq,
        KvPrecision::Int8,
        KvPrecision::Int4,
        0.5,
    )
    .expect("schedule");
    // The squared statistic must select the layer with the larger mean square.
    assert_eq!(selected_layers(&by_sq, KvPrecision::Int8), vec![1]);
    assert_eq!(KvSelectionStatistic::ScaleSq.as_str(), "scale-sq");
    assert_eq!(
        KvSelectionStatistic::parse("scale-sq"),
        Ok(KvSelectionStatistic::ScaleSq)
    );
}
