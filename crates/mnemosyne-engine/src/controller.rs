//! Closed-loop memory pressure classification, initial planning, and live
//! policy evaluation for Phase 12 adaptive memory budgeting.

use mnemosyne_core::{MnemosyneError, Result};
use mnemosyne_nn::{
    AttentionMode, ExecutionPlanRecommendation, KernelCapabilityMetadata, KvMode, KvPrecision,
    KvPrecisionSchedule, KvRuntimeStats, MemoryBudgetSnapshot, MemoryPolicyAdvisor,
    QualityCalibration, QualityConstraints, SnapKvConfig, TransformerConfig,
    WorkloadCharacteristics,
};
use serde::Serialize;

/// Discrete memory pressure bands derived from live occupancy + projected demand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub enum PressureLevel {
    /// Utilization comfortably below `soft_watermark`.
    Normal,
    /// Utilization reached `soft_watermark`: prefer zero-quality-loss mitigations.
    Elevated,
    /// Utilization reached `high_watermark`: apply controlled KV compression if authorized.
    High,
    /// Utilization reached `critical_watermark`: bypass cooldown to avert OOM failure.
    Critical,
}

/// Selects how live memory pressure is computed from a [`MemoryBudgetSnapshot`].
///
/// The two metrics differ fundamentally when model weights already occupy most of
/// the hard ceiling, which is the common case for commodity 16 GB machines
/// running `Q4_0` weights (for example `Qwen2.5-7B-Q4_0` weights are ~98% of a
/// 4288 MiB ceiling). See `docs/learning/10-adaptive-memory-budgeting-and-mixed-kv.md`
/// and `research/RESULTS.md` for the measured motivation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize)]
pub enum PressureMetric {
    /// `(total_bytes + projected_delta) / hard_limit_bytes`.
    ///
    /// Simple and conservative, but it cannot distinguish "the budget is nearly
    /// full" from "the budget is nearly full **with respect to the part that can
    /// still grow**", so it reaches the critical watermark at token 0 whenever
    /// weights dominate the ceiling and triggers compression that the workload
    /// does not require.
    #[default]
    TotalBudgetFraction,
    /// `(total_bytes - weights_bytes + projected_delta) / (hard_limit_bytes - weights_bytes)`.
    ///
    /// Measures pressure against the *growable* headroom only. Fixed weight bytes
    /// are excluded from both numerator and denominator, so the metric reflects
    /// the resource that KV cache, activations, and scratch can actually compete
    /// for. When `hard_limit_bytes - weights_bytes == 0` the state is `Critical`
    /// because nothing else can be allocated.
    HeadroomRelative,
}

impl PressureMetric {
    /// Parses a CLI/config pressure metric identifier.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "total" | "total-budget" | "total_budget_fraction" => Ok(Self::TotalBudgetFraction),
            "headroom" | "headroom-relative" | "headroom_relative" => Ok(Self::HeadroomRelative),
            _ => Err(MnemosyneError::InvalidParameter {
                name: "pressure_metric",
                reason: format!("unknown pressure metric '{raw}' (expected total or headroom)"),
            }),
        }
    }

    /// Canonical lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TotalBudgetFraction => "total",
            Self::HeadroomRelative => "headroom",
        }
    }
}

/// Configuration thresholds and hysteresis parameters for [`AdaptiveMemoryController`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AdaptiveControllerConfig {
    /// Fraction of hard budget at which zero-loss mitigations activate (`default = 0.70`).
    pub soft_watermark: f64,
    /// Fraction of hard budget at which authorized KV compression activates (`default = 0.82`).
    pub high_watermark: f64,
    /// Fraction of hard budget bypassing cooldown hysteresis (`default = 0.90`).
    pub critical_watermark: f64,
    /// Target fraction of available headroom used during initial static planning (`default = 0.85`).
    pub target_headroom_ratio: f64,
    /// Minimum chunk size permitted during chunk shrinking (`default = 32`).
    pub min_prefill_chunk: usize,
    /// Maximum chunk size permitted during chunked prefill (`default = 512`).
    pub max_prefill_chunk: usize,
    /// Minimum sequence tokens between consecutive non-critical transitions (`default = 32`).
    pub cooldown_tokens: usize,
    /// Authorizes `Int4` / `Kivi2Bit` aggressive compression steps when `true`.
    pub allow_extreme_quant: bool,
    /// Decode token polling interval for `evaluate_live` (`default = 16`).
    pub check_interval_tokens: usize,
    /// Formula used to classify live memory pressure (`default = TotalBudgetFraction`).
    pub pressure_metric: PressureMetric,
    /// Ordering of the KV precision ladder (`default = CompressionRank`).
    pub ladder_ordering: LadderOrdering,
    /// Offline-measured per-model quality calibration.
    ///
    /// When `Some`, the controller refuses to select any KV precision that the
    /// calibration marks as violating
    /// [`QualityConstraints::max_relative_ppl_delta`] or
    /// [`QualityConstraints::require_retrieval_safe`]. When `None`, those two
    /// constraints are **inactive** (there is no measured quality to compare
    /// against) and the controller behaves exactly as before.
    pub quality_calibration: Option<QualityCalibration>,
}

impl Default for AdaptiveControllerConfig {
    fn default() -> Self {
        Self {
            soft_watermark: 0.70,
            high_watermark: 0.82,
            critical_watermark: 0.90,
            target_headroom_ratio: 0.85,
            min_prefill_chunk: 32,
            max_prefill_chunk: 512,
            cooldown_tokens: 32,
            allow_extreme_quant: false,
            check_interval_tokens: 16,
            pressure_metric: PressureMetric::default(),
            ladder_ordering: LadderOrdering::default(),
            quality_calibration: None,
        }
    }
}

/// Concrete adaptation action emitted by [`AdaptiveMemoryController::evaluate_live`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaptationAction {
    /// No change required on this boundary.
    None,
    /// Switch attention execution mode (e.g., to `TiledOnlineSoftmax`).
    SwitchAttentionMode(AttentionMode),
    /// Halve prefill chunk size to cap peak transient activation tensors.
    ShrinkPrefillChunk {
        /// Previous chunk length in tokens.
        from: usize,
        /// Updated chunk length in tokens.
        to: usize,
    },
    /// Reclaim free blocks held in `BlockPool` free lists back to `MemoryLedger`.
    ReclaimPagedBlocks,
    /// Layer-by-layer in-place transcoding of KV storage to tighter representation.
    TranscodeKv {
        /// Target base precision (`F16`, `Int8`, `Int8KInt4V`, `Int4`, `Kivi2Bit`).
        precision: KvPrecision,
        /// Per-layer precision schedule (`Uniform` or `Pyramid`).
        schedule: KvPrecisionSchedule,
    },
    /// Reduce retained `SnapKV` token budget while preserving `original_positions`.
    TightenSnapKv {
        /// New physical slot ceiling per layer.
        max_cache_tokens: usize,
    },
    /// The memory budget cannot be met without violating the configured quality
    /// guardrails, so **no** further compression was applied.
    ///
    /// This is the runtime counterpart of
    /// [`ExecutionPlanRecommendation::quality_refusal`]: the controller refuses
    /// to silently degrade quality, and the operator sees an explicit event
    /// instead of a degraded model.
    RefuseQualityDegradation {
        /// The rung that would have been selected without the guardrail.
        blocked: KvPrecision,
    },
}

impl AdaptationAction {
    /// Human-readable canonical description for logs and `AdaptationEvent` records.
    pub fn summary(&self) -> String {
        match self {
            Self::None => "none".to_string(),
            Self::SwitchAttentionMode(mode) => format!("switch_attention:{}", mode.as_str()),
            Self::ShrinkPrefillChunk { from, to } => format!("shrink_chunk:{from}->{to}"),
            Self::ReclaimPagedBlocks => "reclaim_paged_blocks".to_string(),
            Self::TranscodeKv {
                precision,
                schedule,
            } => format!("transcode_kv:{}:{}", precision.as_str(), schedule.as_str()),
            Self::TightenSnapKv { max_cache_tokens } => {
                format!("tighten_snapkv:{max_cache_tokens}")
            }
            Self::RefuseQualityDegradation { blocked } => {
                format!("refuse_quality_degradation:{}", blocked.as_str())
            }
        }
    }
}

/// Structured audit record of a single closed-loop controller adaptation.
#[derive(Debug, Clone, Serialize)]
pub struct AdaptationEvent {
    /// Monotonic event index (`0, 1, ...`).
    pub step_index: usize,
    /// Execution phase when triggered (`"init"`, `"prefill"`, `"decode"`).
    pub phase: String,
    /// Logical token position (`rope_position`) when triggered.
    pub rope_position: usize,
    /// Classified pressure band driving this decision.
    pub pressure: PressureLevel,
    /// Projected ledger utilization fraction `[0.0, ...)`.
    pub utilization: f64,
    /// Human-readable diagnostic rationale.
    pub reason: String,
    /// Executed adaptation summary (`AdaptationAction::summary`).
    pub action: String,
    /// Managed KV bytes prior to executing the action.
    pub kv_bytes_before: usize,
    /// Managed KV bytes immediately after executing the action.
    pub kv_bytes_after: usize,
    /// Total managed ledger bytes immediately after executing the action.
    pub total_bytes_after: usize,
}

const DEFAULT_KIVI_RESIDUAL_LEN: usize = 32;

/// Ordering used when the controller walks its KV precision ladder.
///
/// The two orderings differ because **quality is not monotone in compression
/// ratio**. Measured on `Qwen2.5-0.5B-Q4_0` (3 passages, `research/RESULTS.md`
/// Section 3.3): `int8` mean KL 0.0158, `int8k4v` 0.0281, `kivi2` 0.4779,
/// `int4` 1.0984 — while `int4` (3,456 B/token) occupies *more* memory than
/// `kivi2` (2,688 B/token). A byte-ordered ladder therefore walks through the
/// worst-KL rung before reaching a better one.
///
/// **Caveat measured in the same session:** on `Qwen2.5-1.5B-Q4_0` *both* 2-bit
/// rungs (`kivi2` and `int4`) fail exact needle retrieval (0/4 each), so this
/// ordering improves logit-level fidelity but does **not** restore retrieval
/// at 2 bits on this model. See `research/RESULTS.md` Section 2.7.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize)]
pub enum LadderOrdering {
    /// Order rungs by `KvPrecision::compression_rank` (least compressed first).
    /// This is the historical behaviour and the default.
    #[default]
    CompressionRank,
    /// Order rungs by measured logit-level quality per byte: `F32 -> F16 ->
    /// Int8 -> Int8KInt4V -> Kivi2Bit -> Int4`. `Int4` is Pareto-dominated by
    /// `Kivi2Bit` on the tested models (more bytes *and* 2.3x worse mean KL), so
    /// it is only reachable when nothing else fits. This ordering is derived
    /// from logit divergence only: both 2-bit rungs still fail exact needle
    /// retrieval on `Qwen2.5-1.5B-Q4_0` (0/4 each).
    QualityPerByte,
}

impl LadderOrdering {
    /// Parses a CLI/config ladder ordering identifier.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "compression" | "compression-rank" | "compression_rank" | "bytes" => {
                Ok(Self::CompressionRank)
            }
            "quality" | "quality-per-byte" | "quality_per_byte" => Ok(Self::QualityPerByte),
            _ => Err(MnemosyneError::InvalidParameter {
                name: "ladder_ordering",
                reason: format!(
                    "unknown ladder ordering '{raw}' (expected compression or quality)"
                ),
            }),
        }
    }

    /// Canonical lowercase label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CompressionRank => "compression",
            Self::QualityPerByte => "quality",
        }
    }
}

/// Rungs of the KV precision ladder, ordered by **quality** (best first).
///
/// Ordering rationale (measured, `research/RESULTS.md` Sections 3.3 and 2.7):
/// `int8` mean KL 0.0158 > `int8k4v` 0.0281 > `kivi2` 0.4779 > `int4` 1.0984,
/// while `int4` occupies *more* bytes than `kivi2`. `Kivi2Bit` therefore
/// precedes `Int4` even though it compresses less, and `Int4` is retained only
/// as a last-resort fallback. `Kivi2Bit` is listed with the uniform schedule
/// because the pyramid variant protects the edge layers at `Int8` and therefore
/// costs *more* bytes than uniform `Kivi2Bit`; the pyramid `Int4` variant is
/// kept after uniform `Kivi2Bit` for the same reason.
///
/// **Scope limit:** this ordering is derived from logit divergence and
/// perplexity only. On `Qwen2.5-1.5B-Q4_0` *both* 2-bit rungs fail exact needle
/// retrieval (0/4 each), so preferring `Kivi2Bit` over `Int4` improves
/// logit-level fidelity without restoring retrieval at 2 bits.
const LADDER_QUALITY: &[(KvPrecision, KvPrecisionSchedule, bool)] = &[
    (KvPrecision::F32, KvPrecisionSchedule::Uniform, false),
    (KvPrecision::F16, KvPrecisionSchedule::Uniform, false),
    (KvPrecision::Int8, KvPrecisionSchedule::Uniform, false),
    (
        KvPrecision::Int8KInt4V,
        KvPrecisionSchedule::Pyramid {
            edge: KvPrecision::Int8,
            interior: KvPrecision::Int8KInt4V,
        },
        false,
    ),
    (KvPrecision::Int8KInt4V, KvPrecisionSchedule::Uniform, false),
    (KvPrecision::Kivi2Bit, KvPrecisionSchedule::Uniform, true),
    (
        KvPrecision::Int4,
        KvPrecisionSchedule::Pyramid {
            edge: KvPrecision::Int8,
            interior: KvPrecision::Int4,
        },
        true,
    ),
    (KvPrecision::Int4, KvPrecisionSchedule::Uniform, true),
];

const LADDER: &[(KvPrecision, KvPrecisionSchedule, bool)] = &[
    (KvPrecision::F32, KvPrecisionSchedule::Uniform, false),
    (KvPrecision::F16, KvPrecisionSchedule::Uniform, false),
    (KvPrecision::Int8, KvPrecisionSchedule::Uniform, false),
    (
        KvPrecision::Int8KInt4V,
        KvPrecisionSchedule::Pyramid {
            edge: KvPrecision::Int8,
            interior: KvPrecision::Int8KInt4V,
        },
        false,
    ),
    (KvPrecision::Int8KInt4V, KvPrecisionSchedule::Uniform, false),
    (
        KvPrecision::Int4,
        KvPrecisionSchedule::Pyramid {
            edge: KvPrecision::Int8,
            interior: KvPrecision::Int4,
        },
        true,
    ),
    (KvPrecision::Int4, KvPrecisionSchedule::Uniform, true),
    (
        KvPrecision::Kivi2Bit,
        KvPrecisionSchedule::Pyramid {
            edge: KvPrecision::Int8,
            interior: KvPrecision::Kivi2Bit,
        },
        true,
    ),
];

fn estimate_schedule_kv_bytes(
    precision: KvPrecision,
    schedule: KvPrecisionSchedule,
    tokens: usize,
    num_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> usize {
    let mut per_tok = 0_usize;
    for layer_idx in 0..num_layers {
        let lp = schedule.precision_for_layer(precision, layer_idx, num_layers);
        per_tok = per_tok.saturating_add(lp.estimated_bytes_per_token_per_layer(
            n_kv_heads,
            head_dim,
            DEFAULT_KIVI_RESIDUAL_LEN,
        ));
    }
    per_tok.saturating_mul(tokens)
}

fn estimate_chunk_activation_bytes(chunk: usize, n_kv_heads: usize, head_dim: usize) -> usize {
    // Peak transient buffers in one decoder layer: hidden + normed + Q/K/V + gate/up + residuals
    let hidden_approx = n_kv_heads
        .saturating_mul(head_dim)
        .saturating_mul(4)
        .max(head_dim * 4);
    chunk
        .saturating_mul(hidden_approx)
        .saturating_mul(16)
        .saturating_mul(4)
}

/// Closed-loop adaptive memory controller enforcing [`QualityConstraints`] and
/// budget ceilings across initial planning and runtime prefill/decode boundaries.
#[derive(Debug, Clone)]
pub struct AdaptiveMemoryController {
    cfg: AdaptiveControllerConfig,
    constraints: QualityConstraints,
    last_adaptation_rope_pos: Option<usize>,
    reclaimed_at_rope_pos: Option<usize>,
    /// Latch: a quality-guardrail refusal has already been reported for the
    /// current episode, so the controller does not emit the same refusal event
    /// at every subsequent evaluation boundary.
    quality_refusal_reported: bool,
    events: Vec<AdaptationEvent>,
}

impl AdaptiveMemoryController {
    /// Creates a new controller with `cfg` thresholds and strict `constraints`.
    pub fn new(cfg: AdaptiveControllerConfig, constraints: QualityConstraints) -> Self {
        Self {
            cfg,
            constraints,
            last_adaptation_rope_pos: None,
            reclaimed_at_rope_pos: None,
            quality_refusal_reported: false,
            events: Vec::new(),
        }
    }

    /// Active threshold & hysteresis configuration.
    pub const fn config(&self) -> &AdaptiveControllerConfig {
        &self.cfg
    }

    /// Enforced quality constraints preventing silent degradation.
    pub const fn constraints(&self) -> &QualityConstraints {
        &self.constraints
    }

    /// Returns the KV precision ladder in the configured order.
    fn ladder(&self) -> &'static [(KvPrecision, KvPrecisionSchedule, bool)] {
        match self.cfg.ladder_ordering {
            LadderOrdering::CompressionRank => LADDER,
            LadderOrdering::QualityPerByte => LADDER_QUALITY,
        }
    }

    /// Returns `true` when `precision` is allowed by the configured quality
    /// guardrails.
    ///
    /// Without a calibration the guardrails are **inactive** (there is no
    /// measured quality to compare against) and every precision is permitted.
    /// With a calibration, a precision that is absent from the calibration is
    /// **not** permitted, because an unmeasured rung cannot be shown to satisfy
    /// a quality constraint.
    pub fn precision_permitted(&self, precision: KvPrecision) -> bool {
        match &self.cfg.quality_calibration {
            Some(cal) => cal.permits(precision, &self.constraints),
            None => true,
        }
    }

    /// Returns the precision the quality guardrails would reject, if any.
    pub fn quality_blocked_precision(&self) -> Option<KvPrecision> {
        self.cfg.quality_calibration.as_ref().and_then(|cal| {
            cal.entries
                .iter()
                .find(|e| !cal.permits(e.precision, &self.constraints))
                .map(|e| e.precision)
        })
    }

    /// Chronological audit trail of triggered [`AdaptationEvent`]s.
    pub fn events(&self) -> &[AdaptationEvent] {
        &self.events
    }

    /// Appends a verified adaptation event to the controller's telemetry history.
    pub fn record_event(&mut self, event: AdaptationEvent) {
        if !event.action.starts_with("shrink_chunk")
            && !event.action.starts_with("switch_attention")
        {
            self.last_adaptation_rope_pos = Some(event.rope_position);
        }
        self.events.push(event);
    }

    /// Classifies [`PressureLevel`] after factoring in `projected_delta_bytes`.
    ///
    /// The utilization fraction is computed with the formula selected by
    /// [`AdaptiveControllerConfig::pressure_metric`]:
    /// - [`PressureMetric::TotalBudgetFraction`]: `(total + projected) / hard_limit`.
    /// - [`PressureMetric::HeadroomRelative`]: `(total - weights + projected) / (hard_limit - weights)`,
    ///   i.e. pressure against the bytes that KV cache, activations, and scratch can
    ///   still compete for.
    #[allow(clippy::cast_precision_loss)]
    pub fn classify_pressure(
        &self,
        snap: &MemoryBudgetSnapshot,
        projected_delta_bytes: usize,
    ) -> PressureLevel {
        if snap.hard_limit_bytes == usize::MAX || snap.hard_limit_bytes == 0 {
            return PressureLevel::Normal;
        }
        let (util, projected_total) = match self.cfg.pressure_metric {
            PressureMetric::TotalBudgetFraction => {
                let projected_total = snap.total_bytes.saturating_add(projected_delta_bytes);
                (
                    (projected_total as f64) / (snap.hard_limit_bytes as f64),
                    projected_total,
                )
            }
            PressureMetric::HeadroomRelative => {
                let growable_limit = snap.hard_limit_bytes.saturating_sub(snap.weights_bytes);
                if growable_limit == 0 {
                    // No room for anything beyond the already-committed weights.
                    return PressureLevel::Critical;
                }
                let growable_used = snap.total_bytes.saturating_sub(snap.weights_bytes);
                let projected_growable = growable_used.saturating_add(projected_delta_bytes);
                (
                    (projected_growable as f64) / (growable_limit as f64),
                    snap.total_bytes.saturating_add(projected_delta_bytes),
                )
            }
        };
        if util >= self.cfg.critical_watermark || projected_total > snap.hard_limit_bytes {
            PressureLevel::Critical
        } else if util >= self.cfg.high_watermark {
            PressureLevel::High
        } else if util >= self.cfg.soft_watermark {
            PressureLevel::Elevated
        } else {
            PressureLevel::Normal
        }
    }

    /// Selects an initial lossless-first execution plan and per-layer precision schedule
    /// honoring [`QualityConstraints`], tiled attention, and hardware thread topology.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    pub fn plan_initial(
        &self,
        budget: &MemoryBudgetSnapshot,
        workload: &WorkloadCharacteristics,
        caps: &KernelCapabilityMetadata,
    ) -> (ExecutionPlanRecommendation, KvPrecisionSchedule) {
        let attn = if caps.supports_tiled_attention
            && (workload.prompt_len >= 64 || budget.hard_limit_bytes < usize::MAX)
        {
            AttentionMode::TiledOnlineSoftmax
        } else {
            AttentionMode::StandardSdpa
        };

        let bounded_avail = if budget.hard_limit_bytes == usize::MAX {
            usize::MAX
        } else {
            ((budget.available_bytes as f64) * self.cfg.target_headroom_ratio).floor() as usize
        };

        // Pick largest safe chunk size in [min_prefill_chunk, max_prefill_chunk]
        let mut chunk = if workload.prompt_len > 64 {
            Some(
                workload
                    .prompt_len
                    .min(self.cfg.max_prefill_chunk)
                    .max(self.cfg.min_prefill_chunk),
            )
        } else {
            None
        };
        if let Some(c) = chunk {
            let mut cur_c = c;
            while cur_c > self.cfg.min_prefill_chunk
                && estimate_chunk_activation_bytes(cur_c, workload.n_kv_heads, workload.head_dim)
                    > bounded_avail / 3
            {
                cur_c = (cur_c / 2).max(self.cfg.min_prefill_chunk);
            }
            chunk = Some(cur_c);
        }
        let chunk_act = estimate_chunk_activation_bytes(
            chunk.unwrap_or(1),
            workload.n_kv_heads,
            workload.head_dim,
        );

        let mut kv_mode = if workload.batch_size > 1 {
            KvMode::Paged
        } else {
            KvMode::Contiguous
        };
        let mut kv_precision = KvPrecision::F32;
        let mut schedule = KvPrecisionSchedule::Uniform;
        let mut snapkv = None;
        let mut quality_refusal = None;

        let fp32_kv = estimate_schedule_kv_bytes(
            KvPrecision::F32,
            KvPrecisionSchedule::Uniform,
            workload.target_context_len,
            workload.num_layers,
            workload.n_kv_heads,
            workload.head_dim,
        );

        if self.constraints.allow_lossy_kv
            && caps.supports_quantized_kv
            && fp32_kv.saturating_add(chunk_act) > bounded_avail
        {
            let mut picked = None;
            let mut blocked_by_quality = None;
            for &(prec, sched, is_extreme) in self.ladder() {
                if is_extreme && !self.cfg.allow_extreme_quant {
                    continue;
                }
                let est = estimate_schedule_kv_bytes(
                    prec,
                    sched,
                    workload.target_context_len,
                    workload.num_layers,
                    workload.n_kv_heads,
                    workload.head_dim,
                );
                if est.saturating_add(chunk_act) > bounded_avail {
                    continue;
                }
                // Quality guardrail: a rung that the offline calibration marks as
                // violating the configured perplexity / retrieval constraints is
                // **not** eligible, even though it fits the memory budget.
                if let Some(cal) = &self.cfg.quality_calibration {
                    if !cal.permits(prec, &self.constraints) {
                        // Remember the **first** rung that fits but is blocked: that
                        // is the one the controller would have used without the
                        // guardrail, and therefore the one worth reporting.
                        if blocked_by_quality.is_none() {
                            blocked_by_quality = Some(prec);
                        }
                        continue;
                    }
                }
                picked = Some((prec, sched));
                break;
            }
            if let Some((prec, sched)) = picked {
                kv_mode = KvMode::Quantized;
                kv_precision = prec;
                schedule = sched;
            } else {
                // Emergency fallback along allowed steps (up to extreme if enabled, else Int8KInt4V)
                let fallback = if self.cfg.allow_extreme_quant {
                    (
                        KvPrecision::Kivi2Bit,
                        KvPrecisionSchedule::Pyramid {
                            edge: KvPrecision::Int8,
                            interior: KvPrecision::Kivi2Bit,
                        },
                    )
                } else {
                    (
                        KvPrecision::Int8KInt4V,
                        KvPrecisionSchedule::Pyramid {
                            edge: KvPrecision::Int8,
                            interior: KvPrecision::Int8KInt4V,
                        },
                    )
                };
                // The emergency fallback is still subject to the quality
                // guardrails. If it is not permitted, the honest outcome is a
                // **refusal**, not a silent degradation.
                if self.precision_permitted(fallback.0) {
                    kv_mode = KvMode::Quantized;
                    kv_precision = fallback.0;
                    schedule = fallback.1;
                } else {
                    // Name the best rung the guardrails rejected, so the caller
                    // can report *what* would have been used without the guardrail.
                    quality_refusal = Some(blocked_by_quality.unwrap_or(fallback.0));
                }
            }
        } else if self.constraints.allow_eviction
            && !self.constraints.allow_lossy_kv
            && fp32_kv.saturating_add(chunk_act) > bounded_avail
        {
            let per_tok = estimate_schedule_kv_bytes(
                KvPrecision::F32,
                KvPrecisionSchedule::Uniform,
                1,
                workload.num_layers,
                workload.n_kv_heads,
                workload.head_dim,
            )
            .max(1);
            let max_tokens = (bounded_avail.saturating_sub(chunk_act) / per_tok)
                .clamp(64, workload.target_context_len.max(64));
            kv_mode = KvMode::SnapKv;
            snapkv = Some(SnapKvConfig {
                max_cache_tokens: max_tokens,
                window_size: (max_tokens / 4).clamp(4, 32),
                sink_tokens: 4,
                pool_kernel_size: 5,
                enabled: true,
            });
        }

        let plan = ExecutionPlanRecommendation {
            kv_mode,
            kv_precision,
            attention_mode: attn,
            prefill_chunk_size: chunk,
            snapkv,
            prefill_threads: Some(caps.logical_cores),
            decode_threads: Some(caps.logical_cores.clamp(1, 6)),
            quality_refusal,
        };
        (plan, schedule)
    }

    /// Evaluates live [`MemoryLedger`] utilization + projected delta and chooses the
    /// highest-priority compliant mitigation, honoring hysteresis cooldowns.
    #[allow(
        clippy::too_many_arguments,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    pub fn evaluate_live(
        &mut self,
        snap: &MemoryBudgetSnapshot,
        kv_stats: &KvRuntimeStats,
        model_cfg: &TransformerConfig,
        current_chunk: usize,
        remaining_tokens: usize,
        phase: &str,
    ) -> (PressureLevel, AdaptationAction, String) {
        let next_tokens = if phase == "prefill" {
            current_chunk.min(remaining_tokens.max(1))
        } else {
            1
        };
        let upcoming_act = estimate_chunk_activation_bytes(
            next_tokens,
            model_cfg.num_key_value_heads,
            model_cfg.head_dim,
        );
        let per_tok_kv = kv_stats.precision.estimated_bytes_per_token_per_layer(
            model_cfg.num_key_value_heads,
            model_cfg.head_dim,
            DEFAULT_KIVI_RESIDUAL_LEN,
        ) * model_cfg.num_hidden_layers;
        let upcoming_kv = per_tok_kv.saturating_mul(next_tokens);
        let projected_delta = upcoming_act.saturating_add(upcoming_kv);
        let pressure = self.classify_pressure(snap, projected_delta);

        if pressure == PressureLevel::Normal {
            return (
                PressureLevel::Normal,
                AdaptationAction::None,
                "utilization within soft watermark".to_string(),
            );
        }

        if kv_stats.attention_mode != AttentionMode::TiledOnlineSoftmax {
            return (
                pressure,
                AdaptationAction::SwitchAttentionMode(AttentionMode::TiledOnlineSoftmax),
                "enabling O(Br*Bc) tiled online-softmax attention to bound scratch peak"
                    .to_string(),
            );
        }

        if phase == "prefill"
            && current_chunk > self.cfg.min_prefill_chunk
            && (pressure >= PressureLevel::High || projected_delta > snap.available_bytes / 2)
        {
            let next_chunk = (current_chunk / 2).max(self.cfg.min_prefill_chunk);
            return (
                pressure,
                AdaptationAction::ShrinkPrefillChunk {
                    from: current_chunk,
                    to: next_chunk,
                },
                format!(
                    "halving prefill chunk {current_chunk} -> {next_chunk} under {pressure:?} pressure"
                ),
            );
        }

        if kv_stats.mode == KvMode::Paged
            && self.reclaimed_at_rope_pos != Some(kv_stats.logical_tokens)
        {
            self.reclaimed_at_rope_pos = Some(kv_stats.logical_tokens);
            return (
                pressure,
                AdaptationAction::ReclaimPagedBlocks,
                "reclaiming pooled free physical KV blocks".to_string(),
            );
        }

        let in_cooldown = self.last_adaptation_rope_pos.is_some_and(|prev| {
            kv_stats.logical_tokens.saturating_sub(prev) < self.cfg.cooldown_tokens
        });
        if pressure != PressureLevel::Critical && in_cooldown {
            return (
                pressure,
                AdaptationAction::None,
                "cooldown active between non-critical KV transitions".to_string(),
            );
        }

        if self.constraints.allow_lossy_kv
            && matches!(kv_stats.mode, KvMode::Quantized | KvMode::Contiguous)
            && (pressure >= PressureLevel::High || pressure == PressureLevel::Critical)
        {
            let cur_rank = kv_stats.precision.compression_rank();
            // Never step to a rung that would *grow* the KV footprint: the ladder
            // may be ordered by quality (Section 2.5 of `research/RESULTS.md`),
            // and quality ordering is not byte ordering on every model.
            let cur_bytes_per_token = kv_stats
                .precision
                .estimated_bytes_per_token_per_layer(
                    model_cfg.num_key_value_heads,
                    model_cfg.head_dim,
                    DEFAULT_KIVI_RESIDUAL_LEN,
                )
                .saturating_mul(model_cfg.num_hidden_layers);
            let mut blocked_by_quality = None;
            for &(prec, sched, is_extreme) in self.ladder() {
                if is_extreme
                    && !self.cfg.allow_extreme_quant
                    && pressure != PressureLevel::Critical
                {
                    continue;
                }
                let target_bytes_per_token = estimate_schedule_kv_bytes(
                    prec,
                    sched,
                    1,
                    model_cfg.num_hidden_layers,
                    model_cfg.num_key_value_heads,
                    model_cfg.head_dim,
                );
                if target_bytes_per_token > cur_bytes_per_token {
                    continue;
                }
                if prec.compression_rank() <= cur_rank {
                    continue;
                }
                // Quality guardrail: refuse to transcode into a rung that the
                // offline calibration marks as violating the configured
                // perplexity / retrieval constraints.
                if !self.precision_permitted(prec) {
                    if blocked_by_quality.is_none() {
                        blocked_by_quality = Some(prec);
                    }
                    continue;
                }
                // A successful transcode ends the current refusal episode, so
                // a later refusal is reported again if the situation recurs.
                self.quality_refusal_reported = false;
                return (
                    pressure,
                    AdaptationAction::TranscodeKv {
                        precision: prec,
                        schedule: sched,
                    },
                    format!(
                        "transcoding KV {} -> {} ({}) under {pressure:?} pressure",
                        kv_stats.precision.as_str(),
                        prec.as_str(),
                        sched.as_str()
                    ),
                );
            }
            if let Some(blocked) = blocked_by_quality {
                if self.quality_refusal_reported {
                    // The refusal was already reported for this episode. Do not
                    // emit the same event at every evaluation boundary; the
                    // guardrail stays in force and no further degradation is
                    // applied.
                    return (
                        pressure,
                        AdaptationAction::None,
                        format!(
                            "quality guardrail still blocks KV degradation ({}); \
                             refusal already reported, no further degradation applied",
                            blocked.as_str()
                        ),
                    );
                }
                self.quality_refusal_reported = true;
                return (
                    pressure,
                    AdaptationAction::RefuseQualityDegradation { blocked },
                    format!(
                        "refusing to degrade KV below the configured quality guardrail; \
                         {} was the next rung but is not permitted",
                        blocked.as_str()
                    ),
                );
            }
        }

        if self.constraints.allow_eviction && kv_stats.mode == KvMode::SnapKv {
            let new_cap = (kv_stats.physical_tokens * 3 / 4).max(32);
            if new_cap < kv_stats.physical_tokens {
                return (
                    pressure,
                    AdaptationAction::TightenSnapKv {
                        max_cache_tokens: new_cap,
                    },
                    format!("tightening SnapKV retention budget to {new_cap} slots"),
                );
            }
        }

        (
            pressure,
            AdaptationAction::None,
            "no further constraint-compliant mitigation available".to_string(),
        )
    }
}

impl MemoryPolicyAdvisor for AdaptiveMemoryController {
    fn recommend_plan(
        &self,
        budget: &MemoryBudgetSnapshot,
        workload: &WorkloadCharacteristics,
        caps: &KernelCapabilityMetadata,
        _constraints: &QualityConstraints,
    ) -> ExecutionPlanRecommendation {
        self.plan_initial(budget, workload, caps).0
    }
}
