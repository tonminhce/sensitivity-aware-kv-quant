//! Milestone 4 preparation: Adaptive Memory Intelligence policy interfaces &
//! telemetry structs.
//!
//! Defines explicit inspection contracts without prematurely adding heuristic
//! controllers. [`StaticPolicyAdvisor`] strictly preserves lossless defaults
//! unless the caller explicitly sets `QualityConstraints::allow_lossy_kv`.

use crate::kv::{KvMode, KvPrecision, SnapKvConfig};
use crate::kv_cache::AttentionMode;
use serde::{Deserialize, Serialize};

/// Snapshot of runtime memory budgets and live occupancy exposed to policy advisors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudgetSnapshot {
    /// Hard ceiling configured in [`mnemosyne_core::MemoryLedger`].
    pub hard_limit_bytes: usize,
    /// Currently allocated total managed bytes.
    pub total_bytes: usize,
    /// Static weight bytes already committed.
    pub weights_bytes: usize,
    /// Currently allocated KV cache bytes.
    pub kv_cache_bytes: usize,
    /// Remaining headroom before hitting `hard_limit_bytes`.
    pub available_bytes: usize,
}

/// Request and sequence workload properties relevant to cache/kernel selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkloadCharacteristics {
    /// Expected total context length (`prompt + generation`).
    pub target_context_len: usize,
    /// Prompt length during prefill phase.
    pub prompt_len: usize,
    /// Expected number of tokens to generate.
    pub max_new_tokens: usize,
    /// Concurrent active sequences sharing pools.
    pub batch_size: usize,
    /// Number of Transformer decoder layers.
    pub num_layers: usize,
    /// Key/value heads per layer.
    pub n_kv_heads: usize,
    /// Per-head dimensionality.
    pub head_dim: usize,
}

/// Host hardware and compiled kernel capability metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelCapabilityMetadata {
    /// Active SIMD/scalar CPU tier label (e.g. `"x86_64-avx2-fma"`).
    pub cpu_tier: &'static str,
    /// Logical hardware thread count.
    pub logical_cores: usize,
    /// Whether physical Apple Metal compute is compiled & available.
    pub metal_available: bool,
    /// Whether IO-aware tiled online-softmax attention is available.
    pub supports_tiled_attention: bool,
    /// Whether native low-precision/quantized KV storage is available.
    pub supports_quantized_kv: bool,
}

/// Quality guardrails constraining any automatic compression or quantization policy.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct QualityConstraints {
    /// Must be `true` before any policy may choose `Int8`/`Int4`/`Kivi2Bit` KV storage.
    pub allow_lossy_kv: bool,
    /// Must be `true` before any policy may choose `SnapKV` token eviction.
    pub allow_eviction: bool,
    /// Maximum tolerable perplexity increase ratio (if known from empirical evaluation).
    ///
    /// This field is **only enforceable when a [`QualityCalibration`] is supplied**
    /// to the controller (see
    /// `mnemosyne_engine::AdaptiveControllerConfig::quality_calibration`); without
    /// measured per-model numbers there is nothing to compare the ratio against,
    /// and the constraint is then documented as inactive rather than silently
    /// ignored.
    pub max_relative_ppl_delta: Option<f64>,
    /// When `true`, only precisions whose calibration entry is marked
    /// retrieval-safe may be selected.
    ///
    /// This exists because a perplexity-only guardrail is **not sufficient**: on
    /// `Qwen2.5-1.5B-Q4_0` the `Kivi2Bit` rung scores mean KL 0.4779 (2.3x better
    /// than uniform `Int4`) yet still fails exact needle retrieval 0/4, while
    /// uniform `Int4` fails 0/3. A guardrail that only watches perplexity would
    /// accept a configuration that cannot retrieve.
    pub require_retrieval_safe: bool,
}

/// Offline-measured quality for one KV precision on one model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KvQualityCalibration {
    /// The calibrated KV precision.
    pub precision: KvPrecision,
    /// Measured relative perplexity increase against the lossless reference,
    /// averaged over the evaluation passages.
    pub relative_ppl_delta: f64,
    /// The **worst** measured relative perplexity increase over any single
    /// evaluation passage.
    ///
    /// The guardrail compares against this value, not the mean: the per-passage
    /// spread is large (measured on `Qwen2.5-0.5B-Q4_0`, uniform `int4` scores
    /// +2.17 on one passage and +11.49 on another), so a mean-based threshold
    /// would admit a configuration that degrades badly on some inputs.
    pub worst_relative_ppl_delta: f64,
    /// Whether the precision passed the exact needle-retrieval probe.
    pub retrieval_safe: bool,
}

/// Per-model quality calibration produced by an offline evaluation.
///
/// This is deliberately **not** an online measurement: the runtime has no cheap
/// way to estimate the retrieval quality of a quantized KV cache, and the
/// measurements that motivated this type show that logit-fidelity proxies do
/// not predict retrieval success. The calibration therefore carries the
/// measurements that were actually taken.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityCalibration {
    /// Identifier of the model the entries were measured on (e.g. a GGUF stem).
    pub model_id: String,
    /// Per-precision measured quality.
    pub entries: Vec<KvQualityCalibration>,
}

impl QualityCalibration {
    /// Returns the measured entry for `precision`, if the model was calibrated for it.
    pub fn entry(&self, precision: KvPrecision) -> Option<&KvQualityCalibration> {
        self.entries.iter().find(|e| e.precision == precision)
    }

    /// Returns `true` when `precision` satisfies both configured guardrails.
    ///
    /// A precision with **no** calibration entry is treated as **not** permitted:
    /// an unmeasured rung cannot be shown to satisfy a quality constraint, and
    /// silently admitting it would defeat the purpose of the guardrail.
    pub fn permits(&self, precision: KvPrecision, constraints: &QualityConstraints) -> bool {
        let Some(entry) = self.entry(precision) else {
            return false;
        };
        if let Some(max_delta) = constraints.max_relative_ppl_delta {
            if entry.worst_relative_ppl_delta > max_delta {
                return false;
            }
        }
        !constraints.require_retrieval_safe || entry.retrieval_safe
    }

    /// Returns the calibrated entries as
    /// `(precision, mean_relative_ppl_delta, worst_relative_ppl_delta, retrieval_safe)`.
    pub fn summary(&self) -> Vec<(KvPrecision, f64, f64, bool)> {
        self.entries
            .iter()
            .map(|e| {
                (
                    e.precision,
                    e.relative_ppl_delta,
                    e.worst_relative_ppl_delta,
                    e.retrieval_safe,
                )
            })
            .collect()
    }
}

/// Observed latency and memory telemetry fed back to policy advisors between turns/runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolicyTelemetry {
    /// Measured prefill throughput (`tok/s`).
    pub prefill_tok_per_sec: f64,
    /// Measured decode throughput (`tok/s`).
    pub decode_tok_per_sec: f64,
    /// Effective KV bytes consumed per logical token.
    pub kv_bytes_per_token: f64,
    /// Peak managed bytes observed in the most recent window.
    pub peak_tracked_bytes: usize,
}

/// Execution strategy recommendation produced by a [`MemoryPolicyAdvisor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionPlanRecommendation {
    /// Recommended KV cache topology.
    pub kv_mode: KvMode,
    /// Recommended KV precision.
    pub kv_precision: KvPrecision,
    /// Recommended attention algorithm.
    pub attention_mode: AttentionMode,
    /// Optional chunked prefill size (`None` = unchunked).
    pub prefill_chunk_size: Option<usize>,
    /// Optional `SnapKV` budget when `kv_mode == KvMode::SnapKv`.
    pub snapkv: Option<SnapKvConfig>,
    /// Optional thread count override for compute-heavy prefill.
    pub prefill_threads: Option<usize>,
    /// Optional thread count override for bandwidth-bound decode.
    pub decode_threads: Option<usize>,
    /// Set when the only budget-fitting KV precision was **rejected by the
    /// quality guardrails** (see [`QualityConstraints::calibration`]).
    ///
    /// `Some(precision)` names the rung that would have been used if quality had
    /// not been protected. A caller that receives this must treat the plan as a
    /// **refusal**: the budget cannot be met without violating the configured
    /// quality constraints, and silently picking a different rung would defeat
    /// the guardrail.
    pub quality_refusal: Option<KvPrecision>,
}

/// Clean interface for future Milestone 4 adaptive memory intelligence controllers.
pub trait MemoryPolicyAdvisor {
    /// Recommends an execution plan given budget, workload, hardware, and quality guardrails.
    fn recommend_plan(
        &self,
        budget: &MemoryBudgetSnapshot,
        workload: &WorkloadCharacteristics,
        caps: &KernelCapabilityMetadata,
        constraints: &QualityConstraints,
    ) -> ExecutionPlanRecommendation;
}

/// Deterministic Milestone 3 baseline policy advisor:
/// - Always prefers IO-aware tiled attention when `prompt_len >= 128` (`O(Br*Bc)` scratch).
/// - Uses lossless `F32` (or `Paged` when multi-sequence) by default.
/// - Only selects `Int8`/`Kivi2Bit`/`SnapKV` if headroom is insufficient AND
///   `QualityConstraints` explicitly authorizes lossy compression/eviction.
#[derive(Debug, Clone, Copy, Default)]
pub struct StaticPolicyAdvisor;

impl MemoryPolicyAdvisor for StaticPolicyAdvisor {
    fn recommend_plan(
        &self,
        budget: &MemoryBudgetSnapshot,
        workload: &WorkloadCharacteristics,
        caps: &KernelCapabilityMetadata,
        constraints: &QualityConstraints,
    ) -> ExecutionPlanRecommendation {
        let fp32_kv_bytes = workload
            .target_context_len
            .saturating_mul(workload.num_layers)
            .saturating_mul(workload.n_kv_heads)
            .saturating_mul(workload.head_dim)
            .saturating_mul(2 * 4);

        let attn = if caps.supports_tiled_attention && workload.prompt_len >= 128 {
            AttentionMode::TiledOnlineSoftmax
        } else {
            AttentionMode::StandardSdpa
        };
        let chunk = if workload.prompt_len > 512 {
            Some(256)
        } else {
            None
        };

        let mut kv_mode = if workload.batch_size > 1 {
            KvMode::Paged
        } else {
            KvMode::Contiguous
        };
        let mut kv_precision = KvPrecision::F32;
        let mut snapkv = None;

        // Never activate lossy compression silently unless authorized & needed for budget!
        if fp32_kv_bytes > budget.available_bytes && constraints.allow_lossy_kv {
            if caps.supports_quantized_kv {
                if fp32_kv_bytes / 4 <= budget.available_bytes {
                    kv_mode = KvMode::Quantized;
                    kv_precision = KvPrecision::Int8;
                } else {
                    kv_mode = KvMode::Quantized;
                    kv_precision = KvPrecision::Kivi2Bit;
                }
            }
        } else if fp32_kv_bytes > budget.available_bytes && constraints.allow_eviction {
            let max_tokens = (workload.target_context_len / 2).max(64);
            kv_mode = KvMode::SnapKv;
            snapkv = Some(SnapKvConfig {
                max_cache_tokens: max_tokens,
                window_size: (max_tokens / 4).clamp(4, 32),
                sink_tokens: 4,
                pool_kernel_size: 5,
                enabled: true,
            });
        }

        ExecutionPlanRecommendation {
            kv_mode,
            kv_precision,
            attention_mode: attn,
            prefill_chunk_size: chunk,
            snapkv,
            prefill_threads: Some(caps.logical_cores),
            decode_threads: Some(caps.logical_cores.clamp(1, 6)),
            quality_refusal: None,
        }
    }
}
