//! Closed-loop prefill + autoregressive decode runtime session executing
//! under [`AdaptiveMemoryController`].

use std::sync::Arc;

use mnemosyne_core::{MemoryLedger, MemorySnapshot, MnemosyneError, Result};
use mnemosyne_models::generate::{
    GenerationBackend, GenerationConfig, GenerationMetrics, TextOutput, run_generation,
};
use mnemosyne_models::tokenizer::TextTokenizer;
use mnemosyne_nn::{
    ExecutionPlanRecommendation, ForwardProfile, KernelCapabilityMetadata, KvCacheConfig, KvMode,
    KvPrecision, KvPrecisionSchedule, ManagedKvCache, MemoryBudgetSnapshot, TransformerModel,
    WorkloadCharacteristics,
};
use serde::Serialize;

use crate::controller::{AdaptationAction, AdaptationEvent, AdaptiveMemoryController};

/// Summary telemetry produced by [`AdaptiveSession`].
#[derive(Debug, Clone, Serialize)]
pub struct AdaptiveRunReport {
    /// KV mode chosen at session start (`"contiguous"`, `"paged"`, `"quantized"`, `"snapkv"`).
    pub initial_kv_mode: String,
    /// KV precision chosen at session start.
    pub initial_kv_precision: String,
    /// Layer precision schedule chosen at session start (`"uniform"`, `"pyramid-..."`).
    pub initial_schedule: String,
    /// Initial prefill chunk size (`None` if single-pass prefill).
    pub initial_prefill_chunk: Option<usize>,
    /// Final KV precision active at completion.
    pub final_kv_precision: String,
    /// Final per-layer precisions across all Transformer decoder layers.
    pub final_layer_precisions: Vec<String>,
    /// Ordered history of closed-loop adaptation actions taken during execution.
    pub events: Vec<AdaptationEvent>,
    /// Configured `MemoryLedger` hard ceiling (`usize::MAX` if unlimited).
    pub budget_hard_limit_bytes: usize,
    /// Peak managed bytes observed in `MemoryLedger` over the session.
    pub peak_tracked_bytes: usize,
    /// `true` when `peak_tracked_bytes <= budget_hard_limit_bytes`.
    pub budget_compliant: bool,
    /// Effective KV bytes consumed per logical token at session end.
    pub kv_bytes_per_logical_token: f64,
    /// Cumulative tokens evicted (`SnapKV`, `0` otherwise).
    pub evicted_tokens: usize,
    /// Pressure metric used by the controller (`"total"` or `"headroom"`).
    pub pressure_metric: String,
}

fn to_budget_snapshot(snap: &MemorySnapshot) -> MemoryBudgetSnapshot {
    MemoryBudgetSnapshot {
        hard_limit_bytes: snap.hard_limit_bytes,
        total_bytes: snap.total_bytes,
        weights_bytes: snap.weights_bytes,
        kv_cache_bytes: snap.kv_cache_bytes,
        available_bytes: snap.available_bytes(),
    }
}

/// Managed bytes relative to the hard limit, or `None` without a limit.
#[allow(clippy::cast_precision_loss)]
fn utilization(snap: &MemoryBudgetSnapshot) -> Option<f64> {
    let limited = snap.hard_limit_bytes != usize::MAX && snap.hard_limit_bytes > 0;
    limited.then(|| (snap.total_bytes as f64) / (snap.hard_limit_bytes as f64))
}

/// Re-attributes a memory-budget failure to the quality policy when the
/// controller has already refused to degrade KV quality further.
///
/// Without this, a run that refuses to select a rung below the configured
/// quality floor dies with a bare `MemoryBudgetExceeded` on activations, which
/// points the operator at the wrong cause: the budget was not missed because
/// too much was allocated, but because the only remaining rung was refused.
fn attribute_quality_refusal(
    err: MnemosyneError,
    quality_refused: Option<KvPrecision>,
) -> MnemosyneError {
    match (err, quality_refused) {
        (
            MnemosyneError::MemoryBudgetExceeded {
                category,
                requested_bytes,
                available_bytes,
                limit_bytes,
            },
            Some(blocked),
        ) => MnemosyneError::QualityBudgetRefused {
            blocked_precision: blocked.as_str(),
            reason: format!(
                "the memory ceiling ({limit_bytes} bytes) could not be met without selecting \
                 {} or a more aggressive KV precision; {category} needed \
                 {requested_bytes} bytes but only {available_bytes} were available, and the \
                 quality guardrails forbid that rung",
                blocked.as_str()
            ),
        },
        (err, _) => err,
    }
}

/// Runs the model while the controller watches the memory budget between forward passes.
struct AdaptiveBackend<'a> {
    model: &'a TransformerModel,
    kv: ManagedKvCache,
    controller: &'a mut AdaptiveMemoryController,
    ledger: &'a Arc<MemoryLedger>,
    /// Tokens per prefill pass. The controller can shrink it.
    prefill_chunk: usize,
    max_new_tokens: usize,
    /// Set when the controller refuses to degrade KV quality further. A later budget failure
    /// is then reported as a quality refusal instead of a bare memory-budget error.
    quality_refused: Option<KvPrecision>,
}

impl AdaptiveBackend<'_> {
    /// Asks the controller for one action and applies it. Returns whether there was one.
    fn adapt(&mut self, phase: &str, chunk: usize, remaining: usize) -> Result<bool> {
        let before = to_budget_snapshot(&self.ledger.snapshot()?);
        let kv_stats = self.kv.stats();
        let (pressure, action, reason) = self.controller.evaluate_live(
            &before,
            &kv_stats,
            &self.model.config,
            chunk,
            remaining,
            phase,
        );
        if action == AdaptationAction::None {
            return Ok(false);
        }
        let rope_position = self.kv.rope_position();
        let summary = action.summary();
        self.apply(action)?;
        let event = AdaptationEvent {
            step_index: self.controller.events().len(),
            phase: phase.to_string(),
            rope_position,
            pressure,
            utilization: utilization(&before).unwrap_or(0.0),
            reason,
            action: summary,
            kv_bytes_before: kv_stats.total_reserved_bytes,
            kv_bytes_after: self.kv.stats().total_reserved_bytes,
            total_bytes_after: self.ledger.snapshot()?.total_bytes,
        };
        self.controller.record_event(event);
        Ok(true)
    }

    fn apply(&mut self, action: AdaptationAction) -> Result<()> {
        match action {
            AdaptationAction::None => {}
            AdaptationAction::SwitchAttentionMode(mode) => self.kv.set_attention_mode(mode),
            AdaptationAction::ShrinkPrefillChunk { to, .. } => self.prefill_chunk = to.max(1),
            AdaptationAction::ReclaimPagedBlocks => {
                self.kv.reclaim_free_blocks()?;
            }
            AdaptationAction::TranscodeKv {
                precision,
                schedule,
            } => {
                self.kv
                    .downgrade_precision_schedule(precision, schedule, self.ledger)?;
            }
            AdaptationAction::TightenSnapKv { max_cache_tokens } => {
                self.kv
                    .tighten_snapkv_budget(max_cache_tokens, self.ledger)?;
            }
            // Nothing changes, but the event stays visible in the report and a later budget
            // failure is attributed to the quality policy.
            AdaptationAction::RefuseQualityDegradation { blocked } => {
                self.quality_refused = Some(blocked);
            }
        }
        Ok(())
    }

    fn forward(
        &mut self,
        tokens: &[i32],
        profile: Option<&mut ForwardProfile>,
    ) -> Result<Vec<f32>> {
        self.model
            .forward_next_token_logits_with_cache(tokens, &mut self.kv, self.ledger, profile)
            .map_err(|err| attribute_quality_refusal(err, self.quality_refused))?
            .to_vec_f32()
    }
}

impl GenerationBackend for AdaptiveBackend<'_> {
    fn prefill(
        &mut self,
        prompt_tokens: &[i32],
        mut profile: Option<&mut ForwardProfile>,
    ) -> Result<Vec<f32>> {
        let mut rest = prompt_tokens;
        loop {
            // Up to 2 closed-loop passes per chunk boundary (e.g. shrink chunk + transcode KV)
            for _ in 0..2 {
                if !self.adapt("prefill", self.prefill_chunk, rest.len())? {
                    break;
                }
            }
            let (chunk, tail) = rest.split_at(self.prefill_chunk.min(rest.len()));
            let logits = self.forward(chunk, profile.as_deref_mut())?;
            if tail.is_empty() {
                return Ok(logits);
            }
            rest = tail;
        }
    }

    fn decode(
        &mut self,
        step: usize,
        token: i32,
        profile: Option<&mut ForwardProfile>,
    ) -> Result<Vec<f32>> {
        let cfg = self.controller.config();
        let snap = to_budget_snapshot(&self.ledger.snapshot()?);
        let under_pressure = utilization(&snap).is_some_and(|u| u >= cfg.soft_watermark);
        if under_pressure || step % cfg.check_interval_tokens.max(1) == 0 {
            self.adapt("decode", 1, self.max_new_tokens.saturating_sub(step))?;
        }
        self.forward(&[token], profile)
    }
}

/// Final state of the cache, the budget and the controller after a run.
fn run_report(
    kv: &ManagedKvCache,
    controller: &AdaptiveMemoryController,
    ledger: &MemoryLedger,
    plan: &ExecutionPlanRecommendation,
    initial_mode: KvMode,
    initial_schedule: KvPrecisionSchedule,
) -> Result<AdaptiveRunReport> {
    let final_kv = kv.stats();
    let snap_end = ledger.snapshot()?;
    Ok(AdaptiveRunReport {
        initial_kv_mode: initial_mode.as_str().to_string(),
        initial_kv_precision: plan.kv_precision.as_str().to_string(),
        initial_schedule: initial_schedule.as_str().to_string(),
        initial_prefill_chunk: plan.prefill_chunk_size,
        final_kv_precision: final_kv.precision.as_str().to_string(),
        final_layer_precisions: kv
            .layer_precisions()
            .into_iter()
            .map(|p| p.as_str().to_string())
            .collect(),
        events: controller.events().to_vec(),
        budget_hard_limit_bytes: snap_end.hard_limit_bytes,
        peak_tracked_bytes: snap_end.peak_bytes,
        budget_compliant: snap_end.peak_bytes <= snap_end.hard_limit_bytes,
        kv_bytes_per_logical_token: final_kv.kv_bytes_per_logical_token,
        evicted_tokens: final_kv.evicted_tokens,
        pressure_metric: controller.config().pressure_metric.as_str().to_string(),
    })
}

/// Adaptive closed-loop execution driver coordinating [`ManagedKvCache`] with
/// [`AdaptiveMemoryController`].
pub struct AdaptiveSession;

impl AdaptiveSession {
    /// Runs chunked prefill + autoregressive text generation with UTF-8 streaming callback.
    #[allow(clippy::too_many_arguments)]
    pub fn run_generation<F>(
        model: &TransformerModel,
        tokenizer: &TextTokenizer,
        prompt_tokens: &[i32],
        gen_cfg: &GenerationConfig,
        controller: &mut AdaptiveMemoryController,
        caps: &KernelCapabilityMetadata,
        ledger: &Arc<MemoryLedger>,
        mut on_text: F,
    ) -> Result<(Vec<i32>, GenerationMetrics, AdaptiveRunReport)>
    where
        F: FnMut(&str),
    {
        Self::run_inner(
            model,
            Some((tokenizer, &mut on_text)),
            prompt_tokens,
            gen_cfg,
            controller,
            caps,
            ledger,
        )
    }

    /// Runs chunked prefill + greedy/sampled token generation without requiring a tokenizer.
    pub fn run_token_loop(
        model: &TransformerModel,
        prompt_tokens: &[i32],
        gen_cfg: &GenerationConfig,
        controller: &mut AdaptiveMemoryController,
        caps: &KernelCapabilityMetadata,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<(Vec<i32>, GenerationMetrics, AdaptiveRunReport)> {
        Self::run_inner(
            model,
            None,
            prompt_tokens,
            gen_cfg,
            controller,
            caps,
            ledger,
        )
    }

    fn run_inner(
        model: &TransformerModel,
        output: Option<TextOutput<'_>>,
        prompt_tokens: &[i32],
        gen_cfg: &GenerationConfig,
        controller: &mut AdaptiveMemoryController,
        caps: &KernelCapabilityMetadata,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<(Vec<i32>, GenerationMetrics, AdaptiveRunReport)> {
        if prompt_tokens.is_empty() {
            return Err(MnemosyneError::InvalidShape {
                reason: "AdaptiveSession requires at least 1 prompt token".to_string(),
            });
        }

        let context_len = prompt_tokens.len().saturating_add(gen_cfg.max_new_tokens);
        let snap_init = to_budget_snapshot(&ledger.snapshot()?);
        let workload = WorkloadCharacteristics {
            target_context_len: context_len,
            prompt_len: prompt_tokens.len(),
            max_new_tokens: gen_cfg.max_new_tokens,
            batch_size: 1,
            num_layers: model.config.num_hidden_layers,
            n_kv_heads: model.config.num_key_value_heads,
            head_dim: model.config.head_dim,
        };
        let (plan, init_schedule) = controller.plan_initial(&snap_init, &workload, caps);

        // The controller reports a refusal when the only budget-fitting KV
        // precision violates the configured quality guardrails. Surface that as
        // an explicit error instead of proceeding with a plan that is known to
        // be infeasible under the guardrails.
        if let Some(blocked) = plan.quality_refusal {
            return Err(MnemosyneError::QualityBudgetRefused {
                blocked_precision: blocked.as_str(),
                reason: "offline quality calibration and the configured constraints \
                     exclude the precision that the memory ceiling requires"
                    .to_string(),
            });
        }

        // When lossy compression is authorized, back F32 with QuantizedLayerKvCache::new(F32)
        // so live layer-by-layer transcoding works smoothly from token 1 without an upfront spike.
        let mode = if controller.constraints().allow_lossy_kv && plan.kv_mode == KvMode::Contiguous
        {
            KvMode::Quantized
        } else {
            plan.kv_mode
        };
        let kv = ManagedKvCache::new(
            &model.config,
            KvCacheConfig {
                mode,
                precision: plan.kv_precision,
                precision_schedule: init_schedule,
                attention_mode: plan.attention_mode,
                max_seq_len: context_len.saturating_add(16),
                page_block_size: 16,
                kivi_residual_len: 32,
                snapkv: plan.snapkv,
            },
            ledger,
        )?;

        if plan.kv_precision != KvPrecision::F32 || init_schedule != KvPrecisionSchedule::Uniform {
            controller.record_event(AdaptationEvent {
                step_index: controller.events().len(),
                phase: "init".to_string(),
                rope_position: 0,
                pressure: controller.classify_pressure(&snap_init, 0),
                utilization: utilization(&snap_init).unwrap_or(0.0),
                reason: "initial workload budget planner selected compressed KV profile"
                    .to_string(),
                action: format!(
                    "init_kv:{}:{}",
                    plan.kv_precision.as_str(),
                    init_schedule.as_str()
                ),
                kv_bytes_before: 0,
                kv_bytes_after: kv.stats().total_reserved_bytes,
                total_bytes_after: ledger.snapshot()?.total_bytes,
            });
        }

        let gen_cfg = GenerationConfig {
            prefill_threads: gen_cfg.prefill_threads.or(plan.prefill_threads),
            decode_threads: gen_cfg.decode_threads.or(plan.decode_threads),
            ..gen_cfg.clone()
        };
        let prefill_chunk = plan
            .prefill_chunk_size
            .unwrap_or(controller.config().max_prefill_chunk)
            .max(1);
        let mut backend = AdaptiveBackend {
            model,
            kv,
            controller,
            ledger,
            prefill_chunk,
            max_new_tokens: gen_cfg.max_new_tokens,
            quality_refused: None,
        };
        let (generated, metrics) = run_generation(
            &mut backend,
            &model.config,
            prompt_tokens,
            &gen_cfg,
            ledger,
            output,
        )?;

        let AdaptiveBackend { kv, controller, .. } = backend;
        let report = run_report(&kv, controller, ledger, &plan, mode, init_schedule)?;
        Ok((generated, metrics, report))
    }
}
