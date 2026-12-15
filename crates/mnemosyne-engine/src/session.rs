//! Closed-loop prefill + autoregressive decode runtime session executing
//! under [`AdaptiveMemoryController`].

use std::sync::Arc;
use std::time::Instant;

use mnemosyne_core::{MemoryLedger, MemorySnapshot, MnemosyneError, Result};
use mnemosyne_cpu::{ExecutionConfig, get_execution_config, set_execution_config};
use mnemosyne_models::generate::{GenerationConfig, GenerationMetrics, select_next_token};
use mnemosyne_models::tokenizer::TextTokenizer;
use mnemosyne_nn::{
    AttentionMode, KernelCapabilityMetadata, KvCacheConfig, KvMode, KvPrecision,
    KvPrecisionSchedule, ManagedKvCache, MemoryBudgetSnapshot, TransformerModel,
    WorkloadCharacteristics,
};
use serde::Serialize;

use crate::controller::{
    AdaptationAction, AdaptationEvent, AdaptiveMemoryController, PressureLevel,
};

struct ExecConfigGuard(ExecutionConfig);

impl Drop for ExecConfigGuard {
    fn drop(&mut self) {
        set_execution_config(self.0);
    }
}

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

type TokenizerStream<'a> = (&'a TextTokenizer, &'a mut dyn FnMut(&str));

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

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn apply_action(
    action: AdaptationAction,
    pressure: PressureLevel,
    reason: String,
    phase: &str,
    chunk_size: &mut usize,
    kv: &mut ManagedKvCache,
    controller: &mut AdaptiveMemoryController,
    ledger: &Arc<MemoryLedger>,
    quality_refused: &mut Option<KvPrecision>,
) -> Result<bool> {
    if action == AdaptationAction::None {
        return Ok(false);
    }
    let snap_before = ledger.snapshot()?;
    let kv_before = kv.stats().total_reserved_bytes;
    let rope_pos = kv.rope_position();
    let action_str = action.summary();

    match action {
        AdaptationAction::None => return Ok(false),
        AdaptationAction::SwitchAttentionMode(mode) => kv.set_attention_mode(mode),
        AdaptationAction::ShrinkPrefillChunk { to, .. } => {
            *chunk_size = to.max(1);
        }
        AdaptationAction::ReclaimPagedBlocks => {
            let _ = kv.reclaim_free_blocks()?;
        }
        AdaptationAction::TranscodeKv {
            precision,
            schedule,
        } => {
            let _ = kv.downgrade_precision_schedule(precision, schedule, ledger)?;
        }
        AdaptationAction::TightenSnapKv { max_cache_tokens } => {
            let _ = kv.tighten_snapkv_budget(max_cache_tokens, ledger)?;
        }
        AdaptationAction::RefuseQualityDegradation { blocked } => {
            // No mutation: the controller declined to degrade quality further.
            // The event is still recorded so the refusal is visible in the report.
            // Remember the blocked rung: if the run subsequently cannot fit in
            // the budget, the failure must be attributed to the quality policy
            // rather than reported as a bare memory-budget error.
            *quality_refused = Some(blocked);
        }
    }

    let snap_after = ledger.snapshot()?;
    let kv_after = kv.stats().total_reserved_bytes;
    let util = if snap_before.hard_limit_bytes == usize::MAX || snap_before.hard_limit_bytes == 0 {
        0.0
    } else {
        (snap_before.total_bytes as f64) / (snap_before.hard_limit_bytes as f64)
    };
    let step_index = controller.events().len();
    controller.record_event(AdaptationEvent {
        step_index,
        phase: phase.to_string(),
        rope_position: rope_pos,
        pressure,
        utilization: util,
        reason,
        action: action_str,
        kv_bytes_before: kv_before,
        kv_bytes_after: kv_after,
        total_bytes_after: snap_after.total_bytes,
    });
    Ok(true)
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
    #[allow(clippy::too_many_arguments)]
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

    #[allow(
        clippy::cast_precision_loss,
        clippy::too_many_arguments,
        clippy::too_many_lines
    )]
    fn run_inner(
        model: &TransformerModel,
        mut tokenizer_cb: Option<TokenizerStream<'_>>,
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

        let snap_init = to_budget_snapshot(&ledger.snapshot()?);
        let workload = WorkloadCharacteristics {
            target_context_len: prompt_tokens.len().saturating_add(gen_cfg.max_new_tokens),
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
        let effective_mode =
            if controller.constraints().allow_lossy_kv && plan.kv_mode == KvMode::Contiguous {
                KvMode::Quantized
            } else {
                plan.kv_mode
            };

        let max_ctx = prompt_tokens
            .len()
            .saturating_add(gen_cfg.max_new_tokens)
            .saturating_add(16);
        let mut kv = ManagedKvCache::new(
            &model.config,
            KvCacheConfig {
                mode: effective_mode,
                precision: plan.kv_precision,
                precision_schedule: init_schedule,
                attention_mode: plan.attention_mode,
                max_seq_len: max_ctx,
                page_block_size: 16,
                kivi_residual_len: 32,
                snapkv: plan.snapkv,
            },
            ledger,
        )?;

        if plan.kv_precision != KvPrecision::F32 || init_schedule != KvPrecisionSchedule::Uniform {
            let init_kv_bytes = kv.stats().total_reserved_bytes;
            let snap_post_init = ledger.snapshot()?;
            controller.record_event(AdaptationEvent {
                step_index: controller.events().len(),
                phase: "init".to_string(),
                rope_position: 0,
                pressure: controller.classify_pressure(&snap_init, 0),
                utilization: snap_init
                    .hard_limit_bytes
                    .checked_sub(0)
                    .map_or(0.0, |lim| {
                        if lim == usize::MAX || lim == 0 {
                            0.0
                        } else {
                            (snap_init.total_bytes as f64) / (lim as f64)
                        }
                    }),
                reason: "initial workload budget planner selected compressed KV profile"
                    .to_string(),
                action: format!(
                    "init_kv:{}:{}",
                    plan.kv_precision.as_str(),
                    init_schedule.as_str()
                ),
                kv_bytes_before: 0,
                kv_bytes_after: init_kv_bytes,
                total_bytes_after: snap_post_init.total_bytes,
            });
        }

        let mut stop_set = model.config.eos_token_ids.clone();
        for &s in &gen_cfg.stop_tokens {
            if !stop_set.contains(&s) {
                stop_set.push(s);
            }
        }

        let base_exec = get_execution_config();
        let _exec_guard = ExecConfigGuard(base_exec);
        let prefill_threads = gen_cfg.prefill_threads.or(plan.prefill_threads);
        if let Some(pt) = prefill_threads {
            set_execution_config(ExecutionConfig {
                tier: base_exec.tier,
                num_threads: Some(pt.max(1)),
            });
        }

        let mut prefill_profile = gen_cfg.enable_profile.then(Default::default);
        let mut decode_profile = gen_cfg.enable_profile.then(Default::default);
        let mut chunk_size = plan
            .prefill_chunk_size
            .unwrap_or_else(|| controller.config().max_prefill_chunk.max(1))
            .max(1);

        let mut rng_state = gen_cfg.seed;
        let prefill_start = Instant::now();
        let mut pos = 0_usize;
        let mut first_logits_opt = None;
        // Set when the controller refuses to degrade KV quality further. A
        // later budget failure is then reported as a quality refusal instead
        // of a bare memory-budget error.
        let mut quality_refused: Option<KvPrecision> = None;

        while pos < prompt_tokens.len() {
            let remaining = prompt_tokens.len() - pos;
            // Up to 2 closed-loop passes per chunk boundary (e.g. shrink chunk + transcode KV)
            for _ in 0..2 {
                let snap_now = to_budget_snapshot(&ledger.snapshot()?);
                let kv_stats = kv.stats();
                let (pressure, action, reason) = controller.evaluate_live(
                    &snap_now,
                    &kv_stats,
                    &model.config,
                    chunk_size,
                    remaining,
                    "prefill",
                );
                if !apply_action(
                    action,
                    pressure,
                    reason,
                    "prefill",
                    &mut chunk_size,
                    &mut kv,
                    controller,
                    ledger,
                    &mut quality_refused,
                )? {
                    break;
                }
            }

            let end = (pos + chunk_size).min(prompt_tokens.len());
            let logits_t = model
                .forward_next_token_logits_with_cache(
                    &prompt_tokens[pos..end],
                    &mut kv,
                    ledger,
                    prefill_profile.as_mut(),
                )
                .map_err(|err| attribute_quality_refusal(err, quality_refused))?;
            if end == prompt_tokens.len() {
                first_logits_opt = Some(logits_t.to_vec_f32()?);
            }
            pos = end;
        }

        let first_logits = first_logits_opt.ok_or_else(|| MnemosyneError::InvalidShape {
            reason: "empty logits after prefill".to_string(),
        })?;
        let first_tok = select_next_token(&first_logits, gen_cfg, &mut rng_state)?;
        let ttft_secs = prefill_start.elapsed().as_secs_f64();

        let mut generated = Vec::new();
        let mut decode_secs = 0.0_f64;

        if gen_cfg.max_new_tokens > 0 && !stop_set.contains(&first_tok) {
            generated.push(first_tok);
            let mut emitted_text = String::new();
            if let Some((tok_ref, cb)) = tokenizer_cb.as_mut() {
                let initial_decoded = tok_ref.decode(&generated, true)?;
                let initial_safe = initial_decoded.trim_end_matches('\u{FFFD}');
                if !initial_safe.is_empty() {
                    cb(initial_safe);
                    emitted_text.push_str(initial_safe);
                }
            }

            let decode_threads = gen_cfg.decode_threads.or(plan.decode_threads);
            if let Some(dt) = decode_threads {
                set_execution_config(ExecutionConfig {
                    tier: base_exec.tier,
                    num_threads: Some(dt.max(1)),
                });
            } else if prefill_threads.is_some() {
                set_execution_config(base_exec);
            }

            let check_interval = controller.config().check_interval_tokens.max(1);
            let decode_start = Instant::now();
            let mut current_tok = first_tok;

            for step in 1..gen_cfg.max_new_tokens {
                let snap_now = to_budget_snapshot(&ledger.snapshot()?);
                let high_util = snap_now.hard_limit_bytes != usize::MAX
                    && snap_now.hard_limit_bytes > 0
                    && ((snap_now.total_bytes as f64) / (snap_now.hard_limit_bytes as f64))
                        >= controller.config().soft_watermark;
                if step % check_interval == 0 || high_util {
                    let kv_stats = kv.stats();
                    let (pressure, action, reason) = controller.evaluate_live(
                        &snap_now,
                        &kv_stats,
                        &model.config,
                        1,
                        gen_cfg.max_new_tokens.saturating_sub(step),
                        "decode",
                    );
                    let _ = apply_action(
                        action,
                        pressure,
                        reason,
                        "decode",
                        &mut chunk_size,
                        &mut kv,
                        controller,
                        ledger,
                        &mut quality_refused,
                    )?;
                }

                let logits = model
                    .forward_next_token_logits_with_cache(
                        &[current_tok],
                        &mut kv,
                        ledger,
                        decode_profile.as_mut(),
                    )
                    .map_err(|err| attribute_quality_refusal(err, quality_refused))?
                    .to_vec_f32()?;
                let next_tok = select_next_token(&logits, gen_cfg, &mut rng_state)?;
                if stop_set.contains(&next_tok) {
                    break;
                }
                generated.push(next_tok);
                current_tok = next_tok;

                if let Some((tok_ref, cb)) = tokenizer_cb.as_mut() {
                    let full_decoded = tok_ref.decode(&generated, true)?;
                    let safe_decoded = full_decoded.trim_end_matches('\u{FFFD}');
                    if safe_decoded.len() > emitted_text.len()
                        && safe_decoded.starts_with(&emitted_text)
                        && safe_decoded.is_char_boundary(emitted_text.len())
                    {
                        let piece = &safe_decoded[emitted_text.len()..];
                        cb(piece);
                        emitted_text = safe_decoded.to_string();
                    }
                }
            }
            if let Some((tok_ref, cb)) = tokenizer_cb.as_mut() {
                let final_decoded = tok_ref.decode(&generated, true)?;
                if final_decoded.len() > emitted_text.len()
                    && final_decoded.starts_with(&emitted_text)
                    && final_decoded.is_char_boundary(emitted_text.len())
                {
                    let tail = &final_decoded[emitted_text.len()..];
                    cb(tail);
                }
            }
            decode_secs = decode_start.elapsed().as_secs_f64();
        }

        let decode_steps = generated.len().saturating_sub(1);
        let tpot_ms = if decode_steps > 0 {
            (decode_secs * 1000.0) / (decode_steps as f64)
        } else {
            0.0
        };
        let decode_tok_per_sec = if decode_steps > 0 && decode_secs > 0.0 {
            (decode_steps as f64) / decode_secs
        } else {
            0.0
        };
        let snap_end = ledger.snapshot()?;
        let final_kv = kv.stats();
        let final_layers: Vec<String> = kv
            .layer_precisions()
            .into_iter()
            .map(|p| p.as_str().to_string())
            .collect();

        let report = AdaptiveRunReport {
            initial_kv_mode: effective_mode.as_str().to_string(),
            initial_kv_precision: plan.kv_precision.as_str().to_string(),
            initial_schedule: init_schedule.as_str().to_string(),
            initial_prefill_chunk: plan.prefill_chunk_size,
            final_kv_precision: final_kv.precision.as_str().to_string(),
            final_layer_precisions: final_layers,
            events: controller.events().to_vec(),
            budget_hard_limit_bytes: snap_end.hard_limit_bytes,
            peak_tracked_bytes: snap_end.peak_bytes,
            budget_compliant: snap_end.peak_bytes <= snap_end.hard_limit_bytes,
            kv_bytes_per_logical_token: final_kv.kv_bytes_per_logical_token,
            evicted_tokens: final_kv.evicted_tokens,
            pressure_metric: controller.config().pressure_metric.as_str().to_string(),
        };
        let metrics = GenerationMetrics {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens: generated.len(),
            ttft_ms: ttft_secs * 1000.0,
            prefill_tok_per_sec: (prompt_tokens.len() as f64) / ttft_secs.max(1e-9),
            decode_ms: decode_secs * 1000.0,
            tpot_ms,
            decode_tok_per_sec,
            peak_tracked_bytes: snap_end.peak_bytes,
            weights_bytes: snap_end.weights_bytes,
            kv_cache_bytes: snap_end.kv_cache_bytes,
            prefill_profile,
            decode_profile,
        };
        // Avoid unused warning if AttentionMode wasn't constructed inside match
        let _ = AttentionMode::TiledOnlineSoftmax;
        Ok((generated, metrics, report))
    }
}
