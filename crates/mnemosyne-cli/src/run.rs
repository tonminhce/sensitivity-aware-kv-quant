//! `run`: text generation, perplexity evaluation and reference verification.

use std::sync::Arc;
use std::time::Instant;

use mnemosyne_core::{MemoryBudget, MemoryLedger, MnemosyneError, Result};
use mnemosyne_cpu::{ExecutionConfig, set_execution_config};
use mnemosyne_models::{
    chat_template::{ChatMessage, ChatTemplate},
    hf_loader::LoadedModel,
    safetensors::WeightLoadPrecision,
    tokenizer::TextTokenizer,
};
use mnemosyne_nn::{
    KvCache, KvCacheConfig, KvMode, KvPrecision, KvPrecisionSchedule, KvRuntimeStats,
    KvSelectionStatistic, LayerKvRange, ManagedKvCache, SnapKvConfig, schedule_from_statistic,
    selected_layers,
};

use crate::args::{AutoLayerOptions, RunCliOptions, parse_run_args};
use crate::loading::load_model;
use crate::verify_hf::run_verify_against_hf;
use crate::{eval_ppl, generation};

/// Prompt tokens per forward pass when `--prefill-chunk` is not given.
pub(crate) const DEFAULT_PREFILL_CHUNK: usize = 256;

/// Everything the `run` modes need once the model is loaded and the prompt is tokenized.
pub(crate) struct RunContext<'a> {
    pub(crate) opts: &'a RunCliOptions,
    pub(crate) loaded: &'a LoadedModel,
    pub(crate) tokenizer: &'a TextTokenizer,
    pub(crate) prompt_ids: &'a [i32],
    pub(crate) ledger: &'a Arc<MemoryLedger>,
    kv_profile: KvPrecisionSchedule,
}

/// Runs the `run` command.
pub(crate) fn run_inference_cmd(args: impl Iterator<Item = String>) -> Result<()> {
    let opts = parse_run_args(args)?;
    set_execution_config(ExecutionConfig {
        tier: opts.tier,
        num_threads: opts.threads,
    });
    let budget = match opts.budget_mb {
        Some(mb) => MemoryBudget::new(mb.saturating_mul(1024 * 1024)),
        None => MemoryBudget::unlimited(),
    };
    let ledger = Arc::new(MemoryLedger::new(budget));

    let default_precision = if opts.verify_json.is_some() {
        WeightLoadPrecision::F32
    } else {
        WeightLoadPrecision::Auto
    };
    let bundle = load_model(
        &opts.model_dir,
        opts.tokenizer_dir.as_deref(),
        opts.dtype.unwrap_or(default_precision),
        &ledger,
    )?;
    let model = &bundle.loaded.model;

    if let Some(reference) = &opts.verify_json {
        let quantized = model.embed_tokens.weight.dtype_label() != "f32";
        return run_verify_against_hf(
            opts.tokenizer_dir.as_deref().unwrap_or(&opts.model_dir),
            model,
            &bundle.tokenizer,
            reference,
            quantized,
            &ledger,
        );
    }

    let prompt_ids = if opts.chat_mode {
        let prompt = render_chat_prompt(&opts, bundle.chat_template)?;
        bundle.tokenizer.encode(&prompt, false)?
    } else {
        bundle
            .tokenizer
            .encode(&opts.prompt, opts.add_special_tokens)?
    };
    let mut ctx = RunContext {
        opts: &opts,
        loaded: &bundle.loaded,
        tokenizer: &bundle.tokenizer,
        prompt_ids: &prompt_ids,
        ledger: &ledger,
        kv_profile: opts.kv_profile,
    };
    if let Some(auto) = &opts.auto_layer {
        ctx.kv_profile = ctx.derive_schedule(auto)?;
    }

    if opts.eval_ppl {
        eval_ppl::run(&ctx)
    } else {
        generation::run(&ctx)
    }
}

/// Renders `--system` and `--prompt` with the chat template of the model.
fn render_chat_prompt(opts: &RunCliOptions, embedded: Option<ChatTemplate>) -> Result<String> {
    let template = match (embedded, &opts.tokenizer_dir) {
        (_, Some(dir)) => ChatTemplate::from_model_dir(dir)?,
        (Some(template), None) => template,
        (None, None) => ChatTemplate::from_model_dir(&opts.model_dir)?,
    };
    let mut messages = Vec::new();
    if let Some(system) = &opts.system_prompt {
        messages.push(ChatMessage::new("system", system.clone()));
    }
    messages.push(ChatMessage::new("user", opts.prompt.clone()));
    template.render(&messages, true)
}

/// Whether the per-layer scales alone are enough to compute `statistic`.
const fn needs_scales_only(statistic: KvSelectionStatistic) -> bool {
    matches!(
        statistic,
        KvSelectionStatistic::Scale
            | KvSelectionStatistic::ScaleSq
            | KvSelectionStatistic::ScaleSqCvar10
            | KvSelectionStatistic::MeanPlusSd
            | KvSelectionStatistic::Rrf
            | KvSelectionStatistic::Pareto
            | KvSelectionStatistic::QueryRms
            | KvSelectionStatistic::ScaleQueryRms
            | KvSelectionStatistic::ScaleSqQuerySq
            | KvSelectionStatistic::CausalPrefixQuery
    )
}

impl RunContext<'_> {
    /// Whether any option needs a [`ManagedKvCache`] instead of the plain contiguous cache.
    pub(crate) fn uses_managed_kv(&self) -> bool {
        let opts = self.opts;
        opts.kv_mode != KvMode::Contiguous
            || opts.kv_precision != KvPrecision::F32
            || opts.kv_profile != KvPrecisionSchedule::Uniform
            || opts.auto_layer.is_some()
            || opts.prefill_chunk.is_some()
            || opts.snapkv_budget.is_some()
            || opts.eval_prefix_len > 0
    }

    /// Builds the KV cache selected by the options.
    pub(crate) fn managed_kv(&self) -> Result<ManagedKvCache> {
        let opts = self.opts;
        let mut mode = opts.kv_mode;
        if opts.kv_precision != KvPrecision::F32 && mode == KvMode::Contiguous {
            mode = KvMode::Quantized;
        }
        let mut snapkv = None;
        if mode == KvMode::SnapKv || opts.snapkv_budget.is_some() {
            mode = KvMode::SnapKv;
            let budget = opts.snapkv_budget.unwrap_or(512);
            snapkv = Some(SnapKvConfig {
                max_cache_tokens: budget,
                window_size: opts
                    .snapkv_window
                    .unwrap_or_else(|| (budget / 4).clamp(4, 32)),
                sink_tokens: opts.snapkv_sinks.unwrap_or_else(|| 4.min(budget / 8)),
                pool_kernel_size: 5,
                enabled: true,
            });
        }
        ManagedKvCache::new(
            &self.loaded.model.config,
            KvCacheConfig {
                mode,
                precision: opts.kv_precision,
                precision_schedule: self.kv_profile,
                attention_mode: opts.attention_mode,
                max_seq_len: opts.max_context,
                page_block_size: 16,
                kivi_residual_len: 32,
                snapkv,
            },
            self.ledger,
        )
    }

    /// Builds the plain contiguous FP32 cache.
    pub(crate) fn contiguous_kv(&self) -> Result<KvCache> {
        let mut kv = KvCache::new(
            &self.loaded.model.config,
            self.opts.max_context,
            self.ledger,
        )?;
        kv.set_attention_mode(self.opts.attention_mode);
        Ok(kv)
    }

    /// Derives the per-layer schedule at runtime.
    ///
    /// One calibration forward pass measures the Key dynamic range of every layer; the layers
    /// with the widest range are the ones that are most sensitive to KV quantization, and they
    /// receive the protected precision. The measurement needs no labels and no model
    /// evaluation, so the schedule costs one extra prefill.
    fn derive_schedule(&self, auto: &AutoLayerOptions) -> Result<KvPrecisionSchedule> {
        let calib_len = auto
            .calib_tokens
            .min(self.prompt_ids.len().saturating_sub(1))
            .max(1);
        let mut calib_cache = ManagedKvCache::new(
            &self.loaded.model.config,
            KvCacheConfig {
                mode: KvMode::Quantized,
                precision: auto.protected,
                precision_schedule: KvPrecisionSchedule::Uniform,
                attention_mode: self.opts.attention_mode,
                max_seq_len: self.opts.max_context.max(calib_len + 8),
                page_block_size: 16,
                kivi_residual_len: 32,
                snapkv: None,
            },
            self.ledger,
        )?;
        if auto.statistic.needs_query_stats() {
            calib_cache.set_record_query_stats(true);
        }
        let prefill_start = Instant::now();
        self.loaded.model.prefill_chunked(
            &self.prompt_ids[..calib_len],
            self.opts.prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK),
            &mut calib_cache,
            self.ledger,
            None,
        )?;
        let calib_prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

        let score_start = Instant::now();
        let fast_scale_path = !auto.full_stats && needs_scales_only(auto.statistic);
        let ranges: Vec<LayerKvRange> = if fast_scale_path {
            calib_cache.layer_kv_scales_only()
        } else {
            calib_cache.layer_kv_ranges()
        };
        let schedule = schedule_from_statistic(
            &ranges,
            auto.statistic,
            auto.protected,
            auto.base,
            auto.fraction,
        )
        .map_err(|reason| MnemosyneError::InvalidParameter {
            name: "kv-profile auto",
            reason,
        })?;
        let calib_score_ms = score_start.elapsed().as_secs_f64() * 1000.0;

        if self.opts.json_output {
            let protected_layers = selected_layers(&schedule, auto.protected);
            let mut out = serde_json::json!({
                "auto_layer": {
                    "calibration_tokens": calib_len,
                    "protected_fraction": auto.fraction,
                    "protected_precision": format!("{:?}", auto.protected),
                    "base_precision": format!("{:?}", auto.base),
                    "statistic": auto.statistic.as_str(),
                    "fast_scale_path": fast_scale_path,
                    "calib_prefill_ms": calib_prefill_ms,
                    "calib_score_ms": calib_score_ms,
                    "protected_layers": protected_layers,
                    "k_scale_mean_of_protected_layers": protected_layers
                        .iter()
                        .map(|l| ranges[*l].k_scale_mean)
                        .collect::<Vec<f64>>(),
                }
            });
            if let Ok(ranges) = serde_json::to_value(&ranges) {
                out["layer_kv_ranges"] = ranges;
            }
            println!("{out}");
        }
        Ok(schedule)
    }
}

/// KV cache telemetry fields shared by the JSON reports.
pub(crate) fn kv_stats_json(s: &KvRuntimeStats) -> serde_json::Value {
    serde_json::json!({
        "mode": s.mode.as_str(),
        "precision": s.precision.as_str(),
        "logical_tokens": s.logical_tokens,
        "physical_tokens": s.physical_tokens,
        "evicted_tokens": s.evicted_tokens,
        "payload_bytes": s.payload_bytes,
        "metadata_bytes": s.metadata_bytes,
        "residual_bytes": s.residual_bytes,
        "kv_bytes_per_logical_token": s.kv_bytes_per_logical_token,
    })
}
