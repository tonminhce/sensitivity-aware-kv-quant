//! `kv-stats`: per-layer KV dynamic range of a model.

use std::path::PathBuf;
use std::sync::Arc;

use mnemosyne_core::{MemoryBudget, MemoryLedger, MnemosyneError, Result};
use mnemosyne_cpu::{ExecutionConfig, set_execution_config};
use mnemosyne_models::safetensors::WeightLoadPrecision;
use mnemosyne_nn::{
    AttentionMode, KvCacheConfig, KvMode, KvPrecision, KvPrecisionSchedule, ManagedKvCache,
};

use crate::args::{next_arg_value, next_parsed};
use crate::loading::load_model;
use crate::run::DEFAULT_PREFILL_CHUNK;

/// Options for the `kv-stats` diagnostic command.
struct KvStatsOptions {
    model_dir: PathBuf,
    tokenizer_dir: Option<PathBuf>,
    prompt: String,
    max_context: usize,
    prefill_chunk: Option<usize>,
    threads: Option<usize>,
    kv_precision: KvPrecision,
    kv_profile: KvPrecisionSchedule,
    json_output: bool,
}

fn parse_kv_stats_args(mut args: impl Iterator<Item = String>) -> Result<KvStatsOptions> {
    let args = &mut args;
    let mut model_dir: Option<PathBuf> = None;
    let mut opts = KvStatsOptions {
        model_dir: PathBuf::new(),
        tokenizer_dir: None,
        prompt: String::from("The capital of France is"),
        max_context: 512,
        prefill_chunk: None,
        threads: None,
        kv_precision: KvPrecision::Int8,
        kv_profile: KvPrecisionSchedule::Uniform,
        json_output: false,
    };

    while let Some(arg) = args.next() {
        let flag = arg.as_str();
        match flag {
            "--model" => model_dir = Some(next_arg_value(args, flag)?.into()),
            "--tokenizer-dir" => opts.tokenizer_dir = Some(next_arg_value(args, flag)?.into()),
            "--prompt" => opts.prompt = next_arg_value(args, flag)?,
            "--max-context" => opts.max_context = next_parsed(args, flag, "max-context")?,
            "--prefill-chunk" => {
                opts.prefill_chunk = Some(next_parsed(args, flag, "prefill-chunk")?);
            }
            "--threads" => opts.threads = Some(next_parsed(args, flag, "threads")?),
            "--kv-dtype" => opts.kv_precision = KvPrecision::parse(&next_arg_value(args, flag)?)?,
            "--kv-profile" => {
                opts.kv_profile = KvPrecisionSchedule::parse(&next_arg_value(args, flag)?)?;
            }
            "--json" => opts.json_output = true,
            other => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "kv-stats",
                    reason: format!("unknown argument: {other}"),
                });
            }
        }
    }

    opts.model_dir = model_dir.ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "model",
        reason: "--model is required".to_string(),
    })?;
    Ok(opts)
}

/// Reports the per-layer KV dynamic range of a model.
///
/// The measurement is the per-token quantization scale, which for the
/// symmetric per-token quantizers is exactly `max_abs(value) / qmax` - a
/// direct read-out of how wide each layer's KV dynamic range is. A layer
/// whose KV carries large outlier channels has a large scale, and every
/// other channel in the same token is then crushed into the low bits.
///
/// This is the statistic the massive-activation / attention-sink literature
/// predicts should track KV-quantization sensitivity, and it costs a single
/// forward pass.
pub(crate) fn run_kv_stats_cmd(args: impl Iterator<Item = String>) -> Result<()> {
    let opts = parse_kv_stats_args(args)?;
    set_execution_config(ExecutionConfig {
        tier: None,
        num_threads: opts.threads,
    });

    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));

    let bundle = load_model(
        &opts.model_dir,
        opts.tokenizer_dir.as_deref(),
        WeightLoadPrecision::Auto,
        &ledger,
    )?;
    let model = &bundle.loaded.model;

    let prompt_ids = bundle.tokenizer.encode(&opts.prompt, true)?;
    if prompt_ids.len() < 2 {
        return Err(MnemosyneError::InvalidParameter {
            name: "prompt",
            reason: "prompt must tokenize to at least 2 tokens".to_string(),
        });
    }

    let mut kv_cache = ManagedKvCache::new(
        &model.config,
        KvCacheConfig {
            mode: KvMode::Quantized,
            precision: opts.kv_precision,
            precision_schedule: opts.kv_profile,
            attention_mode: AttentionMode::TiledOnlineSoftmax,
            max_seq_len: opts.max_context.max(prompt_ids.len() + 8),
            page_block_size: 16,
            kivi_residual_len: 32,
            snapkv: None,
        },
        &ledger,
    )?;

    kv_cache.set_record_query_stats(true);
    model.prefill_chunked(
        &prompt_ids,
        opts.prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK),
        &mut kv_cache,
        &ledger,
        None,
    )?;

    let ranges = kv_cache.layer_kv_ranges();
    if opts.json_output {
        println!(
            "{}",
            serde_json::json!({
                "model": opts.model_dir.to_string_lossy(),
                "precision": opts.kv_precision,
                "schedule": format!("{:?}", opts.kv_profile),
                "prompt_tokens": prompt_ids.len(),
                "layers": ranges,
            })
        );
    } else {
        println!(
            "layer  precision     k_scale_mean   k_scale_sq_mean    k_scale_max     v_scale_mean    v_scale_max   k_outlier  v_outlier"
        );
        for r in &ranges {
            println!(
                "{:>5}  {:<12} {:>13.6} {:>15.6} {:>13.6} {:>14.6} {:>13.6} {:>10.3} {:>10.3}",
                r.layer,
                format!("{:?}", r.precision),
                r.k_scale_mean,
                r.k_scale_sq_mean,
                r.k_scale_max,
                r.v_scale_mean,
                r.v_scale_max,
                r.k_outlier_factor,
                r.v_outlier_factor
            );
        }
    }
    Ok(())
}
