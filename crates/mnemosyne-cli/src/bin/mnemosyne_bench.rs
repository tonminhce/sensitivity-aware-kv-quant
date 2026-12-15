//! Dedicated reproducible benchmark binary (`mnemosyne-bench`) matching
//! `llama-bench` timing boundaries (load once -> synthetic prompt prefill `pp`
//! -> single-token KV decode `tg`) plus optional stage breakdown and profiling.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use mnemosyne_core::{MemoryBudget, MemoryLedger, MnemosyneError, Result};
use mnemosyne_cpu::{
    CpuBackendInfo, ExecutionConfig, KernelTier, active_kernel_tier, set_execution_config,
};
use mnemosyne_engine::{
    AdaptiveControllerConfig, AdaptiveMemoryController, AdaptiveRunReport, AdaptiveSession,
    LadderOrdering, PressureMetric,
};
use mnemosyne_metal::MetalCapabilities;
use mnemosyne_models::{
    generate::{GenerationConfig, select_next_token},
    gguf::load_gguf_llama_or_qwen2,
    hf_loader::load_hf_llama_or_qwen2_with_precision,
    safetensors::WeightLoadPrecision,
    tokenizer::TextTokenizer,
};
use mnemosyne_nn::{
    AttentionMode, ForwardProfile, KernelCapabilityMetadata, KvCacheConfig, KvMode, KvPrecision,
    KvPrecisionSchedule, ManagedKvCache, QualityCalibration, QualityConstraints, SnapKvConfig,
};
use serde_json::json;

#[allow(clippy::struct_excessive_bools)]
struct BenchOpts {
    model_path: PathBuf,
    tokenizer_dir: Option<PathBuf>,
    dtype: Option<WeightLoadPrecision>,
    n_prompt: usize,
    n_gen: usize,
    depth: usize,
    threads: Vec<usize>,
    tier: Option<KernelTier>,
    reps: usize,
    warmup: usize,
    max_context: Option<usize>,
    budget_mb: Option<usize>,
    attention_mode: AttentionMode,
    kv_mode: KvMode,
    kv_precision: KvPrecision,
    kv_profile: KvPrecisionSchedule,
    adaptive: bool,
    allow_lossy_kv: bool,
    allow_eviction: bool,
    allow_extreme_quant: bool,
    pressure_metric: PressureMetric,
    ladder_ordering: LadderOrdering,
    quality_calibration: Option<QualityCalibration>,
    require_retrieval_safe: bool,
    max_relative_ppl_delta: Option<f64>,
    prefill_chunk: Option<usize>,
    snapkv_budget: Option<usize>,
    enable_profile: bool,
    enable_breakdown: bool,
    output_json: bool,
}

fn next_val(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    args.next().ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "cli_arg",
        reason: format!("missing value for {flag}"),
    })
}

fn parse_args() -> Result<BenchOpts> {
    let mut args = std::env::args().skip(1);
    let mut model_path: Option<PathBuf> = None;
    let mut tokenizer_dir: Option<PathBuf> = None;
    let mut dtype: Option<WeightLoadPrecision> = None;
    let mut n_prompt = 64_usize;
    let mut n_gen = 32_usize;
    let mut depth = 0_usize;
    let mut threads = vec![6_usize, 14_usize];
    let mut tier: Option<KernelTier> = None;
    let mut reps = 5_usize;
    let mut warmup = 1_usize;
    let mut max_context: Option<usize> = None;
    let mut budget_mb: Option<usize> = None;
    let mut attention_mode = AttentionMode::StandardSdpa;
    let mut kv_mode = KvMode::Contiguous;
    let mut kv_precision = KvPrecision::F32;
    let mut kv_profile = KvPrecisionSchedule::Uniform;
    let mut adaptive = false;
    let mut allow_lossy_kv = false;
    let mut allow_eviction = false;
    let mut allow_extreme_quant = false;
    let mut pressure_metric = PressureMetric::default();
    let mut quality_calibration: Option<QualityCalibration> = None;
    let mut require_retrieval_safe = false;
    let mut max_relative_ppl_delta: Option<f64> = None;
    let mut ladder_ordering = LadderOrdering::default();
    let mut prefill_chunk: Option<usize> = None;
    let mut snapkv_budget: Option<usize> = None;
    let mut enable_profile = false;
    let mut enable_breakdown = false;
    let mut output_json = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-m" | "--model" | "--model-dir" => {
                model_path = Some(PathBuf::from(next_val(&mut args, &arg)?));
            }
            "--tokenizer-dir" => {
                tokenizer_dir = Some(PathBuf::from(next_val(&mut args, &arg)?));
            }
            "--dtype" => {
                dtype = Some(WeightLoadPrecision::parse(&next_val(&mut args, &arg)?)?);
            }
            "-p" | "--n-prompt" => {
                let raw = next_val(&mut args, &arg)?;
                n_prompt = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "n_prompt",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?;
            }
            "-n" | "--n-gen" => {
                let raw = next_val(&mut args, &arg)?;
                n_gen = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "n_gen",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?;
            }
            "-d" | "--depth" => {
                let raw = next_val(&mut args, &arg)?;
                depth = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "depth",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?;
            }
            "-t" | "--threads" => {
                let raw = next_val(&mut args, &arg)?;
                threads = raw
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| {
                        s.trim()
                            .parse::<usize>()
                            .map_err(|e| MnemosyneError::InvalidParameter {
                                name: "threads",
                                reason: format!("invalid thread count '{s}': {e}"),
                            })
                    })
                    .collect::<Result<Vec<_>>>()?;
                if threads.is_empty() {
                    return Err(MnemosyneError::InvalidParameter {
                        name: "threads",
                        reason: "-t requires at least one thread count".to_string(),
                    });
                }
            }
            "--tier" => {
                let raw = next_val(&mut args, &arg)?;
                tier = match raw.as_str() {
                    "auto" => None,
                    "scalar" => Some(KernelTier::ScalarReference),
                    "blocked" => Some(KernelTier::BlockedSafe),
                    "simd" => Some(mnemosyne_cpu::dispatch::detect_best_tier()),
                    other => {
                        return Err(MnemosyneError::InvalidParameter {
                            name: "tier",
                            reason: format!("unknown tier {other}"),
                        });
                    }
                };
            }
            "-r" | "--repetitions" => {
                let raw = next_val(&mut args, &arg)?;
                reps = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "reps",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?;
            }
            "--warmup" => {
                let raw = next_val(&mut args, &arg)?;
                warmup = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "warmup",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?;
            }
            "--max-context" => {
                let raw = next_val(&mut args, &arg)?;
                max_context = Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "max_context",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?);
            }
            "--budget-mb" => {
                let raw = next_val(&mut args, &arg)?;
                budget_mb = Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "budget_mb",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?);
            }
            "--attention" => {
                attention_mode = AttentionMode::parse(&next_val(&mut args, &arg)?)?;
            }
            "--kv-mode" => {
                kv_mode = KvMode::parse(&next_val(&mut args, &arg)?)?;
            }
            "--kv-dtype" => {
                kv_precision = KvPrecision::parse(&next_val(&mut args, &arg)?)?;
            }
            "--kv-profile" => {
                kv_profile = KvPrecisionSchedule::parse(&next_val(&mut args, &arg)?)?;
            }
            "--adaptive" => adaptive = true,
            "--allow-lossy-kv" => allow_lossy_kv = true,
            "--allow-eviction" => allow_eviction = true,
            "--allow-extreme-quant" => allow_extreme_quant = true,
            "--pressure-metric" => {
                pressure_metric = PressureMetric::parse(&next_val(&mut args, &arg)?)?;
            }
            "--ladder-ordering" => {
                ladder_ordering = LadderOrdering::parse(&next_val(&mut args, &arg)?)?;
            }
            "--quality-calibration" => {
                let path = next_val(&mut args, &arg)?;
                let text = std::fs::read_to_string(&path).map_err(|e| {
                    MnemosyneError::InvalidParameter {
                        name: "quality_calibration",
                        reason: format!("failed to read {path}: {e}"),
                    }
                })?;
                quality_calibration = Some(serde_json::from_str(&text).map_err(|e| {
                    MnemosyneError::InvalidParameter {
                        name: "quality_calibration",
                        reason: format!("invalid quality calibration JSON in {path}: {e}"),
                    }
                })?);
            }
            "--require-retrieval-safe" => require_retrieval_safe = true,
            "--max-relative-ppl-delta" => {
                let raw = next_val(&mut args, &arg)?;
                max_relative_ppl_delta =
                    Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                        name: "max_relative_ppl_delta",
                        reason: format!("invalid f64 '{raw}': {e}"),
                    })?);
            }
            "--prefill-chunk" => {
                let raw = next_val(&mut args, &arg)?;
                prefill_chunk =
                    Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                        name: "prefill_chunk",
                        reason: format!("invalid usize '{raw}': {e}"),
                    })?);
            }
            "--snapkv-budget" => {
                let raw = next_val(&mut args, &arg)?;
                snapkv_budget =
                    Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                        name: "snapkv_budget",
                        reason: format!("invalid usize '{raw}': {e}"),
                    })?);
            }
            "--profile" => enable_profile = true,
            "--breakdown" => enable_breakdown = true,
            "-o" => {
                let raw = next_val(&mut args, &arg)?;
                output_json = raw == "json";
            }
            "-h" | "--help" => {
                println!(
                    "USAGE:\n\tmnemosyne-bench -m <FILE_OR_DIR> [-p N_PROMPT] [-n N_GEN] [-d DEPTH] \
                     [-t T1,T2] [-r REPS] [--warmup W] [--dtype auto|f32|bf16|f16|q8_0|q4_0] \
                     [--tier auto|scalar|blocked|simd] [--max-context N] [--budget-mb MB] \
                     [--kv-mode contiguous|paged|quantized|snapkv] [--kv-dtype PRECISION] \
                     [--kv-profile uniform|pyramid-int8-4v|pyramid-int8-4|pyramid-int8-kivi2] \
                     [--attention standard|tiled] [--prefill-chunk N] [--snapkv-budget N] \
                     [--adaptive] [--allow-lossy-kv] [--allow-eviction] [--allow-extreme-quant] \
                     [--pressure-metric total|headroom] [--ladder-ordering compression|quality] \
                     [--profile] [--breakdown] [-o json|md]"
                );
                std::process::exit(0);
            }
            other => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "cli_arg",
                    reason: format!("unknown flag {other}"),
                });
            }
        }
    }

    let model_path = model_path.ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "model",
        reason: "-m / --model is required".to_string(),
    })?;
    Ok(BenchOpts {
        model_path,
        tokenizer_dir,
        dtype,
        n_prompt: n_prompt.max(1),
        n_gen,
        depth,
        threads,
        tier,
        reps: reps.max(1),
        warmup,
        max_context,
        budget_mb,
        attention_mode,
        kv_mode,
        kv_precision,
        kv_profile,
        adaptive,
        allow_lossy_kv,
        allow_eviction,
        allow_extreme_quant,
        pressure_metric,
        ladder_ordering,
        quality_calibration,
        require_retrieval_safe,
        max_relative_ppl_delta,
        prefill_chunk,
        snapkv_budget,
        enable_profile,
        enable_breakdown,
        output_json,
    })
}

fn stats(samples: &[f64]) -> (f64, f64, f64, f64, f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len() as f64;
    let mean = sorted.iter().sum::<f64>() / n;
    let var = sorted.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n.max(1.0);
    let stddev = var.sqrt();
    let median = sorted[sorted.len() / 2];
    let p95 = sorted[(sorted.len() * 95 / 100).min(sorted.len() - 1)];
    let min = sorted[0];
    let max = sorted[sorted.len() - 1];
    (median, mean, stddev, p95, min, max)
}

fn greedy_argmax(logits: &[f32]) -> i32 {
    let mut best_i = 0_usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    i32::try_from(best_i).unwrap_or(0)
}

fn run_bench() -> Result<()> {
    let opts = parse_args()?;
    let budget = match opts.budget_mb {
        Some(mb) => MemoryBudget::new(mb.saturating_mul(1024 * 1024)),
        None => MemoryBudget::unlimited(),
    };
    let ledger = Arc::new(MemoryLedger::new(budget));

    let (loaded, maybe_tok) = if opts.model_path.is_file() {
        let bundle = load_gguf_llama_or_qwen2(&opts.model_path, &ledger)?;
        let tok = match (bundle.tokenizer, &opts.tokenizer_dir) {
            (t, None) => t,
            (_, Some(dir)) => TextTokenizer::from_model_dir(dir).ok(),
        };
        (bundle.loaded, tok)
    } else {
        let precision = opts.dtype.unwrap_or(WeightLoadPrecision::Auto);
        let loaded = load_hf_llama_or_qwen2_with_precision(&opts.model_path, precision, &ledger)?;
        let tok_dir = opts.tokenizer_dir.as_deref().unwrap_or(&opts.model_path);
        (loaded, TextTokenizer::from_model_dir(tok_dir).ok())
    };

    let model = &loaded.model;
    let load_ms = loaded.stats.elapsed.as_secs_f64() * 1000.0;
    let max_ctx = opts
        .max_context
        .unwrap_or_else(|| (opts.depth + opts.n_prompt + opts.n_gen + 16).max(512));
    let vocab_limit = model.config.vocab_size.clamp(16, 30_000);
    let depth_ids: Vec<i32> = (0..opts.depth)
        .map(|i| i32::try_from(100 + (i % (vocab_limit - 100))).unwrap_or(10))
        .collect();
    let prompt_ids: Vec<i32> = (0..opts.n_prompt)
        .map(|i| i32::try_from(200 + (i * 7) % (vocab_limit - 200)).unwrap_or(11))
        .collect();

    if opts.adaptive {
        let cpu_info = CpuBackendInfo::probe();
        let metal_caps = MetalCapabilities::probe();
        let caps = KernelCapabilityMetadata {
            cpu_tier: cpu_info.active_kernel_tier(),
            logical_cores: cpu_info.features.logical_cores,
            metal_available: metal_caps.available,
            supports_tiled_attention: true,
            supports_quantized_kv: true,
        };
        let mut ctrl_cfg = AdaptiveControllerConfig {
            allow_extreme_quant: opts.allow_extreme_quant,
            pressure_metric: opts.pressure_metric,
            ladder_ordering: opts.ladder_ordering,
            quality_calibration: opts.quality_calibration.clone(),
            ..AdaptiveControllerConfig::default()
        };
        if let Some(c) = opts.prefill_chunk {
            ctrl_cfg.max_prefill_chunk = c.max(1);
            ctrl_cfg.min_prefill_chunk = ctrl_cfg.min_prefill_chunk.min(c.max(1));
        }
        let mut bench_rows = Vec::new();
        for &t in &opts.threads {
            set_execution_config(ExecutionConfig {
                tier: opts.tier,
                num_threads: Some(t),
            });
            for _ in 0..opts.warmup {
                let mut ctrl = AdaptiveMemoryController::new(
                    ctrl_cfg.clone(),
                    QualityConstraints {
                        allow_lossy_kv: opts.allow_lossy_kv,
                        allow_eviction: opts.allow_eviction,
                        max_relative_ppl_delta: opts.max_relative_ppl_delta,
                        require_retrieval_safe: opts.require_retrieval_safe,
                    },
                );
                let gcfg = GenerationConfig {
                    max_new_tokens: opts.n_gen,
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    seed: 0,
                    prefill_threads: Some(t),
                    decode_threads: Some(t),
                    ..GenerationConfig::default()
                };
                let _ = AdaptiveSession::run_token_loop(
                    model,
                    &prompt_ids,
                    &gcfg,
                    &mut ctrl,
                    &caps,
                    &ledger,
                )?;
            }

            let mut pp_tok_s_samples = Vec::with_capacity(opts.reps);
            let mut pp_ms_samples = Vec::with_capacity(opts.reps);
            let mut tg_tok_s_samples = Vec::with_capacity(opts.reps);
            let mut tg_ms_samples = Vec::with_capacity(opts.reps);
            let mut last_report: Option<AdaptiveRunReport> = None;
            let mut last_kv_bytes = 0_usize;
            for _ in 0..opts.reps {
                let mut ctrl = AdaptiveMemoryController::new(
                    ctrl_cfg.clone(),
                    QualityConstraints {
                        allow_lossy_kv: opts.allow_lossy_kv,
                        allow_eviction: opts.allow_eviction,
                        max_relative_ppl_delta: opts.max_relative_ppl_delta,
                        require_retrieval_safe: opts.require_retrieval_safe,
                    },
                );
                let gcfg = GenerationConfig {
                    max_new_tokens: opts.n_gen,
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    seed: 0,
                    prefill_threads: Some(t),
                    decode_threads: Some(t),
                    enable_profile: opts.enable_profile,
                    ..GenerationConfig::default()
                };
                let (_ids, m, rep) = AdaptiveSession::run_token_loop(
                    model,
                    &prompt_ids,
                    &gcfg,
                    &mut ctrl,
                    &caps,
                    &ledger,
                )?;
                pp_tok_s_samples.push(m.prefill_tok_per_sec);
                pp_ms_samples.push(m.ttft_ms);
                if opts.n_gen > 1 {
                    tg_tok_s_samples.push(m.decode_tok_per_sec);
                    tg_ms_samples.push(m.decode_ms);
                }
                last_kv_bytes = rep.kv_bytes_per_logical_token.round() as usize;
                last_report = Some(rep);
            }
            let (pp_med, pp_mean, pp_std, pp_p95, pp_min, pp_max) = stats(&pp_tok_s_samples);
            let (pp_ms_med, _, _, pp_ms_p95, _, _) = stats(&pp_ms_samples);
            let (tg_med, tg_mean, tg_std, tg_p95, tg_min, tg_max) = if tg_tok_s_samples.is_empty() {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            } else {
                stats(&tg_tok_s_samples)
            };
            let (tg_ms_med, _, _, _, _, _) = if tg_ms_samples.is_empty() {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            } else {
                stats(&tg_ms_samples)
            };
            let snap = ledger.snapshot()?;
            let rep = last_report.as_ref();
            bench_rows.push(json!({
                "threads": t,
                "tier": active_kernel_tier().to_string(),
                "kv_mode": "adaptive",
                "kv_dtype": rep.map_or("f32", |r| r.final_kv_precision.as_str()),
                "attention_mode": "tiled",
                "logical_tokens": opts.n_prompt + opts.n_gen,
                "physical_tokens": opts.n_prompt + opts.n_gen,
                "evicted_tokens": rep.map_or(0, |r| r.evicted_tokens),
                "kv_bytes_per_logical_token": rep.map_or(last_kv_bytes as f64, |r| r.kv_bytes_per_logical_token),
                "depth": opts.depth,
                "n_prompt": opts.n_prompt,
                "n_gen": opts.n_gen,
                "reps": opts.reps,
                "pp_tok_s_median": pp_med,
                "pp_tok_s_mean": pp_mean,
                "pp_tok_s_stddev": pp_std,
                "pp_tok_s_p95": pp_p95,
                "pp_tok_s_min": pp_min,
                "pp_tok_s_max": pp_max,
                "pp_tok_s_samples": pp_tok_s_samples,
                "ttft_ms_median": pp_ms_med,
                "ttft_ms_p95": pp_ms_p95,
                "tg_tok_s_median": tg_med,
                "tg_tok_s_mean": tg_mean,
                "tg_tok_s_stddev": tg_std,
                "tg_tok_s_p95": tg_p95,
                "tg_tok_s_min": tg_min,
                "tg_tok_s_max": tg_max,
                "tg_tok_s_samples": tg_tok_s_samples,
                "decode_ms_median": tg_ms_med,
                "tpot_ms_median": if opts.n_gen > 0 { tg_ms_med / (opts.n_gen as f64) } else { 0.0 },
                "weights_bytes": snap.weights_bytes,
                "kv_cache_bytes": snap.kv_cache_bytes,
                "peak_tracked_bytes": snap.peak_bytes,
                "adaptive": rep.and_then(|r| serde_json::to_value(r).ok()),
            }));
        }
        let snap = ledger.snapshot()?;
        if opts.output_json {
            println!(
                "{}",
                json!({
                    "model": opts.model_path.display().to_string(),
                    "weights_dtype": model.embed_tokens.weight.dtype_label(),
                    "architecture": format!("{:?}", model.config.architecture),
                    "layers": model.config.num_hidden_layers,
                    "hidden_size": model.config.hidden_size,
                    "vocab_size": model.config.vocab_size,
                    "load_ms": load_ms,
                    "weights_bytes": snap.weights_bytes,
                    "peak_tracked_bytes": snap.peak_bytes,
                    "benchmarks": bench_rows,
                })
            );
        }
        return Ok(());
    }

    let mut effective_mode = opts.kv_mode;
    if (opts.kv_precision != KvPrecision::F32 || opts.kv_profile != KvPrecisionSchedule::Uniform)
        && effective_mode == KvMode::Contiguous
    {
        effective_mode = KvMode::Quantized;
    }
    let snapkv = if effective_mode == KvMode::SnapKv || opts.snapkv_budget.is_some() {
        effective_mode = KvMode::SnapKv;
        let budget = opts.snapkv_budget.unwrap_or(512);
        let sinks = 4.min(budget / 8);
        let window = (budget / 4).clamp(4, 32);
        Some(SnapKvConfig {
            max_cache_tokens: budget,
            window_size: window,
            sink_tokens: sinks,
            pool_kernel_size: 5,
            enabled: true,
        })
    } else {
        None
    };
    let mut kv = ManagedKvCache::new(
        &model.config,
        KvCacheConfig {
            mode: effective_mode,
            precision: opts.kv_precision,
            precision_schedule: opts.kv_profile,
            attention_mode: opts.attention_mode,
            max_seq_len: max_ctx,
            page_block_size: 16,
            kivi_residual_len: 32,
            snapkv,
        },
        &ledger,
    )?;

    let mut bench_rows = Vec::new();
    for &t in &opts.threads {
        set_execution_config(ExecutionConfig {
            tier: opts.tier,
            num_threads: Some(t),
        });

        // Warmup
        for _ in 0..opts.warmup {
            kv.reset()?;
            if !depth_ids.is_empty() {
                if let Some(chunk) = opts.prefill_chunk.filter(|&c| c > 0) {
                    let _ = model.prefill_chunked(&depth_ids, chunk, &mut kv, &ledger, None)?;
                } else {
                    let _ = model
                        .forward_next_token_logits_with_cache(&depth_ids, &mut kv, &ledger, None)?;
                }
            }
            let logits = if let Some(chunk) = opts
                .prefill_chunk
                .filter(|&c| c > 0 && prompt_ids.len() > c)
            {
                model.prefill_chunked(&prompt_ids, chunk, &mut kv, &ledger, None)?
            } else {
                model.forward_next_token_logits_with_cache(&prompt_ids, &mut kv, &ledger, None)?
            }
            .to_vec_f32()?;
            let mut tok = greedy_argmax(&logits);
            for _ in 0..opts.n_gen {
                let l = model
                    .forward_next_token_logits_with_cache(&[tok], &mut kv, &ledger, None)?
                    .to_vec_f32()?;
                tok = greedy_argmax(&l);
            }
        }

        let mut pp_tok_s_samples = Vec::with_capacity(opts.reps);
        let mut pp_ms_samples = Vec::with_capacity(opts.reps);
        let mut tg_tok_s_samples = Vec::with_capacity(opts.reps);
        let mut tg_ms_samples = Vec::with_capacity(opts.reps);
        let mut prof_pp = opts.enable_profile.then(ForwardProfile::default);
        let mut prof_tg = opts.enable_profile.then(ForwardProfile::default);

        for rep in 0..opts.reps {
            kv.reset()?;
            if !depth_ids.is_empty() {
                if let Some(chunk) = opts.prefill_chunk.filter(|&c| c > 0) {
                    let _ = model.prefill_chunked(&depth_ids, chunk, &mut kv, &ledger, None)?;
                } else {
                    let _ = model
                        .forward_next_token_logits_with_cache(&depth_ids, &mut kv, &ledger, None)?;
                }
            }
            let record_prof = rep == opts.reps - 1;
            let t_pp = Instant::now();
            let pp_prof = if record_prof { prof_pp.as_mut() } else { None };
            let logits = if let Some(chunk) = opts
                .prefill_chunk
                .filter(|&c| c > 0 && prompt_ids.len() > c)
            {
                model.prefill_chunked(&prompt_ids, chunk, &mut kv, &ledger, pp_prof)?
            } else {
                model.forward_next_token_logits_with_cache(
                    &prompt_ids,
                    &mut kv,
                    &ledger,
                    pp_prof,
                )?
            }
            .to_vec_f32()?;
            let mut tok = greedy_argmax(&logits);
            let pp_secs = t_pp.elapsed().as_secs_f64();
            pp_ms_samples.push(pp_secs * 1000.0);
            pp_tok_s_samples.push((opts.n_prompt as f64) / pp_secs.max(1e-9));

            if opts.n_gen > 0 {
                let t_tg = Instant::now();
                for _ in 0..opts.n_gen {
                    let l = model
                        .forward_next_token_logits_with_cache(
                            &[tok],
                            &mut kv,
                            &ledger,
                            if record_prof { prof_tg.as_mut() } else { None },
                        )?
                        .to_vec_f32()?;
                    tok = greedy_argmax(&l);
                }
                let tg_secs = t_tg.elapsed().as_secs_f64();
                tg_ms_samples.push(tg_secs * 1000.0);
                tg_tok_s_samples.push((opts.n_gen as f64) / tg_secs.max(1e-9));
            }
        }

        let (pp_med, pp_mean, pp_std, pp_p95, pp_min, pp_max) = stats(&pp_tok_s_samples);
        let (pp_ms_med, _, _, pp_ms_p95, _, _) = stats(&pp_ms_samples);
        let (tg_med, tg_mean, tg_std, tg_p95, tg_min, tg_max) = if tg_tok_s_samples.is_empty() {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        } else {
            stats(&tg_tok_s_samples)
        };
        let (tg_ms_med, _, _, _, _, _) = if tg_ms_samples.is_empty() {
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        } else {
            stats(&tg_ms_samples)
        };

        let prof_to_json = |p: &ForwardProfile| {
            json!({
                "steps": p.steps,
                "total_us": p.total_us(),
                "embed_us": p.embed_us,
                "rmsnorm_us": p.rmsnorm_us,
                "qkv_proj_us": p.qkv_proj_us,
                "rope_us": p.rope_us,
                "kv_append_us": p.kv_append_us,
                "sdpa_us": p.sdpa_us,
                "o_proj_us": p.o_proj_us,
                "residual_add_us": p.residual_add_us,
                "mlp_gate_up_us": p.mlp_gate_up_us,
                "mlp_down_us": p.mlp_down_us,
                "lm_head_us": p.lm_head_us,
            })
        };

        let snap = ledger.snapshot()?;
        let kv_stats = kv.stats();
        bench_rows.push(json!({
            "threads": t,
            "tier": active_kernel_tier().to_string(),
            "kv_mode": kv_stats.mode.as_str(),
            "kv_dtype": kv_stats.precision.as_str(),
            "attention_mode": kv_stats.attention_mode.as_str(),
            "logical_tokens": kv_stats.logical_tokens,
            "physical_tokens": kv_stats.physical_tokens,
            "evicted_tokens": kv_stats.evicted_tokens,
            "kv_bytes_per_logical_token": kv_stats.kv_bytes_per_logical_token,
            "depth": opts.depth,
            "n_prompt": opts.n_prompt,
            "n_gen": opts.n_gen,
            "reps": opts.reps,
            "pp_tok_s_median": pp_med,
            "pp_tok_s_mean": pp_mean,
            "pp_tok_s_stddev": pp_std,
            "pp_tok_s_p95": pp_p95,
            "pp_tok_s_min": pp_min,
            "pp_tok_s_max": pp_max,
            "pp_tok_s_samples": pp_tok_s_samples,
            "ttft_ms_median": pp_ms_med,
            "ttft_ms_p95": pp_ms_p95,
            "tg_tok_s_median": tg_med,
            "tg_tok_s_mean": tg_mean,
            "tg_tok_s_stddev": tg_std,
            "tg_tok_s_p95": tg_p95,
            "tg_tok_s_min": tg_min,
            "tg_tok_s_max": tg_max,
            "tg_tok_s_samples": tg_tok_s_samples,
            "decode_ms_median": tg_ms_med,
            "tpot_ms_median": if opts.n_gen > 0 { tg_ms_med / (opts.n_gen as f64) } else { 0.0 },
            "weights_bytes": snap.weights_bytes,
            "kv_cache_bytes": snap.kv_cache_bytes,
            "peak_tracked_bytes": snap.peak_bytes,
            "prefill_profile": prof_pp.as_ref().map(prof_to_json),
            "decode_profile": prof_tg.as_ref().map(prof_to_json),
        }));
    }

    let breakdown_json = if opts.enable_breakdown {
        if let Some(tok) = maybe_tok.as_ref() {
            let sample_text = "Memory bandwidth governs single-sequence LLM decode performance on consumer processors.";
            let t_tok = Instant::now();
            let ids = tok.encode(sample_text, false)?;
            let tokenize_us = t_tok.elapsed().as_secs_f64() * 1e6;

            kv.reset()?;
            let t_pp = Instant::now();
            let logits = model
                .forward_next_token_logits_with_cache(&ids, &mut kv, &ledger, None)?
                .to_vec_f32()?;
            let prefill_us = t_pp.elapsed().as_secs_f64() * 1e6;

            let gen_cfg = GenerationConfig::default();
            let mut seed_state = 42_u64;
            let t_samp = Instant::now();
            let first = select_next_token(&logits, &gen_cfg, &mut seed_state)?;
            let sample_us = t_samp.elapsed().as_secs_f64() * 1e6;

            let mut out_ids = vec![first];
            let t_dec = Instant::now();
            for _ in 1..16 {
                let l = model
                    .forward_next_token_logits_with_cache(
                        &[out_ids[out_ids.len() - 1]],
                        &mut kv,
                        &ledger,
                        None,
                    )?
                    .to_vec_f32()?;
                out_ids.push(select_next_token(&l, &gen_cfg, &mut seed_state)?);
            }
            let decode_15_us = t_dec.elapsed().as_secs_f64() * 1e6;

            let t_detok = Instant::now();
            let _ = tok.decode(&out_ids, true)?;
            let detokenize_us = t_detok.elapsed().as_secs_f64() * 1e6;

            Some(json!({
                "prompt_tokens": ids.len(),
                "load_ms": load_ms,
                "tokenize_us": tokenize_us,
                "prefill_us": prefill_us,
                "sample_1_us": sample_us,
                "decode_15_us": decode_15_us,
                "detokenize_us": detokenize_us,
            }))
        } else {
            None
        }
    } else {
        None
    };

    let snap = ledger.snapshot()?;
    if opts.output_json {
        println!(
            "{}",
            json!({
                "model": opts.model_path.display().to_string(),
                "weights_dtype": model.embed_tokens.weight.dtype_label(),
                "architecture": format!("{:?}", model.config.architecture),
                "layers": model.config.num_hidden_layers,
                "hidden_size": model.config.hidden_size,
                "vocab_size": model.config.vocab_size,
                "load_ms": load_ms,
                "weights_bytes": snap.weights_bytes,
                "peak_tracked_bytes": snap.peak_bytes,
                "benchmarks": bench_rows,
                "breakdown": breakdown_json,
            })
        );
    } else {
        println!(
            "mnemosyne-bench | model={} | dtype={} | load={:.1} ms | weights={:.2} MiB | peak={:.2} MiB",
            opts.model_path.display(),
            model.embed_tokens.weight.dtype_label(),
            load_ms,
            (snap.weights_bytes as f64) / (1024.0 * 1024.0),
            (snap.peak_bytes as f64) / (1024.0 * 1024.0),
        );
        println!(
            "| threads | pp ({}) med tok/s | tg ({}) med tok/s | tpot ms | pp p95 | tg p95 |",
            opts.n_prompt, opts.n_gen
        );
        println!("|---:|---:|---:|---:|---:|---:|");
        for row in &bench_rows {
            println!(
                "| {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |",
                row["threads"],
                row["pp_tok_s_median"].as_f64().unwrap_or(0.0),
                row["tg_tok_s_median"].as_f64().unwrap_or(0.0),
                row["tpot_ms_median"].as_f64().unwrap_or(0.0),
                row["pp_tok_s_p95"].as_f64().unwrap_or(0.0),
                row["tg_tok_s_p95"].as_f64().unwrap_or(0.0),
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run_bench() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("FAIL: {e}");
            ExitCode::FAILURE
        }
    }
}
