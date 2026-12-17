//! Matched-workload, in-RAM calibration vs. offline KL sweep benchmark (P4).
//!
//! Loads the model **once** into RAM and benchmarks, on the **exact same
//! calibration token prefix** (`--calib-tokens`, default 128):
//! 1. `auto_fast`: 1-pass quantized prefill + metadata-only `layer_kv_scales_only()`
//!    (zero K/V dequantization) + schedule sort.
//! 2. `auto_full`: 1-pass quantized prefill + legacy `layer_kv_ranges()`
//!    (with K/V dequantization for outlier/channel diagnostics) + schedule sort.
//! 3. `bit_identity`: compares the derived schedules AND last-step logits
//!    bit-for-bit (`f32::to_bits()`) between `auto_fast` and `auto_full`.
//! 4. `offline_kl_sweep`: **actual complete offline KL sensitivity sweep** on
//!    the exact same calibration prefix — FP32 reference pass + uniform K8V8
//!    baseline pass + all `L` single-layer K4V4 degradation passes + exact
//!    FP64 log-softmax KL divergence. No extrapolation.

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
use mnemosyne_cpu::{ExecutionConfig, set_execution_config};
use mnemosyne_models::{
    gguf::load_gguf_llama_or_qwen2, hf_loader::load_hf_llama_or_qwen2_with_precision,
    safetensors::WeightLoadPrecision, tokenizer::TextTokenizer,
};
use mnemosyne_nn::{
    AttentionMode, KvCacheConfig, KvMode, KvPrecision, KvPrecisionSchedule, KvSelectionStatistic,
    ManagedKvCache, schedule_from_statistic,
};
use serde_json::json;

struct Opts {
    model_path: PathBuf,
    tokenizer_dir: Option<PathBuf>,
    prompt_file: Option<PathBuf>,
    calib_tokens: usize,
    protected: KvPrecision,
    base: KvPrecision,
    fraction: f64,
    threads: usize,
    reps: usize,
    sweep_reps: usize,
    warmup: usize,
    prefill_chunk: usize,
}

fn next_val(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    args.next().ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "cli_arg",
        reason: format!("missing value for {flag}"),
    })
}

fn parse_args() -> Result<Opts> {
    let mut args = std::env::args().skip(1);
    let mut model_path: Option<PathBuf> = None;
    let mut tokenizer_dir: Option<PathBuf> = None;
    let mut prompt_file: Option<PathBuf> = None;
    let mut calib_tokens = 128_usize;
    let mut protected = KvPrecision::Int8KInt4V;
    let mut base = KvPrecision::Int4;
    let mut fraction = 0.5_f64;
    let mut threads = 14_usize;
    let mut reps = 5_usize;
    let mut sweep_reps = 5_usize;
    let mut warmup = 1_usize;
    let mut prefill_chunk = 256_usize;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-m" | "--model" | "--model-dir" => {
                model_path = Some(PathBuf::from(next_val(&mut args, &arg)?));
            }
            "--tokenizer-dir" => {
                tokenizer_dir = Some(PathBuf::from(next_val(&mut args, "--tokenizer-dir")?));
            }
            "--prompt-file" => {
                prompt_file = Some(PathBuf::from(next_val(&mut args, "--prompt-file")?));
            }
            "--calib-tokens" => {
                calib_tokens = next_val(&mut args, "--calib-tokens")?
                    .parse()
                    .map_err(|e| MnemosyneError::InvalidParameter {
                        name: "calib_tokens",
                        reason: format!("{e}"),
                    })?;
            }
            "--protected" => {
                protected = KvPrecision::parse(&next_val(&mut args, "--protected")?)?;
            }
            "--base" => {
                base = KvPrecision::parse(&next_val(&mut args, "--base")?)?;
            }
            "--fraction" => {
                fraction = next_val(&mut args, "--fraction")?.parse().map_err(|e| {
                    MnemosyneError::InvalidParameter {
                        name: "fraction",
                        reason: format!("{e}"),
                    }
                })?;
            }
            "--threads" => {
                threads = next_val(&mut args, "--threads")?.parse().map_err(|e| {
                    MnemosyneError::InvalidParameter {
                        name: "threads",
                        reason: format!("{e}"),
                    }
                })?;
            }
            "--reps" => {
                reps = next_val(&mut args, "--reps")?.parse().map_err(|e| {
                    MnemosyneError::InvalidParameter {
                        name: "reps",
                        reason: format!("{e}"),
                    }
                })?;
            }
            "--sweep-reps" => {
                sweep_reps = next_val(&mut args, "--sweep-reps")?.parse().map_err(|e| {
                    MnemosyneError::InvalidParameter {
                        name: "sweep_reps",
                        reason: format!("{e}"),
                    }
                })?;
            }
            "--warmup" => {
                warmup = next_val(&mut args, "--warmup")?.parse().map_err(|e| {
                    MnemosyneError::InvalidParameter {
                        name: "warmup",
                        reason: format!("{e}"),
                    }
                })?;
            }
            "--prefill-chunk" => {
                prefill_chunk = next_val(&mut args, "--prefill-chunk")?
                    .parse()
                    .map_err(|e| MnemosyneError::InvalidParameter {
                        name: "prefill_chunk",
                        reason: format!("{e}"),
                    })?;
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
        reason: "--model is required".to_string(),
    })?;
    Ok(Opts {
        model_path,
        tokenizer_dir,
        prompt_file,
        calib_tokens: calib_tokens.max(2),
        protected,
        base,
        fraction,
        threads: threads.max(1),
        reps: reps.max(1),
        sweep_reps: sweep_reps.max(1),
        warmup,
        prefill_chunk: prefill_chunk.max(1),
    })
}

fn exact_kl_fp64(ref_logits: &[f32], got_logits: &[f32]) -> f64 {
    let ref_max = ref_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let got_max = got_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut ref_exp_sum = 0.0_f64;
    let mut got_exp_sum = 0.0_f64;
    for (&r, &g) in ref_logits.iter().zip(got_logits.iter()) {
        ref_exp_sum += f64::from(r - ref_max).exp();
        got_exp_sum += f64::from(g - got_max).exp();
    }
    let ref_lse = f64::from(ref_max) + ref_exp_sum.ln();
    let got_lse = f64::from(got_max) + got_exp_sum.ln();
    let mut kl = 0.0_f64;
    for (&r, &g) in ref_logits.iter().zip(got_logits.iter()) {
        let ref_log_p = f64::from(r) - ref_lse;
        let p_ref = ref_log_p.exp();
        if p_ref > 0.0 {
            let got_log_p = f64::from(g) - got_lse;
            kl += p_ref * (ref_log_p - got_log_p);
        }
    }
    kl.max(0.0)
}

fn summarize(samples: &[f64]) -> serde_json::Value {
    let mut s = samples.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let median = if n % 2 == 1 {
        s[n / 2]
    } else {
        f64::midpoint(s[n / 2 - 1], s[n / 2])
    };
    let mean = s.iter().sum::<f64>() / (n as f64);
    json!({
        "n": n,
        "median_ms": median,
        "mean_ms": mean,
        "min_ms": s[0],
        "max_ms": s[n - 1],
        "samples_ms": samples,
    })
}

fn run_main() -> Result<()> {
    let opts = parse_args()?;
    set_execution_config(ExecutionConfig {
        tier: None,
        num_threads: Some(opts.threads),
    });
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));

    let (loaded, maybe_tok) = if opts.model_path.is_file() {
        let bundle = load_gguf_llama_or_qwen2(&opts.model_path, &ledger)?;
        let tok = match (bundle.tokenizer, &opts.tokenizer_dir) {
            (t, None) => t,
            (_, Some(dir)) => TextTokenizer::from_model_dir(dir).ok(),
        };
        (bundle.loaded, tok)
    } else {
        let loaded = load_hf_llama_or_qwen2_with_precision(
            &opts.model_path,
            WeightLoadPrecision::Auto,
            &ledger,
        )?;
        let tok_dir = opts.tokenizer_dir.as_deref().unwrap_or(&opts.model_path);
        (loaded, TextTokenizer::from_model_dir(tok_dir).ok())
    };
    let model = &loaded.model;
    let load_ms = loaded.stats.elapsed.as_secs_f64() * 1000.0;
    let num_layers = model.config.num_hidden_layers;

    let calib_ids: Vec<i32> = if let (Some(pfile), Some(tok)) = (&opts.prompt_file, &maybe_tok) {
        let text =
            std::fs::read_to_string(pfile).map_err(|e| MnemosyneError::InvalidParameter {
                name: "prompt_file",
                reason: format!("failed to read {}: {e}", pfile.display()),
            })?;
        let ids = tok.encode(&text, false)?;
        if ids.len() < opts.calib_tokens {
            return Err(MnemosyneError::InvalidParameter {
                name: "prompt_file",
                reason: format!(
                    "prompt has only {} tokens, need >= {}",
                    ids.len(),
                    opts.calib_tokens
                ),
            });
        }
        ids[..opts.calib_tokens].to_vec()
    } else {
        let vocab_limit = model.config.vocab_size.clamp(16, 30_000);
        (0..opts.calib_tokens)
            .map(|i| i32::try_from(200 + (i * 7) % (vocab_limit - 200)).unwrap_or(11))
            .collect()
    };

    let make_cfg = |precision: KvPrecision, schedule: KvPrecisionSchedule| KvCacheConfig {
        mode: KvMode::Quantized,
        precision,
        precision_schedule: schedule,
        attention_mode: AttentionMode::StandardSdpa,
        max_seq_len: opts.calib_tokens + 16,
        page_block_size: 16,
        kivi_residual_len: 32,
        snapkv: None,
    };

    // Warmup
    for _ in 0..opts.warmup {
        let mut cache = ManagedKvCache::new(
            &model.config,
            make_cfg(opts.protected, KvPrecisionSchedule::Uniform),
            &ledger,
        )?;
        let _ = model.prefill_chunked(&calib_ids, opts.prefill_chunk, &mut cache, &ledger, None)?;
    }

    // 1. auto_fast (metadata-only scales, zero K/V dequantization)
    let mut fast_prefill_ms = Vec::with_capacity(opts.reps);
    let mut fast_score_ms = Vec::with_capacity(opts.reps);
    let mut fast_total_ms = Vec::with_capacity(opts.reps);
    let mut sched_fast = KvPrecisionSchedule::Uniform;
    let mut fast_logits = Vec::new();
    for rep in 0..opts.reps {
        let t0 = Instant::now();
        let mut cache = ManagedKvCache::new(
            &model.config,
            make_cfg(opts.protected, KvPrecisionSchedule::Uniform),
            &ledger,
        )?;
        let logits_t =
            model.prefill_chunked(&calib_ids, opts.prefill_chunk, &mut cache, &ledger, None)?;
        let t1 = Instant::now();
        let ranges = cache.layer_kv_scales_only();
        let sched = schedule_from_statistic(
            &ranges,
            KvSelectionStatistic::Scale,
            opts.protected,
            opts.base,
            opts.fraction,
        )
        .map_err(|e| MnemosyneError::InvalidParameter {
            name: "schedule",
            reason: e,
        })?;
        let t2 = Instant::now();
        fast_prefill_ms.push((t1 - t0).as_secs_f64() * 1000.0);
        fast_score_ms.push((t2 - t1).as_secs_f64() * 1000.0);
        fast_total_ms.push((t2 - t0).as_secs_f64() * 1000.0);
        if rep == 0 {
            sched_fast = sched;
            fast_logits = logits_t.to_vec_f32()?;
        }
    }

    // 1b. auto_query_p4 (1-pass quantized prefill with GQA-aligned Query-aware P4 accumulator, zero dequantization)
    let mut query_prefill_ms = Vec::with_capacity(opts.reps);
    let mut query_score_ms = Vec::with_capacity(opts.reps);
    let mut query_total_ms = Vec::with_capacity(opts.reps);
    for _ in 0..opts.reps {
        let t0 = Instant::now();
        let mut cache = ManagedKvCache::new(
            &model.config,
            make_cfg(opts.protected, KvPrecisionSchedule::Uniform),
            &ledger,
        )?;
        cache.set_record_query_stats(true);
        let _ = model.prefill_chunked(&calib_ids, opts.prefill_chunk, &mut cache, &ledger, None)?;
        let t1 = Instant::now();
        let ranges = cache.layer_kv_scales_only();
        let _ = schedule_from_statistic(
            &ranges,
            KvSelectionStatistic::ScaleSqQuerySq,
            opts.protected,
            opts.base,
            opts.fraction,
        )
        .map_err(|e| MnemosyneError::InvalidParameter {
            name: "schedule_p4",
            reason: e,
        })?;
        let t2 = Instant::now();
        query_prefill_ms.push((t1 - t0).as_secs_f64() * 1000.0);
        query_score_ms.push((t2 - t1).as_secs_f64() * 1000.0);
        query_total_ms.push((t2 - t0).as_secs_f64() * 1000.0);
    }

    // 2. auto_full (legacy layer_kv_ranges with K/V dequantization)
    let mut full_prefill_ms = Vec::with_capacity(opts.reps);
    let mut full_score_ms = Vec::with_capacity(opts.reps);
    let mut full_total_ms = Vec::with_capacity(opts.reps);
    let mut sched_full = KvPrecisionSchedule::Uniform;
    let mut full_logits = Vec::new();
    for rep in 0..opts.reps {
        let t0 = Instant::now();
        let mut cache = ManagedKvCache::new(
            &model.config,
            make_cfg(opts.protected, KvPrecisionSchedule::Uniform),
            &ledger,
        )?;
        let logits_t =
            model.prefill_chunked(&calib_ids, opts.prefill_chunk, &mut cache, &ledger, None)?;
        let t1 = Instant::now();
        let ranges = cache.layer_kv_ranges();
        let sched = schedule_from_statistic(
            &ranges,
            KvSelectionStatistic::Scale,
            opts.protected,
            opts.base,
            opts.fraction,
        )
        .map_err(|e| MnemosyneError::InvalidParameter {
            name: "schedule",
            reason: e,
        })?;
        let t2 = Instant::now();
        full_prefill_ms.push((t1 - t0).as_secs_f64() * 1000.0);
        full_score_ms.push((t2 - t1).as_secs_f64() * 1000.0);
        full_total_ms.push((t2 - t0).as_secs_f64() * 1000.0);
        if rep == 0 {
            sched_full = sched;
            full_logits = logits_t.to_vec_f32()?;
        }
    }

    // 3. Bit-identity check (schedule + logits under the derived schedule)
    let schedule_identical = sched_fast == sched_full;
    let calib_logits_bit_identical = fast_logits.len() == full_logits.len()
        && fast_logits
            .iter()
            .zip(full_logits.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
    let mut run_cache_fast =
        ManagedKvCache::new(&model.config, make_cfg(opts.base, sched_fast), &ledger)?;
    let run_logits_fast = model
        .prefill_chunked(
            &calib_ids,
            opts.prefill_chunk,
            &mut run_cache_fast,
            &ledger,
            None,
        )?
        .to_vec_f32()?;
    let mut run_cache_full =
        ManagedKvCache::new(&model.config, make_cfg(opts.base, sched_full), &ledger)?;
    let run_logits_full = model
        .prefill_chunked(
            &calib_ids,
            opts.prefill_chunk,
            &mut run_cache_full,
            &ledger,
            None,
        )?
        .to_vec_f32()?;
    let run_logits_bit_identical = run_logits_fast.len() == run_logits_full.len()
        && run_logits_fast
            .iter()
            .zip(run_logits_full.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits());
    let max_abs_diff = run_logits_fast
        .iter()
        .zip(run_logits_full.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);

    // 4. Actual complete offline KL sweep on the EXACT same `calib_tokens` prompt
    //    (FP32 reference + K8V8 baseline + L single-layer K4V4 degradations + FP64 KL).
    let mut sweep_ref_ms = Vec::with_capacity(opts.sweep_reps);
    let mut sweep_base_ms = Vec::with_capacity(opts.sweep_reps);
    let mut sweep_layers_ms = Vec::with_capacity(opts.sweep_reps);
    let mut sweep_kl_ms = Vec::with_capacity(opts.sweep_reps);
    let mut sweep_total_ms = Vec::with_capacity(opts.sweep_reps);
    let mut last_layer_kls = Vec::with_capacity(num_layers);
    let mut last_base_kl = 0.0_f64;

    for srep in 0..opts.sweep_reps {
        let ts0 = Instant::now();
        let mut ref_cache = ManagedKvCache::new(
            &model.config,
            make_cfg(KvPrecision::F32, KvPrecisionSchedule::Uniform),
            &ledger,
        )?;
        let ref_logits = model
            .prefill_chunked(
                &calib_ids,
                opts.prefill_chunk,
                &mut ref_cache,
                &ledger,
                None,
            )?
            .to_vec_f32()?;
        let ts1 = Instant::now();

        let mut base_cache = ManagedKvCache::new(
            &model.config,
            make_cfg(KvPrecision::Int8, KvPrecisionSchedule::Uniform),
            &ledger,
        )?;
        let base_logits = model
            .prefill_chunked(
                &calib_ids,
                opts.prefill_chunk,
                &mut base_cache,
                &ledger,
                None,
            )?
            .to_vec_f32()?;
        let ts2 = Instant::now();

        let tkl0 = Instant::now();
        let base_kl = exact_kl_fp64(&ref_logits, &base_logits);
        let base_kl_s = tkl0.elapsed().as_secs_f64();

        let t_layers_start = Instant::now();
        let mut layers_kl_s = 0.0_f64;
        let mut layer_kls = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let sched = KvPrecisionSchedule::Single {
                layer,
                precision: KvPrecision::Int4,
            };
            let mut lcache =
                ManagedKvCache::new(&model.config, make_cfg(KvPrecision::Int8, sched), &ledger)?;
            let got = model
                .prefill_chunked(&calib_ids, opts.prefill_chunk, &mut lcache, &ledger, None)?
                .to_vec_f32()?;
            let tkl = Instant::now();
            let kl = exact_kl_fp64(&ref_logits, &got);
            layers_kl_s += tkl.elapsed().as_secs_f64();
            layer_kls.push(kl);
        }
        let layers_wall_s = t_layers_start.elapsed().as_secs_f64() - layers_kl_s;
        let kl_acc_s = base_kl_s + layers_kl_s;
        let total_s = ts0.elapsed().as_secs_f64();

        sweep_ref_ms.push((ts1 - ts0).as_secs_f64() * 1000.0);
        sweep_base_ms.push((ts2 - ts1).as_secs_f64() * 1000.0);
        sweep_layers_ms.push(layers_wall_s.max(0.0) * 1000.0);
        sweep_kl_ms.push(kl_acc_s * 1000.0);
        sweep_total_ms.push(total_s * 1000.0);
        if srep + 1 == opts.sweep_reps {
            last_base_kl = base_kl;
            last_layer_kls = layer_kls;
        }
    }

    let fast_sum = summarize(&fast_total_ms);
    let query_sum = summarize(&query_total_ms);
    let full_sum = summarize(&full_total_ms);
    let sweep_sum = summarize(&sweep_total_ms);
    let fast_med = fast_sum["median_ms"].as_f64().unwrap_or(1.0);
    let query_med = query_sum["median_ms"].as_f64().unwrap_or(1.0);
    let sweep_med = sweep_sum["median_ms"].as_f64().unwrap_or(1.0);
    let fast_score_sum = summarize(&fast_score_ms);
    let query_score_sum = summarize(&query_score_ms);
    let full_score_sum = summarize(&full_score_ms);

    let out = json!({
        "model": opts.model_path.display().to_string(),
        "weights_dtype": model.embed_tokens.weight.dtype_label(),
        "num_layers": num_layers,
        "calib_tokens": calib_ids.len(),
        "threads": opts.threads,
        "protected_precision": opts.protected.as_str(),
        "base_precision": opts.base.as_str(),
        "protected_fraction": opts.fraction,
        "load_ms": load_ms,
        "bit_identity": {
            "schedule_identical": schedule_identical,
            "calib_logits_bit_identical": calib_logits_bit_identical,
            "run_logits_bit_identical": run_logits_bit_identical,
            "run_logits_max_abs_diff": max_abs_diff,
            "kv_bytes_per_logical_token": run_cache_fast.stats().kv_bytes_per_logical_token,
        },
        "auto_fast": {
            "prefill": summarize(&fast_prefill_ms),
            "score": fast_score_sum,
            "total": fast_sum,
        },
        "auto_query_p4": {
            "prefill": summarize(&query_prefill_ms),
            "score": query_score_sum,
            "total": query_sum,
        },
        "auto_full": {
            "prefill": summarize(&full_prefill_ms),
            "score": full_score_sum,
            "total": full_sum,
        },
        "offline_kl_sweep": {
            "passes_per_sweep": num_layers + 2,
            "fp32_ref": summarize(&sweep_ref_ms),
            "k8v8_base": summarize(&sweep_base_ms),
            "layers_forward": summarize(&sweep_layers_ms),
            "kl_compute": summarize(&sweep_kl_ms),
            "total": sweep_sum,
            "last_base_kl": last_base_kl,
            "last_layer_kls": last_layer_kls,
        },
        "matched_speedup_sweep_over_auto_fast": sweep_med / fast_med.max(1e-9),
        "matched_speedup_sweep_over_auto_query_p4": sweep_med / query_med.max(1e-9),
        "p4_overhead_ms_over_fast": query_med - fast_med,
        "p4_overhead_pct_over_fast": ((query_med - fast_med) / fast_med.max(1e-9)) * 100.0,
        "score_speedup_full_over_fast": full_score_sum["median_ms"].as_f64().unwrap_or(0.0)
            / fast_score_sum["median_ms"].as_f64().unwrap_or(1e-9).max(1e-9),
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    Ok(())
}

fn main() -> ExitCode {
    match run_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
