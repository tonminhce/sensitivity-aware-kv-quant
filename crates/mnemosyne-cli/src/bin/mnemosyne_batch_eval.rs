//! In-RAM batch evaluator for reproducible KV-cache PPL, generation, and scale calibration studies.
//!
//! Loads a GGUF or Hugging Face model once into RAM, then executes a stream of JSONL jobs
//! using exact pre-tokenized `token_ids` and fresh per-job [`ManagedKvCache`] instances with
//! hard managed-byte assertions.

use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use mnemosyne_core::{MemoryBudget, MemoryLedger, MnemosyneError, Result};
use mnemosyne_cpu::{ExecutionConfig, RecyclingAllocator, set_execution_config};
use mnemosyne_models::{
    generate::{GenerationConfig, generate_tokens_with_cache},
    gguf::load_gguf_llama_or_qwen2,
    hf_loader::load_hf_llama_or_qwen2_with_precision,
    safetensors::WeightLoadPrecision,
    tokenizer::TextTokenizer,
};
use mnemosyne_nn::{
    AttentionMode, KvCacheConfig, KvConditioner, KvMode, KvPrecision, KvPrecisionSchedule,
    ManagedKvCache, TransformerModel,
};
use serde::Deserialize;

/// Reuses tensor buffers between layers and jobs instead of returning them to the system.
#[global_allocator]
static ALLOCATOR: RecyclingAllocator = RecyclingAllocator::new();

struct BatchCli {
    model: PathBuf,
    tokenizer_dir: Option<PathBuf>,
    jobs_path: PathBuf,
    output_path: PathBuf,
    threads: Option<usize>,
    default_chunk_size: usize,
    append: bool,
}

#[derive(Debug, Deserialize)]
struct BatchJob {
    job_id: String,
    mode: String,
    kv_dtype: String,
    #[serde(default = "default_profile")]
    kv_profile: String,
    token_ids: Vec<i32>,
    #[serde(default)]
    eval_prefix_len: usize,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default = "default_max_context")]
    max_context: usize,
    #[serde(default)]
    chunk_size: Option<usize>,
    #[serde(default)]
    expected_kv_bytes_per_token: Option<usize>,
    #[serde(default)]
    record_query_stats: bool,
    #[serde(default)]
    full_stats: bool,
    /// File read by `KvConditioner::load`.
    #[serde(default)]
    kv_conditioner: Option<PathBuf>,
}

fn default_profile() -> String {
    "uniform".to_string()
}

const fn default_max_tokens() -> usize {
    32
}

const fn default_max_context() -> usize {
    2048
}

fn next_val(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    args.next().ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "cli_arg",
        reason: format!("missing value for {flag}"),
    })
}

fn parse_cli(mut args: impl Iterator<Item = String>) -> Result<BatchCli> {
    let mut model: Option<PathBuf> = None;
    let mut tokenizer_dir: Option<PathBuf> = None;
    let mut jobs_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut threads: Option<usize> = None;
    let mut default_chunk_size = 64_usize;
    let mut append = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => model = Some(PathBuf::from(next_val(&mut args, "--model")?)),
            "--tokenizer-dir" => {
                tokenizer_dir = Some(PathBuf::from(next_val(&mut args, "--tokenizer-dir")?));
            }
            "--jobs" => jobs_path = Some(PathBuf::from(next_val(&mut args, "--jobs")?)),
            "--output" => output_path = Some(PathBuf::from(next_val(&mut args, "--output")?)),
            "--threads" => {
                let raw = next_val(&mut args, "--threads")?;
                threads = Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "threads",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?);
            }
            "--chunk-size" => {
                let raw = next_val(&mut args, "--chunk-size")?;
                default_chunk_size = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "chunk_size",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?;
                if default_chunk_size == 0 {
                    return Err(MnemosyneError::InvalidParameter {
                        name: "chunk_size",
                        reason: "chunk_size must be >= 1".to_string(),
                    });
                }
            }
            "--append" => append = true,
            other => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "cli_arg",
                    reason: format!("unknown flag: {other}"),
                });
            }
        }
    }

    Ok(BatchCli {
        model: model.ok_or_else(|| MnemosyneError::InvalidParameter {
            name: "model",
            reason: "--model is required".to_string(),
        })?,
        tokenizer_dir,
        jobs_path: jobs_path.ok_or_else(|| MnemosyneError::InvalidParameter {
            name: "jobs",
            reason: "--jobs <JSONL> is required".to_string(),
        })?,
        output_path: output_path.ok_or_else(|| MnemosyneError::InvalidParameter {
            name: "output",
            reason: "--output <JSONL> is required".to_string(),
        })?,
        threads,
        default_chunk_size,
        append,
    })
}

#[allow(clippy::cast_precision_loss)]
fn run_ppl_job(
    model: &TransformerModel,
    job: &BatchJob,
    kv_cache: &mut ManagedKvCache,
    chunk_size: usize,
    ledger: &Arc<MemoryLedger>,
) -> Result<serde_json::Value> {
    if job.token_ids.len() < 2 {
        return Err(MnemosyneError::InvalidParameter {
            name: "token_ids",
            reason: "ppl job requires >= 2 tokens".to_string(),
        });
    }
    let t0 = Instant::now();
    let vocab_size = model.config.vocab_size;
    let prefix_len = job
        .eval_prefix_len
        .min(job.token_ids.len().saturating_sub(2));
    if prefix_len > 0 {
        let _ = model.prefill_chunked(
            &job.token_ids[..prefix_len],
            chunk_size.max(64),
            kv_cache,
            ledger,
            None,
        )?;
    }

    let eval_start = prefix_len;
    let total_steps = job.token_ids.len() - 1 - eval_start;
    let mut nll_sum = 0.0_f64;
    let mut pos = eval_start;
    while pos < job.token_ids.len() - 1 {
        let end = (pos + chunk_size).min(job.token_ids.len() - 1);
        let chunk_ids = &job.token_ids[pos..end];
        let logits_t = model.forward_tokens_with_cache(chunk_ids, kv_cache, false, ledger, None)?;
        let logits = logits_t.to_vec_f32()?;
        for (offset, step) in (pos..end).enumerate() {
            let row = &logits[offset * vocab_size..(offset + 1) * vocab_size];
            let target = usize::try_from(job.token_ids[step + 1]).unwrap_or(0);
            let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = f64::from(max_l)
                + row
                    .iter()
                    .map(|&z| f64::from(z - max_l).exp())
                    .sum::<f64>()
                    .ln();
            let log_p = f64::from(row[target]) - lse;
            nll_sum -= log_p;
        }
        pos = end;
    }

    let stats = kv_cache.stats();
    if let Some(expected) = job.expected_kv_bytes_per_token
        && (stats.kv_bytes_per_logical_token - (expected as f64)).abs() > 1e-6
    {
        return Err(MnemosyneError::InvalidParameter {
            name: "expected_kv_bytes_per_token",
            reason: format!(
                "job '{}' byte mismatch: got {} != expected {}",
                job.job_id, stats.kv_bytes_per_logical_token, expected
            ),
        });
    }
    let mean_nll = nll_sum / (total_steps as f64);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(serde_json::json!({
        "job_id": job.job_id,
        "mode": "ppl",
        "kv_dtype": job.kv_dtype,
        "kv_profile": job.kv_profile,
        "tokens": job.token_ids.len(),
        "eval_prefix_len": prefix_len,
        "eval_steps": total_steps,
        "chunk_size": chunk_size,
        "nll_sum": nll_sum,
        "mean_nll": mean_nll,
        "perplexity": mean_nll.exp(),
        "elapsed_ms": elapsed_ms,
        "kv_stats": {
            "mode": stats.mode.as_str(),
            "precision": stats.precision.as_str(),
            "logical_tokens": stats.logical_tokens,
            "payload_bytes": stats.payload_bytes,
            "metadata_bytes": stats.metadata_bytes,
            "residual_bytes": stats.residual_bytes,
            "kv_bytes_per_logical_token": stats.kv_bytes_per_logical_token,
        }
    }))
}

#[allow(clippy::cast_precision_loss)]
fn run_generate_job(
    model: &TransformerModel,
    tokenizer: &TextTokenizer,
    job: &BatchJob,
    kv_cache: &mut ManagedKvCache,
    chunk_size: usize,
    ledger: &Arc<MemoryLedger>,
) -> Result<serde_json::Value> {
    let t0 = Instant::now();
    let gen_cfg = GenerationConfig {
        max_new_tokens: job.max_tokens,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 42,
        stop_tokens: Vec::new(),
        prefill_threads: None,
        decode_threads: None,
        enable_profile: false,
    };
    let (generated_ids, metrics) = generate_tokens_with_cache(
        model,
        tokenizer,
        kv_cache,
        &job.token_ids,
        Some(chunk_size.max(64)),
        &gen_cfg,
        ledger,
        |_| {},
    )?;
    let stats = kv_cache.stats();
    if let Some(expected) = job.expected_kv_bytes_per_token
        && (stats.kv_bytes_per_logical_token - (expected as f64)).abs() > 1e-6
    {
        return Err(MnemosyneError::InvalidParameter {
            name: "expected_kv_bytes_per_token",
            reason: format!(
                "job '{}' byte mismatch: got {} != expected {}",
                job.job_id, stats.kv_bytes_per_logical_token, expected
            ),
        });
    }
    let generated_text = tokenizer.decode(&generated_ids, true)?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(serde_json::json!({
        "job_id": job.job_id,
        "mode": "generate",
        "kv_dtype": job.kv_dtype,
        "kv_profile": job.kv_profile,
        "prompt_tokens": job.token_ids.len(),
        "generated_tokens": generated_ids.len(),
        "generated_ids": generated_ids,
        "generated_text": generated_text,
        "ttft_ms": metrics.ttft_ms,
        "prefill_tok_per_sec": metrics.prefill_tok_per_sec,
        "decode_tok_per_sec": metrics.decode_tok_per_sec,
        "elapsed_ms": elapsed_ms,
        "kv_stats": {
            "mode": stats.mode.as_str(),
            "precision": stats.precision.as_str(),
            "logical_tokens": stats.logical_tokens,
            "payload_bytes": stats.payload_bytes,
            "metadata_bytes": stats.metadata_bytes,
            "residual_bytes": stats.residual_bytes,
            "kv_bytes_per_logical_token": stats.kv_bytes_per_logical_token,
        }
    }))
}

#[allow(clippy::cast_precision_loss)]
fn run_kv_stats_job(
    model: &TransformerModel,
    job: &BatchJob,
    kv_cache: &mut ManagedKvCache,
    chunk_size: usize,
    ledger: &Arc<MemoryLedger>,
) -> Result<serde_json::Value> {
    if job.token_ids.len() < 2 {
        return Err(MnemosyneError::InvalidParameter {
            name: "token_ids",
            reason: "kv_stats job requires >= 2 tokens".to_string(),
        });
    }
    if job.record_query_stats {
        kv_cache.set_record_query_stats(true);
    }
    let t_prefill = Instant::now();
    let _ = model.prefill_chunked(&job.token_ids, chunk_size.max(64), kv_cache, ledger, None)?;
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let t_score = Instant::now();
    let layers = if job.full_stats {
        kv_cache.layer_kv_ranges()
    } else {
        kv_cache.layer_kv_scales_only()
    };
    let score_ms = t_score.elapsed().as_secs_f64() * 1000.0;
    let stats = kv_cache.stats();
    if let Some(expected) = job.expected_kv_bytes_per_token
        && (stats.kv_bytes_per_logical_token - (expected as f64)).abs() > 1e-6
    {
        return Err(MnemosyneError::InvalidParameter {
            name: "expected_kv_bytes_per_token",
            reason: format!(
                "job '{}' byte mismatch: got {} != expected {}",
                job.job_id, stats.kv_bytes_per_logical_token, expected
            ),
        });
    }
    Ok(serde_json::json!({
        "job_id": job.job_id,
        "mode": "kv_stats",
        "kv_dtype": job.kv_dtype,
        "kv_profile": job.kv_profile,
        "prompt_tokens": job.token_ids.len(),
        "record_query_stats": job.record_query_stats,
        "full_stats": job.full_stats,
        "prefill_ms": prefill_ms,
        "score_ms": score_ms,
        "elapsed_ms": prefill_ms + score_ms,
        "layers": layers,
        "kv_stats": {
            "mode": stats.mode.as_str(),
            "precision": stats.precision.as_str(),
            "logical_tokens": stats.logical_tokens,
            "payload_bytes": stats.payload_bytes,
            "metadata_bytes": stats.metadata_bytes,
            "residual_bytes": stats.residual_bytes,
            "kv_bytes_per_logical_token": stats.kv_bytes_per_logical_token,
        }
    }))
}

#[allow(clippy::too_many_lines)]
fn run_batch(cli: &BatchCli) -> Result<()> {
    set_execution_config(ExecutionConfig {
        tier: None,
        num_threads: cli.threads,
    });
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));

    let (loaded, tokenizer) = if cli.model.is_file() {
        let bundle = load_gguf_llama_or_qwen2(&cli.model, &ledger)?;
        let tok = match (bundle.tokenizer, &cli.tokenizer_dir) {
            (Some(t), None) => t,
            (_, Some(dir)) => TextTokenizer::from_model_dir(dir)?,
            (None, None) => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "tokenizer",
                    reason: "GGUF missing embedded tokenizer; pass --tokenizer-dir".to_string(),
                });
            }
        };
        (bundle.loaded, tok)
    } else {
        let loaded =
            load_hf_llama_or_qwen2_with_precision(&cli.model, WeightLoadPrecision::Auto, &ledger)?;
        let tok_dir = cli.tokenizer_dir.as_deref().unwrap_or(&cli.model);
        let tok = TextTokenizer::from_model_dir(tok_dir)?;
        (loaded, tok)
    };
    let model_load_ms = loaded.stats.elapsed.as_secs_f64() * 1000.0;
    let weights_dtype = loaded.model.embed_tokens.weight.dtype_label().to_string();

    if let Some(parent) = cli.output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| MnemosyneError::InvalidParameter {
            name: "output",
            reason: format!("failed to create output dir: {e}"),
        })?;
    }
    let out_file = OpenOptions::new()
        .create(true)
        .write(true)
        .append(cli.append)
        .truncate(!cli.append)
        .open(&cli.output_path)
        .map_err(|e| MnemosyneError::InvalidParameter {
            name: "output",
            reason: format!("failed to open {}: {e}", cli.output_path.display()),
        })?;
    let mut writer = BufWriter::new(out_file);

    let in_file =
        std::fs::File::open(&cli.jobs_path).map_err(|e| MnemosyneError::InvalidParameter {
            name: "jobs",
            reason: format!("failed to open {}: {e}", cli.jobs_path.display()),
        })?;
    let reader = BufReader::new(in_file);

    // The maps of the last job that used some; consecutive jobs usually share them.
    let mut conditioner: Option<(PathBuf, Arc<KvConditioner>)> = None;
    let mut completed = 0_usize;
    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| MnemosyneError::InvalidParameter {
            name: "jobs",
            reason: format!("failed reading line {}: {e}", line_no + 1),
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let job: BatchJob =
            serde_json::from_str(trimmed).map_err(|e| MnemosyneError::InvalidParameter {
                name: "jobs",
                reason: format!("invalid JSON on line {}: {e}", line_no + 1),
            })?;

        let precision = KvPrecision::parse(&job.kv_dtype)?;
        let schedule = KvPrecisionSchedule::parse(&job.kv_profile)?;
        let max_seq = job
            .max_context
            .max(job.token_ids.len() + job.max_tokens + 16);
        let mut kv_cache = ManagedKvCache::new(
            &loaded.model.config,
            KvCacheConfig {
                mode: KvMode::Quantized,
                precision,
                precision_schedule: schedule,
                attention_mode: AttentionMode::TiledOnlineSoftmax,
                max_seq_len: max_seq,
                page_block_size: 16,
                kivi_residual_len: 32,
                snapkv: None,
            },
            &ledger,
        )?;

        if let Some(path) = &job.kv_conditioner {
            if conditioner.as_ref().is_none_or(|(p, _)| p != path) {
                conditioner = Some((path.clone(), Arc::new(KvConditioner::load(path, &ledger)?)));
            }
            if let Some((_, maps)) = &conditioner {
                kv_cache.set_conditioner(maps)?;
            }
        }

        let chunk = job.chunk_size.unwrap_or(cli.default_chunk_size).max(1);
        let mut rec = match job.mode.as_str() {
            "ppl" => run_ppl_job(&loaded.model, &job, &mut kv_cache, chunk, &ledger)?,
            "generate" => run_generate_job(
                &loaded.model,
                &tokenizer,
                &job,
                &mut kv_cache,
                chunk,
                &ledger,
            )?,
            "kv_stats" => run_kv_stats_job(&loaded.model, &job, &mut kv_cache, chunk, &ledger)?,
            other => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "mode",
                    reason: format!(
                        "unknown job mode '{other}' (expected ppl, generate, kv_stats)"
                    ),
                });
            }
        };
        if let Some(obj) = rec.as_object_mut() {
            if let Some(path) = &job.kv_conditioner {
                obj.insert("kv_conditioner".to_string(), serde_json::json!(path));
                let bytes = conditioner.as_ref().map(|(_, c)| c.reserved_bytes());
                obj.insert("kv_conditioner_bytes".to_string(), serde_json::json!(bytes));
            }
            obj.insert(
                "model_load_ms".to_string(),
                serde_json::json!(model_load_ms),
            );
            obj.insert(
                "weights_dtype".to_string(),
                serde_json::json!(weights_dtype),
            );
        }
        let serialized =
            serde_json::to_string(&rec).map_err(|e| MnemosyneError::InvalidParameter {
                name: "output",
                reason: format!("failed to serialize output: {e}"),
            })?;
        writeln!(writer, "{serialized}").map_err(|e| MnemosyneError::InvalidParameter {
            name: "output",
            reason: format!("failed to write output: {e}"),
        })?;
        writer
            .flush()
            .map_err(|e| MnemosyneError::InvalidParameter {
                name: "output",
                reason: format!("failed to flush output: {e}"),
            })?;
        completed += 1;
        if completed % 25 == 0 {
            eprintln!("[mnemosyne-batch-eval] completed {completed} jobs...");
        }
    }
    eprintln!(
        "[mnemosyne-batch-eval] done: {completed} jobs (model_load_ms={model_load_ms:.1}, weights={weights_dtype})"
    );
    Ok(())
}

fn main() -> ExitCode {
    match parse_cli(std::env::args().skip(1)).and_then(|cli| run_batch(&cli)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("FAIL: {err}");
            ExitCode::FAILURE
        }
    }
}
