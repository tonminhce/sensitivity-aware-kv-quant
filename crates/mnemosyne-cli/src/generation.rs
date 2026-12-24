//! `run`: text generation and its telemetry.

use std::io::Write;

use mnemosyne_core::Result;
use mnemosyne_cpu::{CpuBackendInfo, active_kernel_tier};
use mnemosyne_engine::{
    AdaptiveControllerConfig, AdaptiveMemoryController, AdaptiveRunReport, AdaptiveSession,
};
use mnemosyne_metal::MetalCapabilities;
use mnemosyne_models::generate::{
    GenerationConfig, GenerationMetrics, generate_tokens, generate_tokens_with_cache,
};
use mnemosyne_nn::{ForwardProfile, KernelCapabilityMetadata, KvRuntimeStats, QualityConstraints};

use crate::args::RunCliOptions;
use crate::mib;
use crate::run::{RunContext, kv_stats_json};

/// Result of one generation run.
struct Generated {
    ids: Vec<i32>,
    metrics: GenerationMetrics,
    kv_stats: Option<KvRuntimeStats>,
    adaptive: Option<AdaptiveRunReport>,
}

/// Generates text for the prompt, streams it and prints the telemetry.
pub(crate) fn run(ctx: &RunContext<'_>) -> Result<()> {
    if !ctx.opts.json_output {
        print_header(ctx);
    }
    let generated = generate(ctx)?;
    if ctx.opts.json_output {
        print_json(ctx, &generated)
    } else {
        print_text(&generated);
        Ok(())
    }
}

fn generate(ctx: &RunContext<'_>) -> Result<Generated> {
    let opts = ctx.opts;
    let gen_cfg = GenerationConfig {
        max_new_tokens: opts.max_tokens,
        temperature: opts.temperature,
        top_k: opts.top_k,
        top_p: opts.top_p,
        seed: opts.seed,
        stop_tokens: Vec::new(),
        prefill_threads: opts.prefill_threads,
        decode_threads: opts.decode_threads,
        enable_profile: opts.enable_profile,
    };
    let on_text = |piece: &str| {
        if !opts.json_output {
            print!("{piece}");
            let _ = std::io::stdout().flush();
        }
    };
    let model = &ctx.loaded.model;

    if opts.adaptive {
        let mut controller = adaptive_controller(opts);
        let (ids, metrics, report) = AdaptiveSession::run_generation(
            model,
            ctx.tokenizer,
            ctx.prompt_ids,
            &gen_cfg,
            &mut controller,
            &kernel_capabilities(),
            ctx.ledger,
            on_text,
        )?;
        return Ok(Generated {
            ids,
            metrics,
            kv_stats: None,
            adaptive: Some(report),
        });
    }

    let (ids, metrics, kv_stats) = if ctx.uses_managed_kv() {
        let mut kv = ctx.managed_kv()?;
        let (ids, metrics) = generate_tokens_with_cache(
            model,
            ctx.tokenizer,
            &mut kv,
            ctx.prompt_ids,
            opts.prefill_chunk,
            &gen_cfg,
            ctx.ledger,
            on_text,
        )?;
        (ids, metrics, Some(kv.stats()))
    } else {
        let (ids, metrics) = generate_tokens(
            model,
            ctx.tokenizer,
            &mut ctx.contiguous_kv()?,
            ctx.prompt_ids,
            &gen_cfg,
            ctx.ledger,
            on_text,
        )?;
        (ids, metrics, None)
    };
    Ok(Generated {
        ids,
        metrics,
        kv_stats,
        adaptive: None,
    })
}

#[allow(clippy::cast_precision_loss)]
fn adaptive_controller(opts: &RunCliOptions) -> AdaptiveMemoryController {
    let mut cfg = AdaptiveControllerConfig {
        allow_extreme_quant: opts.allow_extreme_quant,
        pressure_metric: opts.adaptive_pressure_metric,
        ladder_ordering: opts.ladder_ordering,
        quality_calibration: opts.quality_calibration.clone(),
        ..AdaptiveControllerConfig::default()
    };
    if let Some(chunk) = opts.prefill_chunk {
        cfg.max_prefill_chunk = chunk.max(1);
        cfg.min_prefill_chunk = cfg.min_prefill_chunk.min(chunk.max(1));
    }
    if let Some(pct) = opts.adaptive_soft_pct {
        cfg.soft_watermark = (pct.clamp(10, 99) as f64) / 100.0;
    }
    if let Some(pct) = opts.adaptive_high_pct {
        cfg.high_watermark = (pct.clamp(15, 99) as f64) / 100.0;
    }
    AdaptiveMemoryController::new(
        cfg,
        QualityConstraints {
            allow_lossy_kv: opts.allow_lossy_kv,
            allow_eviction: opts.allow_eviction,
            max_relative_ppl_delta: opts.max_relative_ppl_delta,
            require_retrieval_safe: opts.require_retrieval_safe,
        },
    )
}

fn kernel_capabilities() -> KernelCapabilityMetadata {
    let cpu = CpuBackendInfo::probe();
    KernelCapabilityMetadata {
        cpu_tier: cpu.active_kernel_tier(),
        logical_cores: cpu.features.logical_cores,
        metal_available: MetalCapabilities::probe().available,
        supports_tiled_attention: true,
        supports_quantized_kv: true,
    }
}

fn print_header(ctx: &RunContext<'_>) {
    let (opts, loaded) = (ctx.opts, ctx.loaded);
    let cfg = &loaded.model.config;
    println!(
        "Loaded {} ({} layers, hidden={}, vocab={}, weights_dtype={}, tier={}, threads={:?}) in {:.2} ms ({:.2} MiB weights)",
        opts.model_dir.display(),
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.vocab_size,
        loaded.model.embed_tokens.weight.dtype_label(),
        active_kernel_tier(),
        opts.threads,
        loaded.stats.elapsed.as_secs_f64() * 1000.0,
        mib(loaded.stats.weights_bytes),
    );
    print!("{}", opts.prompt);
    let _ = std::io::stdout().flush();
}

fn profile_json(p: &ForwardProfile) -> serde_json::Value {
    serde_json::json!({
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
}

fn print_json(ctx: &RunContext<'_>, generated: &Generated) -> Result<()> {
    let (opts, metrics) = (ctx.opts, &generated.metrics);
    let kv_stats = generated.kv_stats.as_ref().map(|s| {
        let mut json = kv_stats_json(s);
        json["attention_mode"] = s.attention_mode.as_str().into();
        json
    });
    let adaptive = generated
        .adaptive
        .as_ref()
        .and_then(|report| serde_json::to_value(report).ok());
    println!(
        "{}",
        serde_json::json!({
            "model_dir": opts.model_dir.display().to_string(),
            "weights_dtype": ctx.loaded.model.embed_tokens.weight.dtype_label(),
            "tier": active_kernel_tier().to_string(),
            "threads": opts.threads,
            "prefill_threads": opts.prefill_threads,
            "decode_threads": opts.decode_threads,
            "load_ms": ctx.loaded.stats.elapsed.as_secs_f64() * 1000.0,
            "prompt_tokens": metrics.prompt_tokens,
            "generated_tokens": metrics.generated_tokens,
            "ttft_ms": metrics.ttft_ms,
            "prefill_tok_per_sec": metrics.prefill_tok_per_sec,
            "decode_ms": metrics.decode_ms,
            "tpot_ms": metrics.tpot_ms,
            "decode_tok_per_sec": metrics.decode_tok_per_sec,
            "weights_bytes": metrics.weights_bytes,
            "kv_cache_bytes": metrics.kv_cache_bytes,
            "peak_tracked_bytes": metrics.peak_tracked_bytes,
            "kv_stats": kv_stats,
            "prefill_profile": metrics.prefill_profile.as_ref().map(profile_json),
            "decode_profile": metrics.decode_profile.as_ref().map(profile_json),
            "adaptive": adaptive,
            "generated_text": ctx.tokenizer.decode(&generated.ids, true)?,
        })
    );
    Ok(())
}

fn print_text(generated: &Generated) {
    let metrics = &generated.metrics;
    println!();
    println!(
        "\n--- telemetry ---\n\
         prompt_tokens={} | generated_tokens={} | TTFT={:.2} ms | prefill={:.2} tok/s\n\
         decode={:.2} ms | TPOT={:.2} ms/tok | decode_speed={:.2} tok/s\n\
         ledger weights={:.2} MiB | kv_cache={:.2} MiB | peak_tracked={:.2} MiB",
        metrics.prompt_tokens,
        metrics.generated_tokens,
        metrics.ttft_ms,
        metrics.prefill_tok_per_sec,
        metrics.decode_ms,
        metrics.tpot_ms,
        metrics.decode_tok_per_sec,
        mib(metrics.weights_bytes),
        mib(metrics.kv_cache_bytes),
        mib(metrics.peak_tracked_bytes),
    );
    if let Some(report) = &generated.adaptive {
        println!(
            "adaptive: {} ({}) -> {} | events={} | compliant={}",
            report.initial_kv_precision,
            report.initial_schedule,
            report.final_kv_precision,
            report.events.len(),
            report.budget_compliant,
        );
    }
}
