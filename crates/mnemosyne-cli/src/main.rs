//! Command-line entrypoint for Project Mnemosyne (Phase 5 real-model inference & diagnostics).

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use mnemosyne_core::{
    DType, Device, Layout, MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError, Result,
    Tensor,
};
use mnemosyne_cpu::{
    CpuBackendInfo, ExecutionConfig, KernelTier, RopeConfig, RopePositions, active_kernel_tier,
    add, dispatch::detect_best_tier, matmul, matvec, rmsnorm, set_execution_config, softmax,
};
use mnemosyne_engine::{
    AdaptiveControllerConfig, AdaptiveMemoryController, AdaptiveRunReport, AdaptiveSession,
    LadderOrdering, PressureMetric,
};
use mnemosyne_metal::MetalCapabilities;
use mnemosyne_models::{
    chat_template::{ChatMessage, ChatTemplate},
    generate::{GenerationConfig, generate_tokens, generate_tokens_with_cache},
    gguf::{GgufArchive, load_gguf_llama_or_qwen2},
    hf_loader::{load_hf_llama_or_qwen2_with_precision, parse_hf_config},
    safetensors::{SafetensorsArchive, WeightLoadPrecision},
    tokenizer::TextTokenizer,
};
use mnemosyne_nn::QualityCalibration;
use mnemosyne_nn::{
    AttentionMode, DecoderLayer, Embedding, ForwardProfile, GroupedQueryAttention,
    KernelCapabilityMetadata, KvCache, KvCacheConfig, KvMode, KvPrecision, KvPrecisionSchedule,
    KvSelectionStatistic, LayerKvRange, Linear, ManagedKvCache, ModelArchitecture,
    QualityConstraints, RmsNorm, SnapKvConfig, SwiGluMlp, TransformerConfig, TransformerModel,
    schedule_from_statistic, selected_layers,
};
use serde::Deserialize;

/// Options for the runtime-derived per-layer KV schedule.
///
/// The schedule is derived from the measured **Key dynamic range** of each
/// layer, which is available after one forward pass and needs no labels and no
/// model evaluation. The layers with the widest dynamic range are the ones that
/// are most sensitive to KV quantization, so they are the ones that receive the
/// protected precision.
/// Reuses tensor buffers between layers instead of returning them to the system.
#[global_allocator]
static ALLOCATOR: mnemosyne_cpu::RecyclingAllocator = mnemosyne_cpu::RecyclingAllocator::new();

#[derive(Debug, Clone, Copy)]
struct AutoLayerOptions {
    /// Precision given to the protected layers. Taken from `--kv-auto-protected`
    /// if explicitly passed, otherwise from `--kv-dtype` (default `Int8`).
    protected: KvPrecision,
    /// Tracks whether `--kv-auto-protected` was explicitly supplied.
    protected_explicit: bool,
    /// Precision given to every other layer.
    base: KvPrecision,
    /// Fraction of layers that receive the protected precision.
    fraction: f64,
    /// Which per-layer statistic decides which layers are protected.
    statistic: KvSelectionStatistic,
    /// How many prompt tokens the calibration pass consumes.
    calib_tokens: usize,
    /// Force full K/V dequantization statistics even when `Scale` or `ScaleSq`
    /// is selected (for diagnostics / benchmarking the fast path).
    full_stats: bool,
}

impl Default for AutoLayerOptions {
    fn default() -> Self {
        Self {
            protected: KvPrecision::Int8,
            protected_explicit: false,
            base: KvPrecision::Int4,
            fraction: 0.5,
            statistic: KvSelectionStatistic::Scale,
            calib_tokens: 128,
            full_stats: false,
        }
    }
}

fn print_help() {
    println!(
        "Project Mnemosyne v{}\n\
         Memory-aware, research-grade LLM inference runtime\n\n\
         USAGE:\n\
         \tmnemosyne <COMMAND> [OPTIONS]\n\n\
         COMMANDS:\n\
         \tinspect-model  Inspect config.json, safetensors dtypes/shapes, and memory estimates\n\
         \trun            Load a Hugging Face safetensors model and generate text\n\
         \tkv-stats       Report the per-layer KV dynamic range of a model\n\n\
         \tinfo           Inspect host CPU, SIMD capabilities, and backend status\n\
         \tself-check     Run core layout, storage, view, scalar kernel, and ledger invariants\n\
         \tverify-tiny    Verify synthetic Llama Transformer prefill + KV-cache decode invariants\n\
         \thelp           Show this help message\n\
         \tversion        Show version information",
        env!("CARGO_PKG_VERSION")
    );
}

fn run_info() {
    let cpu = CpuBackendInfo::probe();
    let metal = Device::Metal { index: 0 };
    let metal_caps = MetalCapabilities::probe();
    let simd = cpu.features.enabled_feature_names();

    println!("Project Mnemosyne v{}", env!("CARGO_PKG_VERSION"));
    println!(
        "Phase:              Phase 12 (Adaptive Memory Budgeting, Mixed-Precision KV & Quantized Engine)"
    );
    println!(
        "Host OS / Arch:     {} / {}",
        cpu.features.os, cpu.features.arch
    );
    println!("Logical Cores:      {}", cpu.features.logical_cores);
    println!(
        "CPU Device:         {} (available: {})",
        cpu.device,
        cpu.device.is_available_on_host()
    );
    println!(
        "Metal Device:       {} (available: {}, device: {}, kernels: {}, status: {})",
        metal,
        metal_caps.available,
        metal_caps.device_name,
        metal_caps.kernel_count,
        metal_caps.verification_status
    );
    println!("Active Kernel Tier: {}", cpu.active_kernel_tier());
    println!("Target SIMD Tier:   {}", cpu.recommended_kernel_tier());
    println!(
        "Detected SIMD:      {}",
        if simd.is_empty() {
            "none".to_string()
        } else {
            simd.join(", ")
        }
    );
}

fn check_layout_invariants() -> Result<()> {
    if DType::F32.size_bytes() != 4 || DType::F16.size_bytes() != 2 || DType::BF16.size_bytes() != 2
    {
        return Err(MnemosyneError::InvalidShape {
            reason: "unexpected DType byte width".to_string(),
        });
    }

    let kv = Layout::contiguous(DType::BF16, [2, 8, 16, 64])?;
    let kv_t = kv.transpose(1, 2)?;
    if !kv.is_contiguous() || kv_t.is_contiguous() {
        return Err(MnemosyneError::InvalidShape {
            reason: "unexpected contiguity state for KV layout".to_string(),
        });
    }
    let off_a = kv.byte_offset(&[1, 3, 5, 7])?;
    let off_b = kv_t.byte_offset(&[1, 5, 3, 7])?;
    if off_a != off_b {
        return Err(MnemosyneError::InvalidShape {
            reason: format!("transpose byte offset mismatch: {off_a} != {off_b}"),
        });
    }
    Ok(())
}

fn check_scalar_ops_invariants(ledger: &std::sync::Arc<MemoryLedger>) -> Result<()> {
    let data: Vec<f32> = (0..12_u16).map(f32::from).collect();
    let base = Tensor::from_vec(data, [3, 4], MemoryCategory::Activations, ledger)?;
    let sliced = base.narrow(0, 1, 2)?.transpose(0, 1)?;
    if !base.shares_storage_with(&sliced) || sliced.storage_offset() != 4 {
        return Err(MnemosyneError::InvalidShape {
            reason: "zero-copy narrow+transpose sharing/offset invariant failed".to_string(),
        });
    }
    let dense = sliced.contiguous()?;
    if dense.shares_storage_with(&base)
        || dense.as_contiguous_f32_slice()? != [4.0, 8.0, 5.0, 9.0, 6.0, 10.0, 7.0, 11.0]
    {
        return Err(MnemosyneError::InvalidShape {
            reason: "non-contiguous materialization mismatch".to_string(),
        });
    }

    let bias = Tensor::from_vec(vec![1.0, -1.0], [1, 2], MemoryCategory::Activations, ledger)?;
    let shifted = add(&dense, &bias, MemoryCategory::Activations, ledger)?;
    let normed = rmsnorm(&shifted, None, 1e-6, MemoryCategory::Activations, ledger)?;
    let probs = softmax(&normed, 1, MemoryCategory::Activations, ledger)?;
    let row0_sum: f32 = probs.as_contiguous_f32_slice()?[..2].iter().sum();
    if (row0_sum - 1.0).abs() > 1e-5 {
        return Err(MnemosyneError::InvalidShape {
            reason: format!("softmax row sum mismatch: {row0_sum}"),
        });
    }

    let x = Tensor::from_vec(
        vec![1.0, 2.0, 3.0, 4.0],
        [4],
        MemoryCategory::Activations,
        ledger,
    )?;
    let mv = matvec(&base, &x, MemoryCategory::Activations, ledger)?;
    let mm = matmul(&base, &x.view([4, 1])?, MemoryCategory::Activations, ledger)?;
    if mv.as_contiguous_f32_slice()? != mm.as_contiguous_f32_slice()? {
        return Err(MnemosyneError::InvalidShape {
            reason: "matvec vs matmul mismatch".to_string(),
        });
    }

    let q = Tensor::from_vec(
        vec![1.0, 0.5, -0.5, 2.0],
        [1, 1, 1, 4],
        MemoryCategory::Activations,
        ledger,
    )?;
    let q_rot = mnemosyne_cpu::rope(
        &q,
        RopePositions::Offset(3),
        RopeConfig::split_half(4, 10_000.0),
        MemoryCategory::Activations,
        ledger,
    )?;
    let norm_in: f32 = q.to_vec_f32()?.iter().map(|v| v * v).sum();
    let norm_out: f32 = q_rot.to_vec_f32()?.iter().map(|v| v * v).sum();
    if (norm_in - norm_out).abs() > 1e-5 {
        return Err(MnemosyneError::InvalidShape {
            reason: format!("RoPE norm mismatch: {norm_in} != {norm_out}"),
        });
    }
    Ok(())
}

fn run_self_check() -> Result<()> {
    check_layout_invariants()?;

    let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));
    check_scalar_ops_invariants(&ledger)?;

    let snap = ledger.snapshot()?;
    if snap.total_bytes != 0 || snap.peak_bytes == 0 {
        return Err(MnemosyneError::InvalidShape {
            reason: format!(
                "unexpected RAII ledger snapshot after drop: total={}, peak={}",
                snap.total_bytes, snap.peak_bytes
            ),
        });
    }

    println!(
        "PASS: mnemosyne self-check verified DType, 4D Layout, Tensor views, \
         Phase 2A scalar ops (add, rmsnorm, softmax, matvec/matmul, rope), \
         and RAII MemoryLedger cleanup (peak={} B, after_drop={} B / limit={} B).",
        snap.peak_bytes, snap.total_bytes, snap.hard_limit_bytes
    );
    Ok(())
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_verify_tiny() -> Result<()> {
    let ledger = std::sync::Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let cfg = TransformerConfig {
        architecture: ModelArchitecture::Llama,
        vocab_size: 32,
        hidden_size: 32,
        intermediate_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        rms_norm_eps: 1e-5,
        rope_theta: 100_000.0,
        max_position_embeddings: 32,
        tie_word_embeddings: true,
        attention_bias: false,
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
        rotary_dim: 8,
        qk_norm: false,
        no_rope_layers: Vec::new(),
        rope_attention_scaling: 1.0,
    };

    let make_w = |rows: usize, cols: usize, salt: usize| -> Result<Tensor> {
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| ((((i * 19 + salt) % 89) as f32) - 44.0) * 0.005)
            .collect();
        Tensor::from_vec(vals, [rows, cols], MemoryCategory::Weights, &ledger)
    };

    let embed_w = make_w(cfg.vocab_size, cfg.hidden_size, 3)?;
    let embed_tokens = Embedding::new(embed_w.clone())?;
    let lm_head = Linear::new(embed_w, None)?;
    let norm = RmsNorm::new(
        Tensor::full([cfg.hidden_size], 1.0, MemoryCategory::Weights, &ledger)?,
        cfg.rms_norm_eps,
    )?;

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l_idx in 0..cfg.num_hidden_layers {
        let s = (l_idx + 1) * 11;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        layers.push(DecoderLayer {
            input_layernorm: RmsNorm::new(
                Tensor::full([cfg.hidden_size], 1.0, MemoryCategory::Weights, &ledger)?,
                cfg.rms_norm_eps,
            )?,
            self_attn: GroupedQueryAttention {
                q_proj: Linear::new(make_w(q_dim, cfg.hidden_size, s + 1)?, None)?,
                k_proj: Linear::new(make_w(kv_dim, cfg.hidden_size, s + 2)?, None)?,
                v_proj: Linear::new(make_w(kv_dim, cfg.hidden_size, s + 3)?, None)?,
                o_proj: Linear::new(make_w(cfg.hidden_size, q_dim, s + 4)?, None)?,
                n_heads: cfg.num_attention_heads,
                n_kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                rope_config: RopeConfig::split_half(cfg.head_dim, cfg.rope_theta),
                q_norm: None,
                k_norm: None,
                apply_rope: true,
            },
            post_attention_layernorm: RmsNorm::new(
                Tensor::full([cfg.hidden_size], 1.0, MemoryCategory::Weights, &ledger)?,
                cfg.rms_norm_eps,
            )?,
            mlp: SwiGluMlp {
                gate_proj: Linear::new(
                    make_w(cfg.intermediate_size, cfg.hidden_size, s + 5)?,
                    None,
                )?,
                up_proj: Linear::new(make_w(cfg.intermediate_size, cfg.hidden_size, s + 6)?, None)?,
                down_proj: Linear::new(
                    make_w(cfg.hidden_size, cfg.intermediate_size, s + 7)?,
                    None,
                )?,
            },
        });
    }

    let model = TransformerModel::new(cfg.clone(), embed_tokens, layers, norm, lm_head)?;
    let mut kv = KvCache::new(&cfg, 16, &ledger)?;
    let prompt = [1_i32, 7, 13, 4];
    let p_logits = model.forward_next_token_logits(&prompt, &mut kv, &ledger)?;
    let next1 = p_logits
        .to_vec_f32()?
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0_i32, |(idx, _)| i32::try_from(idx).unwrap_or(0));
    let d1_logits = model
        .forward_next_token_logits(&[next1], &mut kv, &ledger)?
        .to_vec_f32()?;

    let mut fresh_kv = KvCache::new(&cfg, 16, &ledger)?;
    let full_logits = model
        .forward_next_token_logits(&[1, 7, 13, 4, next1], &mut fresh_kv, &ledger)?
        .to_vec_f32()?;

    let mut max_diff = 0.0_f32;
    for (a, b) in d1_logits.iter().zip(&full_logits) {
        max_diff = max_diff.max((a - b).abs());
    }
    if max_diff >= 1e-4 {
        return Err(MnemosyneError::InvalidShape {
            reason: format!("KV-cache decode diverged from full recompute: max_diff={max_diff}"),
        });
    }
    let peak = ledger.snapshot()?.peak_bytes;
    drop(p_logits);
    drop(kv);
    drop(fresh_kv);
    drop(model);
    let after = ledger.snapshot()?.total_bytes;
    println!(
        "PASS: verify-tiny Llama 2L verified tied embeddings, prefill+KV decode (max_diff={max_diff:e} < 1e-4), and cleanup (peak={peak} B, after_drop={after} B)."
    );
    Ok(())
}

fn next_arg_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    args.next().ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "cli_arg",
        reason: format!("missing value for {flag}"),
    })
}

fn parse_inspect_args(mut args: impl Iterator<Item = String>) -> Result<PathBuf> {
    let mut model_dir: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" | "--model" => {
                let raw = next_arg_value(&mut args, &arg)?;
                model_dir = Some(PathBuf::from(raw));
            }
            "-h" | "--help" => {
                println!("USAGE:\n\tmnemosyne inspect-model --model <FILE_OR_DIR>");
                std::process::exit(0);
            }
            other => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "cli_arg",
                    reason: format!("unknown flag for inspect-model: {other}"),
                });
            }
        }
    }
    model_dir.ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "model_dir",
        reason: "--model <FILE_OR_DIR> (or --model-dir) is required".to_string(),
    })
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_inspect_model(args: impl Iterator<Item = String>) -> Result<()> {
    let target = parse_inspect_args(args)?;
    if target.is_file() {
        let archive = GgufArchive::open(&target)?;
        let cfg = archive.transformer_config()?;
        let payload_bytes: usize = archive.tensors().map(|(_, t)| t.nbytes).sum();
        let kv_512 = cfg.kv_cache_bytes(512)?;
        let kv_2048 = cfg.kv_cache_bytes(2048)?;
        println!("GGUF File:            {}", target.display());
        println!("GGUF Version:         v{}", archive.version());
        println!("GGUF Shards:          {}", archive.shard_count());
        println!("GGUF Alignment:       {} B", archive.alignment());
        println!("Architecture:         {:?}", cfg.architecture);
        println!("Vocab Size:           {}", cfg.vocab_size);
        println!("Hidden Size:          {}", cfg.hidden_size);
        println!("Intermediate Size:    {}", cfg.intermediate_size);
        println!("Layers:               {}", cfg.num_hidden_layers);
        println!(
            "Attention Heads:      {} Q / {} KV (head_dim={}, GQA {}x)",
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.num_attention_heads / cfg.num_key_value_heads
        );
        println!("RMSNorm Eps:          {:e}", cfg.rms_norm_eps);
        println!("RoPE Theta:           {}", cfg.rope_theta);
        println!("Max Position Emb:     {}", cfg.max_position_embeddings);
        println!("Tied Embeddings:      {}", cfg.tie_word_embeddings);
        println!("Attention Bias:       {}", cfg.attention_bias);
        println!("GGUF Tensors:         {}", archive.len());
        println!(
            "GGUF Payload Bytes:   {} B ({:.2} MiB)",
            payload_bytes,
            (payload_bytes as f64) / (1024.0 * 1024.0)
        );
        for (dt, (cnt, bytes)) in archive.dtype_breakdown() {
            println!(
                "  dtype {:<16} {:>4} tensors ({:.2} MiB)",
                dt,
                cnt,
                (bytes as f64) / (1024.0 * 1024.0)
            );
        }
        println!(
            "Embedded Tokenizer:   {} | Embedded Chat Template: {}",
            archive.build_tokenizer().is_ok(),
            archive.build_chat_template().is_ok()
        );
        println!(
            "KV Cache (512 ctx):   {} B ({:.2} MiB)",
            kv_512,
            (kv_512 as f64) / (1024.0 * 1024.0)
        );
        println!(
            "KV Cache (2048 ctx):  {} B ({:.2} MiB)",
            kv_2048,
            (kv_2048 as f64) / (1024.0 * 1024.0)
        );
        return Ok(());
    }

    let cfg = parse_hf_config(&target)?;
    let archive = SafetensorsArchive::open_dir(&target)?;
    let est_params: usize = archive
        .entries()
        .map(|(_, e)| e.shape.iter().product::<usize>())
        .sum();
    let raw_bytes: usize = archive
        .entries()
        .map(|(_, e)| {
            usize::try_from(e.byte_end.saturating_sub(e.byte_start)).unwrap_or(usize::MAX)
        })
        .sum();
    let f32_weights_bytes = est_params.saturating_mul(4);
    let kv_512 = cfg.kv_cache_bytes(512)?;
    let kv_2048 = cfg.kv_cache_bytes(2048)?;

    println!("Model Directory:      {}", target.display());
    println!("Architecture:         {:?}", cfg.architecture);
    println!("Vocab Size:           {}", cfg.vocab_size);
    println!("Hidden Size:          {}", cfg.hidden_size);
    println!("Intermediate Size:    {}", cfg.intermediate_size);
    println!("Layers:               {}", cfg.num_hidden_layers);
    println!(
        "Attention Heads:      {} Q / {} KV (head_dim={}, GQA {}x)",
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.num_attention_heads / cfg.num_key_value_heads
    );
    println!("RMSNorm Eps:          {:e}", cfg.rms_norm_eps);
    println!("RoPE Theta:           {}", cfg.rope_theta);
    println!("Max Position Emb:     {}", cfg.max_position_embeddings);
    println!("Tied Embeddings:      {}", cfg.tie_word_embeddings);
    println!("Attention Bias:       {}", cfg.attention_bias);
    println!("Safetensors Shards:   {}", archive.shard_count());
    println!("Safetensors Tensors:  {}", archive.len());
    println!(
        "Stored Param Count:   {} ({:.2} M)",
        est_params,
        (est_params as f64) / 1e6
    );
    println!(
        "On-Disk Weight Bytes: {} B ({:.2} MiB)",
        raw_bytes,
        (raw_bytes as f64) / (1024.0 * 1024.0)
    );
    println!(
        "In-Memory F32 Weights: {} B ({:.2} MiB)",
        f32_weights_bytes,
        (f32_weights_bytes as f64) / (1024.0 * 1024.0)
    );
    println!(
        "KV Cache (512 ctx):   {} B ({:.2} MiB)",
        kv_512,
        (kv_512 as f64) / (1024.0 * 1024.0)
    );
    println!(
        "KV Cache (2048 ctx):  {} B ({:.2} MiB)",
        kv_2048,
        (kv_2048 as f64) / (1024.0 * 1024.0)
    );
    Ok(())
}

#[allow(clippy::struct_excessive_bools)]
struct RunCliOptions {
    model_dir: PathBuf,
    tokenizer_dir: Option<PathBuf>,
    prompt: String,
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    max_context: usize,
    budget_mb: Option<usize>,
    threads: Option<usize>,
    prefill_threads: Option<usize>,
    decode_threads: Option<usize>,
    tier: Option<KernelTier>,
    add_special_tokens: bool,
    chat_mode: bool,
    system_prompt: Option<String>,
    dtype: Option<WeightLoadPrecision>,
    attention_mode: AttentionMode,
    kv_mode: KvMode,
    kv_precision: KvPrecision,
    kv_profile: KvPrecisionSchedule,
    /// When set, the per-layer schedule is **derived at runtime** from the
    /// measured Key dynamic range instead of being named on the command line.
    auto_layer: Option<AutoLayerOptions>,
    adaptive: bool,
    allow_lossy_kv: bool,
    allow_eviction: bool,
    allow_extreme_quant: bool,
    adaptive_soft_pct: Option<usize>,
    adaptive_high_pct: Option<usize>,
    adaptive_pressure_metric: PressureMetric,
    ladder_ordering: LadderOrdering,
    quality_calibration: Option<QualityCalibration>,
    require_retrieval_safe: bool,
    max_relative_ppl_delta: Option<f64>,
    prefill_chunk: Option<usize>,
    snapkv_budget: Option<usize>,
    snapkv_window: Option<usize>,
    snapkv_sinks: Option<usize>,
    eval_ppl: bool,
    eval_prefix_len: usize,
    dump_logits: Option<PathBuf>,
    dump_logits_positions: usize,
    enable_profile: bool,
    verify_json: Option<PathBuf>,
    json_output: bool,
}

fn parse_tier(raw: &str) -> Result<Option<KernelTier>> {
    match raw {
        "auto" => Ok(None),
        "scalar" => Ok(Some(KernelTier::ScalarReference)),
        "blocked" => Ok(Some(KernelTier::BlockedSafe)),
        "simd" => Ok(Some(detect_best_tier())),
        other => Err(MnemosyneError::InvalidParameter {
            name: "tier",
            reason: format!("expected auto|scalar|blocked|simd, got {other}"),
        }),
    }
}

#[allow(clippy::too_many_lines)]
fn parse_run_args(mut args: impl Iterator<Item = String>) -> Result<RunCliOptions> {
    let mut model_dir: Option<PathBuf> = None;
    let mut tokenizer_dir: Option<PathBuf> = None;
    let mut prompt = String::from("The capital of France is");
    let mut max_tokens = 32_usize;
    let mut temperature = 0.0_f32;
    let mut top_k = 40_usize;
    let mut top_p = 0.95_f32;
    let mut seed = 42_u64;
    let mut max_context = 512_usize;
    let mut budget_mb: Option<usize> = None;
    let mut threads: Option<usize> = None;
    let mut prefill_threads: Option<usize> = None;
    let mut decode_threads: Option<usize> = None;
    let mut tier: Option<KernelTier> = None;
    let mut add_special_tokens = true;
    let mut chat_mode = false;
    let mut system_prompt: Option<String> = None;
    let mut dtype: Option<WeightLoadPrecision> = None;
    let mut attention_mode = AttentionMode::StandardSdpa;
    let mut kv_mode = KvMode::Contiguous;
    let mut kv_precision = KvPrecision::F32;
    let mut kv_profile = KvPrecisionSchedule::Uniform;
    let mut auto_layer: Option<AutoLayerOptions> = None;
    let mut adaptive = false;
    let mut allow_lossy_kv = false;
    let mut allow_eviction = false;
    let mut allow_extreme_quant = false;
    let mut adaptive_soft_pct: Option<usize> = None;
    let mut adaptive_high_pct: Option<usize> = None;
    let mut adaptive_pressure_metric: PressureMetric = PressureMetric::default();
    let mut ladder_ordering: LadderOrdering = LadderOrdering::default();
    let mut quality_calibration: Option<QualityCalibration> = None;
    let mut require_retrieval_safe = false;
    let mut max_relative_ppl_delta: Option<f64> = None;
    let mut prefill_chunk: Option<usize> = None;
    let mut snapkv_budget: Option<usize> = None;
    let mut snapkv_window: Option<usize> = None;
    let mut snapkv_sinks: Option<usize> = None;
    let mut eval_ppl = false;
    let mut eval_prefix_len = 0_usize;
    let mut dump_logits: Option<PathBuf> = None;
    let mut dump_logits_positions = 1_usize;
    let mut enable_profile = false;
    let mut verify_json: Option<PathBuf> = None;
    let mut json_output = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" | "--model" => {
                let raw = next_arg_value(&mut args, &arg)?;
                model_dir = Some(PathBuf::from(raw));
            }
            "--tokenizer-dir" => {
                tokenizer_dir = Some(PathBuf::from(next_arg_value(&mut args, "--tokenizer-dir")?));
            }
            "--prompt" => prompt = next_arg_value(&mut args, "--prompt")?,
            "--max-tokens" => {
                let raw = next_arg_value(&mut args, "--max-tokens")?;
                max_tokens = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "max_tokens",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?;
            }
            "--temperature" => {
                let raw = next_arg_value(&mut args, "--temperature")?;
                temperature = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "temperature",
                    reason: format!("invalid f32 '{raw}': {e}"),
                })?;
            }
            "--top-k" => {
                let raw = next_arg_value(&mut args, "--top-k")?;
                top_k = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "top_k",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?;
            }
            "--top-p" => {
                let raw = next_arg_value(&mut args, "--top-p")?;
                top_p = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "top_p",
                    reason: format!("invalid f32 '{raw}': {e}"),
                })?;
            }
            "--seed" => {
                let raw = next_arg_value(&mut args, "--seed")?;
                seed = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "seed",
                    reason: format!("invalid u64 '{raw}': {e}"),
                })?;
            }
            "--max-context" => {
                let raw = next_arg_value(&mut args, "--max-context")?;
                max_context = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "max_context",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?;
            }
            "--budget-mb" => {
                let raw = next_arg_value(&mut args, "--budget-mb")?;
                budget_mb = Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "budget_mb",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?);
            }
            "--threads" => {
                let raw = next_arg_value(&mut args, "--threads")?;
                threads = Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "threads",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?);
            }
            "--prefill-threads" => {
                let raw = next_arg_value(&mut args, "--prefill-threads")?;
                prefill_threads =
                    Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                        name: "prefill_threads",
                        reason: format!("invalid usize '{raw}': {e}"),
                    })?);
            }
            "--decode-threads" => {
                let raw = next_arg_value(&mut args, "--decode-threads")?;
                decode_threads =
                    Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                        name: "decode_threads",
                        reason: format!("invalid usize '{raw}': {e}"),
                    })?);
            }
            "--tier" => {
                let raw = next_arg_value(&mut args, "--tier")?;
                tier = parse_tier(&raw)?;
            }
            "--no-special-tokens" => add_special_tokens = false,
            "--chat" => chat_mode = true,
            "--system" => system_prompt = Some(next_arg_value(&mut args, "--system")?),
            "--dtype" => {
                let raw = next_arg_value(&mut args, "--dtype")?;
                dtype = Some(WeightLoadPrecision::parse(&raw)?);
            }
            "--attention" => {
                let raw = next_arg_value(&mut args, "--attention")?;
                attention_mode = AttentionMode::parse(&raw)?;
            }
            "--kv-mode" => {
                let raw = next_arg_value(&mut args, "--kv-mode")?;
                kv_mode = KvMode::parse(&raw)?;
            }
            "--kv-dtype" => {
                let raw = next_arg_value(&mut args, "--kv-dtype")?;
                kv_precision = KvPrecision::parse(&raw)?;
            }
            "--kv-profile" => {
                let raw = next_arg_value(&mut args, "--kv-profile")?;
                if raw.eq_ignore_ascii_case("auto") {
                    // The schedule is derived at runtime from the measured Key
                    // dynamic range. Preserve any earlier `--auto-layer-*` flags
                    // instead of overwriting them with defaults.
                    let _ = auto_layer.get_or_insert_with(AutoLayerOptions::default);
                } else {
                    kv_profile = KvPrecisionSchedule::parse(&raw)?;
                }
            }
            "--kv-auto-protected" => {
                let raw = next_arg_value(&mut args, "--kv-auto-protected")?;
                let protected = KvPrecision::parse(&raw)?;
                let entry = auto_layer.get_or_insert_with(AutoLayerOptions::default);
                entry.protected = protected;
                entry.protected_explicit = true;
            }
            "--kv-auto-full-stats" => {
                auto_layer
                    .get_or_insert_with(AutoLayerOptions::default)
                    .full_stats = true;
            }
            "--kv-auto-base" => {
                let raw = next_arg_value(&mut args, "--kv-auto-base")?;
                let base = KvPrecision::parse(&raw)?;
                auto_layer
                    .get_or_insert_with(AutoLayerOptions::default)
                    .base = base;
            }
            "--auto-layer-frac" => {
                let raw = next_arg_value(&mut args, "--auto-layer-frac")?;
                let frac = raw
                    .parse::<f64>()
                    .map_err(|e| MnemosyneError::InvalidParameter {
                        name: "auto-layer-frac",
                        reason: format!("invalid fraction: {e}"),
                    })?;
                auto_layer
                    .get_or_insert_with(AutoLayerOptions::default)
                    .fraction = frac;
            }
            "--kv-auto-statistic" => {
                let raw = next_arg_value(&mut args, "--kv-auto-statistic")?;
                let stat = KvSelectionStatistic::parse(&raw).map_err(|e| {
                    MnemosyneError::InvalidParameter {
                        name: "kv-auto-statistic",
                        reason: e,
                    }
                })?;
                auto_layer
                    .get_or_insert_with(AutoLayerOptions::default)
                    .statistic = stat;
            }
            "--auto-layer-calib-tokens" => {
                let raw = next_arg_value(&mut args, "--auto-layer-calib-tokens")?;
                let n = raw
                    .parse::<usize>()
                    .map_err(|e| MnemosyneError::InvalidParameter {
                        name: "auto-layer-calib-tokens",
                        reason: format!("invalid token count: {e}"),
                    })?;
                auto_layer
                    .get_or_insert_with(AutoLayerOptions::default)
                    .calib_tokens = n;
            }
            "--adaptive" => adaptive = true,
            "--allow-lossy-kv" => allow_lossy_kv = true,
            "--allow-eviction" => allow_eviction = true,
            "--allow-extreme-quant" => allow_extreme_quant = true,
            "--adaptive-soft-pct" => {
                let raw = next_arg_value(&mut args, "--adaptive-soft-pct")?;
                adaptive_soft_pct =
                    Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                        name: "adaptive_soft_pct",
                        reason: format!("invalid usize '{raw}': {e}"),
                    })?);
            }
            "--adaptive-high-pct" => {
                let raw = next_arg_value(&mut args, "--adaptive-high-pct")?;
                adaptive_high_pct =
                    Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                        name: "adaptive_high_pct",
                        reason: format!("invalid usize '{raw}': {e}"),
                    })?);
            }
            "--adaptive-pressure-metric" => {
                let raw = next_arg_value(&mut args, "--adaptive-pressure-metric")?;
                adaptive_pressure_metric = PressureMetric::parse(&raw)?;
            }
            "--ladder-ordering" => {
                let raw = next_arg_value(&mut args, "--ladder-ordering")?;
                ladder_ordering = LadderOrdering::parse(&raw)?;
            }
            "--quality-calibration" => {
                let raw = next_arg_value(&mut args, "--quality-calibration")?;
                let text = std::fs::read_to_string(&raw).map_err(|e| {
                    MnemosyneError::InvalidParameter {
                        name: "quality_calibration",
                        reason: format!("failed to read {raw}: {e}"),
                    }
                })?;
                quality_calibration = Some(serde_json::from_str(&text).map_err(|e| {
                    MnemosyneError::InvalidParameter {
                        name: "quality_calibration",
                        reason: format!("invalid quality calibration JSON in {raw}: {e}"),
                    }
                })?);
            }
            "--require-retrieval-safe" => {
                require_retrieval_safe = true;
            }
            "--max-relative-ppl-delta" => {
                let raw = next_arg_value(&mut args, "--max-relative-ppl-delta")?;
                max_relative_ppl_delta =
                    Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                        name: "max_relative_ppl_delta",
                        reason: format!("invalid f64 '{raw}': {e}"),
                    })?);
            }
            "--prefill-chunk" => {
                let raw = next_arg_value(&mut args, "--prefill-chunk")?;
                prefill_chunk =
                    Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                        name: "prefill_chunk",
                        reason: format!("invalid usize '{raw}': {e}"),
                    })?);
            }
            "--snapkv-budget" => {
                let raw = next_arg_value(&mut args, "--snapkv-budget")?;
                snapkv_budget =
                    Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                        name: "snapkv_budget",
                        reason: format!("invalid usize '{raw}': {e}"),
                    })?);
            }
            "--snapkv-window" => {
                let raw = next_arg_value(&mut args, "--snapkv-window")?;
                snapkv_window =
                    Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                        name: "snapkv_window",
                        reason: format!("invalid usize '{raw}': {e}"),
                    })?);
            }
            "--snapkv-sinks" => {
                let raw = next_arg_value(&mut args, "--snapkv-sinks")?;
                snapkv_sinks = Some(raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "snapkv_sinks",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?);
            }
            "--eval-ppl" => eval_ppl = true,
            "--eval-prefix-len" => {
                let raw = next_arg_value(&mut args, "--eval-prefix-len")?;
                eval_prefix_len = raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "eval_prefix_len",
                    reason: format!("invalid usize '{raw}': {e}"),
                })?;
            }
            "--dump-logits" => {
                dump_logits = Some(PathBuf::from(next_arg_value(&mut args, "--dump-logits")?));
            }
            "--dump-logits-positions" => {
                let raw = next_arg_value(&mut args, "--dump-logits-positions")?;
                dump_logits_positions =
                    raw.parse().map_err(|e| MnemosyneError::InvalidParameter {
                        name: "dump_logits_positions",
                        reason: format!("invalid usize '{raw}': {e}"),
                    })?;
                if dump_logits_positions == 0 {
                    return Err(MnemosyneError::InvalidParameter {
                        name: "dump_logits_positions",
                        reason: "must be >= 1".to_string(),
                    });
                }
            }
            "--profile" => enable_profile = true,
            "--verify-json" => {
                verify_json = Some(PathBuf::from(next_arg_value(&mut args, "--verify-json")?));
            }
            "--json" => json_output = true,
            "-h" | "--help" => {
                println!(
                    "USAGE:\n\tmnemosyne run --model <FILE_OR_DIR> [--tokenizer-dir <DIR>] [--prompt <TEXT>] [--chat] [--system <TEXT>] \
                     [--dtype auto|f32|bf16|f16|q8_0|q4_0] [--max-tokens N] [--temperature F] [--top-k K] [--top-p P] \
                     [--seed S] [--max-context N] [--budget-mb MB] [--threads N] [--prefill-threads N] [--decode-threads N] \
                     [--tier auto|scalar|blocked|simd] [--no-special-tokens] [--eval-ppl] [--profile] [--verify-json PATH] [--json]"
                );
                std::process::exit(0);
            }
            other => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "cli_arg",
                    reason: format!("unknown flag for run: {other}"),
                });
            }
        }
    }

    let model_dir = model_dir.ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "model_dir",
        reason: "--model <FILE_OR_DIR> (or --model-dir) is required".to_string(),
    })?;
    if let Some(ref mut auto) = auto_layer {
        if !auto.protected_explicit && kv_precision != KvPrecision::F32 {
            auto.protected = kv_precision;
        }
    }
    Ok(RunCliOptions {
        model_dir,
        tokenizer_dir,
        prompt,
        max_tokens,
        temperature,
        top_k,
        top_p,
        seed,
        max_context,
        budget_mb,
        threads,
        prefill_threads,
        decode_threads,
        tier,
        add_special_tokens,
        chat_mode,
        system_prompt,
        dtype,
        attention_mode,
        kv_mode,
        kv_precision,
        kv_profile,
        auto_layer,
        adaptive,
        allow_lossy_kv,
        allow_eviction,
        allow_extreme_quant,
        adaptive_soft_pct,
        adaptive_high_pct,
        adaptive_pressure_metric,
        ladder_ordering,
        quality_calibration,
        require_retrieval_safe,
        max_relative_ppl_delta,
        prefill_chunk,
        snapkv_budget,
        snapkv_window,
        snapkv_sinks,
        eval_ppl,
        eval_prefix_len,
        dump_logits,
        dump_logits_positions,
        enable_profile,
        verify_json,
        json_output,
    })
}

#[derive(Debug, Deserialize)]
struct HfReferenceLayerSample {
    layer_idx: usize,
    output: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct HfReferenceFixture {
    model_name: String,
    prompt: String,
    add_special_tokens: bool,
    prompt_ids: Vec<i32>,
    embed_out: Vec<f32>,
    layer_samples: Vec<HfReferenceLayerSample>,
    final_norm_out: Vec<f32>,
    prefill_last_logits: Vec<f32>,
    greedy_generated_ids: Vec<i32>,
    greedy_generated_text: String,
    #[serde(default)]
    chat_messages: Vec<ChatMessage>,
    #[serde(default)]
    chat_rendered_prompt: Option<String>,
    #[serde(default)]
    chat_prompt_ids: Option<Vec<i32>>,
    #[serde(default)]
    chat_greedy_ids: Option<Vec<i32>>,
}

fn compare_slice(
    label: &str,
    got: &[f32],
    want: &[f32],
    rel_l2_tol: f64,
    cos_tol: f64,
) -> Result<f32> {
    if got.len() != want.len() {
        return Err(MnemosyneError::InvalidShape {
            reason: format!(
                "{label} length mismatch: got {} vs expected {}",
                got.len(),
                want.len()
            ),
        });
    }
    let mut max_abs = 0.0_f32;
    let mut max_mag = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    let mut diff_sq = 0.0_f64;
    for (&a, &b) in got.iter().zip(want) {
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        max_mag = max_mag.max(b.abs());
        dot += f64::from(a) * f64::from(b);
        na += f64::from(a) * f64::from(a);
        nb += f64::from(b) * f64::from(b);
        diff_sq += f64::from(d) * f64::from(d);
    }
    let denom = na.sqrt() * nb.sqrt();
    let cos = if denom > 0.0 { dot / denom } else { 1.0 };
    let rel_l2 = if nb > 0.0 {
        diff_sq.sqrt() / nb.sqrt()
    } else {
        diff_sq.sqrt()
    };
    println!(
        "  [HF check] {label:<24} len={:<6} max|x|={max_mag:<8.2} max_abs={max_abs:.4e} rel_l2={rel_l2:.4e} cos={cos:.8}",
        got.len()
    );
    if rel_l2 > rel_l2_tol || cos < cos_tol {
        return Err(MnemosyneError::InvalidParameter {
            name: "hf_verification",
            reason: format!(
                "{label} diverged: rel_l2={rel_l2:e} (tol={rel_l2_tol:e}), cos={cos:.8} (min={cos_tol:.6})"
            ),
        });
    }
    Ok(max_abs)
}

#[allow(clippy::too_many_lines)]
fn run_verify_against_hf(
    model_dir: &std::path::Path,
    model: &TransformerModel,
    tokenizer: &TextTokenizer,
    ref_path: &std::path::Path,
    quantized_mode: bool,
    ledger: &Arc<MemoryLedger>,
) -> Result<()> {
    let raw = std::fs::read_to_string(ref_path).map_err(|e| MnemosyneError::InvalidParameter {
        name: "verify_json",
        reason: format!("failed to read {}: {e}", ref_path.display()),
    })?;
    let fixture: HfReferenceFixture =
        serde_json::from_str(&raw).map_err(|e| MnemosyneError::InvalidParameter {
            name: "verify_json",
            reason: format!("invalid HF reference JSON: {e}"),
        })?;

    println!("Verifying against HF reference: {}", fixture.model_name);
    let tok_ids = tokenizer.encode(&fixture.prompt, fixture.add_special_tokens)?;
    if tok_ids != fixture.prompt_ids {
        return Err(MnemosyneError::InvalidParameter {
            name: "tokenizer_parity",
            reason: format!(
                "prompt token IDs mismatch: Rust={tok_ids:?} vs HF={:?}",
                fixture.prompt_ids
            ),
        });
    }
    println!("  [HF check] tokenizer_ids            PASS ({tok_ids:?})");

    let max_seq = fixture.prompt_ids.len() + fixture.greedy_generated_ids.len() + 8;
    let mut kv = KvCache::new(&model.config, max_seq, ledger)?;
    let (logits, maybe_trace) = model.forward_tokens(&tok_ids, &mut kv, true, true, ledger)?;
    let trace = maybe_trace.ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "forward_trace",
        reason: "expected trace when record_trace=true".to_string(),
    })?;

    let embed_vec = trace.embed_out.to_vec_f32()?;
    let w_label = model.embed_tokens.weight.dtype_label();
    let (layer_rel_tol, layer_cos_min, logit_cos_min) = match w_label {
        "f32" => (1e-4, 0.999_99, 0.999_99),
        "f16" | "bf16" => (5e-3, 0.999, 0.999),
        "q8_0" => (0.10, 0.985, 0.985),
        "q4_0" => (0.50, 0.88, 0.90),
        _ => (0.50, 0.90, 0.90),
    };

    let _ = compare_slice(
        "embed_out",
        &embed_vec,
        &fixture.embed_out,
        if quantized_mode { 0.2 } else { 1e-5 },
        if quantized_mode { 0.98 } else { 0.999_999 },
    )?;
    for sample in &fixture.layer_samples {
        let got = trace
            .layer_outputs
            .get(sample.layer_idx)
            .ok_or_else(|| MnemosyneError::InvalidShape {
                reason: format!("layer_idx {} out of range", sample.layer_idx),
            })?
            .to_vec_f32()?;
        let _ = compare_slice(
            &format!("layer_{}_out", sample.layer_idx),
            &got,
            &sample.output,
            layer_rel_tol,
            layer_cos_min,
        )?;
    }
    let norm_vec = trace.final_norm_out.to_vec_f32()?;
    let _ = compare_slice(
        "final_norm_out",
        &norm_vec,
        &fixture.final_norm_out,
        layer_rel_tol,
        layer_cos_min,
    )?;

    let logits_vec = logits.to_vec_f32()?;
    let _ = compare_slice(
        "prefill_last_logits",
        &logits_vec,
        &fixture.prefill_last_logits,
        layer_rel_tol,
        logit_cos_min,
    )?;

    // Compute exact forward KL divergence D_KL(P_ref || P_got) on softmax logits.
    let kl_div = compute_kl_div(&fixture.prefill_last_logits, &logits_vec);
    println!("  [HF check] prefill_logits KL(ref||got) = {kl_div:.6e}");

    drop(trace);
    drop(logits);
    kv.reset();
    let gen_cfg = GenerationConfig {
        max_new_tokens: fixture.greedy_generated_ids.len(),
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 0,
        ..GenerationConfig::default()
    };
    let (rust_gen_ids, metrics) = generate_tokens(
        model,
        tokenizer,
        &mut kv,
        &tok_ids,
        &gen_cfg,
        ledger,
        |_| {},
    )?;
    let rust_text = tokenizer.decode(&rust_gen_ids, true)?;
    if !quantized_mode && rust_gen_ids != fixture.greedy_generated_ids {
        return Err(MnemosyneError::InvalidParameter {
            name: "greedy_parity",
            reason: format!(
                "greedy token sequence diverged!\n  Rust IDs: {rust_gen_ids:?}\n  HF   IDs: {:?}\n  Rust txt: {rust_text:?}\n  HF   txt: {:?}",
                fixture.greedy_generated_ids, fixture.greedy_generated_text
            ),
        });
    }
    if rust_gen_ids == fixture.greedy_generated_ids {
        println!(
            "  [HF check] greedy_tokens ({} steps)  100% EXACT MATCH",
            rust_gen_ids.len()
        );
    } else {
        let prefix_match = rust_gen_ids
            .iter()
            .zip(&fixture.greedy_generated_ids)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "  [HF check] greedy_tokens (quant):   matched prefix {prefix_match}/{} (lossy quant tolerance)",
            fixture.greedy_generated_ids.len()
        );
    }
    println!("  [HF check] generated_text:          {rust_text:?}");
    println!(
        "  [Perf]     TTFT={:.2} ms | Prefill={:.2} tok/s | Decode={:.2} tok/s ({:.2} ms/tok)",
        metrics.ttft_ms, metrics.prefill_tok_per_sec, metrics.decode_tok_per_sec, metrics.tpot_ms
    );

    if let (Some(want_rendered), Some(want_chat_ids), Some(want_chat_gen)) = (
        &fixture.chat_rendered_prompt,
        &fixture.chat_prompt_ids,
        &fixture.chat_greedy_ids,
    ) {
        let tmpl = ChatTemplate::from_model_dir(model_dir)?;
        let rendered = tmpl.render(&fixture.chat_messages, true)?;
        if &rendered != want_rendered {
            return Err(MnemosyneError::InvalidParameter {
                name: "chat_template_parity",
                reason: format!(
                    "chat template render mismatch:\nRust: {rendered:?}\nHF:   {want_rendered:?}"
                ),
            });
        }
        let chat_ids = tokenizer.encode(&rendered, false)?;
        if &chat_ids != want_chat_ids {
            return Err(MnemosyneError::InvalidParameter {
                name: "chat_token_ids",
                reason: format!(
                    "chat token IDs mismatch: Rust={chat_ids:?} vs HF={want_chat_ids:?}"
                ),
            });
        }
        kv.reset();
        let chat_cfg = GenerationConfig {
            max_new_tokens: want_chat_gen.len(),
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            ..GenerationConfig::default()
        };
        let (chat_gen, _) = generate_tokens(
            model,
            tokenizer,
            &mut kv,
            &chat_ids,
            &chat_cfg,
            ledger,
            |_| {},
        )?;
        if !quantized_mode && &chat_gen != want_chat_gen {
            return Err(MnemosyneError::InvalidParameter {
                name: "chat_greedy_parity",
                reason: format!(
                    "chat greedy IDs diverged: Rust={chat_gen:?} vs HF={want_chat_gen:?}"
                ),
            });
        }
        println!(
            "  [HF check] chat_template+tokens     PASS ({} prompt -> {} gen, weights_dtype={})",
            chat_ids.len(),
            chat_gen.len(),
            model.embed_tokens.weight.dtype_label(),
        );
    }
    Ok(())
}

fn compute_kl_div(ref_logits: &[f32], got_logits: &[f32]) -> f64 {
    let max_r = ref_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max_g = got_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_r: f64 = ref_logits.iter().map(|&z| f64::from(z - max_r).exp()).sum();
    let sum_g: f64 = got_logits.iter().map(|&z| f64::from(z - max_g).exp()).sum();
    let lse_r = f64::from(max_r) + sum_r.ln();
    let lse_g = f64::from(max_g) + sum_g.ln();
    let mut kl = 0.0_f64;
    for (&zr, &zg) in ref_logits.iter().zip(got_logits) {
        let lp_ref = f64::from(zr) - lse_r;
        let lp_got = f64::from(zg) - lse_g;
        let pr = lp_ref.exp();
        if pr > 1e-12 {
            kl += pr * (lp_ref - lp_got);
        }
    }
    kl.max(0.0)
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_inference_cmd(args: impl Iterator<Item = String>) -> Result<()> {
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

    let (loaded, tokenizer, embedded_chat_tmpl) = if opts.model_dir.is_file() {
        let bundle = load_gguf_llama_or_qwen2(&opts.model_dir, &ledger)?;
        let tok = match (bundle.tokenizer, &opts.tokenizer_dir) {
            (Some(t), None) => t,
            (_, Some(dir)) => TextTokenizer::from_model_dir(dir)?,
            (None, None) => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "tokenizer",
                    reason: "GGUF missing embedded tokenizer; pass --tokenizer-dir <DIR>"
                        .to_string(),
                });
            }
        };
        (bundle.loaded, tok, bundle.chat_template)
    } else {
        let precision = match (opts.dtype, opts.verify_json.is_some()) {
            (Some(p), _) => p,
            (None, true) => WeightLoadPrecision::F32,
            (None, false) => WeightLoadPrecision::Auto,
        };
        let loaded = load_hf_llama_or_qwen2_with_precision(&opts.model_dir, precision, &ledger)?;
        let tok_dir = opts.tokenizer_dir.as_deref().unwrap_or(&opts.model_dir);
        let tok = TextTokenizer::from_model_dir(tok_dir)?;
        (loaded, tok, None)
    };

    if let Some(ref_path) = &opts.verify_json {
        let quant_mode = loaded.model.embed_tokens.weight.dtype_label() != "f32";
        return run_verify_against_hf(
            opts.tokenizer_dir.as_deref().unwrap_or(&opts.model_dir),
            &loaded.model,
            &tokenizer,
            ref_path,
            quant_mode,
            &ledger,
        );
    }

    let effective_prompt = if opts.chat_mode {
        let tmpl = match (embedded_chat_tmpl, &opts.tokenizer_dir) {
            (Some(t), None) => t,
            (_, Some(dir)) => ChatTemplate::from_model_dir(dir)?,
            (None, None) => ChatTemplate::from_model_dir(&opts.model_dir)?,
        };
        let mut msgs = Vec::new();
        if let Some(sys) = &opts.system_prompt {
            msgs.push(ChatMessage::new("system", sys.clone()));
        }
        msgs.push(ChatMessage::new("user", opts.prompt.clone()));
        tmpl.render(&msgs, true)?
    } else {
        opts.prompt.clone()
    };
    let encode_special = if opts.chat_mode {
        false
    } else {
        opts.add_special_tokens
    };
    let prompt_ids = tokenizer.encode(&effective_prompt, encode_special)?;
    let use_managed_kv = opts.kv_mode != KvMode::Contiguous
        || opts.kv_precision != KvPrecision::F32
        || opts.kv_profile != KvPrecisionSchedule::Uniform
        || opts.auto_layer.is_some()
        || opts.prefill_chunk.is_some()
        || opts.snapkv_budget.is_some()
        || opts.eval_prefix_len > 0;

    // **Runtime-derived per-layer schedule.** One calibration forward pass
    // measures the Key dynamic range of every layer; the layers with the widest
    // range are the ones that are most sensitive to KV quantization, and they
    // receive the protected precision. The measurement needs no labels and no
    // model evaluation, so the schedule costs one extra prefill.
    let mut derived_schedule: Option<KvPrecisionSchedule> = None;
    if let Some(auto) = opts.auto_layer {
        let calib_len = auto
            .calib_tokens
            .min(prompt_ids.len().saturating_sub(1))
            .max(1);
        let mut calib_cache = ManagedKvCache::new(
            &loaded.model.config,
            KvCacheConfig {
                mode: KvMode::Quantized,
                precision: auto.protected,
                precision_schedule: KvPrecisionSchedule::Uniform,
                attention_mode: opts.attention_mode,
                max_seq_len: opts.max_context.max(calib_len + 8),
                page_block_size: 16,
                kivi_residual_len: 32,
                snapkv: None,
            },
            &ledger,
        )?;
        if auto.statistic.needs_query_stats() {
            calib_cache.set_record_query_stats(true);
        }
        let t_calib_prefill = std::time::Instant::now();
        loaded.model.prefill_chunked(
            &prompt_ids[..calib_len],
            opts.prefill_chunk.unwrap_or(256),
            &mut calib_cache,
            &ledger,
            None,
        )?;
        let calib_prefill_ms = t_calib_prefill.elapsed().as_secs_f64() * 1000.0;
        let t_calib_score = std::time::Instant::now();
        let use_fast_scales = !auto.full_stats
            && matches!(
                auto.statistic,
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
            );
        let ranges: Vec<LayerKvRange> = if use_fast_scales {
            calib_cache.layer_kv_scales_only()
        } else {
            calib_cache.layer_kv_ranges()
        };
        let sched = schedule_from_statistic(
            &ranges,
            auto.statistic,
            auto.protected,
            auto.base,
            auto.fraction,
        )
        .map_err(|e| MnemosyneError::InvalidParameter {
            name: "kv-profile auto",
            reason: e,
        })?;
        let calib_score_ms = t_calib_score.elapsed().as_secs_f64() * 1000.0;
        let derived_layers = selected_layers(&sched, auto.protected);
        derived_schedule = Some(sched);
        if opts.json_output {
            let mut out = serde_json::json!({
                "auto_layer": {
                    "calibration_tokens": calib_len,
                    "protected_fraction": auto.fraction,
                    "protected_precision": format!("{:?}", auto.protected),
                    "base_precision": format!("{:?}", auto.base),
                    "statistic": auto.statistic.as_str(),
                    "fast_scale_path": use_fast_scales,
                    "calib_prefill_ms": calib_prefill_ms,
                    "calib_score_ms": calib_score_ms,
                    "protected_layers": derived_layers,
                    "k_scale_mean_of_protected_layers": derived_layers
                        .iter()
                        .map(|l| ranges[*l].k_scale_mean)
                        .collect::<Vec<f64>>(),
                }
            });
            if let Some(obj) = out.as_object_mut() {
                if let Ok(v) = serde_json::to_value(&ranges) {
                    obj.insert("layer_kv_ranges".to_string(), v);
                }
            }
            println!("{out}");
        }
    }

    let build_managed_kv = || -> Result<ManagedKvCache> {
        let mut effective_mode = opts.kv_mode;
        if opts.kv_precision != KvPrecision::F32 && effective_mode == KvMode::Contiguous {
            effective_mode = KvMode::Quantized;
        }
        let snapkv = if effective_mode == KvMode::SnapKv || opts.snapkv_budget.is_some() {
            effective_mode = KvMode::SnapKv;
            let budget = opts.snapkv_budget.unwrap_or(512);
            let sinks = opts.snapkv_sinks.unwrap_or_else(|| 4.min(budget / 8));
            let window = opts
                .snapkv_window
                .unwrap_or_else(|| (budget / 4).clamp(4, 32));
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
        ManagedKvCache::new(
            &loaded.model.config,
            KvCacheConfig {
                mode: effective_mode,
                precision: opts.kv_precision,
                precision_schedule: derived_schedule.unwrap_or(opts.kv_profile),
                attention_mode: opts.attention_mode,
                max_seq_len: opts.max_context,
                page_block_size: 16,
                kivi_residual_len: 32,
                snapkv,
            },
            &ledger,
        )
    };

    if opts.eval_ppl {
        if prompt_ids.len() < 2 {
            return Err(MnemosyneError::InvalidParameter {
                name: "eval_ppl",
                reason: "perplexity evaluation requires at least 2 prompt tokens".to_string(),
            });
        }
        let vocab_size = loaded.model.config.vocab_size;
        let mut nll_sum = 0.0_f64;
        let mut dumped_logits: Vec<f32> = Vec::new();
        let mut dumped_positions = 0_usize;
        let mut eval_kv_stats = None;
        let steps;

        let select_dump_steps = |total_steps: usize, want: usize| -> Vec<usize> {
            if total_steps == 0 || want == 0 {
                return Vec::new();
            }
            if want == 1 || total_steps == 1 {
                return vec![total_steps - 1];
            }
            let k = want.min(total_steps);
            let mut out = Vec::with_capacity(k);
            for i in 0..k {
                let idx = i * (total_steps - 1) / (k - 1);
                if out.last().copied() != Some(idx) {
                    out.push(idx);
                }
            }
            out
        };

        if opts.eval_prefix_len > 0 || use_managed_kv {
            let prefix_len = opts.eval_prefix_len.min(prompt_ids.len().saturating_sub(2));
            let mut managed_kv = build_managed_kv()?;
            let mut eval_start = 0_usize;
            if prefix_len > 0 {
                let chunk = opts.prefill_chunk.unwrap_or(256);
                let _ = loaded.model.prefill_chunked(
                    &prompt_ids[..prefix_len],
                    chunk,
                    &mut managed_kv,
                    &ledger,
                    None,
                )?;
                eval_start = prefix_len;
            }
            steps = prompt_ids.len() - 1 - eval_start;
            let dump_targets = if opts.dump_logits.is_some() {
                select_dump_steps(steps, opts.dump_logits_positions)
            } else {
                Vec::new()
            };
            let mut dump_cursor = 0_usize;
            for (rel_step, step) in (eval_start..prompt_ids.len() - 1).enumerate() {
                let row = loaded
                    .model
                    .forward_next_token_logits_with_cache(
                        &[prompt_ids[step]],
                        &mut managed_kv,
                        &ledger,
                        None,
                    )?
                    .to_vec_f32()?;
                let target = usize::try_from(prompt_ids[step + 1]).unwrap_or(0);
                let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = f64::from(max_l)
                    + row
                        .iter()
                        .map(|&z| f64::from(z - max_l).exp())
                        .sum::<f64>()
                        .ln();
                let log_p = f64::from(row[target]) - lse;
                nll_sum -= log_p;
                if dump_cursor < dump_targets.len() && rel_step == dump_targets[dump_cursor] {
                    dumped_logits.extend_from_slice(&row);
                    dumped_positions += 1;
                    dump_cursor += 1;
                }
            }
            eval_kv_stats = Some(managed_kv.stats());
        } else {
            let mut kv_cache = KvCache::new(&loaded.model.config, opts.max_context, &ledger)?;
            kv_cache.set_attention_mode(opts.attention_mode);
            let logits_t = loaded.model.forward_prefill_all_logits(
                &prompt_ids[..prompt_ids.len() - 1],
                &mut kv_cache,
                &ledger,
            )?;
            let logits = logits_t.to_vec_f32()?;
            steps = prompt_ids.len() - 1;
            let dump_targets = if opts.dump_logits.is_some() {
                select_dump_steps(steps, opts.dump_logits_positions)
            } else {
                Vec::new()
            };
            let mut dump_cursor = 0_usize;
            for step in 0..steps {
                let row = &logits[step * vocab_size..(step + 1) * vocab_size];
                let target = usize::try_from(prompt_ids[step + 1]).unwrap_or(0);
                let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = f64::from(max_l)
                    + row
                        .iter()
                        .map(|&z| f64::from(z - max_l).exp())
                        .sum::<f64>()
                        .ln();
                let log_p = f64::from(row[target]) - lse;
                nll_sum -= log_p;
                if dump_cursor < dump_targets.len() && step == dump_targets[dump_cursor] {
                    dumped_logits.extend_from_slice(row);
                    dumped_positions += 1;
                    dump_cursor += 1;
                }
            }
        }

        if let Some(dump_path) = &opts.dump_logits {
            if !dumped_logits.is_empty() {
                if let Some(parent) = dump_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let mut bytes = Vec::with_capacity(dumped_logits.len() * 4);
                for &v in &dumped_logits {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                std::fs::write(dump_path, &bytes).map_err(|e| {
                    MnemosyneError::InvalidParameter {
                        name: "dump_logits",
                        reason: format!("failed to write logits to '{}': {e}", dump_path.display()),
                    }
                })?;
            }
        }

        let mean_nll = nll_sum / (steps as f64);
        let ppl = mean_nll.exp();
        let snap = ledger.snapshot()?;
        if opts.json_output {
            println!(
                "{}",
                serde_json::json!({
                    "model": opts.model_dir.display().to_string(),
                    "weights_dtype": loaded.model.embed_tokens.weight.dtype_label(),
                    "tokens": prompt_ids.len(),
                    "vocab_size": vocab_size,
                    "eval_steps": steps,
                    "eval_prefix_len": opts.eval_prefix_len,
                    "dumped_logit_positions": dumped_positions,
                    "nll_sum": nll_sum,
                    "mean_nll": mean_nll,
                    "perplexity": ppl,
                    "weights_bytes": snap.weights_bytes,
                    "kv_cache_bytes": snap.kv_cache_bytes,
                    "peak_tracked_bytes": snap.peak_bytes,
                    "kv_stats": eval_kv_stats.map(|s| serde_json::json!({
                        "mode": s.mode.as_str(),
                        "precision": s.precision.as_str(),
                        "logical_tokens": s.logical_tokens,
                        "physical_tokens": s.physical_tokens,
                        "evicted_tokens": s.evicted_tokens,
                        "payload_bytes": s.payload_bytes,
                        "metadata_bytes": s.metadata_bytes,
                        "residual_bytes": s.residual_bytes,
                        "kv_bytes_per_logical_token": s.kv_bytes_per_logical_token,
                    })),
                })
            );
        } else {
            println!(
                "EVAL-PPL {} (weights={}, tokens={}, steps={}, mean_nll={:.6}, ppl={:.4}, weights_mib={:.2})",
                opts.model_dir.display(),
                loaded.model.embed_tokens.weight.dtype_label(),
                prompt_ids.len(),
                steps,
                mean_nll,
                ppl,
                (snap.weights_bytes as f64) / (1024.0 * 1024.0),
            );
        }
        return Ok(());
    }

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

    if !opts.json_output {
        println!(
            "Loaded {} ({} layers, hidden={}, vocab={}, weights_dtype={}, tier={}, threads={:?}) in {:.2} ms ({:.2} MiB weights)",
            opts.model_dir.display(),
            loaded.model.config.num_hidden_layers,
            loaded.model.config.hidden_size,
            loaded.model.config.vocab_size,
            loaded.model.embed_tokens.weight.dtype_label(),
            active_kernel_tier(),
            opts.threads,
            loaded.stats.elapsed.as_secs_f64() * 1000.0,
            (loaded.stats.weights_bytes as f64) / (1024.0 * 1024.0),
        );
        print!("{}", opts.prompt);
        let _ = std::io::stdout().flush();
    }

    let mut run_kv_stats = None;
    let mut adaptive_report: Option<AdaptiveRunReport> = None;
    let (generated_ids, metrics) = if opts.adaptive {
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
            pressure_metric: opts.adaptive_pressure_metric,
            ladder_ordering: opts.ladder_ordering,
            quality_calibration: opts.quality_calibration.clone(),
            ..AdaptiveControllerConfig::default()
        };
        if let Some(c) = opts.prefill_chunk {
            ctrl_cfg.max_prefill_chunk = c.max(1);
            ctrl_cfg.min_prefill_chunk = ctrl_cfg.min_prefill_chunk.min(c.max(1));
        }
        if let Some(p) = opts.adaptive_soft_pct {
            ctrl_cfg.soft_watermark = (p.clamp(10, 99) as f64) / 100.0;
        }
        if let Some(p) = opts.adaptive_high_pct {
            ctrl_cfg.high_watermark = (p.clamp(15, 99) as f64) / 100.0;
        }
        let mut controller = AdaptiveMemoryController::new(
            ctrl_cfg,
            QualityConstraints {
                allow_lossy_kv: opts.allow_lossy_kv,
                allow_eviction: opts.allow_eviction,
                max_relative_ppl_delta: opts.max_relative_ppl_delta,
                require_retrieval_safe: opts.require_retrieval_safe,
            },
        );
        let (ids, m, rep) = AdaptiveSession::run_generation(
            &loaded.model,
            &tokenizer,
            &prompt_ids,
            &gen_cfg,
            &mut controller,
            &caps,
            &ledger,
            |piece| {
                if !opts.json_output {
                    print!("{piece}");
                    let _ = std::io::stdout().flush();
                }
            },
        )?;
        adaptive_report = Some(rep);
        (ids, m)
    } else if use_managed_kv {
        let mut managed_kv = build_managed_kv()?;
        let res = generate_tokens_with_cache(
            &loaded.model,
            &tokenizer,
            &mut managed_kv,
            &prompt_ids,
            opts.prefill_chunk,
            &gen_cfg,
            &ledger,
            |piece| {
                if !opts.json_output {
                    print!("{piece}");
                    let _ = std::io::stdout().flush();
                }
            },
        )?;
        run_kv_stats = Some(managed_kv.stats());
        res
    } else {
        let mut kv_cache = KvCache::new(&loaded.model.config, opts.max_context, &ledger)?;
        kv_cache.set_attention_mode(opts.attention_mode);
        generate_tokens(
            &loaded.model,
            &tokenizer,
            &mut kv_cache,
            &prompt_ids,
            &gen_cfg,
            &ledger,
            |piece| {
                if !opts.json_output {
                    print!("{piece}");
                    let _ = std::io::stdout().flush();
                }
            },
        )?
    };

    if opts.json_output {
        let generated_text = tokenizer.decode(&generated_ids, true)?;
        let prof_json = |p: &ForwardProfile| {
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
        };
        println!(
            "{}",
            serde_json::json!({
                "model_dir": opts.model_dir.display().to_string(),
                "weights_dtype": loaded.model.embed_tokens.weight.dtype_label(),
                "tier": active_kernel_tier().to_string(),
                "threads": opts.threads,
                "prefill_threads": opts.prefill_threads,
                "decode_threads": opts.decode_threads,
                "load_ms": loaded.stats.elapsed.as_secs_f64() * 1000.0,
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
                "kv_stats": run_kv_stats.map(|s| serde_json::json!({
                    "mode": s.mode.as_str(),
                    "precision": s.precision.as_str(),
                    "attention_mode": s.attention_mode.as_str(),
                    "logical_tokens": s.logical_tokens,
                    "physical_tokens": s.physical_tokens,
                    "evicted_tokens": s.evicted_tokens,
                    "payload_bytes": s.payload_bytes,
                    "metadata_bytes": s.metadata_bytes,
                    "residual_bytes": s.residual_bytes,
                    "kv_bytes_per_logical_token": s.kv_bytes_per_logical_token,
                })),
                "prefill_profile": metrics.prefill_profile.as_ref().map(prof_json),
                "decode_profile": metrics.decode_profile.as_ref().map(prof_json),
                "adaptive": adaptive_report.as_ref().and_then(|r| serde_json::to_value(r).ok()),
                "generated_text": generated_text,
            })
        );
    } else {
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
            (metrics.weights_bytes as f64) / (1024.0 * 1024.0),
            (metrics.kv_cache_bytes as f64) / (1024.0 * 1024.0),
            (metrics.peak_tracked_bytes as f64) / (1024.0 * 1024.0),
        );
        if let Some(rep) = &adaptive_report {
            println!(
                "adaptive: {} ({}) -> {} | events={} | compliant={}",
                rep.initial_kv_precision,
                rep.initial_schedule,
                rep.final_kv_precision,
                rep.events.len(),
                rep.budget_compliant,
            );
        }
    }
    Ok(())
}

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

#[allow(clippy::too_many_lines)]
fn parse_kv_stats_args(mut args: impl Iterator<Item = String>) -> Result<KvStatsOptions> {
    let mut model_dir: Option<PathBuf> = None;
    let mut tokenizer_dir: Option<PathBuf> = None;
    let mut prompt = String::from("The capital of France is");
    let mut max_context = 512_usize;
    let mut prefill_chunk = None;
    let mut threads = None;
    let mut kv_precision = KvPrecision::Int8;
    let mut kv_profile = KvPrecisionSchedule::Uniform;
    let mut json_output = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => {
                model_dir = Some(PathBuf::from(args.next().ok_or_else(|| {
                    MnemosyneError::InvalidParameter {
                        name: "model",
                        reason: "--model requires a path".to_string(),
                    }
                })?));
            }
            "--tokenizer-dir" => {
                tokenizer_dir = Some(PathBuf::from(args.next().ok_or_else(|| {
                    MnemosyneError::InvalidParameter {
                        name: "tokenizer-dir",
                        reason: "--tokenizer-dir requires a path".to_string(),
                    }
                })?));
            }
            "--prompt" => {
                prompt = args
                    .next()
                    .ok_or_else(|| MnemosyneError::InvalidParameter {
                        name: "prompt",
                        reason: "--prompt requires a value".to_string(),
                    })?;
            }
            "--max-context" => {
                let v = args
                    .next()
                    .ok_or_else(|| MnemosyneError::InvalidParameter {
                        name: "max-context",
                        reason: "--max-context requires a value".to_string(),
                    })?;
                max_context = v.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "max-context",
                    reason: format!("invalid max-context: {e}"),
                })?;
            }
            "--prefill-chunk" => {
                let v = args
                    .next()
                    .ok_or_else(|| MnemosyneError::InvalidParameter {
                        name: "prefill-chunk",
                        reason: "--prefill-chunk requires a value".to_string(),
                    })?;
                prefill_chunk = Some(v.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "prefill-chunk",
                    reason: format!("invalid prefill-chunk: {e}"),
                })?);
            }
            "--threads" => {
                let v = args
                    .next()
                    .ok_or_else(|| MnemosyneError::InvalidParameter {
                        name: "threads",
                        reason: "--threads requires a value".to_string(),
                    })?;
                threads = Some(v.parse().map_err(|e| MnemosyneError::InvalidParameter {
                    name: "threads",
                    reason: format!("invalid threads: {e}"),
                })?);
            }
            "--kv-dtype" => {
                let v = args
                    .next()
                    .ok_or_else(|| MnemosyneError::InvalidParameter {
                        name: "kv-dtype",
                        reason: "--kv-dtype requires a value".to_string(),
                    })?;
                kv_precision = KvPrecision::parse(&v)?;
            }
            "--kv-profile" => {
                let v = args
                    .next()
                    .ok_or_else(|| MnemosyneError::InvalidParameter {
                        name: "kv-profile",
                        reason: "--kv-profile requires a value".to_string(),
                    })?;
                kv_profile = KvPrecisionSchedule::parse(&v)?;
            }
            "--json" => json_output = true,
            other => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "kv-stats",
                    reason: format!("unknown argument: {other}"),
                });
            }
        }
    }

    let model_dir = model_dir.ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "model",
        reason: "--model is required".to_string(),
    })?;

    Ok(KvStatsOptions {
        model_dir,
        tokenizer_dir,
        prompt,
        max_context,
        prefill_chunk,
        threads,
        kv_precision,
        kv_profile,
        json_output,
    })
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
fn run_kv_stats_cmd(args: impl Iterator<Item = String>) -> Result<()> {
    let opts = parse_kv_stats_args(args)?;
    set_execution_config(ExecutionConfig {
        tier: None,
        num_threads: opts.threads,
    });

    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));

    let (loaded, tokenizer) = if opts.model_dir.is_file() {
        let bundle = load_gguf_llama_or_qwen2(&opts.model_dir, &ledger)?;
        let tok = match (bundle.tokenizer, &opts.tokenizer_dir) {
            (Some(t), None) => t,
            (_, Some(dir)) => TextTokenizer::from_model_dir(dir)?,
            (None, None) => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "tokenizer",
                    reason: "GGUF missing embedded tokenizer; pass --tokenizer-dir <DIR>"
                        .to_string(),
                });
            }
        };
        (bundle.loaded, tok)
    } else {
        let loaded = load_hf_llama_or_qwen2_with_precision(
            &opts.model_dir,
            WeightLoadPrecision::Auto,
            &ledger,
        )?;
        let tok_dir = opts.tokenizer_dir.as_deref().unwrap_or(&opts.model_dir);
        let tok = TextTokenizer::from_model_dir(tok_dir)?;
        (loaded, tok)
    };

    let prompt_ids = tokenizer.encode(&opts.prompt, true)?;
    if prompt_ids.len() < 2 {
        return Err(MnemosyneError::InvalidParameter {
            name: "prompt",
            reason: "prompt must tokenize to at least 2 tokens".to_string(),
        });
    }

    let mut kv_cache = ManagedKvCache::new(
        &loaded.model.config,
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
    loaded.model.prefill_chunked(
        &prompt_ids,
        opts.prefill_chunk.unwrap_or(256),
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
fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(cmd) = args.next() else {
        print_help();
        return ExitCode::SUCCESS;
    };

    match cmd.as_str() {
        "inspect-model" => match run_inspect_model(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("FAIL: {err}");
                ExitCode::FAILURE
            }
        },
        "run" => match run_inference_cmd(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("FAIL: {err}");
                ExitCode::FAILURE
            }
        },
        "kv-stats" => match run_kv_stats_cmd(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("FAIL: {err}");
                ExitCode::FAILURE
            }
        },
        "info" => {
            run_info();
            ExitCode::SUCCESS
        }
        "self-check" => match run_self_check() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("FAIL: {err}");
                ExitCode::FAILURE
            }
        },
        "verify-tiny" => match run_verify_tiny() {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("FAIL: {err}");
                ExitCode::FAILURE
            }
        },
        "help" | "-h" | "--help" => {
            print_help();
            ExitCode::SUCCESS
        }
        "version" | "-V" | "--version" => {
            println!("mnemosyne {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("Unknown command: {other}\n");
            print_help();
            ExitCode::FAILURE
        }
    }
}
