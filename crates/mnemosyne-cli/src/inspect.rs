//! `inspect-model`: configuration, tensors and memory estimates of a model on disk.

use std::path::PathBuf;

use mnemosyne_core::{MnemosyneError, Result};
use mnemosyne_models::{
    gguf::GgufArchive, hf_loader::parse_hf_config, safetensors::SafetensorsArchive,
};
use mnemosyne_nn::TransformerConfig;

use crate::args::next_arg_value;
use crate::mib;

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
pub(crate) fn run_inspect_model(args: impl Iterator<Item = String>) -> Result<()> {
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
        print_config(&cfg);
        println!("GGUF Tensors:         {}", archive.len());
        println!(
            "GGUF Payload Bytes:   {} B ({:.2} MiB)",
            payload_bytes,
            mib(payload_bytes)
        );
        for (dt, (cnt, bytes)) in archive.dtype_breakdown() {
            println!(
                "  dtype {:<16} {:>4} tensors ({:.2} MiB)",
                dt,
                cnt,
                mib(bytes)
            );
        }
        println!(
            "Embedded Tokenizer:   {} | Embedded Chat Template: {}",
            archive.build_tokenizer().is_ok(),
            archive.build_chat_template().is_ok()
        );
        print_kv_sizes(kv_512, kv_2048);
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
    print_config(&cfg);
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
        mib(raw_bytes)
    );
    println!(
        "In-Memory F32 Weights: {} B ({:.2} MiB)",
        f32_weights_bytes,
        mib(f32_weights_bytes)
    );
    print_kv_sizes(kv_512, kv_2048);
    Ok(())
}

fn print_config(cfg: &TransformerConfig) {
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
}

fn print_kv_sizes(kv_512: usize, kv_2048: usize) {
    println!(
        "KV Cache (512 ctx):   {} B ({:.2} MiB)",
        kv_512,
        mib(kv_512)
    );
    println!(
        "KV Cache (2048 ctx):  {} B ({:.2} MiB)",
        kv_2048,
        mib(kv_2048)
    );
}
