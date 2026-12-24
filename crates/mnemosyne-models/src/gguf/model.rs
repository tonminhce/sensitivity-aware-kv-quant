//! Builds a complete model from a GGUF checkpoint.

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use mnemosyne_core::{MemoryCategory, MemoryLedger, Result, Tensor};
use mnemosyne_cpu::RopeConfig;
use mnemosyne_nn::{ModelArchitecture, WeightMatrix};

use super::GgufArchive;
use crate::assembly::{TensorNames, WeightSource, assemble_model};
use crate::chat_template::ChatTemplate;
use crate::hf_loader::LoadedModel;
use crate::tokenizer::TextTokenizer;

impl WeightSource for GgufArchive {
    const NAMES: TensorNames = TensorNames {
        embedding: "token_embd.weight",
        final_norm: "output_norm.weight",
        lm_head: "output.weight",
        layer_prefix: "blk.",
        input_norm: "attn_norm",
        q_proj: "attn_q",
        k_proj: "attn_k",
        v_proj: "attn_v",
        fused_qkv: "attn_qkv",
        o_proj: "attn_output",
        q_norm: "attn_q_norm",
        k_norm: "attn_k_norm",
        post_attention_norm: "ffn_norm",
        gate_proj: "ffn_gate",
        up_proj: "ffn_up",
        fused_gate_up: "ffn_up",
        down_proj: "ffn_down",
    };

    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn load_vector(&self, name: &str, len: usize, ledger: &Arc<MemoryLedger>) -> Result<Tensor> {
        self.load_f32_tensor(name, &[len], MemoryCategory::Weights, ledger)
    }

    fn load_rows(
        &self,
        name: &str,
        shape: [usize; 2],
        rows: Range<usize>,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<WeightMatrix> {
        self.load_weight_rows(name, shape, rows, MemoryCategory::Weights, ledger)
    }
}

/// Complete GGUF model load bundle (model, telemetry, optional embedded tokenizer & chat template).
#[derive(Debug)]
pub struct LoadedGgufBundle {
    /// Loaded Transformer ready for inference without permanent FP32 expansion.
    pub loaded: LoadedModel,
    /// Optional embedded tokenizer reconstructed from `tokenizer.ggml.*`.
    pub tokenizer: Option<TextTokenizer>,
    /// Optional embedded chat template from `tokenizer.chat_template`.
    pub chat_template: Option<ChatTemplate>,
}

/// Loads a GGUF v2/v3 file (or split shard) into `TransformerModel` with native precision.
pub fn load_gguf_llama_or_qwen2(
    path: &Path,
    ledger: &Arc<MemoryLedger>,
) -> Result<LoadedGgufBundle> {
    let started = Instant::now();
    let archive = GgufArchive::open(path)?;
    let cfg = archive.transformer_config()?;
    let rotary_dim = cfg.effective_rotary_dim();
    // GGUF conversion permutes the Q and K rows of these models to interleaved RoPE pairs.
    let rope_config = match cfg.architecture {
        ModelArchitecture::Llama | ModelArchitecture::SmolLm3 => {
            RopeConfig::interleaved(rotary_dim, cfg.rope_theta)
        }
        ModelArchitecture::Qwen2 | ModelArchitecture::Qwen3 | ModelArchitecture::Phi3 => {
            RopeConfig::split_half(rotary_dim, cfg.rope_theta)
        }
    }
    .with_attention_scaling(cfg.effective_rope_attention_scaling());
    Ok(LoadedGgufBundle {
        loaded: assemble_model(&archive, cfg, rope_config, started, ledger)?,
        tokenizer: archive.build_tokenizer().ok(),
        chat_template: archive.build_chat_template().ok(),
    })
}
