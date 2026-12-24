//! Hugging Face `config.json` parser and `TransformerModel` weight loader.

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use mnemosyne_core::{MemoryCategory, MemoryLedger, MnemosyneError, Result, Tensor};
use mnemosyne_cpu::RopeConfig;
use mnemosyne_nn::{ModelArchitecture, TransformerConfig, TransformerModel, WeightMatrix};
use serde::Deserialize;

use crate::assembly::{TensorNames, WeightSource, assemble_model};
use crate::safetensors::{SafetensorsArchive, WeightLoadPrecision};

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EosTokenSpec {
    Single(i32),
    Multiple(Vec<i32>),
}

impl EosTokenSpec {
    fn into_vec(self) -> Vec<i32> {
        match self {
            Self::Single(id) => vec![id],
            Self::Multiple(ids) => ids,
        }
    }
}

#[derive(Debug, Deserialize)]
struct HfConfigJson {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    rms_norm_eps: f32,
    rope_theta: Option<f32>,
    max_position_embeddings: usize,
    tie_word_embeddings: Option<bool>,
    attention_bias: Option<bool>,
    bos_token_id: Option<i32>,
    eos_token_id: Option<EosTokenSpec>,
    partial_rotary_factor: Option<f32>,
    no_rope_layers: Option<Vec<u8>>,
    no_rope_layer_interval: Option<usize>,
    original_max_position_embeddings: Option<usize>,
    rope_scaling: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct HfGenerationConfigJson {
    bos_token_id: Option<i32>,
    eos_token_id: Option<EosTokenSpec>,
}

/// Telemetry returned when loading a pretrained model from disk.
#[derive(Debug, Clone)]
pub struct ModelLoadStats {
    /// Elapsed wall-clock load time (header parsing + weight streaming + `BF16`/`F16` upcast).
    pub elapsed: Duration,
    /// Number of distinct weight tensors loaded.
    pub tensors_loaded: usize,
    /// Total `MemoryCategory::Weights` bytes reserved in `MemoryLedger`.
    pub weights_bytes: usize,
    /// Whether `lm_head` shared storage with `embed_tokens`.
    pub tied_embeddings: bool,
}

/// Loaded pretrained model together with load diagnostics.
#[derive(Debug)]
pub struct LoadedModel {
    /// Ready-to-run explicit Rust Transformer.
    pub model: TransformerModel,
    /// Load timing and memory diagnostics.
    pub stats: ModelLoadStats,
}

/// Parses `config.json` (and optional `generation_config.json`) in `model_dir`
/// into a validated [`TransformerConfig`].
#[allow(clippy::too_many_lines)]
pub fn parse_hf_config(model_dir: &Path) -> Result<TransformerConfig> {
    let cfg_path = model_dir.join("config.json");
    let raw = std::fs::read_to_string(&cfg_path).map_err(|e| MnemosyneError::InvalidParameter {
        name: "config_json",
        reason: format!("failed to read {}: {e}", cfg_path.display()),
    })?;
    let parsed: HfConfigJson =
        serde_json::from_str(&raw).map_err(|e| MnemosyneError::InvalidParameter {
            name: "config_json",
            reason: format!("failed to parse {}: {e}", cfg_path.display()),
        })?;

    let architecture = match parsed.model_type.as_str() {
        "llama" => ModelArchitecture::Llama,
        "qwen2" => ModelArchitecture::Qwen2,
        "qwen3" => ModelArchitecture::Qwen3,
        "smollm3" => ModelArchitecture::SmolLm3,
        "phi3" => ModelArchitecture::Phi3,
        other => {
            return Err(MnemosyneError::InvalidParameter {
                name: "model_type",
                reason: format!(
                    "unsupported Hugging Face model_type `{other}` (expected llama, qwen2, qwen3, smollm3, or phi3)"
                ),
            });
        }
    };

    let n_kv_heads = parsed
        .num_key_value_heads
        .unwrap_or(parsed.num_attention_heads);
    let head_dim = parsed.head_dim.unwrap_or_else(|| {
        parsed
            .hidden_size
            .checked_div(parsed.num_attention_heads)
            .unwrap_or(0)
    });

    let mut bos_token_id = parsed.bos_token_id;
    let mut eos_token_ids = parsed
        .eos_token_id
        .map_or_else(Vec::new, EosTokenSpec::into_vec);

    let gen_cfg_path = model_dir.join("generation_config.json");
    if gen_cfg_path.is_file()
        && let Ok(gen_raw) = std::fs::read_to_string(&gen_cfg_path)
        && let Ok(gen_parsed) = serde_json::from_str::<HfGenerationConfigJson>(&gen_raw)
    {
        if bos_token_id.is_none() {
            bos_token_id = gen_parsed.bos_token_id;
        }
        if let Some(eos) = gen_parsed.eos_token_id {
            for id in eos.into_vec() {
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }
    }

    let attention_bias = parsed
        .attention_bias
        .unwrap_or(matches!(architecture, ModelArchitecture::Qwen2));

    let rotary_dim = if let Some(factor) = parsed.partial_rotary_factor {
        if !factor.is_finite() || factor <= 0.0 || factor > 1.0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "partial_rotary_factor",
                reason: format!("partial_rotary_factor must be in (0, 1], got {factor}"),
            });
        }
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        {
            ((head_dim as f32) * factor).round() as usize
        }
    } else {
        head_dim
    };

    let qk_norm = matches!(architecture, ModelArchitecture::Qwen3);
    let no_rope_layers = if let Some(mask) = parsed.no_rope_layers {
        // HuggingFace SmolLM3 convention: 1 = apply RoPE, 0 = NoPE (skip RoPE).
        mask.into_iter().map(|v| v == 0).collect()
    } else if let Some(interval) = parsed.no_rope_layer_interval
        && interval > 0
    {
        (0..parsed.num_hidden_layers)
            .map(|i| (i + 1) % interval == 0)
            .collect()
    } else {
        Vec::new()
    };

    let rope_attention_scaling = if let Some(rs) = &parsed.rope_scaling {
        let rtype = rs
            .get("type")
            .or_else(|| rs.get("rope_type"))
            .and_then(serde_json::Value::as_str);
        if rtype == Some("longrope") {
            let orig = parsed
                .original_max_position_embeddings
                .or_else(|| {
                    rs.get("original_max_position_embeddings")
                        .and_then(serde_json::Value::as_u64)
                        .and_then(|v| usize::try_from(v).ok())
                })
                .unwrap_or(4096);
            if orig > 1 && parsed.max_position_embeddings > orig {
                #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
                let scale = {
                    let ratio = (parsed.max_position_embeddings as f64) / (orig as f64);
                    (1.0 + ratio.ln() / (orig as f64).ln()).sqrt() as f32
                };
                scale
            } else {
                1.0
            }
        } else {
            1.0
        }
    } else {
        1.0
    };

    let cfg = TransformerConfig {
        architecture,
        vocab_size: parsed.vocab_size,
        hidden_size: parsed.hidden_size,
        intermediate_size: parsed.intermediate_size,
        num_hidden_layers: parsed.num_hidden_layers,
        num_attention_heads: parsed.num_attention_heads,
        num_key_value_heads: n_kv_heads,
        head_dim,
        rms_norm_eps: parsed.rms_norm_eps,
        rope_theta: parsed.rope_theta.unwrap_or(10_000.0),
        max_position_embeddings: parsed.max_position_embeddings,
        tie_word_embeddings: parsed.tie_word_embeddings.unwrap_or(false),
        attention_bias,
        bos_token_id,
        eos_token_ids,
        rotary_dim,
        qk_norm,
        no_rope_layers,
        rope_attention_scaling,
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Hugging Face checkpoint whose matrices are loaded in `precision`.
struct HfWeights {
    archive: SafetensorsArchive,
    precision: WeightLoadPrecision,
}

impl WeightSource for HfWeights {
    const NAMES: TensorNames = TensorNames {
        embedding: "model.embed_tokens.weight",
        final_norm: "model.norm.weight",
        lm_head: "lm_head.weight",
        layer_prefix: "model.layers.",
        input_norm: "input_layernorm",
        q_proj: "self_attn.q_proj",
        k_proj: "self_attn.k_proj",
        v_proj: "self_attn.v_proj",
        fused_qkv: "self_attn.qkv_proj",
        o_proj: "self_attn.o_proj",
        q_norm: "self_attn.q_norm",
        k_norm: "self_attn.k_norm",
        post_attention_norm: "post_attention_layernorm",
        gate_proj: "mlp.gate_proj",
        up_proj: "mlp.up_proj",
        fused_gate_up: "mlp.gate_up_proj",
        down_proj: "mlp.down_proj",
    };

    fn contains(&self, name: &str) -> bool {
        self.archive.contains(name)
    }

    fn load_vector(&self, name: &str, len: usize, ledger: &Arc<MemoryLedger>) -> Result<Tensor> {
        let tensor = self
            .archive
            .load_f32_tensor(name, MemoryCategory::Weights, ledger)?;
        if tensor.shape().dims() != [len] {
            return Err(MnemosyneError::IncompatibleShape {
                from: tensor.shape().dims().to_vec(),
                to: vec![len],
                reason: format!("weight `{name}` shape mismatch"),
            });
        }
        Ok(tensor)
    }

    fn load_rows(
        &self,
        name: &str,
        shape: [usize; 2],
        rows: Range<usize>,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<WeightMatrix> {
        self.archive.load_weight_rows(
            name,
            shape,
            rows,
            self.precision,
            MemoryCategory::Weights,
            ledger,
        )
    }
}

/// Loads `config.json` and `.safetensors` weights from `model_dir` into
/// [`TransformerModel`], upcasting weights to `F32` (used by Phase 5 parity checks).
pub fn load_hf_llama_or_qwen2(model_dir: &Path, ledger: &Arc<MemoryLedger>) -> Result<LoadedModel> {
    load_hf_llama_or_qwen2_with_precision(model_dir, WeightLoadPrecision::F32, ledger)
}

/// Loads `config.json` and `.safetensors` weights from `model_dir` using `precision`
/// (`Auto` preserves native `F16`/`BF16`, `Q8_0`/`Q4_0` quantizes row-by-row on load).
pub fn load_hf_llama_or_qwen2_with_precision(
    model_dir: &Path,
    precision: WeightLoadPrecision,
    ledger: &Arc<MemoryLedger>,
) -> Result<LoadedModel> {
    let started = Instant::now();
    let cfg = parse_hf_config(model_dir)?;
    let weights = HfWeights {
        archive: SafetensorsArchive::open_dir(model_dir)?,
        precision,
    };
    let rope_config = RopeConfig::split_half(cfg.effective_rotary_dim(), cfg.rope_theta)
        .with_attention_scaling(cfg.effective_rope_attention_scaling());
    assemble_model(&weights, cfg, rope_config, started, ledger)
}
