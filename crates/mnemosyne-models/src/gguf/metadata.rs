//! Model configuration, tokenizer and chat template from GGUF metadata.

use mnemosyne_core::{MnemosyneError, Result};
use mnemosyne_nn::{ModelArchitecture, TransformerConfig};
use serde_json::{Map as JsonMap, Value, json};

use super::{GgufArchive, GgufMetaValue};
use crate::chat_template::ChatTemplate;
use crate::tokenizer::TextTokenizer;

const QWEN2_SPLIT: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const GPT2_SPLIT: &str =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

/// GGUF `token_type` of control tokens such as `<|im_end|>`.
const TOKEN_CONTROL: i32 = 3;
/// GGUF `token_type` of tokens that were added by the model author.
const TOKEN_USER_DEFINED: i32 = 4;

/// `SmolLM3` skips the rotary embedding in every fourth layer.
const SMOLLM3_NO_ROPE_INTERVAL: usize = 4;

impl GgufArchive {
    fn meta_usize(&self, key: &str) -> Option<usize> {
        self.meta.get(key).and_then(GgufMetaValue::as_usize)
    }

    fn meta_f32(&self, key: &str) -> Option<f32> {
        self.meta.get(key).and_then(GgufMetaValue::as_f32)
    }

    fn meta_str(&self, key: &str) -> Option<&str> {
        self.meta.get(key).and_then(GgufMetaValue::as_str)
    }

    fn meta_token_id(&self, key: &str) -> Option<i32> {
        self.meta_usize(key).and_then(|id| i32::try_from(id).ok())
    }

    /// Text of the token whose id is stored under `key`.
    fn meta_token(&self, key: &str) -> Option<String> {
        self.tokens.as_ref()?.get(self.meta_usize(key)?).cloned()
    }

    fn architecture(&self) -> Result<(&str, ModelArchitecture)> {
        let name = self.meta_str("general.architecture").ok_or_else(|| {
            MnemosyneError::InvalidParameter {
                name: "general.architecture",
                reason: "GGUF missing `general.architecture` metadata key".to_string(),
            }
        })?;
        let architecture = match name {
            "llama" => ModelArchitecture::Llama,
            "qwen2" => ModelArchitecture::Qwen2,
            "qwen3" => ModelArchitecture::Qwen3,
            "smollm3" => ModelArchitecture::SmolLm3,
            "phi3" => ModelArchitecture::Phi3,
            other => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "general.architecture",
                    reason: format!(
                        "unsupported GGUF architecture `{other}` (expected llama, qwen2, qwen3, smollm3, or phi3)"
                    ),
                });
            }
        };
        Ok((name, architecture))
    }

    /// End-of-sequence tokens: the declared one, then the usual `ChatML` end tokens.
    fn eos_token_ids(&self) -> Vec<i32> {
        let mut ids: Vec<i32> = self
            .meta_token_id("tokenizer.ggml.eos_token_id")
            .into_iter()
            .collect();
        for special in ["<|im_end|>", "<|endoftext|>"] {
            let position = self.tokens.iter().flatten().position(|t| t == special);
            if let Some(id) = position.and_then(|p| i32::try_from(p).ok())
                && !ids.contains(&id)
            {
                ids.push(id);
            }
        }
        ids
    }

    /// Parses GGUF architecture metadata into a validated [`TransformerConfig`].
    pub fn transformer_config(&self) -> Result<TransformerConfig> {
        let (arch, architecture) = self.architecture()?;
        let key = |suffix: &str| format!("{arch}.{suffix}");
        let optional = |suffix: &str| self.meta_usize(&key(suffix));
        let required = |suffix: &str| {
            optional(suffix).ok_or_else(|| MnemosyneError::InvalidParameter {
                name: "gguf_metadata",
                reason: format!("missing or invalid GGUF metadata `{arch}.{suffix}`"),
            })
        };

        let hidden_size = required("embedding_length")?;
        let num_hidden_layers = required("block_count")?;
        let num_attention_heads = required("attention.head_count")?;
        let head_dim = optional("attention.key_length")
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(0));
        let vocab_size = optional("vocab_size")
            .or_else(|| self.tokens.as_ref().map(Vec::len))
            .or_else(|| self.tensors.get("token_embd.weight").map(|t| t.shape[0]))
            .ok_or_else(|| MnemosyneError::InvalidParameter {
                name: "vocab_size",
                reason: "unable to determine GGUF vocab_size".to_string(),
            })?;
        let default_no_rope_interval =
            matches!(architecture, ModelArchitecture::SmolLm3).then_some(SMOLLM3_NO_ROPE_INTERVAL);
        let no_rope_interval = optional("rope.no_rope_layer_interval")
            .or_else(|| optional("no_rope_layer_interval"))
            .filter(|&interval| interval > 0)
            .or(default_no_rope_interval);

        let cfg = TransformerConfig {
            architecture,
            vocab_size,
            hidden_size,
            intermediate_size: required("feed_forward_length")?,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads: optional("attention.head_count_kv").unwrap_or(num_attention_heads),
            head_dim,
            rms_norm_eps: self
                .meta_f32(&key("attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-5),
            rope_theta: self.meta_f32(&key("rope.freq_base")).unwrap_or(10_000.0),
            max_position_embeddings: optional("context_length").unwrap_or(2048),
            tie_word_embeddings: !self.tensors.contains_key("output.weight"),
            attention_bias: self.tensors.contains_key("blk.0.attn_q.bias"),
            bos_token_id: self.meta_token_id("tokenizer.ggml.bos_token_id"),
            eos_token_ids: self.eos_token_ids(),
            rotary_dim: optional("rope.dimension_count").unwrap_or(head_dim),
            qk_norm: matches!(architecture, ModelArchitecture::Qwen3)
                || self.tensors.contains_key("blk.0.attn_q_norm.weight"),
            no_rope_layers: no_rope_interval.map_or_else(Vec::new, |interval| {
                (0..num_hidden_layers)
                    .map(|layer| (layer + 1) % interval == 0)
                    .collect()
            }),
            rope_attention_scaling: self
                .meta_f32(&key("rope.scaling.attn_factor"))
                .unwrap_or(1.0),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Control and user-defined tokens, which the tokenizer must not split.
    fn added_tokens(&self, tokens: &[String]) -> Vec<Value> {
        self.token_types
            .iter()
            .flatten()
            .zip(tokens)
            .enumerate()
            .filter(|(_, (kind, _))| matches!(**kind, TOKEN_CONTROL | TOKEN_USER_DEFINED))
            .map(|(id, (&kind, token))| {
                json!({
                    "id": id,
                    "content": token,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": kind == TOKEN_CONTROL
                })
            })
            .collect()
    }

    /// Reconstructs a `TextTokenizer` directly from embedded `tokenizer.ggml.*` metadata.
    pub fn build_tokenizer(&self) -> Result<TextTokenizer> {
        let tokens = self
            .tokens
            .as_ref()
            .ok_or_else(|| MnemosyneError::InvalidParameter {
                name: "tokenizer.ggml.tokens",
                reason: "GGUF does not contain embedded `tokenizer.ggml.tokens`".to_string(),
            })?;
        let merges = self.merges.as_deref().unwrap_or(&[]);
        let vocab: JsonMap<String, Value> = tokens
            .iter()
            .enumerate()
            .map(|(id, token)| (token.clone(), id.into()))
            .collect();
        let is_gpt2 = self.meta_str("tokenizer.ggml.model").unwrap_or("gpt2") == "gpt2";

        let (normalizer, pre_tokenizer, byte_level) = if is_gpt2 {
            let split = match self.meta_str("tokenizer.ggml.pre") {
                Some("qwen2") => QWEN2_SPLIT,
                _ => GPT2_SPLIT,
            };
            let byte_level = json!({
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            });
            let pre_tokenizer = json!({
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {"Regex": split},
                        "behavior": "Isolated",
                        "invert": false
                    },
                    byte_level
                ]
            });
            (json!({"type": "NFC"}), pre_tokenizer, byte_level)
        } else {
            (Value::Null, json!({"type": "WhitespaceSplit"}), Value::Null)
        };

        let model = if !is_gpt2 && merges.is_empty() {
            let unknown = tokens
                .iter()
                .find(|t| t.as_str() == "<unk>")
                .or_else(|| tokens.first())
                .map_or("", String::as_str);
            json!({"type": "WordLevel", "unk_token": unknown, "vocab": vocab})
        } else {
            json!({
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": vocab,
                "merges": merges,
            })
        };

        let tokenizer = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": self.added_tokens(tokens),
            "normalizer": normalizer,
            "pre_tokenizer": pre_tokenizer,
            "post_processor": byte_level,
            "decoder": byte_level,
            "model": model,
        });
        let raw = serde_json::to_vec(&tokenizer).map_err(|e| MnemosyneError::InvalidParameter {
            name: "gguf_tokenizer",
            reason: format!("failed to serialize GGUF tokenizer JSON: {e}"),
        })?;
        TextTokenizer::from_bytes(&raw)
    }

    /// Extracts embedded `tokenizer.chat_template` if present.
    pub fn build_chat_template(&self) -> Result<ChatTemplate> {
        let template = self.meta_str("tokenizer.chat_template").ok_or_else(|| {
            MnemosyneError::InvalidParameter {
                name: "tokenizer.chat_template",
                reason: "GGUF does not contain `tokenizer.chat_template` metadata".to_string(),
            }
        })?;
        Ok(ChatTemplate::from_raw(
            template,
            self.meta_token("tokenizer.ggml.bos_token_id"),
            self.meta_token("tokenizer.ggml.eos_token_id"),
        ))
    }
}
