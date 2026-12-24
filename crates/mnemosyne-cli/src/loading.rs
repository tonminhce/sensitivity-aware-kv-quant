//! Model and tokenizer loading shared by `run` and `kv-stats`.

use std::path::Path;
use std::sync::Arc;

use mnemosyne_core::{MemoryLedger, MnemosyneError, Result};
use mnemosyne_models::{
    chat_template::ChatTemplate,
    gguf::load_gguf_llama_or_qwen2,
    hf_loader::{LoadedModel, load_hf_llama_or_qwen2_with_precision},
    safetensors::WeightLoadPrecision,
    tokenizer::TextTokenizer,
};

/// A model with its tokenizer.
pub(crate) struct ModelBundle {
    pub(crate) loaded: LoadedModel,
    pub(crate) tokenizer: TextTokenizer,
    /// Chat template embedded in a GGUF file.
    pub(crate) chat_template: Option<ChatTemplate>,
}

/// Loads a GGUF file, or a Hugging Face directory with weights in `precision`.
///
/// `tokenizer_dir` overrides the tokenizer that belongs to the model.
pub(crate) fn load_model(
    model: &Path,
    tokenizer_dir: Option<&Path>,
    precision: WeightLoadPrecision,
    ledger: &Arc<MemoryLedger>,
) -> Result<ModelBundle> {
    if !model.is_file() {
        return Ok(ModelBundle {
            loaded: load_hf_llama_or_qwen2_with_precision(model, precision, ledger)?,
            tokenizer: TextTokenizer::from_model_dir(tokenizer_dir.unwrap_or(model))?,
            chat_template: None,
        });
    }
    let gguf = load_gguf_llama_or_qwen2(model, ledger)?;
    let tokenizer = match (gguf.tokenizer, tokenizer_dir) {
        (_, Some(dir)) => TextTokenizer::from_model_dir(dir)?,
        (Some(embedded), None) => embedded,
        (None, None) => {
            return Err(MnemosyneError::InvalidParameter {
                name: "tokenizer",
                reason: "GGUF missing embedded tokenizer; pass --tokenizer-dir <DIR>".to_string(),
            });
        }
    };
    Ok(ModelBundle {
        loaded: gguf.loaded,
        tokenizer,
        chat_template: gguf.chat_template,
    })
}
