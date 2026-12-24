//! Pretrained model loading, BPE tokenization, and autoregressive generation (Phase 5).

mod assembly;
pub mod chat_template;
pub mod generate;
pub mod gguf;
pub mod hf_loader;
pub mod safetensors;
mod stream;
pub mod tokenizer;
