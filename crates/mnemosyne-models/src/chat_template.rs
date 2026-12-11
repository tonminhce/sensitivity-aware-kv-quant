//! Hugging Face `tokenizer_config.json` Jinja2 chat-template rendering.

use std::path::Path;

use minijinja::{Environment, Error as JinjaError, ErrorKind, context};
use mnemosyne_core::{MnemosyneError, Result};
use serde::{Deserialize, Serialize};

/// A single chat conversation turn compatible with Hugging Face chat templates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Role identifier (`"system"`, `"user"`, `"assistant"`, etc.).
    pub role: String,
    /// Message text payload.
    pub content: String,
}

impl ChatMessage {
    /// Creates a new [`ChatMessage`].
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum SpecialTokenField {
    Text(String),
    Object { content: String },
}

impl SpecialTokenField {
    fn into_string(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::Object { content } => content,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ChatTemplateSpec {
    Single(String),
    NamedList(Vec<NamedChatTemplate>),
}

#[derive(Debug, Deserialize)]
struct NamedChatTemplate {
    name: String,
    template: String,
}

#[derive(Debug, Deserialize)]
struct TokenizerConfigJson {
    chat_template: Option<ChatTemplateSpec>,
    bos_token: Option<SpecialTokenField>,
    eos_token: Option<SpecialTokenField>,
}

/// Compiled Hugging Face chat template renderer backed by `minijinja`.
#[derive(Debug, Clone)]
pub struct ChatTemplate {
    template: String,
    bos_token: Option<String>,
    eos_token: Option<String>,
}

fn jinja_raise_exception(msg: String) -> std::result::Result<String, JinjaError> {
    Err(JinjaError::new(ErrorKind::InvalidOperation, msg))
}

impl ChatTemplate {
    /// Builds a [`ChatTemplate`] directly from a Jinja2 template string and optional special tokens.
    pub fn from_raw(
        template: impl Into<String>,
        bos_token: Option<String>,
        eos_token: Option<String>,
    ) -> Self {
        Self {
            template: template.into(),
            bos_token,
            eos_token,
        }
    }

    /// Loads `tokenizer_config.json` from `model_dir` and extracts the default chat template.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        Self::from_tokenizer_config(&model_dir.join("tokenizer_config.json"))
    }

    /// Parses a `tokenizer_config.json` file and extracts `chat_template`, `bos_token`, and `eos_token`.
    pub fn from_tokenizer_config(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| MnemosyneError::InvalidParameter {
            name: "tokenizer_config",
            reason: format!("failed to read {}: {e}", path.display()),
        })?;
        let parsed: TokenizerConfigJson =
            serde_json::from_str(&raw).map_err(|e| MnemosyneError::InvalidParameter {
                name: "tokenizer_config",
                reason: format!("invalid JSON in {}: {e}", path.display()),
            })?;

        let template = match parsed.chat_template {
            Some(ChatTemplateSpec::Single(t)) => t,
            Some(ChatTemplateSpec::NamedList(list)) => list
                .iter()
                .find(|entry| entry.name == "default")
                .or_else(|| list.first())
                .map(|entry| entry.template.clone())
                .ok_or_else(|| MnemosyneError::InvalidParameter {
                    name: "chat_template",
                    reason: format!("{} defines an empty chat_template list", path.display()),
                })?,
            None => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "chat_template",
                    reason: format!("{} does not contain `chat_template`", path.display()),
                });
            }
        };

        Ok(Self {
            template,
            bos_token: parsed.bos_token.map(SpecialTokenField::into_string),
            eos_token: parsed.eos_token.map(SpecialTokenField::into_string),
        })
    }

    /// Renders `messages` into the prompt string expected by the model tokenizer.
    pub fn render(&self, messages: &[ChatMessage], add_generation_prompt: bool) -> Result<String> {
        let mut env = Environment::new();
        env.add_function("raise_exception", jinja_raise_exception);
        env.add_template("chat", &self.template)
            .map_err(|e| MnemosyneError::InvalidParameter {
                name: "chat_template",
                reason: format!("failed to compile chat template: {e}"),
            })?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| MnemosyneError::InvalidParameter {
                name: "chat_template",
                reason: format!("failed to fetch compiled chat template: {e}"),
            })?;

        let ctx = context! {
            messages => messages,
            add_generation_prompt => add_generation_prompt,
            bos_token => self.bos_token.as_deref().unwrap_or(""),
            eos_token => self.eos_token.as_deref().unwrap_or(""),
        };
        tmpl.render(ctx)
            .map_err(|e| MnemosyneError::InvalidParameter {
                name: "chat_template",
                reason: format!("chat template rendering failed: {e}"),
            })
    }
}
