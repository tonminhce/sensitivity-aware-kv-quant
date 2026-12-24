//! Builds a [`TransformerModel`] from the named tensors of a checkpoint.

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use mnemosyne_core::{MemoryLedger, Result, Tensor};
use mnemosyne_cpu::RopeConfig;
use mnemosyne_nn::{
    DecoderLayer, Embedding, GroupedQueryAttention, Linear, RmsNorm, SwiGluMlp, TransformerConfig,
    TransformerModel, WeightMatrix,
};

use crate::hf_loader::{LoadedModel, ModelLoadStats};

/// Tensor names of a checkpoint format.
///
/// The names from `input_norm` on are relative to a layer and have no `.weight` suffix.
pub(crate) struct TensorNames {
    pub(crate) embedding: &'static str,
    pub(crate) final_norm: &'static str,
    pub(crate) lm_head: &'static str,
    /// Text in front of the layer index.
    pub(crate) layer_prefix: &'static str,
    pub(crate) input_norm: &'static str,
    pub(crate) q_proj: &'static str,
    pub(crate) k_proj: &'static str,
    pub(crate) v_proj: &'static str,
    /// Q, K and V stacked in one matrix.
    pub(crate) fused_qkv: &'static str,
    pub(crate) o_proj: &'static str,
    pub(crate) q_norm: &'static str,
    pub(crate) k_norm: &'static str,
    pub(crate) post_attention_norm: &'static str,
    pub(crate) gate_proj: &'static str,
    pub(crate) up_proj: &'static str,
    /// Gate and up projection stacked in one matrix. Used when there is no `gate_proj`.
    pub(crate) fused_gate_up: &'static str,
    pub(crate) down_proj: &'static str,
}

/// A checkpoint that can load tensors by name.
pub(crate) trait WeightSource {
    const NAMES: TensorNames;

    /// Whether the checkpoint has the tensor `name`.
    fn contains(&self, name: &str) -> bool;

    /// Loads a vector of `len` elements as `F32`.
    fn load_vector(&self, name: &str, len: usize, ledger: &Arc<MemoryLedger>) -> Result<Tensor>;

    /// Loads some `rows` of the matrix `name`, whose full size is `shape`.
    fn load_rows(
        &self,
        name: &str,
        shape: [usize; 2],
        rows: Range<usize>,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<WeightMatrix>;
}

/// Loads all weights of `source` and builds the model described by `cfg`.
pub(crate) fn assemble_model<S: WeightSource>(
    source: &S,
    cfg: TransformerConfig,
    rope_config: RopeConfig,
    started: Instant,
    ledger: &Arc<MemoryLedger>,
) -> Result<LoadedModel> {
    let mut assembler = Assembler {
        source,
        cfg: &cfg,
        rope_config,
        ledger,
        tensors_loaded: 0,
    };
    let embedding = assembler.matrix(S::NAMES.embedding, cfg.vocab_size, cfg.hidden_size)?;
    let embed_tokens = Embedding::from_weight_matrix(embedding.clone())?;
    let norm = assembler.norm(S::NAMES.final_norm, cfg.hidden_size)?;
    let lm_head = if source.contains(S::NAMES.lm_head) {
        assembler.matrix(S::NAMES.lm_head, cfg.vocab_size, cfg.hidden_size)?
    } else {
        embedding
    };
    let lm_head = Linear::from_weight_matrix(lm_head, None)?;
    let layers = (0..cfg.num_hidden_layers)
        .map(|idx| assembler.layer(idx))
        .collect::<Result<Vec<_>>>()?;
    let tensors_loaded = assembler.tensors_loaded;

    let model = TransformerModel::new(cfg, embed_tokens, layers, norm, lm_head)?;
    let stats = ModelLoadStats {
        elapsed: started.elapsed(),
        tensors_loaded,
        weights_bytes: ledger.snapshot()?.weights_bytes,
        tied_embeddings: model.has_tied_embeddings(),
    };
    Ok(LoadedModel { model, stats })
}

struct Assembler<'a, S> {
    source: &'a S,
    cfg: &'a TransformerConfig,
    rope_config: RopeConfig,
    ledger: &'a Arc<MemoryLedger>,
    tensors_loaded: usize,
}

impl<S: WeightSource> Assembler<'_, S> {
    fn matrix(&mut self, name: &str, rows: usize, cols: usize) -> Result<WeightMatrix> {
        self.tensors_loaded += 1;
        self.source
            .load_rows(name, [rows, cols], 0..rows, self.ledger)
    }

    fn vector(&mut self, name: &str, len: usize) -> Result<Tensor> {
        self.tensors_loaded += 1;
        self.source.load_vector(name, len, self.ledger)
    }

    fn norm(&mut self, name: &str, len: usize) -> Result<RmsNorm> {
        RmsNorm::new(self.vector(name, len)?, self.cfg.rms_norm_eps)
    }

    /// Loads the normalization of the Queries or Keys, if the model has one.
    fn qk_norm(&mut self, name: &str) -> Result<Option<RmsNorm>> {
        if self.cfg.qk_norm || self.source.contains(name) {
            Ok(Some(self.norm(name, self.cfg.head_dim)?))
        } else {
            Ok(None)
        }
    }

    /// Loads `{prefix}.weight` and, if it exists, `{prefix}.bias`.
    fn linear_with_bias(&mut self, prefix: &str, rows: usize, cols: usize) -> Result<Linear> {
        let weight = self.matrix(&format!("{prefix}.weight"), rows, cols)?;
        let bias_name = format!("{prefix}.bias");
        let bias = if self.source.contains(&bias_name) {
            Some(self.vector(&bias_name, rows)?)
        } else {
            None
        };
        Linear::from_weight_matrix(weight, bias)
    }

    fn linear(&mut self, name: &str, rows: usize, cols: usize) -> Result<Linear> {
        Linear::from_weight_matrix(self.matrix(name, rows, cols)?, None)
    }

    /// Loads some rows of a matrix that holds several stacked projections.
    fn stacked(&self, name: &str, shape: [usize; 2], rows: Range<usize>) -> Result<Linear> {
        Linear::from_weight_matrix(self.source.load_rows(name, shape, rows, self.ledger)?, None)
    }

    fn layer(&mut self, idx: usize) -> Result<DecoderLayer> {
        let cfg = self.cfg;
        let names = S::NAMES;
        let prefix = |name: &str| format!("{}{idx}.{name}", names.layer_prefix);
        let weight = |name: &str| format!("{}.weight", prefix(name));
        let hidden = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let mlp_dim = cfg.intermediate_size;

        let input_layernorm = self.norm(&weight(names.input_norm), hidden)?;

        let qkv = weight(names.fused_qkv);
        let (q_proj, k_proj, v_proj) = if self.source.contains(&qkv) {
            self.tensors_loaded += 1;
            let shape = [q_dim + 2 * kv_dim, hidden];
            (
                self.stacked(&qkv, shape, 0..q_dim)?,
                self.stacked(&qkv, shape, q_dim..q_dim + kv_dim)?,
                self.stacked(&qkv, shape, q_dim + kv_dim..shape[0])?,
            )
        } else {
            (
                self.linear_with_bias(&prefix(names.q_proj), q_dim, hidden)?,
                self.linear_with_bias(&prefix(names.k_proj), kv_dim, hidden)?,
                self.linear_with_bias(&prefix(names.v_proj), kv_dim, hidden)?,
            )
        };
        let self_attn = GroupedQueryAttention {
            q_proj,
            k_proj,
            v_proj,
            o_proj: self.linear_with_bias(&prefix(names.o_proj), hidden, q_dim)?,
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rope_config: self.rope_config,
            q_norm: self.qk_norm(&weight(names.q_norm))?,
            k_norm: self.qk_norm(&weight(names.k_norm))?,
            apply_rope: cfg.layer_uses_rope(idx),
        };

        let post_attention_layernorm = self.norm(&weight(names.post_attention_norm), hidden)?;

        let gate = weight(names.gate_proj);
        let gate_up = weight(names.fused_gate_up);
        let (gate_proj, up_proj) = if !self.source.contains(&gate) && self.source.contains(&gate_up)
        {
            self.tensors_loaded += 1;
            let shape = [2 * mlp_dim, hidden];
            (
                self.stacked(&gate_up, shape, 0..mlp_dim)?,
                self.stacked(&gate_up, shape, mlp_dim..shape[0])?,
            )
        } else {
            (
                self.linear(&gate, mlp_dim, hidden)?,
                self.linear(&weight(names.up_proj), mlp_dim, hidden)?,
            )
        };
        let mlp = SwiGluMlp {
            gate_proj,
            up_proj,
            down_proj: self.linear(&weight(names.down_proj), hidden, mlp_dim)?,
        };
        Ok(DecoderLayer {
            input_layernorm,
            self_attn,
            post_attention_layernorm,
            mlp,
        })
    }
}
