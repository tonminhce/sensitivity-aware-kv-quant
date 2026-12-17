//! Explicit decoder-only Transformer neural network modules.

use std::sync::Arc;
use std::time::Instant;

use mnemosyne_core::{DType, MemoryCategory, MemoryLedger, MnemosyneError, Result, Tensor};
use mnemosyne_cpu::{
    RopeConfig, RopePositions, ScratchWorkspace, add, embedding_lookup, linear, mul, rmsnorm, rope,
    silu,
};
use mnemosyne_quant::{
    QuantizedTensor, embedding_lookup_low_precision, embedding_lookup_quantized,
    linear_low_precision, linear_quantized,
};

use crate::config::TransformerConfig;
use crate::kv::ManagedKvCache;
use crate::kv_cache::{KvCache, LayerKvCache};

fn record_elapsed_us(slot: Option<(&mut u64, Instant)>) {
    if let Some((acc, t0)) = slot {
        *acc += u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
    }
}

/// Unified weight matrix storage supporting dense (`F32`, `F16`, `BF16`)
/// and GGML block-quantized (`Q8_0`, `Q4_0`) matrices without permanent FP32 expansion.
#[derive(Debug, Clone)]
pub enum WeightMatrix {
    /// Standard dense 2D tensor (`DType::F32`, `DType::F16`, or `DType::BF16`).
    Tensor(Tensor),
    /// Block-quantized 2D matrix (`Q8_0` or `Q4_0`).
    Quantized(QuantizedTensor),
}

impl WeightMatrix {
    /// Returns number of matrix rows (`out_features` or `vocab_size`).
    pub fn rows(&self) -> usize {
        match self {
            Self::Tensor(t) => t.shape().dims()[0],
            Self::Quantized(q) => q.rows(),
        }
    }

    /// Returns number of matrix columns (`in_features` or `hidden_size`).
    pub fn cols(&self) -> usize {
        match self {
            Self::Tensor(t) => t.shape().dims()[1],
            Self::Quantized(q) => q.cols(),
        }
    }

    /// Canonical dtype label (`"f32"`, `"f16"`, `"bf16"`, `"q8_0"`, `"q4_0"`).
    pub fn dtype_label(&self) -> &'static str {
        match self {
            Self::Tensor(t) => t.dtype().name(),
            Self::Quantized(q) => q.format().as_str(),
        }
    }

    /// Returns `true` when `other` points to the same shared backing buffer.
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Tensor(a), Self::Tensor(b)) => a.shares_storage_with(b),
            (Self::Quantized(a), Self::Quantized(b)) => a.shares_storage_with(b),
            _ => false,
        }
    }

    /// Returns the number of live handles sharing this weight matrix's backing buffer.
    pub fn storage_ref_count(&self) -> usize {
        match self {
            Self::Tensor(t) => t.storage_ref_count(),
            Self::Quantized(q) => q.storage_ref_count(),
        }
    }
}

/// Token embedding table `[vocab_size, hidden_size]`.
#[derive(Debug, Clone)]
pub struct Embedding {
    /// Embedding weight matrix of shape `[vocab_size, hidden_size]`.
    pub weight: WeightMatrix,
}

impl Embedding {
    /// Creates a new `Embedding` layer wrapping dense `weight` (`[vocab_size, hidden_size]`).
    pub fn new(weight: Tensor) -> Result<Self> {
        Self::from_weight_matrix(WeightMatrix::Tensor(weight))
    }

    /// Creates a new `Embedding` layer from a dense or quantized [`WeightMatrix`].
    pub fn from_weight_matrix(weight: WeightMatrix) -> Result<Self> {
        if let WeightMatrix::Tensor(ref t) = weight {
            if t.rank() != 2 {
                return Err(MnemosyneError::ShapeRankMismatch {
                    expected: 2,
                    actual: t.rank(),
                });
            }
            if !matches!(t.dtype(), DType::F32 | DType::F16 | DType::BF16) {
                return Err(MnemosyneError::UnsupportedDType {
                    dtype: t.dtype(),
                    operation: "Embedding::from_weight_matrix",
                });
            }
        }
        Ok(Self { weight })
    }

    /// Performs integer token embedding lookup returning `[..., hidden_size]`.
    pub fn forward(
        &self,
        indices: &Tensor,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        match &self.weight {
            WeightMatrix::Tensor(t) if t.dtype() == DType::F32 => {
                embedding_lookup(t, indices, category, ledger)
            }
            WeightMatrix::Tensor(t) => embedding_lookup_low_precision(t, indices, category, ledger),
            WeightMatrix::Quantized(q) => embedding_lookup_quantized(q, indices, category, ledger),
        }
    }
}

/// Root-Mean-Square Layer Normalization (`x * rsqrt(mean(x^2) + eps) * weight`).
#[derive(Debug, Clone)]
pub struct RmsNorm {
    /// Scale vector `[hidden_size]`.
    pub weight: Tensor,
    /// Stability constant $\epsilon > 0$.
    pub eps: f32,
}

impl RmsNorm {
    /// Creates an `RmsNorm` layer.
    pub fn new(weight: Tensor, eps: f32) -> Result<Self> {
        if weight.rank() != 1 {
            return Err(MnemosyneError::ShapeRankMismatch {
                expected: 1,
                actual: weight.rank(),
            });
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "eps",
                reason: format!("RmsNorm eps must be finite and > 0, got {eps}"),
            });
        }
        Ok(Self { weight, eps })
    }

    /// Normalizes `x` over its trailing dimension.
    pub fn forward(
        &self,
        x: &Tensor,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        rmsnorm(x, Some(&self.weight), self.eps, category, ledger)
    }
}

/// Linear projection `x @ weight^T (+ bias)` with `[out_features, in_features]` weights.
#[derive(Debug, Clone)]
pub struct Linear {
    /// Weight matrix `[out_features, in_features]` (`F32`, `F16`, `BF16`, `Q8_0`, or `Q4_0`).
    pub weight: WeightMatrix,
    /// Optional bias vector `[out_features]`.
    pub bias: Option<Tensor>,
}

impl Linear {
    /// Creates a `Linear` layer validating dense 2D weight and optional 1D bias.
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        Self::from_weight_matrix(WeightMatrix::Tensor(weight), bias)
    }

    /// Creates a `Linear` layer from a dense or quantized [`WeightMatrix`] and optional bias.
    pub fn from_weight_matrix(weight: WeightMatrix, bias: Option<Tensor>) -> Result<Self> {
        if let WeightMatrix::Tensor(ref t) = weight {
            if t.rank() != 2 {
                return Err(MnemosyneError::ShapeRankMismatch {
                    expected: 2,
                    actual: t.rank(),
                });
            }
            if !matches!(t.dtype(), DType::F32 | DType::F16 | DType::BF16) {
                return Err(MnemosyneError::UnsupportedDType {
                    dtype: t.dtype(),
                    operation: "Linear::from_weight_matrix",
                });
            }
        }
        let out_features = weight.rows();
        if let Some(ref b) = bias {
            if b.rank() != 1 {
                return Err(MnemosyneError::ShapeRankMismatch {
                    expected: 1,
                    actual: b.rank(),
                });
            }
            if b.shape().dims()[0] != out_features {
                return Err(MnemosyneError::IncompatibleShape {
                    from: b.shape().dims().to_vec(),
                    to: vec![out_features],
                    reason: "linear bias length must match weight out_features".to_string(),
                });
            }
        }
        Ok(Self { weight, bias })
    }

    /// Applies `linear(x, weight, bias)` using the weight's native representation.
    pub fn forward(
        &self,
        x: &Tensor,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        match &self.weight {
            WeightMatrix::Tensor(w) if w.dtype() == DType::F32 => {
                linear(x, w, self.bias.as_ref(), category, ledger)
            }
            WeightMatrix::Tensor(w) => {
                linear_low_precision(x, w, self.bias.as_ref(), category, ledger)
            }
            WeightMatrix::Quantized(q) => {
                linear_quantized(x, q, self.bias.as_ref(), category, ledger)
            }
        }
    }
}

/// Gated `SwiGLU` feed-forward network: `down(silu(gate(x)) * up(x))`.
#[derive(Debug, Clone)]
pub struct SwiGluMlp {
    /// Gate projection `[intermediate_size, hidden_size]`.
    pub gate_proj: Linear,
    /// Up projection `[intermediate_size, hidden_size]`.
    pub up_proj: Linear,
    /// Down projection `[hidden_size, intermediate_size]`.
    pub down_proj: Linear,
}

impl SwiGluMlp {
    /// Forward pass through `SwiGLU`.
    pub fn forward(
        &self,
        x: &Tensor,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        self.forward_profiled(x, category, ledger, None)
    }

    /// Forward pass through `SwiGLU`, optionally recording stage timings.
    pub fn forward_profiled(
        &self,
        x: &Tensor,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
        mut profile: Option<&mut ForwardProfile>,
    ) -> Result<Tensor> {
        let t_gu = profile.as_ref().map(|_| Instant::now());
        let gate = self.gate_proj.forward(x, category, ledger)?;
        let gate_act = silu(&gate, category, ledger)?;
        drop(gate);
        let up = self.up_proj.forward(x, category, ledger)?;
        let hidden = mul(&gate_act, &up, category, ledger)?;
        drop(gate_act);
        drop(up);
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_gu)
                .map(|(p, t)| (&mut p.mlp_gate_up_us, t)),
        );
        let t_dn = profile.as_ref().map(|_| Instant::now());
        let out = self.down_proj.forward(&hidden, category, ledger)?;
        record_elapsed_us(profile.zip(t_dn).map(|(p, t)| (&mut p.mlp_down_us, t)));
        Ok(out)
    }
}

/// Multi-head / Grouped-Query Attention with `SplitHalf` `RoPE` and KV cache.
#[derive(Debug, Clone)]
pub struct GroupedQueryAttention {
    /// Query projection `[n_heads * head_dim, hidden_size]`.
    pub q_proj: Linear,
    /// Key projection `[n_kv_heads * head_dim, hidden_size]`.
    pub k_proj: Linear,
    /// Value projection `[n_kv_heads * head_dim, hidden_size]`.
    pub v_proj: Linear,
    /// Output projection `[hidden_size, n_heads * head_dim]`.
    pub o_proj: Linear,
    /// Number of query heads.
    pub n_heads: usize,
    /// Number of key/value heads.
    pub n_kv_heads: usize,
    /// Per-head feature width.
    pub head_dim: usize,
    /// Rotary embedding hyperparameters.
    pub rope_config: RopeConfig,
    /// Optional per-head Query `RMSNorm` applied before `RoPE` (`Qwen3`).
    pub q_norm: Option<RmsNorm>,
    /// Optional per-head Key `RMSNorm` applied before `RoPE` (`Qwen3`).
    pub k_norm: Option<RmsNorm>,
    /// Whether `RoPE` is applied on this layer (`false` for `SmolLM3` `NoPE` layers).
    pub apply_rope: bool,
}

impl GroupedQueryAttention {
    /// Forward pass updating `kv_cache` with newly projected keys/values.
    pub fn forward(
        &self,
        x: &Tensor,
        kv_cache: &mut LayerKvCache,
        scratch: &mut ScratchWorkspace,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        self.forward_profiled(x, kv_cache, scratch, category, ledger, None)
    }

    /// Forward pass updating `kv_cache`, optionally recording per-operator timings.
    #[allow(clippy::too_many_lines)]
    pub fn forward_profiled(
        &self,
        x: &Tensor,
        kv_cache: &mut LayerKvCache,
        scratch: &mut ScratchWorkspace,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
        mut profile: Option<&mut ForwardProfile>,
    ) -> Result<Tensor> {
        let dims = x.shape().dims();
        if dims.len() != 3 || dims[0] != 1 {
            return Err(MnemosyneError::IncompatibleShape {
                from: dims.to_vec(),
                to: vec![
                    1,
                    dims.get(1).copied().unwrap_or(0),
                    dims.get(2).copied().unwrap_or(0),
                ],
                reason: "GroupedQueryAttention expects [1, seq_len, hidden_size]".to_string(),
            });
        }
        let seq_len = dims[1];

        let t_qkv = profile.as_ref().map(|_| Instant::now());
        let q_raw = self.q_proj.forward(x, category, ledger)?;
        let k_raw = self.k_proj.forward(x, category, ledger)?;
        let v_raw = self.v_proj.forward(x, category, ledger)?;
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_qkv)
                .map(|(p, t)| (&mut p.qkv_proj_us, t)),
        );

        let q_shaped = q_raw.reshape([1, seq_len, self.n_heads, self.head_dim])?;
        let k_shaped = k_raw.reshape([1, seq_len, self.n_kv_heads, self.head_dim])?;
        let v_4d = v_raw
            .reshape([1, seq_len, self.n_kv_heads, self.head_dim])?
            .transpose(1, 2)?;
        drop(q_raw);
        drop(k_raw);
        drop(v_raw);

        let q_normed = if let Some(ref qn) = self.q_norm {
            let t_qn = profile.as_ref().map(|_| Instant::now());
            let out = qn.forward(&q_shaped, category, ledger)?;
            record_elapsed_us(
                profile
                    .as_deref_mut()
                    .zip(t_qn)
                    .map(|(p, t)| (&mut p.rmsnorm_us, t)),
            );
            drop(q_shaped);
            out
        } else {
            q_shaped
        };
        let k_normed = if let Some(ref kn) = self.k_norm {
            let t_kn = profile.as_ref().map(|_| Instant::now());
            let out = kn.forward(&k_shaped, category, ledger)?;
            record_elapsed_us(
                profile
                    .as_deref_mut()
                    .zip(t_kn)
                    .map(|(p, t)| (&mut p.rmsnorm_us, t)),
            );
            drop(k_shaped);
            out
        } else {
            k_shaped
        };
        let q_4d = q_normed.transpose(1, 2)?;
        let k_4d = k_normed.transpose(1, 2)?;

        let past_len = kv_cache.seq_len();
        let (q_rot, k_rot) = if self.apply_rope {
            let t_rope = profile.as_ref().map(|_| Instant::now());
            let qr = rope(
                &q_4d,
                RopePositions::Offset(past_len),
                self.rope_config,
                category,
                ledger,
            )?;
            let kr = rope(
                &k_4d,
                RopePositions::Offset(past_len),
                self.rope_config,
                category,
                ledger,
            )?;
            record_elapsed_us(
                profile
                    .as_deref_mut()
                    .zip(t_rope)
                    .map(|(p, t)| (&mut p.rope_us, t)),
            );
            drop(q_4d);
            drop(k_4d);
            (qr, kr)
        } else {
            (q_4d, k_4d)
        };

        let t_app = profile.as_ref().map(|_| Instant::now());
        let _ = kv_cache.append(&k_rot, &v_4d)?;
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_app)
                .map(|(p, t)| (&mut p.kv_append_us, t)),
        );
        drop(k_rot);
        drop(v_4d);

        let t_sdpa = profile.as_ref().map(|_| Instant::now());
        let attn = kv_cache.sdpa_with_scratch(&q_rot, past_len, None, scratch, category, ledger)?;
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_sdpa)
                .map(|(p, t)| (&mut p.sdpa_us, t)),
        );
        drop(q_rot);

        let merged = attn
            .transpose(1, 2)?
            .reshape([1, seq_len, self.n_heads * self.head_dim])?;
        drop(attn);
        let t_o = profile.as_ref().map(|_| Instant::now());
        let out = self.o_proj.forward(&merged, category, ledger)?;
        record_elapsed_us(profile.zip(t_o).map(|(p, t)| (&mut p.o_proj_us, t)));
        Ok(out)
    }

    /// Forward pass updating a unified [`ManagedKvCache`] layer using monotonic `rope_position()`.
    #[allow(clippy::too_many_lines)]
    pub fn forward_with_managed_kv_profiled(
        &self,
        layer_idx: usize,
        x: &Tensor,
        kv_cache: &mut ManagedKvCache,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
        mut profile: Option<&mut ForwardProfile>,
    ) -> Result<Tensor> {
        let dims = x.shape().dims();
        if dims.len() != 3 || dims[0] != 1 {
            return Err(MnemosyneError::IncompatibleShape {
                from: dims.to_vec(),
                to: vec![
                    1,
                    dims.get(1).copied().unwrap_or(0),
                    dims.get(2).copied().unwrap_or(0),
                ],
                reason: "GroupedQueryAttention expects [1, seq_len, hidden_size]".to_string(),
            });
        }
        let seq_len = dims[1];

        let t_qkv = profile.as_ref().map(|_| Instant::now());
        let q_raw = self.q_proj.forward(x, category, ledger)?;
        let k_raw = self.k_proj.forward(x, category, ledger)?;
        let v_raw = self.v_proj.forward(x, category, ledger)?;
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_qkv)
                .map(|(p, t)| (&mut p.qkv_proj_us, t)),
        );

        let q_shaped = q_raw.reshape([1, seq_len, self.n_heads, self.head_dim])?;
        let k_shaped = k_raw.reshape([1, seq_len, self.n_kv_heads, self.head_dim])?;
        let v_4d = v_raw
            .reshape([1, seq_len, self.n_kv_heads, self.head_dim])?
            .transpose(1, 2)?;
        drop(q_raw);
        drop(k_raw);
        drop(v_raw);

        let q_normed = if let Some(ref qn) = self.q_norm {
            let t_qn = profile.as_ref().map(|_| Instant::now());
            let out = qn.forward(&q_shaped, category, ledger)?;
            record_elapsed_us(
                profile
                    .as_deref_mut()
                    .zip(t_qn)
                    .map(|(p, t)| (&mut p.rmsnorm_us, t)),
            );
            drop(q_shaped);
            out
        } else {
            q_shaped
        };
        let k_normed = if let Some(ref kn) = self.k_norm {
            let t_kn = profile.as_ref().map(|_| Instant::now());
            let out = kn.forward(&k_shaped, category, ledger)?;
            record_elapsed_us(
                profile
                    .as_deref_mut()
                    .zip(t_kn)
                    .map(|(p, t)| (&mut p.rmsnorm_us, t)),
            );
            drop(k_shaped);
            out
        } else {
            k_shaped
        };
        let q_4d = q_normed.transpose(1, 2)?;
        let k_4d = k_normed.transpose(1, 2)?;

        let past_rope_pos = kv_cache.layer_rope_position(layer_idx);
        let (q_rot, k_rot) = if self.apply_rope {
            let t_rope = profile.as_ref().map(|_| Instant::now());
            let qr = rope(
                &q_4d,
                RopePositions::Offset(past_rope_pos),
                self.rope_config,
                category,
                ledger,
            )?;
            let kr = rope(
                &k_4d,
                RopePositions::Offset(past_rope_pos),
                self.rope_config,
                category,
                ledger,
            )?;
            record_elapsed_us(
                profile
                    .as_deref_mut()
                    .zip(t_rope)
                    .map(|(p, t)| (&mut p.rope_us, t)),
            );
            drop(q_4d);
            drop(k_4d);
            (qr, kr)
        } else {
            (q_4d, k_4d)
        };

        let t_sdpa = profile.as_ref().map(|_| Instant::now());
        let attn =
            kv_cache.append_and_attend_layer(layer_idx, &q_rot, &k_rot, &v_4d, category, ledger)?;
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_sdpa)
                .map(|(p, t)| (&mut p.sdpa_us, t)),
        );
        drop(q_rot);
        drop(k_rot);
        drop(v_4d);

        let merged = attn
            .transpose(1, 2)?
            .reshape([1, seq_len, self.n_heads * self.head_dim])?;
        drop(attn);
        let t_o = profile.as_ref().map(|_| Instant::now());
        let out = self.o_proj.forward(&merged, category, ledger)?;
        record_elapsed_us(profile.zip(t_o).map(|(p, t)| (&mut p.o_proj_us, t)));
        Ok(out)
    }
}

/// Pre-norm decoder block (`RMSNorm -> GQA + Residual -> RMSNorm -> SwiGLU + Residual`).
#[derive(Debug, Clone)]
pub struct DecoderLayer {
    /// Pre-attention normalization.
    pub input_layernorm: RmsNorm,
    /// Self-attention block.
    pub self_attn: GroupedQueryAttention,
    /// Post-attention / pre-MLP normalization.
    pub post_attention_layernorm: RmsNorm,
    /// Feed-forward MLP block.
    pub mlp: SwiGluMlp,
}

impl DecoderLayer {
    /// Forward pass through one decoder layer.
    pub fn forward(
        &self,
        x: &Tensor,
        kv_cache: &mut LayerKvCache,
        scratch: &mut ScratchWorkspace,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        self.forward_profiled(x, kv_cache, scratch, category, ledger, None)
    }

    /// Forward pass through one decoder layer, optionally recording operator timings.
    pub fn forward_profiled(
        &self,
        x: &Tensor,
        kv_cache: &mut LayerKvCache,
        scratch: &mut ScratchWorkspace,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
        mut profile: Option<&mut ForwardProfile>,
    ) -> Result<Tensor> {
        let t_norm1 = profile.as_ref().map(|_| Instant::now());
        let normed = self.input_layernorm.forward(x, category, ledger)?;
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_norm1)
                .map(|(p, t)| (&mut p.rmsnorm_us, t)),
        );
        let attn_out = self.self_attn.forward_profiled(
            &normed,
            kv_cache,
            scratch,
            category,
            ledger,
            profile.as_deref_mut(),
        )?;
        drop(normed);
        let t_res1 = profile.as_ref().map(|_| Instant::now());
        let h = add(x, &attn_out, category, ledger)?;
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_res1)
                .map(|(p, t)| (&mut p.residual_add_us, t)),
        );
        drop(attn_out);

        let t_norm2 = profile.as_ref().map(|_| Instant::now());
        let post_norm = self
            .post_attention_layernorm
            .forward(&h, category, ledger)?;
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_norm2)
                .map(|(p, t)| (&mut p.rmsnorm_us, t)),
        );
        let mlp_out =
            self.mlp
                .forward_profiled(&post_norm, category, ledger, profile.as_deref_mut())?;
        drop(post_norm);
        let t_res2 = profile.as_ref().map(|_| Instant::now());
        let out = add(&h, &mlp_out, category, ledger)?;
        record_elapsed_us(
            profile
                .zip(t_res2)
                .map(|(p, t)| (&mut p.residual_add_us, t)),
        );
        Ok(out)
    }

    /// Forward pass through one decoder layer backed by a [`ManagedKvCache`].
    pub fn forward_with_managed_kv_profiled(
        &self,
        layer_idx: usize,
        x: &Tensor,
        kv_cache: &mut ManagedKvCache,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
        mut profile: Option<&mut ForwardProfile>,
    ) -> Result<Tensor> {
        let t_norm1 = profile.as_ref().map(|_| Instant::now());
        let normed = self.input_layernorm.forward(x, category, ledger)?;
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_norm1)
                .map(|(p, t)| (&mut p.rmsnorm_us, t)),
        );
        let attn_out = self.self_attn.forward_with_managed_kv_profiled(
            layer_idx,
            &normed,
            kv_cache,
            category,
            ledger,
            profile.as_deref_mut(),
        )?;
        drop(normed);
        let t_res1 = profile.as_ref().map(|_| Instant::now());
        let h = add(x, &attn_out, category, ledger)?;
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_res1)
                .map(|(p, t)| (&mut p.residual_add_us, t)),
        );
        drop(attn_out);

        let t_norm2 = profile.as_ref().map(|_| Instant::now());
        let post_norm = self
            .post_attention_layernorm
            .forward(&h, category, ledger)?;
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_norm2)
                .map(|(p, t)| (&mut p.rmsnorm_us, t)),
        );
        let mlp_out =
            self.mlp
                .forward_profiled(&post_norm, category, ledger, profile.as_deref_mut())?;
        drop(post_norm);
        let t_res2 = profile.as_ref().map(|_| Instant::now());
        let out = add(&h, &mlp_out, category, ledger)?;
        record_elapsed_us(
            profile
                .zip(t_res2)
                .map(|(p, t)| (&mut p.residual_add_us, t)),
        );
        Ok(out)
    }
}

/// Cumulative per-component forward-pass timing breakdown in microseconds.
#[derive(Debug, Clone, Default)]
pub struct ForwardProfile {
    /// Cumulative token embedding lookup time (`us`).
    pub embed_us: u64,
    /// Cumulative `RMSNorm` time across input, post-attention, and final norms (`us`).
    pub rmsnorm_us: u64,
    /// Cumulative Q/K/V linear projection time (`us`).
    pub qkv_proj_us: u64,
    /// Cumulative `RoPE` rotation time (`us`).
    pub rope_us: u64,
    /// Cumulative KV-cache append time (`us`).
    pub kv_append_us: u64,
    /// Cumulative scaled dot-product attention time (`us`).
    pub sdpa_us: u64,
    /// Cumulative attention output projection (`o_proj`) time (`us`).
    pub o_proj_us: u64,
    /// Cumulative residual addition time (`us`).
    pub residual_add_us: u64,
    /// Cumulative `SwiGLU` gate + `SiLU` + up + mul time (`us`).
    pub mlp_gate_up_us: u64,
    /// Cumulative `SwiGLU` down projection time (`us`).
    pub mlp_down_us: u64,
    /// Cumulative final LM-head projection time (`us`).
    pub lm_head_us: u64,
    /// Number of forward passes accumulated into this profile.
    pub steps: usize,
}

impl ForwardProfile {
    /// Sum of accounted operator timings across all forward components (`us`).
    pub const fn total_us(&self) -> u64 {
        self.embed_us
            + self.rmsnorm_us
            + self.qkv_proj_us
            + self.rope_us
            + self.kv_append_us
            + self.sdpa_us
            + self.o_proj_us
            + self.residual_add_us
            + self.mlp_gate_up_us
            + self.mlp_down_us
            + self.lm_head_us
    }
}

/// Recorded intermediate tensors for layer-by-layer PyTorch/HF parity checks.
#[derive(Debug, Clone)]
pub struct ForwardTrace {
    /// Output of `embed_tokens` `[1, seq_len, hidden_size]`.
    pub embed_out: Tensor,
    /// Output of each decoder layer `[1, seq_len, hidden_size]`.
    pub layer_outputs: Vec<Tensor>,
    /// Output of final `norm` before `lm_head` `[1, seq_len, hidden_size]`.
    pub final_norm_out: Tensor,
}

/// Complete decoder-only Transformer model.
#[derive(Debug, Clone)]
pub struct TransformerModel {
    /// Model configuration.
    pub config: TransformerConfig,
    /// Token embedding table.
    pub embed_tokens: Embedding,
    /// Stack of `config.num_hidden_layers` decoder layers.
    pub layers: Vec<DecoderLayer>,
    /// Final `RmsNorm` applied prior to `lm_head`.
    pub norm: RmsNorm,
    /// Language model output projection (`lm_head`). May share storage with `embed_tokens`.
    pub lm_head: Linear,
}

impl TransformerModel {
    /// Constructs a `TransformerModel` after validating configuration and layer counts.
    pub fn new(
        config: TransformerConfig,
        embed_tokens: Embedding,
        layers: Vec<DecoderLayer>,
        norm: RmsNorm,
        lm_head: Linear,
    ) -> Result<Self> {
        config.validate()?;
        if layers.len() != config.num_hidden_layers {
            return Err(MnemosyneError::InvalidParameter {
                name: "num_hidden_layers",
                reason: format!(
                    "expected {} decoder layers, got {}",
                    config.num_hidden_layers,
                    layers.len()
                ),
            });
        }
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
        })
    }

    /// Returns `true` when `lm_head` and `embed_tokens` share the exact same `Arc` storage.
    pub fn has_tied_embeddings(&self) -> bool {
        self.embed_tokens
            .weight
            .shares_storage_with(&self.lm_head.weight)
    }

    /// Executes forward pass for `token_ids`, updating `kv_cache`.
    ///
    /// When `last_token_only` is `true`, only the final token position is projected
    /// through `lm_head` (returning `[1, 1, vocab_size]`), avoiding unnecessary
    /// `[seq_len, vocab_size]` compute during autoregressive prompt prefill.
    pub fn forward_tokens(
        &self,
        token_ids: &[i32],
        kv_cache: &mut KvCache,
        record_trace: bool,
        last_token_only: bool,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<(Tensor, Option<ForwardTrace>)> {
        self.forward_tokens_profiled(
            token_ids,
            kv_cache,
            record_trace,
            last_token_only,
            ledger,
            None,
        )
    }

    /// Executes forward pass while optionally accumulating operator timings into `profile`.
    #[allow(clippy::too_many_lines)]
    pub fn forward_tokens_profiled(
        &self,
        token_ids: &[i32],
        kv_cache: &mut KvCache,
        record_trace: bool,
        last_token_only: bool,
        ledger: &Arc<MemoryLedger>,
        mut profile: Option<&mut ForwardProfile>,
    ) -> Result<(Tensor, Option<ForwardTrace>)> {
        if token_ids.is_empty() {
            return Err(MnemosyneError::InvalidShape {
                reason: "TransformerModel::forward_tokens requires at least 1 token".to_string(),
            });
        }
        if kv_cache.num_layers() != self.layers.len() {
            return Err(MnemosyneError::InvalidParameter {
                name: "kv_cache",
                reason: format!(
                    "KvCache layer count {} does not match model {}",
                    kv_cache.num_layers(),
                    self.layers.len()
                ),
            });
        }

        let seq_len = token_ids.len();
        let t_emb = profile.as_ref().map(|_| Instant::now());
        let ids_tensor = Tensor::from_vec_i32(
            token_ids.to_vec(),
            [1, seq_len],
            MemoryCategory::Activations,
            ledger,
        )?;
        let mut hidden =
            self.embed_tokens
                .forward(&ids_tensor, MemoryCategory::Activations, ledger)?;
        drop(ids_tensor);
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_emb)
                .map(|(p, t)| (&mut p.embed_us, t)),
        );

        let embed_out = if record_trace {
            Some(hidden.clone())
        } else {
            None
        };
        let mut layer_outputs = if record_trace {
            Vec::with_capacity(self.layers.len())
        } else {
            Vec::new()
        };

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let (layer_cache, scratch) = kv_cache.layer_and_scratch_mut(layer_idx).ok_or(
                MnemosyneError::InvalidParameter {
                    name: "layer_idx",
                    reason: "missing KvCache layer".to_string(),
                },
            )?;
            hidden = layer.forward_profiled(
                &hidden,
                layer_cache,
                scratch,
                MemoryCategory::Activations,
                ledger,
                profile.as_deref_mut(),
            )?;
            if record_trace {
                layer_outputs.push(hidden.clone());
            }
        }

        let t_fn = profile.as_ref().map(|_| Instant::now());
        let final_norm = self
            .norm
            .forward(&hidden, MemoryCategory::Activations, ledger)?;
        drop(hidden);
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_fn)
                .map(|(p, t)| (&mut p.rmsnorm_us, t)),
        );

        let trace = embed_out.map(|e| ForwardTrace {
            embed_out: e,
            layer_outputs,
            final_norm_out: final_norm.clone(),
        });

        let head_in = if last_token_only && seq_len > 1 {
            final_norm.narrow(1, seq_len - 1, 1)?
        } else {
            final_norm
        };
        let t_head = profile.as_ref().map(|_| Instant::now());
        let logits = self
            .lm_head
            .forward(&head_in, MemoryCategory::Activations, ledger)?;
        if let Some(prof) = profile {
            record_elapsed_us(t_head.map(|t| (&mut prof.lm_head_us, t)));
            prof.steps += 1;
        }
        Ok((logits, trace))
    }

    /// Prefill / forward returning logits `[1, seq_len, vocab_size]` across all prompt positions.
    pub fn forward_prefill_all_logits(
        &self,
        token_ids: &[i32],
        kv_cache: &mut KvCache,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        let (logits, _) = self.forward_tokens(token_ids, kv_cache, false, false, ledger)?;
        Ok(logits)
    }

    /// Prefill / decode step returning only the next-token logits vector `[vocab_size]`.
    pub fn forward_next_token_logits(
        &self,
        token_ids: &[i32],
        kv_cache: &mut KvCache,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        self.forward_next_token_logits_profiled(token_ids, kv_cache, ledger, None)
    }

    /// Prefill / decode step returning `[vocab_size]` logits and accumulating operator profile timings.
    pub fn forward_next_token_logits_profiled(
        &self,
        token_ids: &[i32],
        kv_cache: &mut KvCache,
        ledger: &Arc<MemoryLedger>,
        profile: Option<&mut ForwardProfile>,
    ) -> Result<Tensor> {
        let (logits_3d, _) =
            self.forward_tokens_profiled(token_ids, kv_cache, false, true, ledger, profile)?;
        logits_3d.reshape([self.config.vocab_size])
    }

    /// Executes forward pass for `token_ids` against any [`ManagedKvCache`] mode
    /// (contiguous, paged, quantized/KIVI, or `SnapKV`).
    #[allow(clippy::too_many_lines)]
    pub fn forward_tokens_with_cache(
        &self,
        token_ids: &[i32],
        kv_cache: &mut ManagedKvCache,
        last_token_only: bool,
        ledger: &Arc<MemoryLedger>,
        mut profile: Option<&mut ForwardProfile>,
    ) -> Result<Tensor> {
        if token_ids.is_empty() {
            return Err(MnemosyneError::InvalidShape {
                reason: "TransformerModel::forward_tokens_with_cache requires >= 1 token"
                    .to_string(),
            });
        }
        if kv_cache.num_layers() != self.layers.len() {
            return Err(MnemosyneError::InvalidParameter {
                name: "kv_cache",
                reason: format!(
                    "ManagedKvCache layer count {} does not match model {}",
                    kv_cache.num_layers(),
                    self.layers.len()
                ),
            });
        }

        let seq_len = token_ids.len();
        let t_emb = profile.as_ref().map(|_| Instant::now());
        let ids_tensor = Tensor::from_vec_i32(
            token_ids.to_vec(),
            [1, seq_len],
            MemoryCategory::Activations,
            ledger,
        )?;
        let mut hidden =
            self.embed_tokens
                .forward(&ids_tensor, MemoryCategory::Activations, ledger)?;
        drop(ids_tensor);
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_emb)
                .map(|(p, t)| (&mut p.embed_us, t)),
        );

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward_with_managed_kv_profiled(
                layer_idx,
                &hidden,
                kv_cache,
                MemoryCategory::Activations,
                ledger,
                profile.as_deref_mut(),
            )?;
        }

        let t_fn = profile.as_ref().map(|_| Instant::now());
        let final_norm = self
            .norm
            .forward(&hidden, MemoryCategory::Activations, ledger)?;
        drop(hidden);
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_fn)
                .map(|(p, t)| (&mut p.rmsnorm_us, t)),
        );

        let head_in = if last_token_only && seq_len > 1 {
            final_norm.narrow(1, seq_len - 1, 1)?
        } else {
            final_norm
        };
        let t_head = profile.as_ref().map(|_| Instant::now());
        let logits = self
            .lm_head
            .forward(&head_in, MemoryCategory::Activations, ledger)?;
        if let Some(prof) = profile {
            record_elapsed_us(t_head.map(|t| (&mut prof.lm_head_us, t)));
            prof.steps += 1;
        }
        Ok(logits)
    }

    /// Runs `forward_tokens_with_cache` returning `[vocab_size]` logits for the final token.
    pub fn forward_next_token_logits_with_cache(
        &self,
        token_ids: &[i32],
        kv_cache: &mut ManagedKvCache,
        ledger: &Arc<MemoryLedger>,
        profile: Option<&mut ForwardProfile>,
    ) -> Result<Tensor> {
        let logits_3d =
            self.forward_tokens_with_cache(token_ids, kv_cache, true, ledger, profile)?;
        logits_3d.reshape([self.config.vocab_size])
    }

    /// Runs chunked prefill (`chunks(chunk_size)`) bounding activation scratch to
    /// `O(chunk_size * hidden_size)` and returning final `[vocab_size]` logits.
    pub fn prefill_chunked(
        &self,
        token_ids: &[i32],
        chunk_size: usize,
        kv_cache: &mut ManagedKvCache,
        ledger: &Arc<MemoryLedger>,
        mut profile: Option<&mut ForwardProfile>,
    ) -> Result<Tensor> {
        if token_ids.is_empty() {
            return Err(MnemosyneError::InvalidShape {
                reason: "TransformerModel::prefill_chunked requires >= 1 token".to_string(),
            });
        }
        if chunk_size == 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "chunk_size",
                reason: "chunk_size must be > 0".to_string(),
            });
        }
        if token_ids.len() <= chunk_size {
            return self.forward_next_token_logits_with_cache(token_ids, kv_cache, ledger, profile);
        }

        let chunks: Vec<&[i32]> = token_ids.chunks(chunk_size).collect();
        for &chunk in &chunks[..chunks.len() - 1] {
            let hidden = self.forward_tokens_hidden_with_cache(
                chunk,
                kv_cache,
                ledger,
                profile.as_deref_mut(),
            )?;
            drop(hidden);
        }
        self.forward_next_token_logits_with_cache(
            chunks[chunks.len() - 1],
            kv_cache,
            ledger,
            profile,
        )
    }

    fn forward_tokens_hidden_with_cache(
        &self,
        token_ids: &[i32],
        kv_cache: &mut ManagedKvCache,
        ledger: &Arc<MemoryLedger>,
        mut profile: Option<&mut ForwardProfile>,
    ) -> Result<Tensor> {
        let seq_len = token_ids.len();
        let t_emb = profile.as_ref().map(|_| Instant::now());
        let ids_tensor = Tensor::from_vec_i32(
            token_ids.to_vec(),
            [1, seq_len],
            MemoryCategory::Activations,
            ledger,
        )?;
        let mut hidden =
            self.embed_tokens
                .forward(&ids_tensor, MemoryCategory::Activations, ledger)?;
        drop(ids_tensor);
        record_elapsed_us(
            profile
                .as_deref_mut()
                .zip(t_emb)
                .map(|(p, t)| (&mut p.embed_us, t)),
        );
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward_with_managed_kv_profiled(
                layer_idx,
                &hidden,
                kv_cache,
                MemoryCategory::Activations,
                ledger,
                profile.as_deref_mut(),
            )?;
        }
        if let Some(prof) = profile {
            prof.steps += 1;
        }
        Ok(hidden)
    }
}
