//! Executed Phase 8 verification for IO-aware tiled online-softmax attention.
//!
//! Verifies:
//! 1. `PyTorch` parity across causal/non-causal MHA/GQA, non-square `Q != K`,
//!    chunked `past_len > 0`, non-contiguous transpose/narrow views, additive masks,
//!    and `NaN` / `+inf` / all-masked `-inf` edge semantics.
//! 2. Both `ScalarReference` and SIMD+Rayon fast tiled tiers across multiple tile sizes.
//! 3. Strict `O(block_q * block_kv)` `MemoryLedger` scratch bounds independent of sequence length.
//! 4. End-to-end `TransformerModel` parity between `AttentionMode::StandardSdpa`
//!    and `AttentionMode::TiledOnlineSoftmax` (plus chunked vs full prefill).

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError, Tensor};
use mnemosyne_cpu::{
    ExecutionConfig, KernelTier, RopeConfig, RopePairing, TiledAttentionConfig,
    scaled_dot_product_attention, set_execution_config, tiled_scaled_dot_product_attention,
};
use mnemosyne_nn::{
    AttentionMode, DecoderLayer, Embedding, GroupedQueryAttention, KvCache, Linear,
    ModelArchitecture, RmsNorm, SwiGluMlp, TransformerConfig, TransformerModel,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct FixtureFile {
    cases: Vec<OracleCase>,
}

#[derive(Debug, Deserialize)]
struct OracleCase {
    name: String,
    q: TensorSpec,
    k: TensorSpec,
    v: TensorSpec,
    attn_mask: Option<TensorSpec>,
    is_causal: bool,
    past_len: usize,
    scale: Option<f32>,
    expected: ExpectedTensor,
}

#[derive(Debug, Deserialize)]
struct TensorSpec {
    base_shape: Vec<usize>,
    base_data: Vec<JsonFloat>,
    view_ops: Vec<ViewOp>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum ViewOp {
    Transpose {
        dim0: usize,
        dim1: usize,
    },
    Narrow {
        axis: usize,
        start: usize,
        len: usize,
    },
}

#[derive(Debug, Deserialize)]
struct ExpectedTensor {
    shape: Vec<usize>,
    data: Vec<JsonFloat>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum JsonFloat {
    Number(f64),
    Special(String),
}

impl JsonFloat {
    #[allow(clippy::cast_possible_truncation)]
    fn to_f32(&self) -> f32 {
        match self {
            Self::Number(v) => *v as f32,
            Self::Special(s) => match s.as_str() {
                "NaN" => f32::NAN,
                "Infinity" => f32::INFINITY,
                "-Infinity" => f32::NEG_INFINITY,
                other => panic!("unknown special float: {other}"),
            },
        }
    }
}

fn build_tensor(spec: &TensorSpec, ledger: &Arc<MemoryLedger>) -> Tensor {
    let data: Vec<f32> = spec.base_data.iter().map(JsonFloat::to_f32).collect();
    let mut t = Tensor::from_vec(
        data,
        spec.base_shape.as_slice(),
        MemoryCategory::Activations,
        ledger,
    )
    .expect("construct oracle tensor");
    for op in &spec.view_ops {
        t = match *op {
            ViewOp::Transpose { dim0, dim1 } => t.transpose(dim0, dim1).expect("transpose"),
            ViewOp::Narrow { axis, start, len } => t.narrow(axis, start, len).expect("narrow"),
        };
    }
    t
}

fn assert_approx_equal(name: &str, got: &[f32], exp: &[f32], tol: f32) {
    assert_eq!(got.len(), exp.len(), "{name}: length mismatch");
    let mut max_abs = 0.0_f32;
    for (idx, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        if e.is_nan() {
            assert!(g.is_nan(), "{name}[{idx}]: expected NaN, got {g}");
        } else if e.is_infinite() {
            assert_eq!(g, e, "{name}[{idx}]: infinity mismatch");
        } else {
            let diff = (g - e).abs();
            max_abs = max_abs.max(diff);
            assert!(
                diff <= tol,
                "{name}[{idx}]: diff={diff} exceeds tol={tol} (got={g}, exp={e})"
            );
        }
    }
}

#[test]
fn pytorch_phase8_tiled_attention_parity_across_tiers_and_tile_sizes() {
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("phase8_tiled_attn_oracle.json");
    let raw = fs::read_to_string(&fixture_path).expect("read phase8 oracle fixture");
    let fixture: FixtureFile = serde_json::from_str(&raw).expect("parse phase8 oracle fixture");
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));

    let configs = [
        TiledAttentionConfig {
            block_q: 2,
            block_kv: 3,
        },
        TiledAttentionConfig::default(),
    ];

    for case in &fixture.cases {
        let q = build_tensor(&case.q, &ledger);
        let k = build_tensor(&case.k, &ledger);
        let v = build_tensor(&case.v, &ledger);
        let mask = case.attn_mask.as_ref().map(|m| build_tensor(m, &ledger));
        let expected: Vec<f32> = case.expected.data.iter().map(JsonFloat::to_f32).collect();

        let std_out = scaled_dot_product_attention(
            &q,
            &k,
            &v,
            mask.as_ref(),
            case.is_causal,
            case.past_len,
            case.scale,
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("standard sdpa");
        assert_approx_equal(
            &format!("{}::std", case.name),
            &std_out.to_vec_f32().expect("std vec"),
            &expected,
            1e-5,
        );

        for &tier in &[
            KernelTier::ScalarReference,
            mnemosyne_cpu::dispatch::detect_best_tier(),
        ] {
            set_execution_config(ExecutionConfig {
                tier: Some(tier),
                num_threads: Some(2),
            });
            for cfg in configs {
                let got = tiled_scaled_dot_product_attention(
                    &q,
                    &k,
                    &v,
                    mask.as_ref(),
                    case.is_causal,
                    case.past_len,
                    case.scale,
                    cfg,
                    MemoryCategory::Activations,
                    &ledger,
                )
                .expect("tiled sdpa");
                assert_eq!(got.shape().dims(), case.expected.shape.as_slice());
                assert_approx_equal(
                    &format!("{}::{tier}::{}x{}", case.name, cfg.block_q, cfg.block_kv),
                    &got.to_vec_f32().expect("got vec"),
                    &expected,
                    1e-5,
                );
            }
        }
    }

    set_execution_config(ExecutionConfig::default());
}

#[test]
#[allow(clippy::too_many_lines)]
fn tiled_attention_enforces_constant_scratch_budget_and_handles_empty_dims() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let seq = 256_usize;
    let d = 16_usize;
    let q_data = vec![0.05_f32; seq * d];
    let q = Tensor::from_vec(
        q_data.clone(),
        [1, 1, seq, d],
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("q");
    let k = Tensor::from_vec(
        q_data.clone(),
        [1, 1, seq, d],
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("k");
    let v =
        Tensor::from_vec(q_data, [1, 1, seq, d], MemoryCategory::Activations, &ledger).expect("v");

    let base_bytes = ledger.snapshot().expect("snap").total_bytes;
    let out_bytes = seq * d * 4;
    let cfg = TiledAttentionConfig {
        block_q: 8,
        block_kv: 16,
    };
    let scratch_bytes = cfg.block_q * cfg.block_kv * 4; // 512 B < 256 * 4 = 1024 B

    // Limit budget strictly above tiled scratch + output, but BELOW standard O(K)-scratch?
    // Verify via ledger peak_bytes difference explicitly:
    set_execution_config(ExecutionConfig {
        tier: Some(KernelTier::ScalarReference),
        num_threads: Some(1),
    });
    let tight_ledger = Arc::new(MemoryLedger::new(MemoryBudget::new(
        base_bytes + out_bytes + scratch_bytes,
    )));
    let qt = Tensor::from_vec(
        vec![0.05_f32; seq * d],
        [1, 1, seq, d],
        MemoryCategory::Activations,
        &tight_ledger,
    )
    .expect("qt");
    let kt = Tensor::from_vec(
        vec![0.05_f32; seq * d],
        [1, 1, seq, d],
        MemoryCategory::Activations,
        &tight_ledger,
    )
    .expect("kt");
    let vt = Tensor::from_vec(
        vec![0.05_f32; seq * d],
        [1, 1, seq, d],
        MemoryCategory::Activations,
        &tight_ledger,
    )
    .expect("vt");

    let tiled_out = tiled_scaled_dot_product_attention(
        &qt,
        &kt,
        &vt,
        None,
        true,
        0,
        None,
        cfg,
        MemoryCategory::Activations,
        &tight_ledger,
    )
    .expect("fits strictly under O(Br*Bc) budget");
    assert_eq!(tiled_out.shape().dims(), &[1, 1, seq, d]);
    drop(tiled_out);

    // Standard O(K) SDPA needs seq * 4 = 1024 B scratch > 512 B remaining -> rejected!
    let err = scaled_dot_product_attention(
        &qt,
        &kt,
        &vt,
        None,
        true,
        0,
        None,
        MemoryCategory::Activations,
        &tight_ledger,
    )
    .unwrap_err();
    assert!(matches!(err, MnemosyneError::MemoryBudgetExceeded { .. }));

    // Also test kv_len == 0 -> NaN, q_len == 0 -> empty, invalid tile config
    let q0 = Tensor::zeros(
        [1, 2, 0, d],
        mnemosyne_core::DType::F32,
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("q0");
    let k0 = Tensor::zeros(
        [1, 2, 0, d],
        mnemosyne_core::DType::F32,
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("k0");
    let v0 = Tensor::zeros(
        [1, 2, 0, d],
        mnemosyne_core::DType::F32,
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("v0");
    let out_empty = tiled_scaled_dot_product_attention(
        &q0,
        &k,
        &v,
        None,
        true,
        0,
        None,
        cfg,
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("q_len=0");
    assert_eq!(out_empty.numel(), 0);
    let q_small = Tensor::from_vec(
        vec![1.0; 2 * 3 * d],
        [1, 2, 3, d],
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("qs");
    let out_kv0 = tiled_scaled_dot_product_attention(
        &q_small,
        &k0,
        &v0,
        None,
        false,
        0,
        None,
        cfg,
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("kv_len=0");
    assert!(
        out_kv0
            .to_vec_f32()
            .expect("vec")
            .iter()
            .all(|x| x.is_nan())
    );
    let bad_cfg = TiledAttentionConfig {
        block_q: 0,
        block_kv: 32,
    };
    let cfg_err = tiled_scaled_dot_product_attention(
        &q,
        &k,
        &v,
        None,
        true,
        0,
        None,
        bad_cfg,
        MemoryCategory::Activations,
        &ledger,
    )
    .unwrap_err();
    assert!(matches!(cfg_err, MnemosyneError::InvalidParameter { .. }));

    set_execution_config(ExecutionConfig::default());
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn transformer_tiled_attention_and_chunked_prefill_match_standard_sdpa() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let cfg = TransformerConfig {
        architecture: ModelArchitecture::Llama,
        vocab_size: 32,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 4,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        max_position_embeddings: 64,
        tie_word_embeddings: false,
        attention_bias: false,
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
        rotary_dim: 4,
        qk_norm: false,
        no_rope_layers: Vec::new(),
        rope_attention_scaling: 1.0,
    };
    let w = |shape: [usize; 2], bias: f32| -> Linear {
        let len = shape[0] * shape[1];
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.015 + bias)
            .collect();
        Linear::new(
            Tensor::from_vec(vals, shape, MemoryCategory::Weights, &ledger).expect("w"),
            None,
        )
        .expect("linear")
    };
    let emb_vals: Vec<f32> = (0..cfg.vocab_size * cfg.hidden_size)
        .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.02)
        .collect();
    let embed = Embedding::new(
        Tensor::from_vec(
            emb_vals,
            [cfg.vocab_size, cfg.hidden_size],
            MemoryCategory::Weights,
            &ledger,
        )
        .expect("emb"),
    )
    .expect("embedding");
    let norm = |b: f32| -> RmsNorm {
        RmsNorm::new(
            Tensor::from_vec(
                vec![1.0 + b; cfg.hidden_size],
                [cfg.hidden_size],
                MemoryCategory::Weights,
                &ledger,
            )
            .expect("nw"),
            cfg.rms_norm_eps,
        )
        .expect("rmsnorm")
    };

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let off = (l as f32) * 0.001;
        layers.push(DecoderLayer {
            input_layernorm: norm(off),
            self_attn: GroupedQueryAttention {
                q_proj: w(
                    [cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size],
                    off,
                ),
                k_proj: w(
                    [cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size],
                    -off,
                ),
                v_proj: w(
                    [cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size],
                    off * 0.5,
                ),
                o_proj: w(
                    [cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim],
                    0.0,
                ),
                n_heads: cfg.num_attention_heads,
                n_kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                rope_config: RopeConfig {
                    rotary_dim: cfg.head_dim,
                    base_theta: cfg.rope_theta,
                    pairing: RopePairing::SplitHalf,
                    attention_scaling: 1.0,
                },
                q_norm: None,
                k_norm: None,
                apply_rope: true,
            },
            post_attention_layernorm: norm(-off),
            mlp: SwiGluMlp {
                gate_proj: w([cfg.intermediate_size, cfg.hidden_size], off),
                up_proj: w([cfg.intermediate_size, cfg.hidden_size], -off),
                down_proj: w([cfg.hidden_size, cfg.intermediate_size], 0.0),
            },
        });
    }
    let model = TransformerModel::new(
        cfg.clone(),
        embed,
        layers,
        norm(0.0),
        w([cfg.vocab_size, cfg.hidden_size], 0.0),
    )
    .expect("model");

    let tokens = vec![1_i32, 5, 12, 7, 19, 3, 25, 11, 8, 14, 2, 9];
    let mut kv_std = KvCache::new(&cfg, 64, &ledger).expect("kv_std");
    kv_std.set_attention_mode(AttentionMode::StandardSdpa);
    let std_logits = model
        .forward_next_token_logits(&tokens, &mut kv_std, &ledger)
        .expect("std logits")
        .to_vec_f32()
        .expect("vec");

    let mut kv_tiled = KvCache::new(&cfg, 64, &ledger).expect("kv_tiled");
    kv_tiled.set_attention_mode(AttentionMode::TiledOnlineSoftmax);
    // Chunked prefill across boundaries (5 + 4 + 3 = 12) + 1 decode step:
    for chunk in [&tokens[..5], &tokens[5..9], &tokens[9..]] {
        let _ = model
            .forward_next_token_logits(chunk, &mut kv_tiled, &ledger)
            .expect("chunk");
    }
    let std_next = model
        .forward_next_token_logits(&[17_i32], &mut kv_std, &ledger)
        .expect("std dec")
        .to_vec_f32()
        .expect("vec");
    let tiled_next = model
        .forward_next_token_logits(&[17_i32], &mut kv_tiled, &ledger)
        .expect("tiled dec")
        .to_vec_f32()
        .expect("vec");

    let mut kv_tiled_full = KvCache::new(&cfg, 64, &ledger).expect("kv_full");
    kv_tiled_full.set_attention_mode(AttentionMode::TiledOnlineSoftmax);
    let tiled_full_logits = model
        .forward_next_token_logits(&tokens, &mut kv_tiled_full, &ledger)
        .expect("tiled full")
        .to_vec_f32()
        .expect("vec");

    assert_approx_equal(
        "prefill_std_vs_tiled",
        &tiled_full_logits,
        &std_logits,
        1e-5,
    );
    assert_approx_equal("decode_std_vs_chunked_tiled", &tiled_next, &std_next, 1e-5);
}
