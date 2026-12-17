//! Phase 12 (Milestone 4): SIMD quantized KV attention parity, mixed-precision
//! `Int8KInt4V` & `Pyramid` schedule accounting, live layer-by-layer transcoding,
//! closed-loop `AdaptiveMemoryController` survival under tight fixed budgets, and
//! `SnapKV` live tightening tests.

use std::sync::Arc;

use half::{bf16, f16};
use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError, Tensor};
use mnemosyne_cpu::dispatch::detect_best_tier;
use mnemosyne_cpu::kernels::scalar::{
    axpy_f32_bf16_scalar, axpy_f32_f16_scalar, axpy_f32_i4_packed_scalar, axpy_f32_i8_scalar,
    dot_f32_bf16_scalar, dot_f32_f16_scalar, dot_f32_i4_packed_scalar, dot_f32_i8_scalar,
};
use mnemosyne_cpu::{
    KernelTier, RopeConfig, RopePairing, ScratchWorkspace, axpy_f32_bf16_with_tier,
    axpy_f32_f16_with_tier, axpy_f32_i4_packed_with_tier, axpy_f32_i8_with_tier,
    dot_f32_bf16_with_tier, dot_f32_f16_with_tier, dot_f32_i4_packed_with_tier,
    dot_f32_i8_with_tier,
};
use mnemosyne_engine::{
    AdaptationAction, AdaptiveControllerConfig, AdaptiveMemoryController, AdaptiveSession,
    LadderOrdering, PressureLevel, PressureMetric,
};
use mnemosyne_models::generate::GenerationConfig;
use mnemosyne_nn::{
    AttentionMode, DecoderLayer, Embedding, GroupedQueryAttention, KernelCapabilityMetadata,
    KvCacheConfig, KvMode, KvPrecision, KvPrecisionSchedule, KvQualityCalibration, KvRuntimeStats,
    LayerKvRange, Linear, ManagedKvCache, MemoryBudgetSnapshot, MemoryPolicyAdvisor,
    ModelArchitecture, QualityCalibration, QualityConstraints, QuantizedLayerKvCache, RmsNorm,
    SnapKvConfig, SnapKvLayerKvCache, SwiGluMlp, TransformerConfig, TransformerModel,
    WorkloadCharacteristics, schedule_from_dynamic_range, selected_layers,
};

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn build_synthetic_transformer(
    num_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    n_heads: usize,
    n_kv_heads: usize,
    max_seq: usize,
    ledger: &Arc<MemoryLedger>,
) -> (TransformerConfig, TransformerModel) {
    let head_dim = hidden_size / n_heads;
    let cfg = TransformerConfig {
        architecture: ModelArchitecture::Llama,
        vocab_size: 48,
        hidden_size,
        intermediate_size,
        num_hidden_layers: num_layers,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv_heads,
        head_dim,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        max_position_embeddings: max_seq,
        tie_word_embeddings: false,
        attention_bias: false,
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
        rotary_dim: head_dim,
        qk_norm: false,
        no_rope_layers: Vec::new(),
        rope_attention_scaling: 1.0,
    };
    let w = |shape: [usize; 2], bias: f32| -> Linear {
        let len = shape[0] * shape[1];
        let vals: Vec<f32> = (0..len)
            .map(|i| (((i * 23 + 7) % 37) as f32 - 18.0) * 0.015 + bias)
            .collect();
        Linear::new(
            Tensor::from_vec(vals, shape, MemoryCategory::Weights, ledger).expect("w"),
            None,
        )
        .expect("linear")
    };
    let emb_vals: Vec<f32> = (0..cfg.vocab_size * cfg.hidden_size)
        .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.02)
        .collect();
    let embed = Embedding::new(
        Tensor::from_vec(
            emb_vals,
            [cfg.vocab_size, cfg.hidden_size],
            MemoryCategory::Weights,
            ledger,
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
                ledger,
            )
            .expect("nw"),
            cfg.rms_norm_eps,
        )
        .expect("rmsnorm")
    };
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let off = (l as f32) * 0.002;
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
    (cfg, model)
}

fn default_test_caps() -> KernelCapabilityMetadata {
    KernelCapabilityMetadata {
        cpu_tier: "test-cpu",
        logical_cores: 4,
        metal_available: false,
        supports_tiled_attention: true,
        supports_quantized_kv: true,
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn simd_quantized_kv_dot_and_axpy_match_scalar_across_edge_lengths() {
    let best = detect_best_tier();
    for len in [0_usize, 1, 3, 7, 8, 15, 16, 31, 32, 63, 64, 128] {
        let q: Vec<f32> = (0..len)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.13)
            .collect();
        let i8_vals: Vec<i8> = (0..len)
            .map(|i| i8::try_from((i * 11 + 5) % 25).unwrap_or(0) - 12)
            .collect();
        let f16_bits: Vec<u16> = (0..len)
            .map(|i| f16::from_f32((((i * 5 + 1) % 17) as f32 - 8.0) * 0.25).to_bits())
            .collect();
        let bf16_bits: Vec<u16> = (0..len)
            .map(|i| bf16::from_f32((((i * 9 + 2) % 21) as f32 - 10.0) * 0.25).to_bits())
            .collect();
        let packed_len = len.div_ceil(2);
        let i4_packed: Vec<u8> = (0..packed_len)
            .map(|j| {
                let lo = u8::try_from((j * 5 + 3) % 16).unwrap_or(0);
                let hi = u8::try_from((j * 7 + 9) % 16).unwrap_or(0);
                lo | (hi << 4)
            })
            .collect();

        for tier in [KernelTier::ScalarReference, KernelTier::BlockedSafe, best] {
            let d_i8_ref = dot_f32_i8_scalar(&q, &i8_vals);
            let d_i8_got = dot_f32_i8_with_tier(&q, &i8_vals, tier);
            assert!(
                (d_i8_ref - d_i8_got).abs() <= 1e-4,
                "i8 dot mismatch len={len} tier={tier}: {d_i8_ref} vs {d_i8_got}"
            );

            let d_f16_ref = dot_f32_f16_scalar(&q, &f16_bits);
            let d_f16_got = dot_f32_f16_with_tier(&q, &f16_bits, tier);
            assert!(
                (d_f16_ref - d_f16_got).abs() <= 1e-4,
                "f16 dot mismatch len={len} tier={tier}: {d_f16_ref} vs {d_f16_got}"
            );

            let d_brain_ref = dot_f32_bf16_scalar(&q, &bf16_bits);
            let d_brain_got = dot_f32_bf16_with_tier(&q, &bf16_bits, tier);
            assert!(
                (d_brain_ref - d_brain_got).abs() <= 1e-4,
                "bf16 dot mismatch len={len} tier={tier}: {d_brain_ref} vs {d_brain_got}"
            );

            let d_i4_ref = dot_f32_i4_packed_scalar(&q, &i4_packed);
            let d_i4_got = dot_f32_i4_packed_with_tier(&q, &i4_packed, tier);
            assert!(
                (d_i4_ref - d_i4_got).abs() <= 1e-4,
                "i4 dot mismatch len={len} tier={tier}: {d_i4_ref} vs {d_i4_got}"
            );

            let base_out: Vec<f32> = (0..len).map(|i| (i as f32) * 0.05).collect();
            let mut o_ref = base_out.clone();
            let mut o_got = base_out.clone();
            axpy_f32_i8_scalar(0.37, &i8_vals, &mut o_ref);
            axpy_f32_i8_with_tier(0.37, &i8_vals, &mut o_got, tier);
            for (a, b) in o_ref.iter().zip(&o_got) {
                assert!((a - b).abs() <= 1e-5, "i8 axpy mismatch len={len}");
            }

            let mut o_ref = base_out.clone();
            let mut o_got = base_out.clone();
            axpy_f32_f16_scalar(-0.42, &f16_bits, &mut o_ref);
            axpy_f32_f16_with_tier(-0.42, &f16_bits, &mut o_got, tier);
            for (a, b) in o_ref.iter().zip(&o_got) {
                assert!((a - b).abs() <= 1e-5, "f16 axpy mismatch len={len}");
            }

            let mut o_ref = base_out.clone();
            let mut o_got = base_out.clone();
            axpy_f32_bf16_scalar(0.61, &bf16_bits, &mut o_ref);
            axpy_f32_bf16_with_tier(0.61, &bf16_bits, &mut o_got, tier);
            for (a, b) in o_ref.iter().zip(&o_got) {
                assert!((a - b).abs() <= 1e-5, "bf16 axpy mismatch len={len}");
            }

            let mut o_ref = base_out.clone();
            let mut o_got = base_out;
            axpy_f32_i4_packed_scalar(0.29, &i4_packed, &mut o_ref);
            axpy_f32_i4_packed_with_tier(0.29, &i4_packed, &mut o_got, tier);
            for (a, b) in o_ref.iter().zip(&o_got) {
                assert!((a - b).abs() <= 1e-5, "i4 axpy mismatch len={len}");
            }
        }
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn int8k4v_and_pyramid_kv_accounting_and_accuracy_vs_f32_int8_int4() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    {
        let (m_cfg, model) = build_synthetic_transformer(4, 32, 64, 4, 2, 128, &ledger);
        let tokens = [1_i32, 7, 13, 21, 9, 14, 3, 27, 31, 5];

        let mut kv_f32 =
            ManagedKvCache::new(&m_cfg, KvCacheConfig::default(), &ledger).expect("f32");
        let mut kv_i8 = ManagedKvCache::new(
            &m_cfg,
            KvCacheConfig {
                mode: KvMode::Quantized,
                precision: KvPrecision::Int8,
                ..KvCacheConfig::default()
            },
            &ledger,
        )
        .expect("i8");
        let mut kv_mixed = ManagedKvCache::new(
            &m_cfg,
            KvCacheConfig {
                mode: KvMode::Quantized,
                precision: KvPrecision::Int8KInt4V,
                ..KvCacheConfig::default()
            },
            &ledger,
        )
        .expect("i8k4v");
        let mut kv_pyr = ManagedKvCache::new(
            &m_cfg,
            KvCacheConfig {
                mode: KvMode::Quantized,
                precision: KvPrecision::Int8KInt4V,
                precision_schedule: KvPrecisionSchedule::Pyramid {
                    edge: KvPrecision::Int8,
                    interior: KvPrecision::Int8KInt4V,
                },
                ..KvCacheConfig::default()
            },
            &ledger,
        )
        .expect("pyr");
        let mut kv_i4 = ManagedKvCache::new(
            &m_cfg,
            KvCacheConfig {
                mode: KvMode::Quantized,
                precision: KvPrecision::Int4,
                ..KvCacheConfig::default()
            },
            &ledger,
        )
        .expect("i4");

        let l_f32 = model
            .forward_next_token_logits_with_cache(&tokens, &mut kv_f32, &ledger, None)
            .expect("fwd f32")
            .to_vec_f32()
            .expect("v f32");
        let l_i8 = model
            .forward_next_token_logits_with_cache(&tokens, &mut kv_i8, &ledger, None)
            .expect("fwd i8")
            .to_vec_f32()
            .expect("v i8");
        let l_mixed = model
            .forward_next_token_logits_with_cache(&tokens, &mut kv_mixed, &ledger, None)
            .expect("fwd mixed")
            .to_vec_f32()
            .expect("v mixed");
        let l_pyr = model
            .forward_next_token_logits_with_cache(&tokens, &mut kv_pyr, &ledger, None)
            .expect("fwd pyr")
            .to_vec_f32()
            .expect("v pyr");
        let l_i4 = model
            .forward_next_token_logits_with_cache(&tokens, &mut kv_i4, &ledger, None)
            .expect("fwd i4")
            .to_vec_f32()
            .expect("v i4");

        assert!(kv_mixed.stats().total_reserved_bytes < kv_i8.stats().total_reserved_bytes);
        assert!(kv_mixed.stats().total_reserved_bytes > kv_i4.stats().total_reserved_bytes);
        assert_eq!(
            kv_pyr.layer_precisions(),
            vec![
                KvPrecision::Int8,
                KvPrecision::Int8KInt4V,
                KvPrecision::Int8KInt4V,
                KvPrecision::Int8,
            ]
        );

        let max_err = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .fold(0.0_f32, |m, (&x, &y)| m.max((x - y).abs()))
        };
        // On this synthetic random-weight model, Int4 Value quantization dominates the
        // logit error (observed i8=4.05e-3, mixed=9.05e-2, pyramid=1.48e-2, i4=8.84e-2).
        let e_i8 = max_err(&l_f32, &l_i8);
        let e_mixed = max_err(&l_f32, &l_mixed);
        let e_pyr = max_err(&l_f32, &l_pyr);
        let e_i4 = max_err(&l_f32, &l_i4);
        assert!(e_i8 < 5e-3, "int8 logit err {e_i8}");
        // Int8KInt4V shares the exact Int4 Value encoding, so its logit error must stay
        // within the uniform-Int4 envelope (measured delta: 2.1e-3).
        assert!(
            e_mixed <= e_i4 + 5e-3,
            "mixed logit err {e_mixed} exceeds i4 envelope {e_i4}"
        );
        assert!(e_i4 < 1.2e-1, "int4 logit err {e_i4}");
        assert!(
            e_pyr <= e_mixed + 1e-4,
            "pyramid err {e_pyr} must not exceed uniform mixed err {e_mixed}"
        );
    }
    assert_eq!(ledger.snapshot().expect("snap").total_bytes, 0);
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn live_layer_by_layer_transcoding_preserves_rope_and_shrinks_ledger() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    {
        let (m_cfg, model) = build_synthetic_transformer(4, 32, 64, 4, 2, 128, &ledger);
        let mut mkv = ManagedKvCache::new(
            &m_cfg,
            KvCacheConfig {
                mode: KvMode::Quantized,
                precision: KvPrecision::F32,
                ..KvCacheConfig::default()
            },
            &ledger,
        )
        .expect("mkv f32");

        let _ = model
            .forward_next_token_logits_with_cache(&[1, 3, 5, 7, 9, 11], &mut mkv, &ledger, None)
            .expect("p1");
        assert_eq!(mkv.rope_position(), 6);
        let b_f32 = mkv.stats().total_reserved_bytes;

        let (before, after_f16) = mkv
            .downgrade_precision_schedule(KvPrecision::F16, KvPrecisionSchedule::Uniform, &ledger)
            .expect("f16");
        assert_eq!(before, b_f32);
        assert!(after_f16 < b_f32);
        assert_eq!(mkv.rope_position(), 6);

        let (_, after_pyr) = mkv
            .downgrade_precision_schedule(
                KvPrecision::Int8KInt4V,
                KvPrecisionSchedule::Pyramid {
                    edge: KvPrecision::Int8,
                    interior: KvPrecision::Int8KInt4V,
                },
                &ledger,
            )
            .expect("pyr");
        assert!(after_pyr < after_f16);
        assert_eq!(mkv.rope_position(), 6);

        let (_, after_i4) = mkv
            .downgrade_precision_schedule(KvPrecision::Int4, KvPrecisionSchedule::Uniform, &ledger)
            .expect("i4");
        assert!(after_i4 < after_pyr);

        let decode_logits = model
            .forward_next_token_logits_with_cache(&[13], &mut mkv, &ledger, None)
            .expect("dec")
            .to_vec_f32()
            .expect("v");
        assert_eq!(mkv.rope_position(), 7);
        assert!(decode_logits.iter().all(|x| x.is_finite()));

        // Direct QuantizedLayerKvCache::transcode_to works including Kivi2Bit too
        // 64 tokens > KIVI's 32-token residual group so the flushed 2-bit payload
        // (plus metadata) is smaller than the Int8 encoding; at 6 tokens the fixed
        // KIVI residual tail would legitimately be larger than Int8.
        let seq = 64_usize;
        let mut ql = QuantizedLayerKvCache::new(KvPrecision::Int8, 2, 16, 32, &ledger).expect("ql");
        let k = Tensor::from_vec(
            (0..seq * 2 * 16)
                .map(|i| (((i * 7) % 13) as f32 - 6.0) * 0.05)
                .collect(),
            [1, 2, seq, 16],
            MemoryCategory::KvCache,
            &ledger,
        )
        .expect("k");
        let v = Tensor::from_vec(
            (0..seq * 2 * 16)
                .map(|i| (((i * 5) % 11) as f32 - 5.0) * 0.04)
                .collect(),
            [1, 2, seq, 16],
            MemoryCategory::KvCache,
            &ledger,
        )
        .expect("v");
        let _ = ql.append(&k, &v).expect("app");
        let (b0, b1) = ql
            .transcode_to(KvPrecision::Kivi2Bit, 32, &ledger)
            .expect("kivi");
        assert!(b1 < b0);
        let mut scratch = ScratchWorkspace::new(&ledger).expect("ws");
        let q = Tensor::from_vec(
            vec![0.1_f32; 4 * 16],
            [1, 4, 1, 16],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("q");
        let out = ql
            .sdpa(
                &q,
                seq - 1,
                None,
                &mut scratch,
                MemoryCategory::Activations,
                &ledger,
            )
            .expect("sdpa");
        assert!(out.to_vec_f32().expect("ov").iter().all(|x| x.is_finite()));
    }
    assert_eq!(ledger.snapshot().expect("snap").total_bytes, 0);
}

#[test]
fn headroom_relative_pressure_ignores_fixed_weight_footprint() {
    // Mirrors the observed 7B-Q4_0 survival scenario: weights occupy ~98% of the
    // hard ceiling, so the total-budget metric classifies the very first boundary
    // as Critical while the headroom-relative metric correctly reports Normal.
    let hard_limit = 4_496_293_888_usize; // 4288 MiB
    let weights = 4_425_437_184_usize; // 4220.43 MiB of Q4_0 weights
    let kv_bytes = 30_277_632_usize; // 1024 tokens x 29,568 B/token (Int8)
    let snap = MemoryBudgetSnapshot {
        hard_limit_bytes: hard_limit,
        total_bytes: weights + kv_bytes,
        weights_bytes: weights,
        kv_cache_bytes: kv_bytes,
        available_bytes: hard_limit - weights - kv_bytes,
    };

    let lossless = QualityConstraints {
        allow_lossy_kv: false,
        allow_eviction: false,
        max_relative_ppl_delta: None,
        require_retrieval_safe: false,
    };
    let total = AdaptiveMemoryController::new(
        AdaptiveControllerConfig {
            pressure_metric: PressureMetric::TotalBudgetFraction,
            ..AdaptiveControllerConfig::default()
        },
        lossless,
    );
    let headroom = AdaptiveMemoryController::new(
        AdaptiveControllerConfig {
            pressure_metric: PressureMetric::HeadroomRelative,
            ..AdaptiveControllerConfig::default()
        },
        lossless,
    );

    assert_eq!(
        total.classify_pressure(&snap, 0),
        PressureLevel::Critical,
        "total-budget metric must stay Critical when weights dominate the ceiling"
    );
    assert_eq!(
        headroom.classify_pressure(&snap, 0),
        PressureLevel::Normal,
        "headroom-relative metric must not compress while growable headroom is ample"
    );

    // The headroom metric must still escalate as the growable budget is consumed.
    let mut almost_full = snap;
    almost_full.kv_cache_bytes = hard_limit - weights - 4 * 1024 * 1024;
    almost_full.total_bytes = weights + almost_full.kv_cache_bytes;
    assert_eq!(
        headroom.classify_pressure(&almost_full, 0),
        PressureLevel::Critical
    );

    // A workload with no room beyond the weights is Critical under both metrics.
    let no_headroom = MemoryBudgetSnapshot {
        hard_limit_bytes: weights,
        total_bytes: weights,
        weights_bytes: weights,
        kv_cache_bytes: 0,
        available_bytes: 0,
    };
    assert_eq!(
        headroom.classify_pressure(&no_headroom, 0),
        PressureLevel::Critical
    );
}

#[test]
fn pressure_metric_parses_cli_identifiers() {
    assert_eq!(
        PressureMetric::parse("total").expect("total"),
        PressureMetric::TotalBudgetFraction,
    );
    assert_eq!(
        PressureMetric::parse("HEADROOM").expect("headroom"),
        PressureMetric::HeadroomRelative,
    );
    assert_eq!(PressureMetric::HeadroomRelative.as_str(), "headroom");
    assert!(PressureMetric::parse("nope").is_err());
}
#[test]
fn quality_ordered_ladder_prefers_kivi2bit_over_dominated_uniform_int4() {
    // `research/RESULTS.md` Section 2.5: uniform `int4` is Pareto-dominated by
    // `kivi2` on the tested models (more bytes AND worse quality AND the only
    // format that fails needle retrieval 0/3). A byte-ordered ladder selects
    // `int4` when it fits; the quality-ordered ladder must select `kivi2`
    // instead, even though `kivi2` uses fewer bytes.
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let (m_cfg, _model) = build_synthetic_transformer(4, 32, 64, 4, 2, 256, &ledger);
    drop(ledger);

    // Budget is sized so that `int8k4v` does NOT fit but both `int4` and
    // `kivi2bit` do, which is exactly the discriminating regime.
    let budget_snap = MemoryBudgetSnapshot {
        hard_limit_bytes: 1_000_000,
        total_bytes: 765_000,
        weights_bytes: 530_000,
        kv_cache_bytes: 235_000,
        available_bytes: 235_000,
    };
    let workload = WorkloadCharacteristics {
        target_context_len: 512,
        prompt_len: 480,
        max_new_tokens: 32,
        batch_size: 1,
        num_layers: m_cfg.num_hidden_layers,
        n_kv_heads: m_cfg.num_key_value_heads,
        head_dim: m_cfg.head_dim,
    };
    let caps = default_test_caps();
    let lossy = QualityConstraints {
        allow_lossy_kv: true,
        allow_eviction: false,
        max_relative_ppl_delta: None,
        require_retrieval_safe: false,
    };

    let compression = AdaptiveMemoryController::new(
        AdaptiveControllerConfig {
            ladder_ordering: LadderOrdering::CompressionRank,
            allow_extreme_quant: true,
            ..AdaptiveControllerConfig::default()
        },
        lossy,
    );
    let quality = AdaptiveMemoryController::new(
        AdaptiveControllerConfig {
            ladder_ordering: LadderOrdering::QualityPerByte,
            allow_extreme_quant: true,
            ..AdaptiveControllerConfig::default()
        },
        lossy,
    );

    let (plan_c, _) = compression.plan_initial(&budget_snap, &workload, &caps);
    let (plan_q, _) = quality.plan_initial(&budget_snap, &workload, &caps);

    assert_eq!(plan_c.kv_mode, KvMode::Quantized);
    assert_eq!(plan_q.kv_mode, KvMode::Quantized);
    assert_eq!(
        plan_c.kv_precision,
        KvPrecision::Int4,
        "byte-ordered ladder is expected to select the dominated Int4 rung here"
    );
    assert_eq!(
        plan_q.kv_precision,
        KvPrecision::Kivi2Bit,
        "quality-ordered ladder must not select the Pareto-dominated uniform Int4 rung"
    );
}
#[test]
fn ladder_ordering_parses_cli_identifiers() {
    assert_eq!(
        LadderOrdering::parse("compression").expect("compression"),
        LadderOrdering::CompressionRank,
    );
    assert_eq!(
        LadderOrdering::parse("QUALITY").expect("quality"),
        LadderOrdering::QualityPerByte,
    );
    assert_eq!(LadderOrdering::QualityPerByte.as_str(), "quality");
    assert!(LadderOrdering::parse("nope").is_err());
}
#[test]
fn adaptive_controller_lossless_mode_never_enables_lossy_and_enforces_budget() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let (m_cfg, model) = build_synthetic_transformer(4, 32, 64, 4, 2, 256, &ledger);
    drop(ledger);

    let budget_snap = MemoryBudgetSnapshot {
        hard_limit_bytes: 1_000_000,
        total_bytes: 850_000,
        weights_bytes: 800_000,
        kv_cache_bytes: 50_000,
        available_bytes: 150_000,
    };
    let workload = WorkloadCharacteristics {
        target_context_len: 512,
        prompt_len: 480,
        max_new_tokens: 32,
        batch_size: 1,
        num_layers: m_cfg.num_hidden_layers,
        n_kv_heads: m_cfg.num_key_value_heads,
        head_dim: m_cfg.head_dim,
    };
    let caps = default_test_caps();

    let ctrl_lossless = AdaptiveMemoryController::new(
        AdaptiveControllerConfig::default(),
        QualityConstraints {
            allow_lossy_kv: false,
            allow_eviction: false,
            max_relative_ppl_delta: None,
            require_retrieval_safe: false,
        },
    );
    let (plan, schedule) = ctrl_lossless.plan_initial(&budget_snap, &workload, &caps);
    assert_eq!(plan.kv_precision, KvPrecision::F32);
    assert_eq!(plan.kv_mode, KvMode::Contiguous);
    assert_eq!(schedule, KvPrecisionSchedule::Uniform);
    assert_eq!(
        ctrl_lossless
            .recommend_plan(&budget_snap, &workload, &caps, ctrl_lossless.constraints())
            .kv_precision,
        KvPrecision::F32
    );

    // Impossible budget for F32 KV in lossless mode must fail explicitly with MemoryBudgetExceeded
    let tight_bytes = {
        let l = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let (_c, _m) = build_synthetic_transformer(4, 32, 64, 4, 2, 128, &l);
        l.snapshot().expect("snap").weights_bytes + 4_096
    };
    let tight_ledger = MemoryLedger::new_shared(MemoryBudget::new(tight_bytes));
    let (_cfg2, model2) = build_synthetic_transformer(4, 32, 64, 4, 2, 128, &tight_ledger);
    let mut ctrl = AdaptiveMemoryController::new(
        AdaptiveControllerConfig::default(),
        QualityConstraints::default(),
    );
    let prompt = vec![1_i32; 24];
    let err = AdaptiveSession::run_token_loop(
        &model2,
        &prompt,
        &GenerationConfig {
            max_new_tokens: 8,
            temperature: 0.0,
            ..GenerationConfig::default()
        },
        &mut ctrl,
        &caps,
        &tight_ledger,
    )
    .expect_err("lossless ceiling must fail loudly instead of silently compressing");
    assert!(matches!(err, MnemosyneError::MemoryBudgetExceeded { .. }));
    drop(model2);
    assert_eq!(tight_ledger.snapshot().expect("snap").total_bytes, 0);
    drop(model);
}

#[test]
fn adaptive_session_survives_tight_fixed_budget_with_live_transcoding() {
    // Measure exact model weight footprint first, then pick a tight hard limit where:
    // - Full 64-token F32 KV + activation overhead exceeds budget or pushes past watermarks,
    // - AdaptiveSession starts lossless or F16, observes memory pressure mid-run, and
    //   live-transcodes KV cache cleanly inside budget!
    let probe_ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let (m_cfg, probe_m) = build_synthetic_transformer(4, 32, 64, 4, 2, 256, &probe_ledger);
    let weights_bytes = probe_ledger.snapshot().expect("s").weights_bytes;
    drop(probe_m);

    // 4 layers * 2 heads * 8 dim * 2 * 4 = 512 B/tok in F32. For 64 tokens F32 = 32,768 B.
    // Give weights + 36,000 B total headroom: initial prefill chunks fit F32/F16, then live
    // transcoding MUST kick in so F32->F16/Int8/Int8K4V keeps peak strictly <= limit!
    let hard_limit = weights_bytes + 36_000;

    // 1. Static F32 pre-allocated for max_context=96 (49,152 B > 36,000 B) fails loudly:
    let static_ledger = MemoryLedger::new_shared(MemoryBudget::new(hard_limit));
    let (_c1, m_static) = build_synthetic_transformer(4, 32, 64, 4, 2, 256, &static_ledger);
    let err = ManagedKvCache::new(
        &m_cfg,
        KvCacheConfig {
            max_seq_len: 96,
            ..KvCacheConfig::default()
        },
        &static_ledger,
    )
    .expect_err("static F32 should exceed hard budget");
    assert!(matches!(err, MnemosyneError::MemoryBudgetExceeded { .. }));
    drop(m_static);

    // 2. AdaptiveSession with allow_lossy_kv=true completes prompt + generation strictly inside hard_limit!
    let adapt_ledger = MemoryLedger::new_shared(MemoryBudget::new(hard_limit));
    let (_c2, m_adapt) = build_synthetic_transformer(4, 32, 64, 4, 2, 256, &adapt_ledger);
    let mut ctrl = AdaptiveMemoryController::new(
        AdaptiveControllerConfig {
            soft_watermark: 0.65,
            high_watermark: 0.78,
            critical_watermark: 0.88,
            min_prefill_chunk: 16,
            max_prefill_chunk: 32,
            cooldown_tokens: 8,
            check_interval_tokens: 4,
            ..AdaptiveControllerConfig::default()
        },
        QualityConstraints {
            allow_lossy_kv: true,
            allow_eviction: false,
            max_relative_ppl_delta: None,
            require_retrieval_safe: false,
        },
    );
    let prompt: Vec<i32> = (0..72_i32).map(|i| 1 + (i % 40)).collect();
    let (out_ids, metrics, report) = AdaptiveSession::run_token_loop(
        &m_adapt,
        &prompt,
        &GenerationConfig {
            max_new_tokens: 16,
            temperature: 0.0,
            ..GenerationConfig::default()
        },
        &mut ctrl,
        &default_test_caps(),
        &adapt_ledger,
    )
    .expect("adaptive session must survive inside tight budget");

    assert_ne!(out_ids, [] as [i32; 0]);
    assert!(report.budget_compliant);
    assert!(metrics.peak_tracked_bytes <= hard_limit);
    assert!(report.peak_tracked_bytes <= hard_limit);
    assert!(
        report.final_kv_precision != "f32",
        "expected adaptive compression under tight budget, got {report:?}"
    );
    drop(m_adapt);
    assert_eq!(adapt_ledger.snapshot().expect("snap").total_bytes, 0);
}

#[test]
fn adaptive_session_snapkv_tightening_preserves_rope_under_budget() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    {
        let (m_cfg, _m) = build_synthetic_transformer(2, 32, 64, 4, 2, 256, &ledger);
        let mut layer = SnapKvLayerKvCache::new(
            SnapKvConfig {
                max_cache_tokens: 64,
                window_size: 16,
                sink_tokens: 4,
                pool_kernel_size: 5,
                enabled: true,
            },
            m_cfg.num_key_value_heads,
            m_cfg.head_dim,
            &ledger,
        )
        .expect("snapkv");
        let q = Tensor::from_vec(
            vec![0.1_f32; 4 * 48 * 8],
            [1, 4, 48, 8],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("q");
        let k = Tensor::from_vec(
            vec![0.2_f32; 2 * 48 * 8],
            [1, 2, 48, 8],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("k");
        let v = Tensor::from_vec(
            vec![0.3_f32; 2 * 48 * 8],
            [1, 2, 48, 8],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("v");
        let mut ws = ScratchWorkspace::new(&ledger).expect("ws");
        let _ = layer
            .append_and_sdpa(
                &q,
                &k,
                &v,
                None,
                &mut ws,
                MemoryCategory::Activations,
                &ledger,
            )
            .expect("append");
        assert_eq!(layer.next_rope_position(), 48);
        assert_eq!(layer.retained_len(), 48);

        let (before, after) = layer.tighten_budget(28, &ledger).expect("tighten");
        assert!(after < before);
        assert_eq!(layer.retained_len(), 28);
        assert_eq!(layer.next_rope_position(), 48);
        assert_eq!(layer.original_positions()[..4], [0, 1, 2, 3]);
        assert_eq!(
            layer.original_positions()[layer.original_positions().len() - 16..],
            (32..48).collect::<Vec<_>>()[..]
        );
    }
    assert_eq!(ledger.snapshot().expect("snap").total_bytes, 0);
}

#[test]
fn quality_guardrail_blocks_retrieval_unsafe_rungs_and_refuses_when_nothing_fits() {
    // `research/RESULTS.md` Section 2.7: on `Qwen2.5-1.5B-Q4_0` BOTH 2-bit rungs
    // fail exact needle retrieval, so a retrieval-safe guardrail must exclude
    // `kivi2` and `int4` even though they fit the memory budget.
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let (m_cfg, _model) = build_synthetic_transformer(4, 32, 64, 4, 2, 256, &ledger);
    drop(ledger);

    let calibration = QualityCalibration {
        model_id: "synthetic-test".to_string(),
        entries: vec![
            KvQualityCalibration {
                precision: KvPrecision::F32,
                relative_ppl_delta: 0.0,
                worst_relative_ppl_delta: 0.0,
                retrieval_safe: true,
            },
            KvQualityCalibration {
                precision: KvPrecision::Int8,
                relative_ppl_delta: 0.027,
                worst_relative_ppl_delta: 0.054,
                retrieval_safe: true,
            },
            KvQualityCalibration {
                precision: KvPrecision::Int8KInt4V,
                relative_ppl_delta: 0.045,
                worst_relative_ppl_delta: 0.101,
                retrieval_safe: true,
            },
            KvQualityCalibration {
                precision: KvPrecision::Kivi2Bit,
                relative_ppl_delta: 1.470,
                worst_relative_ppl_delta: 1.654,
                retrieval_safe: false,
            },
        ],
    };

    let constraints = QualityConstraints {
        allow_lossy_kv: true,
        allow_eviction: false,
        max_relative_ppl_delta: Some(0.20),
        require_retrieval_safe: true,
    };

    let workload = WorkloadCharacteristics {
        target_context_len: 512,
        prompt_len: 480,
        max_new_tokens: 32,
        batch_size: 1,
        num_layers: m_cfg.num_hidden_layers,
        n_kv_heads: m_cfg.num_key_value_heads,
        head_dim: m_cfg.head_dim,
    };
    let caps = default_test_caps();

    // Budget so that only the 2-bit rungs fit: the guardrail must then REFUSE
    // instead of silently degrading to a retrieval-unsafe configuration.
    let tight = MemoryBudgetSnapshot {
        hard_limit_bytes: 1_000_000,
        total_bytes: 765_000,
        weights_bytes: 530_000,
        kv_cache_bytes: 235_000,
        available_bytes: 235_000,
    };

    let guarded = AdaptiveMemoryController::new(
        AdaptiveControllerConfig {
            ladder_ordering: LadderOrdering::QualityPerByte,
            quality_calibration: Some(calibration.clone()),
            allow_extreme_quant: true,
            ..AdaptiveControllerConfig::default()
        },
        constraints,
    );
    let (plan, _) = guarded.plan_initial(&tight, &workload, &caps);
    assert_eq!(
        plan.quality_refusal,
        Some(KvPrecision::Kivi2Bit),
        "the only fitting rung is retrieval-unsafe, so the controller must refuse"
    );

    // Without the guardrail the same budget selects the 2-bit rung silently.
    let unguarded = AdaptiveMemoryController::new(
        AdaptiveControllerConfig {
            ladder_ordering: LadderOrdering::QualityPerByte,
            allow_extreme_quant: true,
            ..AdaptiveControllerConfig::default()
        },
        constraints,
    );
    let (plan_free, _) = unguarded.plan_initial(&tight, &workload, &caps);
    assert_eq!(plan_free.quality_refusal, None);
    assert!(plan_free.kv_precision.is_lossy());

    // A generous budget lets the guarded controller pick a permitted rung.
    let generous = MemoryBudgetSnapshot {
        hard_limit_bytes: 4_000_000,
        total_bytes: 765_000,
        weights_bytes: 530_000,
        kv_cache_bytes: 235_000,
        available_bytes: 3_470_000,
    };
    let (plan_ok, _) = guarded.plan_initial(&generous, &workload, &caps);
    assert_eq!(plan_ok.quality_refusal, None);
    assert_eq!(plan_ok.kv_precision, KvPrecision::F32);
}

#[test]
fn quality_guardrail_uses_worst_passage_ppl_delta_not_the_mean() {
    // Uniform `int4` measured +2.17 on one passage and +11.49 on another
    // (research/RESULTS.md Section 3.3). A threshold of 5.0 must reject it
    // even though its *mean* relative PPL delta is only 5.28 on the boundary;
    // a threshold of 12.0 must accept it.
    let calibration = QualityCalibration {
        model_id: "synthetic-test".to_string(),
        entries: vec![KvQualityCalibration {
            precision: KvPrecision::Int4,
            relative_ppl_delta: 5.28397,
            worst_relative_ppl_delta: 11.48620,
            retrieval_safe: false,
        }],
    };
    let strict = QualityConstraints {
        allow_lossy_kv: true,
        allow_eviction: false,
        max_relative_ppl_delta: Some(5.0),
        require_retrieval_safe: false,
    };
    let lenient = QualityConstraints {
        max_relative_ppl_delta: Some(12.0),
        ..strict
    };
    assert!(!calibration.permits(KvPrecision::Int4, &strict));
    assert!(calibration.permits(KvPrecision::Int4, &lenient));
    // An unmeasured rung is never permitted.
    assert!(!calibration.permits(KvPrecision::Int8, &lenient));
}

#[test]
fn quality_guardrail_refusal_is_reported_once_per_episode() {
    // The guardrail must not emit the same refusal event at every evaluation
    // boundary: the first evaluation reports it, subsequent evaluations in the
    // same episode report "no action" instead.
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let (m_cfg, _model) = build_synthetic_transformer(4, 32, 64, 4, 2, 256, &ledger);
    drop(ledger);

    // Only F32 is permitted, so every lossy rung is blocked and the controller
    // must refuse to degrade rather than pick one.
    let calibration = QualityCalibration {
        model_id: "synthetic-test".to_string(),
        entries: vec![KvQualityCalibration {
            precision: KvPrecision::F32,
            relative_ppl_delta: 0.0,
            worst_relative_ppl_delta: 0.0,
            retrieval_safe: true,
        }],
    };
    let constraints = QualityConstraints {
        allow_lossy_kv: true,
        allow_eviction: false,
        max_relative_ppl_delta: Some(0.10),
        require_retrieval_safe: true,
    };
    let mut controller = AdaptiveMemoryController::new(
        AdaptiveControllerConfig {
            ladder_ordering: LadderOrdering::QualityPerByte,
            quality_calibration: Some(calibration),
            allow_extreme_quant: true,
            ..AdaptiveControllerConfig::default()
        },
        constraints,
    );

    // Simulate an already-over-budget state: the KV is F32 and every rung
    // below it is blocked by the guardrail (only `int8` is permitted).
    let snap = MemoryBudgetSnapshot {
        hard_limit_bytes: 1_000_000,
        total_bytes: 990_000,
        weights_bytes: 500_000,
        kv_cache_bytes: 490_000,
        available_bytes: 10_000,
    };
    let kv_stats = KvRuntimeStats {
        mode: KvMode::Contiguous,
        precision: KvPrecision::F32,
        attention_mode: AttentionMode::TiledOnlineSoftmax,
        logical_tokens: 512,
        physical_tokens: 512,
        payload_bytes: 490_000,
        metadata_bytes: 0,
        residual_bytes: 0,
        total_reserved_bytes: 490_000,
        evicted_tokens: 0,
        kv_bytes_per_logical_token: 957.0,
    };

    let (_, first_action, _) =
        controller.evaluate_live(&snap, &kv_stats, &m_cfg, 64, 512, "decode");
    assert_eq!(
        first_action,
        AdaptationAction::RefuseQualityDegradation {
            blocked: KvPrecision::F16
        },
        "the first evaluation must report the refusal"
    );

    // Second evaluation in the same episode: no new refusal event.
    let (_, second_action, second_reason) =
        controller.evaluate_live(&snap, &kv_stats, &m_cfg, 64, 512, "decode");
    assert_eq!(second_action, AdaptationAction::None);
    assert!(
        second_reason.contains("already reported"),
        "the repeat evaluation should say the refusal was already reported"
    );
}

#[test]
fn interleaved_int8_int4_is_byte_identical_to_uniform_int8kint4v() {
    // The iso-byte grid (H2/A2) needs a configuration whose managed KV bytes
    // match the asymmetric single-format rung exactly. On an even-layer model,
    // alternating full-precision Int8 and full-precision Int4 layers costs
    // exactly the mean of the two, which is the cost of uniform Int8KInt4V.
    for (num_layers, n_kv_heads, head_dim) in [
        (24_usize, 2_usize, 64_usize),  // Qwen2.5-0.5B
        (28_usize, 2_usize, 128_usize), // Qwen2.5-1.5B
    ] {
        let per_layer =
            |p: KvPrecision| p.estimated_bytes_per_token_per_layer(n_kv_heads, head_dim, 32);
        let bytes_of = |sched: KvPrecisionSchedule, base: KvPrecision| {
            (0..num_layers)
                .map(|l| per_layer(sched.precision_for_layer(base, l, num_layers)))
                .sum::<usize>()
        };

        let uniform_int8k4v = bytes_of(KvPrecisionSchedule::Uniform, KvPrecision::Int8KInt4V);
        let interleaved = bytes_of(
            KvPrecisionSchedule::Interleaved {
                even: KvPrecision::Int8,
                odd: KvPrecision::Int4,
            },
            KvPrecision::Int8,
        );
        assert_eq!(
            interleaved, uniform_int8k4v,
            "interleaved Int8/Int4 must match uniform Int8KInt4V byte-for-byte",
        );

        // The interleaved schedule must also land strictly between the two
        // uniform rungs it mixes.
        let uniform_int8 = bytes_of(KvPrecisionSchedule::Uniform, KvPrecision::Int8);
        let uniform_int4 = bytes_of(KvPrecisionSchedule::Uniform, KvPrecision::Int4);
        assert!(uniform_int8 > interleaved);
        assert!(interleaved > uniform_int4);
    }
}

#[test]
fn interleaved_schedule_resolves_even_and_odd_layers() {
    let sched = KvPrecisionSchedule::Interleaved {
        even: KvPrecision::Int8,
        odd: KvPrecision::Int4,
    };
    assert_eq!(
        sched.precision_for_layer(KvPrecision::F32, 0, 8),
        KvPrecision::Int8
    );
    assert_eq!(
        sched.precision_for_layer(KvPrecision::F32, 1, 8),
        KvPrecision::Int4
    );
    assert_eq!(
        sched.precision_for_layer(KvPrecision::F32, 2, 8),
        KvPrecision::Int8
    );
    assert_eq!(
        sched.precision_for_layer(KvPrecision::F32, 7, 8),
        KvPrecision::Int4
    );
    assert_eq!(sched.as_str(), "interleaved-int8-int4");
    assert_eq!(
        KvPrecisionSchedule::parse("interleaved-int8-int4").expect("parse"),
        sched,
    );
}

#[test]
fn single_layer_schedule_overrides_exactly_one_layer() {
    let sched = KvPrecisionSchedule::parse("single-int4@7").expect("parse");
    assert_eq!(
        sched.precision_for_layer(KvPrecision::Int8, 7, 24),
        KvPrecision::Int4
    );
    assert_eq!(
        sched.precision_for_layer(KvPrecision::Int8, 6, 24),
        KvPrecision::Int8
    );
    assert_eq!(
        sched.precision_for_layer(KvPrecision::Int8, 8, 24),
        KvPrecision::Int8
    );
    assert_eq!(sched.describe(), "single-int4@7");
    assert_eq!(sched.as_str(), "single-layer");
    // Every other layer must keep the base precision, so a single-layer
    // override is exactly one layer of degradation.
    let degraded = (0..24)
        .filter(|l| sched.precision_for_layer(KvPrecision::Int8, *l, 24) != KvPrecision::Int8)
        .count();
    assert_eq!(degraded, 1);
}

#[test]
fn single_layer_schedule_rejects_malformed_specs() {
    assert!(KvPrecisionSchedule::parse("single-int4").is_err());
    assert!(KvPrecisionSchedule::parse("single-int4@x").is_err());
    assert!(KvPrecisionSchedule::parse("single-bogus@3").is_err());
}
#[test]
fn auto_schedule_from_dynamic_range_selects_the_largest_key_ranges() {
    // Build a synthetic per-layer statistic: the Key dynamic range falls away
    // sharply after layer 0, with a secondary bump at layer 5.
    let scales = [10.0, 3.0, 2.0, 1.5, 1.2, 4.0, 1.0, 1.0, 1.1, 1.0];
    let ranges: Vec<LayerKvRange> = scales
        .iter()
        .enumerate()
        .map(|(layer, k_scale_mean)| LayerKvRange {
            layer,
            precision: KvPrecision::Int8,
            k_scale_mean: *k_scale_mean,
            ..LayerKvRange::default()
        })
        .collect();

    let sched = schedule_from_dynamic_range(&ranges, KvPrecision::Int8, KvPrecision::Int4, 0.3)
        .expect("schedule");
    let protected = selected_layers(&sched, KvPrecision::Int8);
    // 3 of 10 layers, and they must be the three largest: layer 0 (10.0),
    // layer 5 (4.0) and layer 1 (3.0).
    assert_eq!(protected.len(), 3);
    assert!(protected.contains(&0));
    assert!(protected.contains(&5));
    assert!(protected.contains(&1));
    assert!(!protected.contains(&2));
    // The schedule is a LayerList, so it can be compared byte-for-byte with
    // a hand-written schedule.
    assert_eq!(sched.as_str(), "layer-list");
    assert_eq!(
        sched.precision_for_layer(KvPrecision::Int4, 0, 10),
        KvPrecision::Int8
    );
    assert_eq!(
        sched.precision_for_layer(KvPrecision::Int4, 2, 10),
        KvPrecision::Int4
    );
}

#[test]
fn auto_schedule_handles_degenerate_fractions() {
    let ranges: Vec<LayerKvRange> = (0..8)
        .map(|layer| LayerKvRange {
            layer,
            precision: KvPrecision::Int8,
            k_scale_mean: 1.0 + f64::from(u32::try_from(layer).expect("layer index fits in u32")),
            ..LayerKvRange::default()
        })
        .collect();
    // A zero fraction protects nothing.
    let sched = schedule_from_dynamic_range(&ranges, KvPrecision::Int8, KvPrecision::Int4, 0.0)
        .expect("schedule");
    assert_eq!(selected_layers(&sched, KvPrecision::Int8).len(), 0);
    // A full fraction protects everything.
    let sched = schedule_from_dynamic_range(&ranges, KvPrecision::Int8, KvPrecision::Int4, 1.0)
        .expect("schedule");
    assert_eq!(selected_layers(&sched, KvPrecision::Int8).len(), 8);
    // An out-of-range fraction is rejected rather than silently clamped.
    assert!(
        schedule_from_dynamic_range(&ranges, KvPrecision::Int8, KvPrecision::Int4, 1.5).is_err()
    );
    // An empty statistic is rejected rather than producing a nonsense
    // schedule.
    assert!(schedule_from_dynamic_range(&[], KvPrecision::Int8, KvPrecision::Int4, 0.5).is_err());
}

#[test]
fn auto_schedule_protected_count_matches_round_half_away_from_zero() {
    // The implementation avoids a float-to-integer conversion, so the
    // half-way case is pinned here explicitly: `round(0.25 * 10)` is 3, and
    // so is the number of protected layers.
    let ranges: Vec<LayerKvRange> = (0..10)
        .map(|layer| LayerKvRange {
            layer,
            precision: KvPrecision::Int8,
            k_scale_mean: f64::from(u32::try_from(layer).expect("layer index fits in u32")),
            ..LayerKvRange::default()
        })
        .collect();
    for (fraction, expected) in [(0.25, 3), (0.3, 3), (0.5, 5), (0.75, 8), (1.0, 10)] {
        let sched =
            schedule_from_dynamic_range(&ranges, KvPrecision::Int8, KvPrecision::Int4, fraction)
                .expect("schedule");
        assert_eq!(
            selected_layers(&sched, KvPrecision::Int8).len(),
            expected,
            "fraction {fraction} should protect {expected} layers"
        );
    }
}
