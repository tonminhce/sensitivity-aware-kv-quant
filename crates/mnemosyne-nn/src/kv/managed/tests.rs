use super::*;
use crate::config::ModelArchitecture;
use crate::kv::{KvSelectionStatistic, schedule_from_statistic, selected_layers};
use mnemosyne_core::{MemoryBudget, Shape};

fn tiny_model_cfg(num_layers: usize) -> TransformerConfig {
    TransformerConfig {
        architecture: ModelArchitecture::Llama,
        vocab_size: 32,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: num_layers,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 4,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        max_position_embeddings: 64,
        tie_word_embeddings: true,
        attention_bias: false,
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
        rotary_dim: 4,
        qk_norm: false,
        no_rope_layers: Vec::new(),
        rope_attention_scaling: 1.0,
    }
}

#[test]
fn managed_kv_pyramid_downgrade_and_reclaim() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let m_cfg = tiny_model_cfg(4);

    // Start in Quantized F32 and append 4 tokens across all 4 layers
    let mut mkv = ManagedKvCache::new(
        &m_cfg,
        KvCacheConfig {
            mode: KvMode::Quantized,
            precision: KvPrecision::F32,
            kivi_residual_len: 4,
            ..KvCacheConfig::default()
        },
        &ledger,
    )
    .expect("mkv");
    assert_eq!(mkv.layer_precisions(), vec![KvPrecision::F32; 4]);

    let q = Tensor::from_vec(
        vec![0.1_f32; 64],
        Shape::from([1, 4, 4, 4]),
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("q");
    let k = Tensor::from_vec(
        vec![0.2_f32; 32],
        Shape::from([1, 2, 4, 4]),
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("k");
    let v = Tensor::from_vec(
        vec![0.3_f32; 32],
        Shape::from([1, 2, 4, 4]),
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("v");
    for l in 0..4 {
        let _ = mkv
            .append_and_attend_layer(l, &q, &k, &v, MemoryCategory::Activations, &ledger)
            .expect("append");
    }

    let sched = KvPrecisionSchedule::parse("pyramid-int8-4v").expect("sched");
    let (old_b, new_b) = mkv
        .downgrade_precision_schedule(KvPrecision::Int8, sched, &ledger)
        .expect("downgrade");
    assert!(old_b > new_b);
    assert_eq!(
        mkv.layer_precisions(),
        vec![
            KvPrecision::Int8,
            KvPrecision::Int8KInt4V,
            KvPrecision::Int8KInt4V,
            KvPrecision::Int8,
        ]
    );
    assert_eq!(mkv.stats().precision, KvPrecision::Int8KInt4V);
    assert_eq!(mkv.stats().total_reserved_bytes, new_b);
    assert_eq!(mkv.reclaim_free_blocks().expect("reclaim"), 0);

    // Empty Contiguous -> Quantized swap + set_attention_mode
    let mut contig =
        ManagedKvCache::new(&m_cfg, KvCacheConfig::default(), &ledger).expect("contig");
    contig.set_attention_mode(AttentionMode::TiledOnlineSoftmax);
    assert_eq!(contig.attention_mode(), AttentionMode::TiledOnlineSoftmax);
    let (c_old, c_new) = contig
        .downgrade_precision_schedule(KvPrecision::Int8, KvPrecisionSchedule::Uniform, &ledger)
        .expect("empty contig downgrade");
    assert!(c_old > 0);
    assert_eq!(c_new, 0);
    assert_eq!(contig.mode(), KvMode::Quantized);
    assert_eq!(contig.layer_precisions(), vec![KvPrecision::Int8; 4]);
}

#[test]
fn layer_kv_scales_only_matches_full_ranges_without_dequantization() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let m_cfg = tiny_model_cfg(4);
    let mut mkv = ManagedKvCache::new(
        &m_cfg,
        KvCacheConfig {
            mode: KvMode::Quantized,
            precision: KvPrecision::Int8KInt4V,
            ..KvCacheConfig::default()
        },
        &ledger,
    )
    .expect("mkv");
    let q = Tensor::from_vec(
        vec![0.1_f32; 64],
        Shape::from([1, 4, 4, 4]),
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("q");
    for l in 0..4_u8 {
        let amp = (f32::from(l) + 1.0) * 1.5;
        let k_data: Vec<f32> = (0_u8..32).map(|i| amp * (f32::from(i % 7) - 3.0)).collect();
        let v_data: Vec<f32> = (0_u8..32)
            .map(|i| 0.25 * (f32::from(i % 5) - 2.0))
            .collect();
        let k = Tensor::from_vec(
            k_data,
            Shape::from([1, 2, 4, 4]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("k");
        let v = Tensor::from_vec(
            v_data,
            Shape::from([1, 2, 4, 4]),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("v");
        let _ = mkv
            .append_and_attend_layer(
                usize::from(l),
                &q,
                &k,
                &v,
                MemoryCategory::Activations,
                &ledger,
            )
            .expect("append");
    }
    let full = mkv.layer_kv_ranges();
    let fast = mkv.layer_kv_scales_only();
    assert_eq!(full.len(), fast.len());
    for (a, b) in full.iter().zip(fast.iter()) {
        assert_eq!(a.layer, b.layer);
        assert_eq!(a.precision, b.precision);
        assert_eq!(a.k_scale_mean.to_bits(), b.k_scale_mean.to_bits());
        assert_eq!(a.k_scale_sq_mean.to_bits(), b.k_scale_sq_mean.to_bits());
        assert_eq!(a.k_scale_max.to_bits(), b.k_scale_max.to_bits());
        assert_eq!(a.v_scale_mean.to_bits(), b.v_scale_mean.to_bits());
        assert_eq!(a.v_scale_max.to_bits(), b.v_scale_max.to_bits());
        assert_eq!(b.k_rms.to_bits(), 0.0_f64.to_bits());
        assert_eq!(b.k_outlier_factor.to_bits(), 0.0_f64.to_bits());
    }
}

#[test]
fn query_aware_p2_p3_p4_match_gqa_reference() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let m_cfg = tiny_model_cfg(2); // 4 Q heads, 2 KV heads (group size 2), head_dim 4
    let mut mkv = ManagedKvCache::new(
        &m_cfg,
        KvCacheConfig {
            mode: KvMode::Quantized,
            precision: KvPrecision::Int8KInt4V,
            ..KvCacheConfig::default()
        },
        &ledger,
    )
    .expect("mkv");
    mkv.set_record_query_stats(true);

    // Layer 0: Q head group 0 has norm^2 = 4.0 (all 1s), Q head group 1 has norm^2 = 16.0 (all 2s)
    // K head 0 has max_abs = 127.0 (scale = 1.0), K head 1 has max_abs = 254.0 (scale = 2.0)
    // seq_len = 1 -> expected q_rms = sqrt((2*4 + 2*16)/16) = sqrt(40/16) = sqrt(2.5)
    // expected S_0 = (1.0 + 2.0)/2 = 1.5, P3 = 1.5 * sqrt(2.5)
    // expected P4 = (1^2 * 4.0 + 2^2 * 16.0) / 2 = (4 + 64)/2 = 34.0
    let mut q0 = vec![1.0_f32; 16];
    for v in &mut q0[8..16] {
        *v = 2.0_f32;
    }
    let mut k0 = vec![0.0_f32; 8];
    k0[0] = 127.0;
    k0[4] = 254.0;
    let v0 = vec![1.0_f32; 8];
    let qt = Tensor::from_vec(
        q0,
        Shape::from([1, 4, 1, 4]),
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("q");
    let kt = Tensor::from_vec(
        k0,
        Shape::from([1, 2, 1, 4]),
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("k");
    let vt = Tensor::from_vec(
        v0,
        Shape::from([1, 2, 1, 4]),
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("v");
    let _ = mkv
        .append_and_attend_layer(0, &qt, &kt, &vt, MemoryCategory::Activations, &ledger)
        .expect("l0");

    let fast = mkv.layer_kv_scales_only();
    let r0 = fast[0];
    let expected_q_rms = 2.5_f64.sqrt();
    assert!((r0.k_scale_mean - 1.5).abs() < 1e-6);
    assert!((r0.q_rms - expected_q_rms).abs() < 1e-6);
    assert!((r0.scale_q_rms - 1.5 * expected_q_rms).abs() < 1e-6);
    assert!((r0.scale_sq_q_sq_mean - 34.0).abs() < 1e-5);
    assert_eq!(
        KvSelectionStatistic::parse("p4").expect("p4"),
        KvSelectionStatistic::ScaleSqQuerySq
    );
    assert_eq!(
        KvSelectionStatistic::parse("p3").expect("p3"),
        KvSelectionStatistic::ScaleQueryRms
    );
    assert_eq!(
        KvSelectionStatistic::parse("p2").expect("p2"),
        KvSelectionStatistic::QueryRms
    );
}

#[test]
fn causal_prefix_query_and_rrf_pareto_match_reference() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    // 1 layer, 1 Q head, 1 KV head, head_dim = 2
    let mut m_cfg = tiny_model_cfg(1);
    m_cfg.num_attention_heads = 1;
    m_cfg.num_key_value_heads = 1;
    m_cfg.head_dim = 2;
    m_cfg.rotary_dim = 2;
    m_cfg.hidden_size = 2;
    let mut mkv = ManagedKvCache::new(
        &m_cfg,
        KvCacheConfig {
            mode: KvMode::Quantized,
            precision: KvPrecision::Int8KInt4V,
            ..KvCacheConfig::default()
        },
        &ledger,
    )
    .expect("mkv");
    mkv.set_record_query_stats(true);

    // 3 tokens with K scales [1, 2, 3] (max_abs = [127, 254, 381]) and ||Q_t||^2 = [4, 5, 6]
    // Matches revision_helpers.py::causal_uniform_score([1,2,3], [4,5,6], head_dim=2)
    // = (4*1/2 + 5*2.5/2 + 6*(14/3)/2) / 3 = (4 + 12.5 + 28) / 6 = 44.5 / 6 = 7.416666...
    let q_data = vec![2.0_f32, 0.0, 2.0, 1.0, 2.0, 2.0_f32.sqrt()];
    let k_data = vec![127.0_f32, 0.0, 254.0, 0.0, 381.0, 0.0];
    let v_data = vec![1.0_f32; 6];
    let qt = Tensor::from_vec(
        q_data,
        Shape::from([1, 1, 3, 2]),
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("q");
    let kt = Tensor::from_vec(
        k_data,
        Shape::from([1, 1, 3, 2]),
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("k");
    let vt = Tensor::from_vec(
        v_data,
        Shape::from([1, 1, 3, 2]),
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("v");
    let _ = mkv
        .append_and_attend_layer(0, &qt, &kt, &vt, MemoryCategory::Activations, &ledger)
        .expect("l0");

    let fast = mkv.layer_kv_scales_only();
    let expected_causal = (4.0 + 5.0 * 2.5 + 6.0 * (14.0 / 3.0)) / 6.0;
    assert!(
        (fast[0].scale_sq_q_sq_causal_mean - expected_causal).abs() < 1e-5,
        "got {} expected {}",
        fast[0].scale_sq_q_sq_causal_mean,
        expected_causal
    );

    // Check RRF & Pareto schedule determinism on 4 synthetic layers
    let ranges = vec![
        LayerKvRange {
            layer: 0,
            k_scale_mean: 1.0,
            ..LayerKvRange::default()
        },
        LayerKvRange {
            layer: 1,
            k_scale_mean: 3.0,
            ..LayerKvRange::default()
        },
        LayerKvRange {
            layer: 2,
            k_scale_mean: 2.0,
            ..LayerKvRange::default()
        },
        LayerKvRange {
            layer: 3,
            k_scale_mean: 4.0,
            ..LayerKvRange::default()
        },
    ];
    let rrf_sched = schedule_from_statistic(
        &ranges,
        KvSelectionStatistic::Rrf,
        KvPrecision::Int8KInt4V,
        KvPrecision::Int4,
        0.5,
    )
    .expect("rrf");
    assert_eq!(
        selected_layers(&rrf_sched, KvPrecision::Int8KInt4V),
        vec![0, 3]
    );

    let pareto_sched = schedule_from_statistic(
        &ranges,
        KvSelectionStatistic::Pareto,
        KvPrecision::Int8KInt4V,
        KvPrecision::Int4,
        0.5,
    )
    .expect("pareto");
    // Non-dominated front 1 is {L0 (1.0), L1 (3.0), L3 (4.0)}; top 2 by scale in front 1 are L3 and L1.
    assert_eq!(
        selected_layers(&pareto_sched, KvPrecision::Int8KInt4V),
        vec![1, 3]
    );
}
