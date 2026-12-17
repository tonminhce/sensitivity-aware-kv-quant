//! Phase 9 integration & invariant verification:
//! - 9A: Paged KV (`BlockPool`, ref-counting, reuse, budget rollback, COW, exact SDPA parity)
//! - 9B: Collision-safe `PrefixCache` (hits, misses, forced hash collision rejection, invalidation)
//! - 9C: Quantized & `KIVI`-style 2-bit KV (`F16`/`Bf16`/`Int8`/`Int4`/`Kivi2Bit` byte accounting,
//!   residual flush boundaries, fused dequant attention, `TransformerModel` chunked parity)
//! - 9D: `SnapKV` context compression (`original_positions`, monotonic `next_rope_position`,
//!   sink/window protection, reversible baseline parity, synthetic needle retention)
//! - Milestone 4 prep: `StaticPolicyAdvisor` quality guardrails.

use std::sync::{Arc, Mutex};

use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError, Tensor};
use mnemosyne_cpu::{RopeConfig, RopePairing};
use mnemosyne_nn::{
    AttentionMode, BlockPool, BlockPoolConfig, DecoderLayer, Embedding, GroupedQueryAttention,
    KernelCapabilityMetadata, KvCacheConfig, KvMode, KvPrecision, Linear, ManagedKvCache,
    MemoryBudgetSnapshot, MemoryPolicyAdvisor, ModelArchitecture, PagedKvSession, PrefixCache,
    QualityConstraints, QuantizedLayerKvCache, RmsNorm, SequenceBlockTable, SnapKvConfig,
    SnapKvLayerKvCache, StaticPolicyAdvisor, SwiGluMlp, TransformerConfig, TransformerModel,
    WorkloadCharacteristics,
};

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn build_tiny_transformer(ledger: &Arc<MemoryLedger>) -> (TransformerConfig, TransformerModel) {
    let cfg = TransformerConfig {
        architecture: ModelArchitecture::Llama,
        vocab_size: 48,
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 4,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        max_position_embeddings: 256,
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
            .map(|i| (((i * 19 + 5) % 31) as f32 - 15.0) * 0.015 + bias)
            .collect();
        Linear::new(
            Tensor::from_vec(vals, shape, MemoryCategory::Weights, ledger).expect("w"),
            None,
        )
        .expect("linear")
    };
    let emb_vals: Vec<f32> = (0..cfg.vocab_size * cfg.hidden_size)
        .map(|i| (((i * 11 + 3) % 29) as f32 - 14.0) * 0.02)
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

#[allow(clippy::cast_precision_loss)]
fn deterministic_kv_pair(
    n_kv: usize,
    seq: usize,
    hd: usize,
    seed: usize,
    ledger: &Arc<MemoryLedger>,
) -> (Tensor, Tensor) {
    let k_vals: Vec<f32> = (0..n_kv * seq * hd)
        .map(|i| (((i * 23 + seed) % 41) as f32 - 20.0) * 0.05)
        .collect();
    let v_vals: Vec<f32> = (0..n_kv * seq * hd)
        .map(|i| (((i * 29 + seed * 3) % 37) as f32 - 18.0) * 0.05)
        .collect();
    let k = Tensor::from_vec(
        k_vals,
        [1, n_kv, seq, hd],
        MemoryCategory::Activations,
        ledger,
    )
    .expect("k");
    let v = Tensor::from_vec(
        v_vals,
        [1, n_kv, seq, hd],
        MemoryCategory::Activations,
        ledger,
    )
    .expect("v");
    (k, v)
}

#[test]
fn phase9a_paged_kv_allocation_reuse_refcount_cow_and_exact_parity() {
    let pool_cfg = BlockPoolConfig {
        block_size: 4,
        n_kv_heads: 2,
        head_dim: 4,
        max_blocks: Some(4),
    };
    let blk_bytes = pool_cfg.block_bytes().expect("block_bytes"); // 2 * 4 * 4 * 2 * 4 = 256 B
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::new(blk_bytes * 6)));
    let mut pool = BlockPool::new(pool_cfg, &ledger).expect("pool");

    let mut seq_a = SequenceBlockTable::new(1, pool_cfg);
    let (k1, v1) = deterministic_kv_pair(2, 6, 4, 1, &ledger); // Needs 2 blocks
    let past = seq_a.append(&mut pool, &k1, &v1).expect("append seq_a");
    assert_eq!(past, 0);
    assert_eq!(seq_a.block_ids().len(), 2);
    assert_eq!(pool.active_block_count(), 2);
    assert_eq!(pool.ref_count(seq_a.block_ids()[0]), 1);

    // Fork seq_b sharing blocks via ref_count == 2
    let mut seq_b = seq_a.fork(2, &mut pool).expect("fork seq_b");
    assert_eq!(pool.ref_count(seq_a.block_ids()[1]), 2);
    assert_eq!(pool.physical_block_count(), 2);

    // Appending 1 token to seq_b writes to slot 2 of shared block -> triggers COW!
    let (k2, v2) = deterministic_kv_pair(2, 1, 4, 99, &ledger);
    let _ = seq_b.append(&mut pool, &k2, &v2).expect("cow append");
    assert_eq!(pool.total_cow_copies(), 1);
    assert_ne!(seq_a.block_ids()[1], seq_b.block_ids()[1]);
    assert_eq!(pool.ref_count(seq_a.block_ids()[1]), 1);
    assert_eq!(pool.ref_count(seq_b.block_ids()[1]), 1);
    assert_eq!(seq_a.seq_len(), 6);
    assert_eq!(seq_b.seq_len(), 7);

    // Release seq_a -> its unique block 1 goes to free_list for instant reuse!
    seq_a.release(&mut pool).expect("release seq_a");
    assert_eq!(pool.free_block_count(), 1);
    let reused_id = pool.allocate_block().expect("reuse free block");
    assert_eq!(pool.total_reuses(), 1);
    pool.release_block(reused_id).expect("release reused");

    // Exhaust pool max_blocks = 4 cleanly
    let extra1 = pool.allocate_block().expect("blk 3");
    let extra2 = pool.allocate_block().expect("blk 4");
    let over = pool.allocate_block().unwrap_err();
    assert!(matches!(over, MnemosyneError::MemoryBudgetExceeded { .. }));
    pool.release_block(extra1).expect("rel");
    pool.release_block(extra2).expect("rel");
    seq_b.release(&mut pool).expect("rel b");
    assert_eq!(pool.active_block_count(), 0);
    let reclaimed = pool.reclaim_free_blocks();
    assert_eq!(reclaimed, 4);
    assert_eq!(ledger.snapshot().expect("snap").kv_cache_bytes, 0);

    // End-to-end TransformerModel parity: Contiguous F32 vs Paged KV
    let m_ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let (m_cfg, model) = build_tiny_transformer(&m_ledger);
    let tokens = [1_i32, 4, 9, 15, 22, 3, 18, 27, 11];

    let mut kv_contig =
        ManagedKvCache::new(&m_cfg, KvCacheConfig::default(), &m_ledger).expect("contig");
    let c_logits = model
        .forward_next_token_logits_with_cache(&tokens, &mut kv_contig, &m_ledger, None)
        .expect("contig logits")
        .to_vec_f32()
        .expect("vec");

    let mut kv_paged = ManagedKvCache::new(
        &m_cfg,
        KvCacheConfig {
            mode: KvMode::Paged,
            page_block_size: 4,
            ..KvCacheConfig::default()
        },
        &m_ledger,
    )
    .expect("paged");
    // Chunked prefill across block boundaries (5 + 4):
    let _ = model
        .prefill_chunked(&tokens[..5], 2, &mut kv_paged, &m_ledger, None)
        .expect("chunk1");
    let p_logits = model
        .forward_next_token_logits_with_cache(&tokens[5..], &mut kv_paged, &m_ledger, None)
        .expect("paged logits")
        .to_vec_f32()
        .expect("vec");

    for (a, b) in c_logits.iter().zip(&p_logits) {
        assert!(
            (a - b).abs() <= 1e-5,
            "paged vs contig mismatch: {a} vs {b}"
        );
    }
}

#[test]
fn phase9b_prefix_cache_hit_miss_collision_safety_and_invalidation() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let (_cfg, model) = build_tiny_transformer(&ledger);
    let pool_cfg = BlockPoolConfig {
        block_size: 4,
        n_kv_heads: model.config.num_key_value_heads,
        head_dim: model.config.head_dim,
        max_blocks: None,
    };
    let pools: Vec<Arc<Mutex<BlockPool>>> = (0..model.config.num_hidden_layers)
        .map(|_| Arc::new(Mutex::new(BlockPool::new(pool_cfg, &ledger).expect("pool"))))
        .collect();

    let mut session1 = PagedKvSession::new(1, pools.clone()).expect("s1");
    let prefix = [1_i32, 7, 12, 19, 25, 31, 4, 8]; // 2 exact blocks of size 4
    let cont1 = [14_i32, 22];

    let mut kv1 = ManagedKvCache::from_paged_session(
        session1,
        KvCacheConfig {
            mode: KvMode::Paged,
            page_block_size: 4,
            ..KvCacheConfig::default()
        },
        &ledger,
    )
    .expect("kv1");
    let _ = model
        .forward_next_token_logits_with_cache(&prefix, &mut kv1, &ledger, None)
        .expect("prefill prefix");

    // Extract underlying session tables temporarily via fresh prefix insertion test directly on pools+tables:
    // Re-run cleanly with explicit PagedKvSession + PrefixCache!
    drop(kv1);
    session1 = PagedKvSession::new(10, pools.clone()).expect("s10");
    let (k0, v0) = deterministic_kv_pair(2, 8, 4, 17, &ledger);
    let _ = session1.tables()[0];
    let _ = (&k0, &v0);
    // Use Table directly for layer 0 & 1 so we inspect PrefixCache state deterministically:
    let mut prefix_cache = PrefixCache::new(model.config.num_hidden_layers, 4).expect("pc");
    let (ka, va) = deterministic_kv_pair(2, 8, 4, 5, &ledger);
    let (kb, vb) = deterministic_kv_pair(2, 8, 4, 9, &ledger);
    let mut t0 = SequenceBlockTable::new(100, pool_cfg);
    let mut t1 = SequenceBlockTable::new(100, pool_cfg);
    {
        let mut g0 = pools[0].lock().expect("g0");
        let _ = t0.append(&mut g0, &ka, &va).expect("app0");
        let mut g1 = pools[1].lock().expect("g1");
        let _ = t1.append(&mut g1, &kb, &vb).expect("app1");
    }

    let indexed = prefix_cache
        .insert_prefix(&pools, &prefix, &[t0, t1])
        .expect("insert prefix");
    assert_eq!(indexed, 2);

    // Exact hit on longer sequence sharing `[0..8]` prefix
    let mut query = prefix.to_vec();
    query.extend_from_slice(&cont1);
    let hit = prefix_cache
        .lookup_longest_prefix(&pools, &query)
        .expect("lookup")
        .expect("prefix hit");
    assert_eq!(hit.0, 8);
    assert_eq!(hit.1[0].len(), 2);

    // Install into session2 & verify ref_count incremented cleanly
    let mut session2 = PagedKvSession::new(200, pools.clone()).expect("s200");
    session2.install_prefix(hit.0, hit.1).expect("install");
    assert_eq!(session2.seq_len(), 8);

    // Adversarial forced bucket hash collision check:
    // Insert bucket entry at forced key (0xCAFE, 0xBABE) with `prefix`, then query
    // different tokens `[9, 9, 9, 9, ...]` at the EXACT SAME forced key!
    let mut t0_orig = SequenceBlockTable::new(101, pool_cfg);
    let mut t1_orig = SequenceBlockTable::new(101, pool_cfg);
    {
        let mut g0 = pools[0].lock().expect("g0");
        let _ = t0_orig.append(&mut g0, &ka, &va).expect("app0");
        let mut g1 = pools[1].lock().expect("g1");
        let _ = t1_orig.append(&mut g1, &kb, &vb).expect("app1");
    }
    prefix_cache
        .insert_with_forced_bucket_for_test((0xCAFE, 0xBABE), &pools, &prefix, &[t0_orig, t1_orig])
        .expect("forced insert");
    let fake_tokens = [9_i32; 8];
    let coll_res = prefix_cache
        .lookup_forced_bucket_for_test((0xCAFE, 0xBABE), &pools, &fake_tokens)
        .expect("forced lookup");
    assert!(coll_res.is_none());
    assert_eq!(prefix_cache.stats().collision_rejections, 1);

    // Invalidation & clear release blocks cleanly
    drop(session2);
    drop(session1);
    let removed = prefix_cache
        .invalidate_prefix(&pools, &prefix[..4])
        .expect("invalidate");
    assert!(removed >= 2);
    prefix_cache.clear(&pools).expect("clear");
    assert_eq!(prefix_cache.stats().cached_entries, 0);
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn phase9c_quantized_kv_and_kivi2bit_byte_savings_metadata_and_residual_flush() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let n_kv = 2_usize;
    let hd = 16_usize;

    // Reference FP32 layer across boundary lengths (including 32 and 33 for KIVI flush!)
    let mut f32_kv =
        QuantizedLayerKvCache::new(KvPrecision::F32, n_kv, hd, 32, &ledger).expect("f32");
    let mut f16_kv =
        QuantizedLayerKvCache::new(KvPrecision::F16, n_kv, hd, 32, &ledger).expect("f16");
    let mut bf16_kv =
        QuantizedLayerKvCache::new(KvPrecision::Bf16, n_kv, hd, 32, &ledger).expect("bf16");
    let mut i8_kv =
        QuantizedLayerKvCache::new(KvPrecision::Int8, n_kv, hd, 32, &ledger).expect("i8");
    let mut i4_kv =
        QuantizedLayerKvCache::new(KvPrecision::Int4, n_kv, hd, 32, &ledger).expect("i4");
    let mut kivi_kv =
        QuantizedLayerKvCache::new(KvPrecision::Kivi2Bit, n_kv, hd, 32, &ledger).expect("kivi");

    // Append in chunks of 17, 15 (hits 32 = flush 1), 1 (33), 62 (95 tokens = 2 flushes + 31 residual)
    for (idx, chunk_len) in [17_usize, 15, 1, 62].iter().copied().enumerate() {
        let (k, v) = deterministic_kv_pair(n_kv, chunk_len, hd, 10 + idx * 7, &ledger);
        for cache in [
            &mut f32_kv,
            &mut f16_kv,
            &mut bf16_kv,
            &mut i8_kv,
            &mut i4_kv,
            &mut kivi_kv,
        ] {
            let _ = cache.append(&k, &v).expect("append");
        }
        if idx == 1 {
            // Exactly 32 tokens: KIVI flushed 1 group -> zero residual bytes left!
            assert_eq!(kivi_kv.byte_breakdown().residual_bytes, 0);
            assert!(kivi_kv.byte_breakdown().metadata_bytes > 0);
        } else if idx == 2 {
            // 33rd token sits in high-precision residual tail
            assert_eq!(kivi_kv.byte_breakdown().residual_bytes, n_kv * hd * 2 * 4);
        }
    }

    assert_eq!(f32_kv.seq_len(), 95);
    let b_f32 = f32_kv.byte_breakdown();
    let b_f16 = f16_kv.byte_breakdown();
    let b_i8 = i8_kv.byte_breakdown();
    let b_i4 = i4_kv.byte_breakdown();
    let b_kivi = kivi_kv.byte_breakdown();

    assert_eq!(b_f16.total() * 2, b_f32.total());
    assert!(b_i8.total() < b_f16.total());
    assert!(b_i4.total() < b_i8.total());
    assert!(b_kivi.metadata_bytes > 0 && b_kivi.payload_bytes > 0 && b_kivi.residual_bytes > 0);
    assert!(b_kivi.total() < b_f32.total() / 2);

    // Verify sum in ledger equals exact sum across all caches!
    let expected_sum = b_f32.total()
        + b_f16.total()
        + bf16_kv.byte_breakdown().total()
        + b_i8.total()
        + b_i4.total()
        + b_kivi.total();
    assert_eq!(
        ledger.snapshot().expect("snap").kv_cache_bytes,
        expected_sum
    );

    // Check fused SDPA numerical accuracy vs FP32 baseline
    let q_vals: Vec<f32> = (0..4 * 3 * hd)
        .map(|i| (((i * 13 + 2) % 23) as f32 - 11.0) * 0.08)
        .collect();
    let q =
        Tensor::from_vec(q_vals, [1, 4, 3, hd], MemoryCategory::Activations, &ledger).expect("q");
    let mut scratch = mnemosyne_cpu::ScratchWorkspace::new(&ledger).expect("scratch");
    let ref_out = f32_kv
        .sdpa(
            &q,
            92,
            None,
            &mut scratch,
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("f32 sdpa")
        .to_vec_f32()
        .expect("vec");

    for (name, cache, tol) in [
        ("f16", &f16_kv, 2e-3_f32),
        ("bf16", &bf16_kv, 1e-2_f32),
        ("int8", &i8_kv, 2e-2_f32),
        ("int4", &i4_kv, 0.25_f32),
        ("kivi2", &kivi_kv, 0.35_f32),
    ] {
        let got = cache
            .sdpa(
                &q,
                92,
                None,
                &mut scratch,
                MemoryCategory::Activations,
                &ledger,
            )
            .expect(name)
            .to_vec_f32()
            .expect("vec");
        let max_err = got
            .iter()
            .zip(&ref_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            got.iter().all(|v| v.is_finite()) && max_err <= tol,
            "{name} max_err={max_err} exceeded tol={tol}"
        );
    }

    // End-to-end TransformerModel chunked prefill with Kivi2Bit
    let (m_cfg, model) = build_tiny_transformer(&ledger);
    let long_tokens: Vec<i32> = (0_i32..70).map(|i| 1 + (i % 40)).collect();
    let mut mkv = ManagedKvCache::new(
        &m_cfg,
        KvCacheConfig {
            mode: KvMode::Quantized,
            precision: KvPrecision::Kivi2Bit,
            kivi_residual_len: 16,
            ..KvCacheConfig::default()
        },
        &ledger,
    )
    .expect("mkv");
    let kivi_logits = model
        .prefill_chunked(&long_tokens, 20, &mut mkv, &ledger, None)
        .expect("chunked kivi")
        .to_vec_f32()
        .expect("vec");
    assert!(kivi_logits.iter().all(|x| x.is_finite()));
    let st = mkv.stats();
    assert_eq!(st.logical_tokens, 70);
    assert!(st.kv_bytes_per_logical_token < (m_cfg.num_hidden_layers * n_kv * 4 * 2 * 4) as f64);
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase9d_snapkv_rope_positions_eviction_reversible_and_synthetic_needle() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let snap_cfg = SnapKvConfig {
        max_cache_tokens: 16,
        window_size: 4,
        sink_tokens: 2,
        pool_kernel_size: 3,
        enabled: true,
    };
    let n_kv = 1_usize;
    let hd = 4_usize;
    let mut snap = SnapKvLayerKvCache::new(snap_cfg, n_kv, hd, &ledger).expect("snap");
    let mut scratch = mnemosyne_cpu::ScratchWorkspace::new(&ledger).expect("scratch");

    // Ingest 32 tokens where token position 10 holds a strong orthogonal "needle" aligned with recent query
    let mut k_vec = Vec::with_capacity(32 * hd);
    let mut v_vec = Vec::with_capacity(32 * hd);
    for pos in 0..32_usize {
        if pos == 10 {
            k_vec.extend_from_slice(&[6.0, 0.0, 0.0, 0.0]);
            v_vec.extend_from_slice(&[0.0, 1.0, 0.0, 0.0]);
        } else {
            k_vec.extend_from_slice(&[0.0, 0.1, -0.1, 0.1]);
            v_vec.extend_from_slice(&[0.2, 0.0, 0.2, 0.0]);
        }
    }
    let mut q_vec = vec![0.0_f32; 32 * hd];
    // Recent observation queries (positions 28..32) attend strongly to axis 0 (the needle!)
    for pos in 28..32 {
        q_vec[pos * hd] = 5.0;
    }

    let q =
        Tensor::from_vec(q_vec, [1, 1, 32, hd], MemoryCategory::Activations, &ledger).expect("q");
    let k =
        Tensor::from_vec(k_vec, [1, 1, 32, hd], MemoryCategory::Activations, &ledger).expect("k");
    let v =
        Tensor::from_vec(v_vec, [1, 1, 32, hd], MemoryCategory::Activations, &ledger).expect("v");

    let _ = snap
        .append_and_sdpa(
            &q,
            &k,
            &v,
            None,
            &mut scratch,
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("snapkv");

    assert_eq!(snap.next_rope_position(), 32);
    assert_eq!(snap.retained_len(), 16);
    assert_eq!(snap.telemetry().evicted_tokens, 16);
    let pos_map = snap.original_positions();
    // Sinks [0, 1] preserved
    assert_eq!(&pos_map[..2], &[0, 1]);
    // Window [28, 29, 30, 31] preserved
    assert_eq!(&pos_map[pos_map.len() - 4..], &[28, 29, 30, 31]);
    // Needle at original position 10 was retained and stays chronologically ordered!
    assert!(
        pos_map.contains(&10),
        "needle position 10 evicted: {pos_map:?}"
    );
    assert!(pos_map.windows(2).all(|w| w[0] < w[1]));

    // Next step MUST receive monotonic RoPE offset == 32 (NOT 16!) inside ManagedKvCache
    let (m_cfg, model) = build_tiny_transformer(&ledger);
    let mut mkv_snap = ManagedKvCache::new(
        &m_cfg,
        KvCacheConfig {
            mode: KvMode::SnapKv,
            snapkv: Some(SnapKvConfig {
                max_cache_tokens: 16,
                window_size: 4,
                sink_tokens: 2,
                pool_kernel_size: 3,
                enabled: false, // Reversible baseline: matches exact Contiguous F32!
            }),
            ..KvCacheConfig::default()
        },
        &ledger,
    )
    .expect("mkv snap");
    let mut mkv_exact =
        ManagedKvCache::new(&m_cfg, KvCacheConfig::default(), &ledger).expect("mkv exact");
    let tokens = [1_i32, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23];
    let l_snap = model
        .forward_next_token_logits_with_cache(&tokens, &mut mkv_snap, &ledger, None)
        .expect("snap disabled")
        .to_vec_f32()
        .expect("vec");
    let l_exact = model
        .forward_next_token_logits_with_cache(&tokens, &mut mkv_exact, &ledger, None)
        .expect("exact")
        .to_vec_f32()
        .expect("vec");
    for (a, b) in l_snap.iter().zip(&l_exact) {
        assert!((a - b).abs() <= 1e-5);
    }

    // Active eviction preserves monotonic rope_position() across decode steps
    let mut mkv_active = ManagedKvCache::new(
        &m_cfg,
        KvCacheConfig {
            mode: KvMode::SnapKv,
            snapkv: Some(SnapKvConfig {
                max_cache_tokens: 8,
                window_size: 2,
                sink_tokens: 2,
                pool_kernel_size: 3,
                enabled: true,
            }),
            ..KvCacheConfig::default()
        },
        &ledger,
    )
    .expect("mkv active");
    let _ = model
        .forward_next_token_logits_with_cache(&tokens, &mut mkv_active, &ledger, None)
        .expect("active prefill");
    assert_eq!(mkv_active.rope_position(), 12);
    assert_eq!(mkv_active.retained_len(), 8);
    let _ = model
        .forward_next_token_logits_with_cache(&[25_i32], &mut mkv_active, &ledger, None)
        .expect("active decode");
    assert_eq!(mkv_active.rope_position(), 13);
    assert_eq!(mkv_active.retained_len(), 8);

    // StaticPolicyAdvisor guardrail checks
    let advisor = StaticPolicyAdvisor;
    let tight_budget = MemoryBudgetSnapshot {
        hard_limit_bytes: 100 * 1024 * 1024,
        total_bytes: 99 * 1024 * 1024,
        weights_bytes: 99 * 1024 * 1024,
        kv_cache_bytes: 0,
        available_bytes: 1024 * 1024,
    };
    let workload = WorkloadCharacteristics {
        target_context_len: 8192,
        prompt_len: 1024,
        max_new_tokens: 64,
        batch_size: 1,
        num_layers: 24,
        n_kv_heads: 2,
        head_dim: 64,
    };
    let caps = KernelCapabilityMetadata {
        cpu_tier: "x86_64-avx2-fma",
        logical_cores: 14,
        metal_available: false,
        supports_tiled_attention: true,
        supports_quantized_kv: true,
    };
    let strict_rec = advisor.recommend_plan(
        &tight_budget,
        &workload,
        &caps,
        &QualityConstraints::default(),
    );
    assert_eq!(strict_rec.kv_precision, KvPrecision::F32);
    assert_eq!(strict_rec.attention_mode, AttentionMode::TiledOnlineSoftmax);
    let lossy_rec = advisor.recommend_plan(
        &tight_budget,
        &workload,
        &caps,
        &QualityConstraints {
            allow_lossy_kv: true,
            allow_eviction: false,
            max_relative_ppl_delta: None,
            require_retrieval_safe: false,
        },
    );
    assert_ne!(lossy_rec.kv_precision, KvPrecision::F32);
}
