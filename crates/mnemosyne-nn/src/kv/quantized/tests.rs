use mnemosyne_core::{MemoryBudget, Shape};
use mnemosyne_cpu::ScratchWorkspace;

use super::*;

fn make_tensor(dims: [usize; 4], offset: f32, ledger: &Arc<MemoryLedger>) -> Tensor {
    let count: usize = dims.iter().product();
    let data: Vec<f32> = (0..count)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let x = ((i % 23) as f32 - 11.0) * 0.1 + offset;
            x
        })
        .collect();
    Tensor::from_vec(data, Shape::from(dims), MemoryCategory::Activations, ledger).expect("tensor")
}

#[test]
fn precision_parse_rank_and_byte_estimates() {
    assert_eq!(
        KvPrecision::parse("int8k4v").expect("int8k4v"),
        KvPrecision::Int8KInt4V
    );
    assert_eq!(
        KvPrecision::parse("i8k4v").expect("i8k4v"),
        KvPrecision::Int8KInt4V
    );
    assert_eq!(
        KvPrecision::parse("k8v4").expect("k8v4"),
        KvPrecision::Int8KInt4V
    );
    assert_eq!(
        KvPrecision::parse("mixed_8_4").expect("mixed_8_4"),
        KvPrecision::Int8KInt4V
    );
    assert_eq!(KvPrecision::Int8KInt4V.as_str(), "int8k4v");

    let precs = [
        KvPrecision::F32,
        KvPrecision::F16,
        KvPrecision::Int8,
        KvPrecision::Int8KInt4V,
        KvPrecision::Int4,
        KvPrecision::Kivi2Bit,
    ];
    for win in precs.windows(2) {
        assert!(win[0].compression_rank() < win[1].compression_rank());
        let b0 = win[0].estimated_bytes_per_token_per_layer(8, 64, 32);
        let b1 = win[1].estimated_bytes_per_token_per_layer(8, 64, 32);
        assert!(
            b0 > b1,
            "expected {b0} > {b1} for {:?} vs {:?}",
            win[0],
            win[1]
        );
    }
    assert_eq!(
        KvPrecision::F16.compression_rank(),
        KvPrecision::Bf16.compression_rank()
    );
}

#[test]
fn dequantize_and_transcode_across_all_variants() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let n_kv = 2;
    let hd = 7; // odd head_dim exercises odd packed 4-bit / 2-bit tails
    let k_t = make_tensor([1, n_kv, 6, hd], 0.05, &ledger);
    let v_t = make_tensor([1, n_kv, 6, hd], -0.03, &ledger);
    let q_t = make_tensor([1, 4, 2, hd], 0.02, &ledger);

    let mut base =
        QuantizedLayerKvCache::new(KvPrecision::F32, n_kv, hd, 4, &ledger).expect("base f32");
    base.append(&k_t, &v_t).expect("append base");
    assert_eq!(base.total_reserved_bytes(), base.byte_breakdown().total());

    let mut scratch = ScratchWorkspace::new(&ledger).expect("scratch");
    let ref_out = base
        .sdpa(
            &q_t,
            4,
            None,
            &mut scratch,
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("ref sdpa")
        .to_vec_f32()
        .expect("vec");

    for target in [
        KvPrecision::F16,
        KvPrecision::Bf16,
        KvPrecision::Int8,
        KvPrecision::Int8KInt4V,
        KvPrecision::Int4,
        KvPrecision::Kivi2Bit,
    ] {
        let mut cache =
            QuantizedLayerKvCache::new(KvPrecision::F32, n_kv, hd, 4, &ledger).expect("f32");
        cache.append(&k_t, &v_t).expect("append");
        let (old_b, new_b) = cache.transcode_to(target, 4, &ledger).expect("transcode");
        assert!(old_b > new_b);
        assert_eq!(cache.precision(), target);
        assert_eq!(cache.total_reserved_bytes(), new_b);
        assert_eq!(cache.byte_breakdown().total(), new_b);

        let out = cache
            .sdpa(
                &q_t,
                4,
                None,
                &mut scratch,
                MemoryCategory::Activations,
                &ledger,
            )
            .expect("sdpa")
            .to_vec_f32()
            .expect("vec");
        assert_eq!(out.len(), ref_out.len());
        assert!(out.iter().all(|x| x.is_finite()));

        // Verify dequantize_token_head_k/v on flushed and residual tokens
        let mut k_buf = vec![0.0_f32; hd];
        let mut v_buf = vec![0.0_f32; hd];
        for tok in [0, 3, 4, 5] {
            cache
                .dequantize_token_head_k(tok, 1, &mut k_buf)
                .expect("deq k");
            cache
                .dequantize_token_head_v(tok, 1, &mut v_buf)
                .expect("deq v");
            assert!(k_buf.iter().all(|x| x.is_finite()));
            assert!(v_buf.iter().all(|x| x.is_finite()));
        }
    }
}

#[test]
fn int8k4v_matches_int8_keys_and_int4_values_exactly() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let n_kv = 2;
    let hd = 7; // odd head_dim exercises the packed 4-bit tail
    let k_t = make_tensor([1, n_kv, 5, hd], 0.07, &ledger);
    let v_t = make_tensor([1, n_kv, 5, hd], -0.04, &ledger);

    let mut mixed =
        QuantizedLayerKvCache::new(KvPrecision::Int8KInt4V, n_kv, hd, 4, &ledger).expect("mixed");
    mixed.append(&k_t, &v_t).expect("append mixed");
    let mut k8 = QuantizedLayerKvCache::new(KvPrecision::Int8, n_kv, hd, 4, &ledger).expect("k8");
    k8.append(&k_t, &v_t).expect("append k8");
    let mut v4 = QuantizedLayerKvCache::new(KvPrecision::Int4, n_kv, hd, 4, &ledger).expect("v4");
    v4.append(&k_t, &v_t).expect("append v4");

    let mut got = vec![0.0_f32; hd];
    let mut expected = vec![0.0_f32; hd];
    for tok in 0..5 {
        for h in 0..n_kv {
            mixed
                .dequantize_token_head_k(tok, h, &mut got)
                .expect("mixed k");
            k8.dequantize_token_head_k(tok, h, &mut expected)
                .expect("i8 k");
            assert_eq!(
                got, expected,
                "mixed K must match Int8 K at tok={tok} h={h}"
            );

            mixed
                .dequantize_token_head_v(tok, h, &mut got)
                .expect("mixed v");
            v4.dequantize_token_head_v(tok, h, &mut expected)
                .expect("i4 v");
            assert_eq!(
                got, expected,
                "mixed V must match Int4 V at tok={tok} h={h}"
            );
        }
    }
}

#[test]
fn transcode_propagates_budget_exceeded_under_tight_limit() {
    let n_kv = 2;
    let hd = 8;
    let f32_bytes = 4 * n_kv * hd * 8;
    // Room for the initial F32 allocation + tensors, but NOT enough for transient copy during transcode.
    let tight = MemoryLedger::new_shared(MemoryBudget::new(f32_bytes + 4096));
    let k_t = make_tensor([1, n_kv, 4, hd], 0.1, &tight);
    let v_t = make_tensor([1, n_kv, 4, hd], -0.1, &tight);

    let mut cache = QuantizedLayerKvCache::new(KvPrecision::F32, n_kv, hd, 4, &tight).expect("f32");
    cache.append(&k_t, &v_t).expect("append");
    drop(k_t);
    drop(v_t);

    let cur = tight.snapshot().expect("snap").total_bytes;
    let filler = tight
        .try_reserve(MemoryCategory::Other, (f32_bytes + 4096) - cur)
        .expect("fill remaining headroom");
    let err = cache
        .transcode_to(KvPrecision::Int8, 4, &tight)
        .expect_err("tight budget rejects transient double-buffer");
    assert!(matches!(err, MnemosyneError::MemoryBudgetExceeded { .. }));
    assert_eq!(cache.precision(), KvPrecision::F32);
    drop(filler);

    let (_old, new_b) = cache
        .transcode_to(KvPrecision::Int8, 4, &tight)
        .expect("succeeds once headroom available");
    assert_eq!(cache.precision(), KvPrecision::Int8);
    assert_eq!(cache.total_reserved_bytes(), new_b);
}

#[test]
fn int4k8v_matches_int4_keys_int8_values_and_cvar10_exact() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let n_kv = 2;
    let hd = 8;
    let k_t = make_tensor([1, n_kv, 6, hd], 0.09, &ledger);
    let v_t = make_tensor([1, n_kv, 6, hd], -0.05, &ledger);

    let mut k4v8 =
        QuantizedLayerKvCache::new(KvPrecision::Int4KInt8V, n_kv, hd, 4, &ledger).expect("k4v8");
    k4v8.append(&k_t, &v_t).expect("append k4v8");
    let mut k8v4 =
        QuantizedLayerKvCache::new(KvPrecision::Int8KInt4V, n_kv, hd, 4, &ledger).expect("k8v4");
    k8v4.append(&k_t, &v_t).expect("append k8v4");
    let mut k4 = QuantizedLayerKvCache::new(KvPrecision::Int4, n_kv, hd, 4, &ledger).expect("k4");
    k4.append(&k_t, &v_t).expect("append k4");
    let mut v8 = QuantizedLayerKvCache::new(KvPrecision::Int8, n_kv, hd, 4, &ledger).expect("v8");
    v8.append(&k_t, &v_t).expect("append v8");

    // Exact managed byte equality between K4V8 and K8V4.
    assert_eq!(k4v8.byte_breakdown(), k8v4.byte_breakdown());
    assert_eq!(k4v8.total_reserved_bytes(), k8v4.total_reserved_bytes());

    let mut got = vec![0.0_f32; hd];
    let mut expected = vec![0.0_f32; hd];
    for tok in 0..6 {
        for h in 0..n_kv {
            k4v8.dequantize_token_head_k(tok, h, &mut got)
                .expect("k4v8 k");
            k4.dequantize_token_head_k(tok, h, &mut expected)
                .expect("k4 k");
            assert_eq!(got, expected);

            k4v8.dequantize_token_head_v(tok, h, &mut got)
                .expect("k4v8 v");
            v8.dequantize_token_head_v(tok, h, &mut expected)
                .expect("v8 v");
            assert_eq!(got, expected);
        }
    }

    // Verify fractional-boundary CVaR_0.9(s^2) on 12 scales (top 1.2 entries = 1 full + 0.2 of #2).
    let scales = k8v4.k_scales_slice().expect("k_scales");
    assert_eq!(scales.len(), 12);
    let mut sq: Vec<f64> = scales
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .collect();
    sq.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let expected_cvar10 = (sq[0] + 0.2 * sq[1]) / 1.2;
    let got_cvar10 = k8v4.kv_scale_sq_cvar(0.1).expect("cvar10");
    assert!((got_cvar10 - expected_cvar10).abs() < 1e-12);
}

/// Prompt chunks share decoded tiles; single queries use the row path. Both must agree
/// bit for bit for every storage precision.
#[test]
fn shared_tile_attention_matches_row_attention_bits() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let (n_q, n_kv, hd, total) = (4, 2, 32, 150);
    let wave = |heads: usize, seed: usize| {
        let data = (0..heads * total * hd)
            .map(|i| {
                let x = u16::try_from((i * 7919 + seed) % 2003).expect("small");
                (f32::from(x) - 1001.0) * 0.003
            })
            .collect::<Vec<_>>();
        Tensor::from_vec(
            data,
            [1, heads, total, hd],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("tensor")
    };
    let (q, k, v) = (wave(n_q, 5), wave(n_kv, 11), wave(n_kv, 23));
    for precision in [
        KvPrecision::F16,
        KvPrecision::Bf16,
        KvPrecision::Int8,
        KvPrecision::Int8KInt4V,
        KvPrecision::Int4KInt8V,
        KvPrecision::Int4,
    ] {
        let mut cache =
            QuantizedLayerKvCache::new(precision, n_kv, hd, total, &ledger).expect("cache");
        cache.append(&k, &v).expect("append");
        let mut scratch = ScratchWorkspace::new(&ledger).expect("scratch");
        let mut attend = |q: &Tensor, past: usize| {
            cache
                .sdpa(
                    q,
                    past,
                    None,
                    &mut scratch,
                    MemoryCategory::Activations,
                    &ledger,
                )
                .expect("sdpa")
                .contiguous()
                .expect("contiguous")
                .as_contiguous_f32_slice()
                .expect("slice")
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        let block = attend(&q, 0);
        for pos in [0, 1, 15, 16, 63, 64, 65, 128, total - 1] {
            let one = q.narrow(2, pos, 1).expect("query row");
            let row = attend(&one, pos);
            for h in 0..n_q {
                assert_eq!(
                    block[(h * total + pos) * hd..(h * total + pos + 1) * hd],
                    row[h * hd..(h + 1) * hd],
                    "{precision:?} head {h} position {pos}"
                );
            }
        }
    }
}
