use mnemosyne_core::{MemoryBudget, Shape};
use mnemosyne_cpu::{KernelTier, ScratchWorkspace, active_kernel_tier};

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
        KvPrecision::parse("mid4k3v").expect("mid"),
        KvPrecision::parse("mid2k8v").expect("mid"),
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

/// Maps whose inverse is known: `M = D P` with a diagonal `D` and a rotation `P` of the channels.
fn conditioner(
    n_kv: usize,
    hd: usize,
    identity: bool,
    ledger: &Arc<MemoryLedger>,
) -> KvConditioner {
    let mut data = vec![0.0_f32; 4 * n_kv * hd * hd];
    for (i, matrix) in data.chunks_exact_mut(hd * hd).enumerate() {
        let (map, head) = (i / n_kv, i % n_kv);
        for r in 0..hd {
            let (c, d) = if identity {
                (r, 1.0)
            } else {
                ((r + head + 1) % hd, [0.5_f32, 2.0, 4.0][r % 3])
            };
            match map {
                0 | 2 => matrix[r * hd + c] = d,
                1 => matrix[r * hd + c] = 1.0 / d,
                _ => matrix[c * hd + r] = 1.0 / d,
            }
        }
    }
    KvConditioner::new(false, 1, n_kv, hd, data, ledger).expect("conditioner")
}

/// One map in both forms: the diagonals `D` and the dense matrices of `H D`.
fn hadamard_pair(n_kv: usize, hd: usize, ledger: &Arc<MemoryLedger>) -> [Arc<KvConditioner>; 2] {
    let diagonals: Vec<f32> = (0..2 * n_kv * hd)
        .map(|i| [0.5_f32, -2.0, 1.0, 4.0, -0.25][i % 5])
        .collect();
    let norm = 1.0 / f32::from(u16::try_from(hd).expect("small")).sqrt();
    let mut dense = Vec::with_capacity(4 * n_kv * hd * hd);
    for (map, head, r, c) in (0..4 * n_kv * hd * hd).map(|i| {
        (
            i / (n_kv * hd * hd),
            i / (hd * hd) % n_kv,
            i / hd % hd,
            i % hd,
        )
    }) {
        let h = if (r & c).count_ones() % 2 == 0 {
            norm
        } else {
            -norm
        };
        let d = |channel: usize| diagonals[((map / 2) * n_kv + head) * hd + channel];
        dense.push(match map {
            0 | 2 => h * d(c),
            1 => h / d(c),
            _ => h / d(r),
        });
    }
    let new = |fast, data| KvConditioner::new(fast, 1, n_kv, hd, data, ledger).expect("maps");
    [Arc::new(new(false, dense)), Arc::new(new(true, diagonals))]
}

#[test]
fn hadamard_form_matches_dense_maps() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let (n_kv, hd, len) = (2, 32, 40);
    // Random vectors: regular ones give exact zeros after the Hadamard step, and those sit on a
    // boundary between two half-integer codes.
    let mut noise = noise(11);
    let mut random = |heads: usize, len: usize| {
        let data = (0..heads * len * hd).map(|_| noise()).collect();
        let category = MemoryCategory::Activations;
        Tensor::from_vec(data, Shape::from([1, heads, len, hd]), category, &ledger).expect("tensor")
    };
    let (k, v, q) = (random(n_kv, len), random(n_kv, len), random(2 * n_kv, 3));
    let mut scratch = ScratchWorkspace::new(&ledger).expect("scratch");
    for precision in [
        KvPrecision::F32,
        KvPrecision::parse("mid4k4v").expect("mid"),
    ] {
        let [dense, fast] = hadamard_pair(n_kv, hd, &ledger).map(|maps| {
            let mut cache =
                QuantizedLayerKvCache::new(precision, n_kv, hd, 32, &ledger).expect("cache");
            cache.set_conditioner(maps, 0).expect("set");
            cache.append(&k, &v).expect("append");
            let category = MemoryCategory::Activations;
            let out = cache
                .sdpa(&q, len - 3, None, &mut scratch, category, &ledger)
                .expect("sdpa");
            let (mut key, mut value) = (vec![0.0; hd], vec![0.0; hd]);
            cache.dequantize_token_head_k(5, 1, &mut key).expect("key");
            cache
                .dequantize_token_head_v(5, 1, &mut value)
                .expect("value");
            [
                out.as_contiguous_f32_slice().expect("slice").to_vec(),
                key,
                value,
            ]
            .concat()
        });
        for (a, b) in dense.iter().zip(&fast) {
            assert!((a - b).abs() < 1e-4, "{precision:?} {a} {b}");
        }
    }
    let zero = KvConditioner::new(true, 1, 1, 4, vec![0.0; 8], &ledger);
    let odd = KvConditioner::new(true, 1, 1, 3, vec![1.0; 6], &ledger);
    assert!(zero.is_err() && odd.is_err());
}

#[test]
fn conditioner_keeps_results_and_bytes() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let (n_kv, hd, len) = (2, 32, 70);
    let k = make_tensor([1, n_kv, len, hd], 0.03, &ledger);
    let v = make_tensor([1, n_kv, len, hd], -0.05, &ledger);
    let mut scratch = ScratchWorkspace::new(&ledger).expect("scratch");
    let mut run = |precision, cond: Option<bool>, q_len: usize| {
        let mut cache =
            QuantizedLayerKvCache::new(precision, n_kv, hd, 32, &ledger).expect("cache");
        if let Some(identity) = cond {
            let maps = Arc::new(conditioner(n_kv, hd, identity, &ledger));
            cache.set_conditioner(maps, 0).expect("set");
        }
        cache.append(&k, &v).expect("append");
        let q = make_tensor([1, 2 * n_kv, q_len, hd], 0.01, &ledger);
        let category = MemoryCategory::Activations;
        let out = cache
            .sdpa(&q, len - q_len, None, &mut scratch, category, &ledger)
            .expect("sdpa");
        let mut key = vec![0.0; hd];
        let mut value = vec![0.0; hd];
        cache.dequantize_token_head_k(5, 1, &mut key).expect("key");
        cache
            .dequantize_token_head_v(5, 1, &mut value)
            .expect("value");
        let out = out.as_contiguous_f32_slice().expect("slice").to_vec();
        (out, key, value, cache.total_reserved_bytes())
    };
    // A single row and a block of rows use different attention paths.
    for q_len in [1, 20] {
        for precision in [KvPrecision::Int4, KvPrecision::Int8KInt4V] {
            assert_eq!(
                run(precision, None, q_len),
                run(precision, Some(true), q_len)
            );
        }
        let (plain, mapped) = (
            run(KvPrecision::F32, None, q_len),
            run(KvPrecision::F32, Some(false), q_len),
        );
        assert_eq!(plain.3, mapped.3);
        for (a, b) in [
            (&plain.0, &mapped.0),
            (&plain.1, &mapped.1),
            (&plain.2, &mapped.2),
        ] {
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-5, "{x} {y}");
            }
        }
    }
}

#[test]
fn conditioner_is_rejected_when_it_cannot_apply() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let maps = Arc::new(conditioner(2, 32, true, &ledger));
    let new = |precision, n_kv| {
        QuantizedLayerKvCache::new(precision, n_kv, 32, 32, &ledger).expect("cache")
    };
    let mut other_shape = new(KvPrecision::Int4, 4);
    assert!(other_shape.set_conditioner(Arc::clone(&maps), 0).is_err());
    let mut kivi = new(KvPrecision::Kivi2Bit, 2);
    assert!(kivi.set_conditioner(Arc::clone(&maps), 0).is_err());
    let mut filled = new(KvPrecision::Int4, 2);
    assert!(filled.set_conditioner(Arc::clone(&maps), 1).is_err());
    let x = make_tensor([1, 2, 1, 32], 0.0, &ledger);
    filled.append(&x, &x).expect("append");
    assert!(filled.set_conditioner(maps, 0).is_err());
}

/// Uniform values in `[-2, 2)`.
#[allow(clippy::cast_precision_loss)]
fn noise(mut state: u64) -> impl FnMut() -> f32 {
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32 / (1_u32 << 24) as f32 - 0.5) * 4.0
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn mid_codes_round_trip_and_use_the_best_scale() {
    // Reference written out directly, without packing.
    let mut noise = noise(7);
    for bits in [2_usize, 3, 4, 8] {
        for hd in [1_usize, 7, 8, 64, 128] {
            let x: Vec<f32> = (0..hd).map(|_| noise() * noise()).collect();
            let mut packed = vec![0_u8; (hd * bits).div_ceil(8)];
            let scale = codec::encode_mid(&x, bits, &mut packed);
            let mut got = vec![0.0_f32; hd];
            codec::decode_mid(&packed, bits, &mut got);
            for tier in [KernelTier::ScalarReference, active_kernel_tier()] {
                let mut fast = vec![0.0_f32; hd];
                codec::decode_mid_with_tier(&packed, bits, &mut fast, tier);
                assert_eq!(fast, got, "{bits} {hd} {tier:?}");
            }
            let half = (1_i32 << (bits - 1)) as f32;
            let top = x.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let decode = |v: f32, s: f32| ((v / s).floor().clamp(-half, half - 1.0) + 0.5) * s;
            let error = |s: f32| x.iter().map(|&v| (decode(v, s) - v).powi(2)).sum::<f32>();
            for (g, &v) in got.iter().zip(&x) {
                assert_eq!(
                    (g * scale).to_bits(),
                    decode(v, scale).to_bits(),
                    "{bits} {hd}"
                );
            }
            for clip in [1.0_f32, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4] {
                assert!(
                    error(scale) <= error(top * clip / half),
                    "{bits} {hd} {clip}"
                );
            }
        }
    }
    let mut packed = [0_u8; 3];
    assert!(codec::encode_mid(&[0.0; 8], 3, &mut packed).is_finite());
}

#[test]
fn conditioner_files_are_validated() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let path = std::env::temp_dir().join(format!("mnemosyne_maps_{}.mkvc", std::process::id()));
    let load = |magic: &[u8], header: [u32; 3], values: &[f32]| {
        let mut bytes = magic.to_vec();
        bytes.extend(header.iter().flat_map(|d| d.to_le_bytes()));
        bytes.extend(values.iter().flat_map(|x| x.to_le_bytes()));
        std::fs::write(&path, bytes).expect("write");
        KvConditioner::load(&path, &ledger)
    };
    let fast = load(b"MKVCONDH", [1, 1, 4], &[2.0; 8]).expect("compact");
    assert_eq!((fast.dims(), fast.reserved_bytes()), ((1, 1, 4), 32));
    // M, M^-T, W, W^-1 of one-dimensional heads.
    assert!(load(b"MKVCOND1", [1, 1, 1], &[2.0, 0.5, 4.0, 0.25]).is_ok());
    assert!(load(b"MKVCOND1", [1, 1, 1], &[2.0, 2.0, 4.0, 0.25]).is_err());
    assert!(load(b"MKVCOND1", [1, 1, 1], &[2.0, 0.5, 4.0, 0.0]).is_err());
    assert!(load(b"MKVCONDH", [1, 1, 4], &[1.0e-40; 8]).is_err());
    assert!(load(b"MKVCONDH", [1, 1, 4], &[2.0; 7]).is_err());
    assert!(load(b"MKVCONDX", [1, 1, 4], &[2.0; 8]).is_err());
    assert!(load(b"MKVCOND1", [u32::MAX; 3], &[2.0; 8]).is_err());
    std::fs::remove_file(&path).expect("remove");
}

#[test]
fn non_finite_input_is_rejected() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    for tag in ["f16", "int4", "int8", "mid4k4v"] {
        for bad in [f32::NAN, f32::INFINITY] {
            let precision = KvPrecision::parse(tag).expect("tag");
            let mut cache =
                QuantizedLayerKvCache::new(precision, 1, 32, 32, &ledger).expect("cache");
            let good = make_tensor([1, 1, 1, 32], 0.1, &ledger);
            let mut data = vec![0.5_f32; 32];
            data[3] = bad;
            let category = MemoryCategory::Activations;
            let bad = Tensor::from_vec(data, [1, 1, 1, 32], category, &ledger).expect("tensor");
            assert!(cache.append(&bad, &good).is_err() && cache.append(&good, &bad).is_err());
            assert_eq!(
                (cache.seq_len(), cache.total_reserved_bytes()),
                (0, 0),
                "{tag}"
            );
        }
    }
}
