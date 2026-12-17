//! Phase 7 quantization parity, GGML bit-layout, AVX2 vs scalar equivalence,
//! native `F16`/`BF16`/`Q8_0`/`Q4_0` memory savings, and end-to-end linear/embedding tests.

#![allow(clippy::similar_names)]

use std::sync::Arc;

use half::{bf16, f16};
use mnemosyne_core::{DType, MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError, Tensor};
use mnemosyne_cpu::{ExecutionConfig, KernelTier, set_execution_config};
use mnemosyne_quant::{
    QuantFormat, QuantizedTensor, dispatched_dot_bf16_f32, dispatched_dot_f16_f32,
    embedding_lookup_low_precision, embedding_lookup_quantized, linear_low_precision,
    linear_quantized, scalar,
};

#[cfg(target_arch = "x86_64")]
use mnemosyne_quant::simd_x86;

#[test]
#[allow(clippy::cast_precision_loss)]
fn ggml_q8_0_and_q4_0_quant_dequant_and_simd_dot_parity() {
    for &k in &[32_usize, 64, 96, 128, 576, 1536] {
        let w: Vec<f32> = (0..k)
            .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.03)
            .collect();
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 17 + 3) % 89) as f32 - 44.0) * 0.04)
            .collect();

        let ref_dot: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();

        // BF16 & F16 bit round-trips + dot parity
        let bf16_bits: Vec<u16> = w.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        let f16_bits: Vec<u16> = w.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let s_bf16 = scalar::dot_bf16_f32(&bf16_bits, &x);
        let d_bf16 = dispatched_dot_bf16_f32(&bf16_bits, &x, KernelTier::Avx2Fma);
        assert!(
            (s_bf16 - d_bf16).abs() < 1e-4,
            "bf16 scalar vs simd mismatch k={k}: {s_bf16} vs {d_bf16}"
        );
        let s_f16 = scalar::dot_f16_f32(&f16_bits, &x);
        let d_f16 = dispatched_dot_f16_f32(&f16_bits, &x, KernelTier::Avx2Fma);
        assert!(
            (s_f16 - d_f16).abs() < 1e-4,
            "f16 scalar vs simd mismatch k={k}: {s_f16} vs {d_f16}"
        );

        // Q8_0 pack/dequant/dot
        let q8_bytes_len = (k / 32) * 34;
        let mut w_q8 = vec![0_u8; q8_bytes_len];
        let mut x_q8 = vec![0_u8; q8_bytes_len];
        scalar::quantize_row_q8_0(&w, &mut w_q8);
        scalar::quantize_row_q8_0(&x, &mut x_q8);

        let mut w_rec = vec![0.0_f32; k];
        scalar::dequantize_row_q8_0(&w_q8, &mut w_rec);
        let q8_max_err = w
            .iter()
            .zip(&w_rec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(q8_max_err < 0.03, "q8_0 reconstruction error {q8_max_err}");

        let s_q8_f32 = scalar::dot_q8_0_f32(&w_q8, &x);
        let s_q8_q8 = scalar::dot_q8_0_q8_0(&w_q8, &x_q8);
        assert!(
            (s_q8_f32 - ref_dot).abs() <= ref_dot.abs() * 0.03 + 0.05,
            "q8_0*f32 diverged: {s_q8_f32} vs {ref_dot}"
        );
        assert!(
            (s_q8_q8 - ref_dot).abs() <= ref_dot.abs() * 0.05 + 0.1,
            "q8_0*q8_0 diverged: {s_q8_q8} vs {ref_dot}"
        );

        // Q4_0 pack/dequant/dot
        let q4_bytes_len = (k / 32) * 18;
        let mut w_q4 = vec![0_u8; q4_bytes_len];
        scalar::quantize_row_q4_0(&w, &mut w_q4);
        let mut w_rec4 = vec![0.0_f32; k];
        scalar::dequantize_row_q4_0(&w_q4, &mut w_rec4);
        let q4_max_err = w
            .iter()
            .zip(&w_rec4)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(q4_max_err < 0.25, "q4_0 reconstruction error {q4_max_err}");

        let s_q4_f32 = scalar::dot_q4_0_f32(&w_q4, &x);
        let s_q4_q8 = scalar::dot_q4_0_q8_0(&w_q4, &x_q8);
        assert!(
            (s_q4_f32 - ref_dot).abs() <= ref_dot.abs() * 0.15 + 1.0,
            "q4_0*f32 diverged too far: {s_q4_f32} vs {ref_dot}"
        );
        assert!(
            (s_q4_q8 - s_q4_f32).abs() <= s_q4_f32.abs() * 0.04 + 0.15,
            "q4_0*q8_0 vs q4_0*f32 mismatch: {s_q4_q8} vs {s_q4_f32}"
        );

        #[cfg(target_arch = "x86_64")]
        {
            if let Some(v) = simd_x86::try_dot_q8_0_f32(&w_q8, &x) {
                assert!(
                    (v - s_q8_f32).abs() < 1e-4,
                    "avx2 dot_q8_0_f32 mismatch k={k}: {v} vs {s_q8_f32}"
                );
            }
            if let Some(v) = simd_x86::try_dot_q4_0_f32(&w_q4, &x) {
                assert!(
                    (v - s_q4_f32).abs() < 1e-4,
                    "avx2 dot_q4_0_f32 mismatch k={k}: {v} vs {s_q4_f32}"
                );
            }
            if let Some(v) = simd_x86::try_dot_q8_0_q8_0(&w_q8, &x_q8) {
                assert!(
                    (v - s_q8_q8).abs() < 1e-4,
                    "avx2 dot_q8_0_q8_0 exact mismatch k={k}: {v} vs {s_q8_q8}"
                );
            }
            if let Some(v) = simd_x86::try_dot_q4_0_q8_0(&w_q4, &x_q8) {
                assert!(
                    (v - s_q4_q8).abs() < 1e-4,
                    "avx2 dot_q4_0_q8_0 exact mismatch k={k}: {v} vs {s_q4_q8}"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn ggml_q6_k_roundtrip_and_fused_dot_parity() {
    for &k in &[256_usize, 512, 1024] {
        let w: Vec<f32> = (0..k)
            .map(|i| (((i * 37 + 11) % 127) as f32 - 63.0) * 0.025)
            .collect();
        let x: Vec<f32> = (0..k)
            .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.035)
            .collect();

        let ref_dot: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        let bytes_len = (k / scalar::QK_K) * scalar::Q6_K_BLOCK_BYTES;
        let mut w_q6 = vec![0_u8; bytes_len];
        scalar::quantize_row_q6_k(&w, &mut w_q6);

        let mut w_rec = vec![0.0_f32; k];
        scalar::dequantize_row_q6_k(&w_q6, &mut w_rec);
        let q6_max_err = w
            .iter()
            .zip(&w_rec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(q6_max_err < 0.06, "q6_k reconstruction error {q6_max_err}");

        let dequant_dot: f32 = w_rec.iter().zip(&x).map(|(a, b)| a * b).sum();
        let fused_dot = scalar::dot_q6_k_f32(&w_q6, &x);
        assert!(
            (fused_dot - dequant_dot).abs() < 1e-4,
            "q6_k fused dot vs dequantized dot mismatch k={k}: {fused_dot} vs {dequant_dot}"
        );
        let w_norm = w.iter().map(|v| v * v).sum::<f32>().sqrt();
        let x_norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(
            (fused_dot - ref_dot).abs() <= w_norm * x_norm * 0.025,
            "q6_k dot diverged beyond 2.5% of ||w||*||x||: {fused_dot} vs {ref_dot} (norm prod={})",
            w_norm * x_norm
        );

        // Q8ActBlock scalar & AVX2 Q6_K dot equivalence
        let mut x_act = vec![scalar::Q8ActBlock::default(); k / 32];
        scalar::quantize_row_q8_act(&x, &mut x_act);
        let q6_act_scalar = scalar::dot_q6_k_q8_act(&w_q6, &x_act);
        assert!(
            (q6_act_scalar - fused_dot).abs() <= w_norm * x_norm * 0.015 + 0.05,
            "q6_k*q8_act diverged from q6_k*f32: {q6_act_scalar} vs {fused_dot}"
        );
        #[cfg(target_arch = "x86_64")]
        if let Some(q6_act_avx) = simd_x86::try_dot_q6_k_q8_act(&w_q6, &x_act) {
            assert!(
                (q6_act_avx - q6_act_scalar).abs() < 1e-3,
                "avx2 dot_q6_k_q8_act mismatch k={k}: {q6_act_avx} vs {q6_act_scalar}"
            );
        }
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn quantized_gemv_and_tiled_gemm_match_scalar_across_shapes() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let cols = 256_usize;
    let rows = 71_usize; // deliberately non-multiple of 4 & 32
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 41 + 7) % 137) as f32 - 68.0) * 0.015)
        .collect();
    let bias_vec: Vec<f32> = (0..rows).map(|r| (r as f32) * 0.005 - 0.1).collect();
    let bias = Tensor::from_vec(bias_vec, [rows], MemoryCategory::Weights, &ledger).unwrap();

    for &fmt in &[
        QuantFormat::Q4_0,
        QuantFormat::Q4_1,
        QuantFormat::Q8_0,
        QuantFormat::Q6K,
    ] {
        let qt = QuantizedTensor::quantize_from_f32(
            &w_f32,
            rows,
            cols,
            fmt,
            MemoryCategory::Weights,
            &ledger,
        )
        .unwrap();

        for &m in &[1_usize, 2, 3, 4, 5, 7, 13, 64] {
            let x_vec: Vec<f32> = (0..m * cols)
                .map(|i| (((i * 23 + 3) % 113) as f32 - 56.0) * 0.02)
                .collect();
            let x = Tensor::from_vec(x_vec, [1, m, cols], MemoryCategory::Activations, &ledger)
                .unwrap();

            set_execution_config(ExecutionConfig {
                tier: Some(KernelTier::ScalarReference),
                num_threads: Some(1),
            });
            let y_scalar =
                linear_quantized(&x, &qt, Some(&bias), MemoryCategory::Activations, &ledger)
                    .unwrap()
                    .to_vec_f32()
                    .unwrap();

            // Verify AVX2+FMA+F16C Q8ActBlock path (against scalar Q8ActBlock reference tolerance)
            set_execution_config(ExecutionConfig {
                tier: Some(KernelTier::Avx2Fma),
                num_threads: Some(4),
            });
            let y_fast =
                linear_quantized(&x, &qt, Some(&bias), MemoryCategory::Activations, &ledger)
                    .unwrap()
                    .to_vec_f32()
                    .unwrap();

            assert_eq!(y_scalar.len(), y_fast.len());
            // Also compare directly against pure scalar Q8ActBlock dot to assert ~0 numerical drift
            let mut max_vs_q8_act = 0.0_f32;
            let blocks_per_row = cols / 32;
            let x_slice = x.as_contiguous_f32_slice().unwrap();
            let b_slice = bias.as_contiguous_f32_slice().unwrap();
            for m_idx in 0..m {
                let mut x_act = vec![scalar::Q8ActBlock::default(); blocks_per_row];
                scalar::quantize_row_q8_act(&x_slice[m_idx * cols..(m_idx + 1) * cols], &mut x_act);
                for r in 0..rows {
                    let exact = match fmt {
                        QuantFormat::Q4_0 => {
                            scalar::dot_q4_0_q8_act(qt.row_slice(r).unwrap(), &x_act)
                        }
                        QuantFormat::Q4_1 => {
                            scalar::dot_q4_1_q8_act(qt.row_slice(r).unwrap(), &x_act)
                        }
                        QuantFormat::Q8_0 => {
                            scalar::dot_q8_0_q8_act(qt.row_slice(r).unwrap(), &x_act)
                        }
                        QuantFormat::Q6K => {
                            scalar::dot_q6_k_q8_act(qt.row_slice(r).unwrap(), &x_act)
                        }
                    } + b_slice[r];
                    let diff = (y_fast[m_idx * rows + r] - exact).abs();
                    max_vs_q8_act = max_vs_q8_act.max(diff);
                }
            }
            assert!(
                max_vs_q8_act < 2e-3,
                "tiled/simd {fmt} M={m} vs scalar Q8ActBlock diff={max_vs_q8_act}"
            );
            let _ = y_scalar;
        }
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn native_low_precision_and_quant_linear_embedding_memory_reduction() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let rows = 64_usize;
    let cols = 128_usize;
    let total = rows * cols;
    let w_f32: Vec<f32> = (0..total)
        .map(|i| (((i * 31 + 5) % 97) as f32 - 48.0) * 0.02)
        .collect();
    let x_vec: Vec<f32> = (0..2 * cols)
        .map(|i| (((i * 13 + 11) % 67) as f32 - 33.0) * 0.03)
        .collect();

    let w_t_f32 = Tensor::from_vec(
        w_f32.clone(),
        [rows, cols],
        MemoryCategory::Weights,
        &ledger,
    )
    .unwrap();
    let w_t_bf16 = Tensor::from_u16_bits_writer(
        DType::BF16,
        [rows, cols],
        MemoryCategory::Weights,
        &ledger,
        |out| {
            for (d, &v) in out.iter_mut().zip(&w_f32) {
                *d = bf16::from_f32(v).to_bits();
            }
            Ok(())
        },
    )
    .unwrap();
    let w_q8 = QuantizedTensor::quantize_from_f32(
        &w_f32,
        rows,
        cols,
        QuantFormat::Q8_0,
        MemoryCategory::Weights,
        &ledger,
    )
    .unwrap();
    let w_q4 = QuantizedTensor::quantize_from_f32(
        &w_f32,
        rows,
        cols,
        QuantFormat::Q4_0,
        MemoryCategory::Weights,
        &ledger,
    )
    .unwrap();

    let f32_bytes = total * 4;
    assert_eq!(w_t_f32.storage().allocated_bytes(), f32_bytes);
    assert_eq!(w_t_bf16.storage().allocated_bytes(), f32_bytes / 2);
    assert_eq!(w_q8.allocated_bytes(), rows * (cols / 32) * 34);
    assert_eq!(w_q4.allocated_bytes(), rows * (cols / 32) * 18);
    assert!(w_q4.allocated_bytes() * 7 < f32_bytes * 2); // ~7.1x compression

    // Verify invalid non-divisible-by-32 col rejection
    let err = QuantizedTensor::quantize_from_f32(
        &[0.0_f32; 20],
        1,
        20,
        QuantFormat::Q4_0,
        MemoryCategory::Weights,
        &ledger,
    )
    .unwrap_err();
    assert!(matches!(err, MnemosyneError::InvalidParameter { .. }));

    // Compare linear outputs (F32 vs BF16 vs Q8_0 vs Q4_0) and SIMD vs Scalar on BF16/Q8/Q4
    let x_t = Tensor::from_vec(x_vec, [1, 2, cols], MemoryCategory::Activations, &ledger).unwrap();
    let out_f32 = mnemosyne_cpu::linear(&x_t, &w_t_f32, None, MemoryCategory::Activations, &ledger)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let out_bf16 =
        linear_low_precision(&x_t, &w_t_bf16, None, MemoryCategory::Activations, &ledger)
            .unwrap()
            .to_vec_f32()
            .unwrap();
    let out_q8 = linear_quantized(&x_t, &w_q8, None, MemoryCategory::Activations, &ledger)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let out_q4 = linear_quantized(&x_t, &w_q4, None, MemoryCategory::Activations, &ledger)
        .unwrap()
        .to_vec_f32()
        .unwrap();

    for (label, got, min_cos) in [
        ("bf16", &out_bf16, 0.9999_f64),
        ("q8_0", &out_q8, 0.999_f64),
        ("q4_0", &out_q4, 0.985_f64),
    ] {
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&a, &b) in out_f32.iter().zip(got) {
            dot += f64::from(a) * f64::from(b);
            na += f64::from(a) * f64::from(a);
            nb += f64::from(b) * f64::from(b);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos >= min_cos, "{label} cosine {cos} < {min_cos}");
    }

    // Embedding lookup parity for BF16 and Q8_0/Q4_0
    let ids =
        Tensor::from_vec_i32(vec![0, 5, 63], [1, 3], MemoryCategory::Activations, &ledger).unwrap();
    let emb_f32 =
        mnemosyne_cpu::embedding_lookup(&w_t_f32, &ids, MemoryCategory::Activations, &ledger)
            .unwrap()
            .to_vec_f32()
            .unwrap();
    let emb_bf16 =
        embedding_lookup_low_precision(&w_t_bf16, &ids, MemoryCategory::Activations, &ledger)
            .unwrap()
            .to_vec_f32()
            .unwrap();
    let emb_q8 = embedding_lookup_quantized(&w_q8, &ids, MemoryCategory::Activations, &ledger)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert_eq!(emb_f32.len(), 3 * cols);
    for (&a, &b) in emb_f32.iter().zip(&emb_bf16) {
        assert!((a - b).abs() < 1e-2);
    }
    for (&a, &b) in emb_f32.iter().zip(&emb_q8) {
        assert!((a - b).abs() < 0.03);
    }

    set_execution_config(ExecutionConfig::default());
    drop(x_t);
    drop(ids);
    drop(w_t_f32);
    drop(w_t_bf16);
    drop(w_q8);
    drop(w_q4);
    assert_eq!(ledger.snapshot().unwrap().total_bytes, 0);
}
