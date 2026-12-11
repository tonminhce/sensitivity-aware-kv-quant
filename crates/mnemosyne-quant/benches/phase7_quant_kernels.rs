//! Phase 7 / Milestone 3.1 kernel-only micro-benchmark measuring Scalar vs AVX2
//! (`Q4_0`, `Q8_0`, `Q6_K`) GEMV (`M = 1`) and L2-slab tiled GEMM (`M = 64`),
//! emitting reproducible JSON to `benchmarks/baselines/m3_quant_kernels_windows_x86_64.json`.

#![allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, Tensor};
use mnemosyne_cpu::{ExecutionConfig, KernelTier, set_execution_config};
use mnemosyne_quant::{QuantFormat, QuantizedTensor, linear_quantized};
use serde_json::json;

fn bench_op<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> (f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut times_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    times_us.sort_by(f64::total_cmp);
    let med = times_us[times_us.len() / 2];
    let p95 = times_us[(times_us.len() * 95 / 100).min(times_us.len() - 1)];
    (med, p95)
}

fn main() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let rows = 1536_usize;
    let cols = 1536_usize;
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 37 + 13) % 199) as f32 - 99.0) * 0.01)
        .collect();

    let mut records = Vec::new();
    for &fmt in &[QuantFormat::Q4_0, QuantFormat::Q8_0, QuantFormat::Q6K] {
        let qt = QuantizedTensor::quantize_from_f32(
            &w_f32,
            rows,
            cols,
            fmt,
            MemoryCategory::Weights,
            &ledger,
        )
        .expect("quantize benchmark weight");
        let w_bytes = qt.allocated_bytes();

        for &m in &[1_usize, 64_usize] {
            let x_data: Vec<f32> = (0..m * cols)
                .map(|i| (((i * 19 + 5) % 131) as f32 - 65.0) * 0.02)
                .collect();
            let x_tensor =
                Tensor::from_vec(x_data, [1, m, cols], MemoryCategory::Activations, &ledger)
                    .expect("activation tensor");

            let flops = 2.0_f64 * (m as f64) * (rows as f64) * (cols as f64);
            let iters = if m == 1 { 20 } else { 10 };

            for &(tier_label, tier) in &[
                ("scalar_1t", KernelTier::ScalarReference),
                ("avx2_1t", KernelTier::Avx2Fma),
                ("avx2_14t", KernelTier::Avx2Fma),
            ] {
                if fmt == QuantFormat::Q6K && m == 64 && tier_label == "scalar_1t" {
                    // Quick 2-iter run to keep total bench fast while collecting real measurement.
                    set_execution_config(ExecutionConfig {
                        tier: Some(tier),
                        num_threads: Some(1),
                    });
                    let (med_us, p95_us) = bench_op(1, 3, || {
                        let y = linear_quantized(
                            &x_tensor,
                            &qt,
                            None,
                            MemoryCategory::Activations,
                            &ledger,
                        )
                        .unwrap();
                        black_box(y);
                    });
                    let gflops = (flops / 1e9) / (med_us / 1e6);
                    let gbps = ((w_bytes as f64) / 1e9) / (med_us / 1e6);
                    println!(
                        "{:5} M={:2} {:9}: med={:8.1} us p95={:8.1} us | {:6.2} GFLOP/s | eff_w_bw={:6.2} GB/s",
                        fmt.as_str(),
                        m,
                        tier_label,
                        med_us,
                        p95_us,
                        gflops,
                        gbps
                    );
                    records.push(json!({
                        "format": fmt.as_str(),
                        "m": m,
                        "rows": rows,
                        "cols": cols,
                        "tier": tier_label,
                        "median_us": med_us,
                        "p95_us": p95_us,
                        "gflops": gflops,
                        "weight_bytes": w_bytes,
                        "effective_weight_gbps": gbps,
                    }));
                    continue;
                }

                let n_threads = if tier_label.ends_with("14t") {
                    Some(14)
                } else {
                    Some(1)
                };
                set_execution_config(ExecutionConfig {
                    tier: Some(tier),
                    num_threads: n_threads,
                });
                let (med_us, p95_us) = bench_op(2, iters, || {
                    let y = linear_quantized(
                        &x_tensor,
                        &qt,
                        None,
                        MemoryCategory::Activations,
                        &ledger,
                    )
                    .unwrap();
                    black_box(y);
                });
                let gflops = (flops / 1e9) / (med_us / 1e6);
                let gbps = ((w_bytes as f64) / 1e9) / (med_us / 1e6);
                println!(
                    "{:5} M={:2} {:9}: med={:8.1} us p95={:8.1} us | {:6.2} GFLOP/s | eff_w_bw={:6.2} GB/s",
                    fmt.as_str(),
                    m,
                    tier_label,
                    med_us,
                    p95_us,
                    gflops,
                    gbps
                );
                records.push(json!({
                    "format": fmt.as_str(),
                    "m": m,
                    "rows": rows,
                    "cols": cols,
                    "tier": tier_label,
                    "median_us": med_us,
                    "p95_us": p95_us,
                    "gflops": gflops,
                    "weight_bytes": w_bytes,
                    "effective_weight_gbps": gbps,
                }));
            }
        }
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let out_path = root.join("benchmarks/baselines/m3_quant_kernels_windows_x86_64.json");
    std::fs::write(
        &out_path,
        serde_json::to_string_pretty(&json!({
            "schema_version": 1,
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "shape": [rows, cols],
            "benchmarks": records,
        }))
        .unwrap()
            + "\n",
    )
    .expect("write kernel bench baseline");
    println!("Wrote {}", out_path.display());
}
