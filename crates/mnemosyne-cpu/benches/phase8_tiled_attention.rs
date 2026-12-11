//! Release-mode Phase 8 benchmark comparing Mnemosyne's existing `O(K)`-scratch
//! `scaled_dot_product_attention` against IO-aware `(block_q, block_kv)`-tiled online-softmax
//! attention (`tiled_scaled_dot_product_attention`) across sequence lengths 128..4096.

use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, Tensor};
use mnemosyne_cpu::kernels::scalar::scaled_dot_product_attention_with_scratch_into;
use mnemosyne_cpu::kernels::tiled_attention::{
    TiledAttentionConfig, tiled_scaled_dot_product_attention_fast_into,
    tiled_scaled_dot_product_attention_scalar_with_scratch_into,
};
use mnemosyne_cpu::{ExecutionConfig, KernelTier, set_execution_config};

#[derive(Debug, Clone)]
struct BenchRow {
    name: String,
    kernel: &'static str,
    workload: &'static str,
    seq_len: usize,
    q_len: usize,
    kv_len: usize,
    scratch_bytes: usize,
    median_us: f64,
    p95_us: f64,
    effective_gflops: f64,
    max_abs_vs_std: f64,
}

#[allow(clippy::cast_precision_loss)]
fn deterministic_vec(len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) * (scale / 125.0))
        .collect()
}

fn summarize_us(mut samples: Vec<f64>) -> (f64, f64) {
    samples.sort_by(f64::total_cmp);
    let len = samples.len();
    let median = if len % 2 == 1 {
        samples[len / 2]
    } else {
        f64::midpoint(samples[len / 2 - 1], samples[len / 2])
    };
    let p95 = samples[((len - 1) * 95) / 100];
    (median, p95)
}

#[allow(clippy::cast_precision_loss)]
fn time_kernel<F: FnMut()>(warmup: usize, reps: usize, mut f: F) -> (f64, f64) {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        f();
        let d: Duration = t0.elapsed();
        samples.push(d.as_secs_f64() * 1e6);
    }
    summarize_us(samples)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| f64::from((x - y).abs()))
        .fold(0.0_f64, f64::max)
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn main() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let n_q_heads = 8_usize;
    let n_kv_heads = 2_usize;
    let head_dim = 64_usize;
    let cfg = TiledAttentionConfig::default();

    let mut rows = Vec::new();
    set_execution_config(ExecutionConfig {
        tier: Some(mnemosyne_cpu::dispatch::detect_best_tier()),
        num_threads: Some(6),
    });

    for &seq_len in &[128_usize, 512, 1024, 2048, 4096] {
        let k_len = seq_len;
        let k_vec = deterministic_vec(n_kv_heads * k_len * head_dim, 0.5);
        let v_vec = deterministic_vec(n_kv_heads * k_len * head_dim, 0.5);
        let k = Tensor::from_vec(
            k_vec,
            [1, n_kv_heads, k_len, head_dim],
            MemoryCategory::KvCache,
            &ledger,
        )
        .expect("k");
        let v = Tensor::from_vec(
            v_vec,
            [1, n_kv_heads, k_len, head_dim],
            MemoryCategory::KvCache,
            &ledger,
        )
        .expect("v");

        for &(workload, q_len, past_len, warmup, reps) in &[
            (
                "prefill",
                seq_len,
                0_usize,
                1_usize,
                if seq_len >= 2048 { 3_usize } else { 5_usize },
            ),
            ("decode", 1_usize, seq_len - 1, 2_usize, 20_usize),
        ] {
            let q_vec = deterministic_vec(n_q_heads * q_len * head_dim, 0.5);
            let q = Tensor::from_vec(
                q_vec,
                [1, n_q_heads, q_len, head_dim],
                MemoryCategory::Activations,
                &ledger,
            )
            .expect("q");

            let out_len = n_q_heads * q_len * head_dim;
            let mut out_std = vec![0.0_f32; out_len];
            let mut std_scratch = vec![0.0_f32; k_len];
            let mut out_tiled_scalar = vec![0.0_f32; out_len];
            let mut tiled_scratch = vec![0.0_f32; cfg.block_q * cfg.block_kv];
            let mut out_tiled_fast = vec![0.0_f32; out_len];

            // Causal attention effective FLOPs: ~ 2 * H_q * valid_pairs * 2 * D (QK^T + PV)
            let valid_pairs = if q_len == 1 {
                k_len as f64
            } else {
                0.5 * (q_len as f64) * (k_len as f64)
            };
            let flops = 4.0 * (n_q_heads as f64) * valid_pairs * (head_dim as f64);

            // Standard O(K)-scratch SDPA (run scalar reference up to seq 2048 prefill & all decode)
            if seq_len <= 2048 || q_len == 1 {
                let (med, p95) = time_kernel(warmup, reps, || {
                    scaled_dot_product_attention_with_scratch_into(
                        black_box(&q),
                        black_box(&k),
                        black_box(&v),
                        None,
                        true,
                        past_len,
                        None,
                        &mut std_scratch,
                        &mut out_std,
                    )
                    .expect("std sdpa");
                    black_box(&out_std);
                });
                rows.push(BenchRow {
                    name: format!("{workload}_s{seq_len}_standard_o_k"),
                    kernel: "standard_o_k_scalar",
                    workload,
                    seq_len,
                    q_len,
                    kv_len: k_len,
                    scratch_bytes: k_len * 4,
                    median_us: med,
                    p95_us: p95,
                    effective_gflops: flops / (med * 1e3),
                    max_abs_vs_std: 0.0,
                });

                let (med_ts, p95_ts) = time_kernel(warmup, reps, || {
                    tiled_scaled_dot_product_attention_scalar_with_scratch_into(
                        black_box(&q),
                        black_box(&k),
                        black_box(&v),
                        None,
                        true,
                        past_len,
                        None,
                        cfg,
                        &mut tiled_scratch,
                        &mut out_tiled_scalar,
                    )
                    .expect("tiled scalar");
                    black_box(&out_tiled_scalar);
                });
                rows.push(BenchRow {
                    name: format!("{workload}_s{seq_len}_tiled_scalar"),
                    kernel: "tiled_32x64_scalar",
                    workload,
                    seq_len,
                    q_len,
                    kv_len: k_len,
                    scratch_bytes: cfg.block_q * cfg.block_kv * 4,
                    median_us: med_ts,
                    p95_us: p95_ts,
                    effective_gflops: flops / (med_ts * 1e3),
                    max_abs_vs_std: max_abs_diff(&out_tiled_scalar, &out_std),
                });
            }

            let (med_tf, p95_tf) = time_kernel(warmup, reps, || {
                tiled_scaled_dot_product_attention_fast_into(
                    black_box(&q),
                    black_box(&k),
                    black_box(&v),
                    None,
                    true,
                    past_len,
                    None,
                    cfg,
                    &mut out_tiled_fast,
                )
                .expect("tiled fast");
                black_box(&out_tiled_fast);
            });
            let diff = if seq_len <= 2048 || q_len == 1 {
                max_abs_diff(&out_tiled_fast, &out_std)
            } else {
                tiled_scaled_dot_product_attention_scalar_with_scratch_into(
                    &q,
                    &k,
                    &v,
                    None,
                    true,
                    past_len,
                    None,
                    cfg,
                    &mut tiled_scratch,
                    &mut out_tiled_scalar,
                )
                .expect("ref scalar");
                max_abs_diff(&out_tiled_fast, &out_tiled_scalar)
            };
            rows.push(BenchRow {
                name: format!("{workload}_s{seq_len}_tiled_fast"),
                kernel: "tiled_32x64_simd_mt6",
                workload,
                seq_len,
                q_len,
                kv_len: k_len,
                scratch_bytes: cfg.block_q * cfg.block_kv * 4,
                median_us: med_tf,
                p95_us: p95_tf,
                effective_gflops: flops / (med_tf * 1e3),
                max_abs_vs_std: diff,
            });
        }
    }

    set_execution_config(ExecutionConfig {
        tier: Some(KernelTier::Avx2Fma),
        num_threads: None,
    });

    let rustc_ver = Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .unwrap_or_else(|| "unknown".to_string());

    println!("| Name | Kernel | Seq | Q | Scratch B | Med us | P95 us | GFLOP/s | MaxAbsErr |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");
    let mut json_rows = String::new();
    for (idx, r) in rows.iter().enumerate() {
        println!(
            "| {} | {} | {} | {} | {} | {:.1} | {:.1} | {:.2} | {:.2e} |",
            r.name,
            r.kernel,
            r.seq_len,
            r.q_len,
            r.scratch_bytes,
            r.median_us,
            r.p95_us,
            r.effective_gflops,
            r.max_abs_vs_std,
        );
        let comma = if idx + 1 == rows.len() { "" } else { "," };
        let _ = writeln!(
            json_rows,
            "    {{\"name\": \"{}\", \"kernel\": \"{}\", \"workload\": \"{}\", \"seq_len\": {}, \"q_len\": {}, \"kv_len\": {}, \"scratch_bytes\": {}, \"median_us\": {:.3}, \"p95_us\": {:.3}, \"effective_gflops\": {:.3}, \"max_abs_vs_ref\": {:.6e}}}{comma}",
            r.name,
            r.kernel,
            r.workload,
            r.seq_len,
            r.q_len,
            r.kv_len,
            r.scratch_bytes,
            r.median_us,
            r.p95_us,
            r.effective_gflops,
            r.max_abs_vs_std,
        );
    }

    let out_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("benchmarks/baselines/phase8_tiled_attention_windows_x86_64.json");
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).expect("mkdir");
    }
    let json_doc = format!(
        "{{\n  \"os\": \"{}\",\n  \"arch\": \"{}\",\n  \"rustc\": \"{}\",\n  \"shape\": \"H_q=8, H_kv=2, D=64, block_q={}, block_kv={}\",\n  \"benchmarks\": [\n{}\n  ]\n}}\n",
        std::env::consts::OS,
        std::env::consts::ARCH,
        rustc_ver.trim(),
        cfg.block_q,
        cfg.block_kv,
        json_rows
    );
    fs::write(&out_path, json_doc).expect("write json");
    println!("Wrote {}", out_path.display());
}
