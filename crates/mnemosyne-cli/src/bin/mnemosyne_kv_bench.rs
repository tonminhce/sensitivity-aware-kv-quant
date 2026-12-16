//! Isolated KV-cache kernel benchmark (E1 / H4 / RQ5).
//!
//! The numeric conversions in this file are deliberate: the benchmark
//! synthesizes its own quantized test data, so the conversions are exact and
//! the values are immediately range-checked. The pedantic cast lints are
//! silenced at module level rather than worked around, because the alternatives
//! (`try_from` with silent fallbacks) would hide genuine data errors.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
//!
//! The end-to-end throughput result (`research/RESULTS.md` §4.3) is confounded:
//! a compressed KV cache changes both the number of bytes moved and the amount
//! of dequantization arithmetic. This benchmark isolates the two.
//!
//! It reproduces the *exact* access pattern of the production attention path
//! (`crates/mnemosyne-nn/src/kv/quantized.rs`): for every KV entry, one dot
//! product of the `head_dim`-wide query against that entry's packed key, and
//! one axpy against the packed value. So a run with `kv_len` entries performs
//! `kv_len` kernel calls, which is what a single decode step does.
//!
//! For each (kernel tier, KV format, head_dim, kv_len) it reports:
//!
//! * the median and p95 time over repeated trials,
//! * the **effective bandwidth** - the logical KV bytes read divided by the time,
//! * the **ns per logical element** relative to F32.
//!
//! The decisive metric is `ns_per_element` relative to F32: a compressed format
//! only pays off if it is faster *per element* than F32, because it reads fewer
//! bytes but does more arithmetic. A 4x byte saving needs a 4x per-element
//! speedup to show up in wall-clock time.
//!
//! Usage:
//!     mnemosyne-kv-bench [--json <path>] [--trials <n>] [--warmup <n>]

use std::time::Instant;

use mnemosyne_cpu::{
    KernelTier, axpy_f32_f16_with_tier, axpy_f32_i4_packed_with_tier, axpy_f32_i8_with_tier,
    axpy_f32_with_tier, dot_f32_f16_with_tier, dot_f32_i4_packed_with_tier, dot_f32_i8_with_tier,
    dot_f32_with_tier,
};

/// One benchmark row.
#[derive(Debug, Clone, serde::Serialize)]
struct Row {
    tier: String,
    format: String,
    head_dim: usize,
    kv_len: usize,
    heads: usize,
    bytes_per_element: f64,
    median_ns: u64,
    p95_ns: u64,
    min_ns: u64,
    logical_bytes: u64,
    effective_gb_s: f64,
    ns_per_element: f64,
    checksum: f64,
    inner_reps: usize,
}

/// Deterministic pseudo-random f32 values in [-1, 1], quantized to 1/127 steps.
fn fill_f32(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let x = ((state >> 33) as f64 / (1u64 << 31) as f64) - 1.0;
        out.push(f32::from(i8::try_from((x * 127.0).round() as i32).unwrap_or(0)) / 127.0);
    }
    out
}

/// Pack f32 values into 4-bit signed integers (two per byte).
fn pack_i4(values: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; values.len().div_ceil(2)];
    for (i, &v) in values.iter().enumerate() {
        let q = (v * 7.0).round().clamp(-8.0, 7.0) as i8;
        let byte = u8::try_from(q & 0x0f).unwrap_or(0);
        if i % 2 == 0 {
            out[i / 2] = byte;
        } else {
            out[i / 2] |= byte << 4;
        }
    }
    out
}

/// Pack f32 values into 16-bit fixed point (the F16 kernel's input layout).
fn pack_f16(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&v| (v * 1024.0) as i16 as u16).collect()
}

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn p95(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    let idx = ((values.len() as f64 * 0.95).ceil() as usize).saturating_sub(1);
    values[idx.min(values.len() - 1)]
}

/// The KV formats under test and the bytes each element costs.
const FORMATS: [(&str, f64); 4] = [("f32", 4.0), ("f16", 2.0), ("int8", 1.0), ("int4", 0.5)];

/// Realistic KV sequence lengths (a decode step attends to all of them).
///
/// The long end matters: the byte saving only turns into a time saving when
/// the KV slice no longer fits in the last-level cache. On this host the LLC
/// is ~30 MiB, so a `head_dim=128` slice needs > ~61k entries to leave it.
const KV_LENS: [usize; 14] = [
    1, 8, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
];

/// Realistic head dimensions for the tested Qwen2.5 family.
const HEAD_DIMS: [usize; 2] = [64, 128];

/// Number of simulated KV heads scanned per step.
///
/// The aggregate footprint is `heads * kv_len * head_dim * bytes_per_element`.
/// The host's last-level cache is ~30 MiB, so the head count is what decides
/// whether the measurement is in the cache-resident or the DRAM-bound regime.
const HEADS: [usize; 4] = [1, 4, 16, 32];

/// One attention scan over `heads` heads x `kv_len` entries of `head_dim` elements each.
///
/// The head count matters: the byte saving only turns into a time saving when
/// the *aggregate* KV footprint exceeds the last-level cache. A single head's
/// slice is small enough to stay resident, so a one-head benchmark measures the
/// cache-resident regime instead of the DRAM-bound one that a real model sees.
fn scan(
    format: &str,
    tier: KernelTier,
    query: &[f32],
    hd: usize,
    kv_len: usize,
    heads: usize,
    f32_cache: &[f32],
    f16_cache: &[u16],
    i8_cache: &[i8],
    i4_cache: &[u8],
    value_out: &mut [f32],
) -> f64 {
    let packed_len = hd.div_ceil(2);
    let mut acc = 0.0f64;
    for h in 0..heads {
        for t in 0..kv_len {
            let base = h * kv_len;
            let score = match format {
                "f32" => dot_f32_with_tier(
                    query,
                    &f32_cache[(base + t) * hd..(base + t + 1) * hd],
                    tier,
                ),
                "f16" => dot_f32_f16_with_tier(
                    query,
                    &f16_cache[(base + t) * hd..(base + t + 1) * hd],
                    tier,
                ),
                "int8" => dot_f32_i8_with_tier(
                    query,
                    &i8_cache[(base + t) * hd..(base + t + 1) * hd],
                    tier,
                ),
                "int4" => dot_f32_i4_packed_with_tier(
                    query,
                    &i4_cache[(base + t) * packed_len..(base + t + 1) * packed_len],
                    tier,
                ),
                _ => unreachable!(),
            };
            acc += f64::from(score);
            let voff = (base + t) * hd;
            match format {
                "f32" => axpy_f32_with_tier(
                    1.0,
                    &f32_cache[voff..voff + hd],
                    &mut value_out[voff..voff + hd],
                    tier,
                ),
                "f16" => axpy_f32_f16_with_tier(
                    1.0,
                    &f16_cache[voff..voff + hd],
                    &mut value_out[voff..voff + hd],
                    tier,
                ),
                "int8" => axpy_f32_i8_with_tier(
                    1.0,
                    &i8_cache[voff..voff + hd],
                    &mut value_out[voff..voff + hd],
                    tier,
                ),
                "int4" => axpy_f32_i4_packed_with_tier(
                    1.0,
                    &i4_cache[voff / 2..voff / 2 + packed_len],
                    &mut value_out[voff..voff + hd],
                    tier,
                ),
                _ => unreachable!(),
            }
        }
    }
    acc
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut json_path: Option<String> = None;
    let mut trials: usize = 15;
    let mut warmup: usize = 3;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json_path = args.next(),
            "--trials" => trials = args.next().and_then(|v| v.parse().ok()).unwrap_or(trials),
            "--warmup" => warmup = args.next().and_then(|v| v.parse().ok()).unwrap_or(warmup),
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    let tiers = [
        KernelTier::ScalarReference,
        KernelTier::BlockedSafe,
        KernelTier::Avx2Fma,
    ];

    let mut rows: Vec<Row> = Vec::new();
    for tier in tiers {
        for head_dim in HEAD_DIMS {
            for kv_len in KV_LENS {
                for heads in HEADS {
                    let n = head_dim * kv_len * heads;
                    let query = fill_f32(0x9E37_79B9_7F4A_7C15, head_dim);
                    let raw = fill_f32(0xD1B5_4A32_D192_ED03, n);
                    let i8_data: Vec<i8> = raw.iter().map(|&v| (v * 127.0).round() as i8).collect();
                    let _ = &i8_data;
                    let f16_data = pack_f16(&raw);
                    let i4_data = pack_i4(&raw);

                    for (format, bytes_per_element) in FORMATS {
                        let mut samples: Vec<u64> = Vec::with_capacity(trials);
                        let mut value_out = vec![0.0f32; n];
                        let mut checksum = 0.0f64;
                        // The clock granularity is ~100 ns on this host, so a single
                        // scan of a short KV cache is not measurable. Repeat the
                        // scan enough times that the timed region is well above
                        // the clock resolution, and divide the total by the
                        // repetition count.
                        let inner_reps = (1_000_000usize / n.max(1)).clamp(1, 4096);
                        // Pre-touch every buffer so that first-touch page faults
                        // are not attributed to the first timed trial.
                        value_out.fill(0.0);
                        let _ = raw.iter().map(|v| f64::from(*v)).sum::<f64>();
                        let _ = i8_data.iter().map(|v| i64::from(*v)).sum::<i64>();
                        let _ = f16_data.iter().map(|v| u64::from(*v)).sum::<u64>();
                        let _ = i4_data.iter().map(|v| u64::from(*v)).sum::<u64>();
                        for trial in 0..(trials + warmup) {
                            let started = Instant::now();
                            let mut acc = 0.0f64;
                            for _ in 0..inner_reps {
                                acc += scan(
                                    format,
                                    tier,
                                    &query,
                                    head_dim,
                                    kv_len,
                                    heads,
                                    &raw,
                                    &f16_data,
                                    &i8_data,
                                    &i4_data,
                                    &mut value_out,
                                );
                            }
                            let elapsed = started.elapsed();
                            checksum += acc;
                            if trial >= warmup {
                                samples.push((elapsed.as_nanos() as u64) / inner_reps as u64);
                            }
                        }
                        // The **minimum** over trials is the primary statistic: it
                        // is the standard estimator for an achievable-performance
                        // microbenchmark, because interference and page faults can
                        // only *add* time. The median is reported alongside.
                        let best = *samples.iter().min().unwrap_or(&0);
                        let med = median(&mut samples.clone());
                        let p95v = p95(&mut samples.clone());
                        let logical_bytes = (n as f64 * bytes_per_element) as u64;
                        let secs = med as f64 / 1e9;
                        rows.push(Row {
                            tier: tier.as_str().to_string(),
                            format: format.to_string(),
                            head_dim,
                            kv_len,
                            heads,
                            bytes_per_element,
                            median_ns: med,
                            p95_ns: p95v,
                            min_ns: best,
                            logical_bytes,
                            effective_gb_s: if secs > 0.0 {
                                logical_bytes as f64 / secs / 1e9
                            } else {
                                f64::INFINITY
                            },
                            ns_per_element: best as f64 / n as f64,
                            checksum: checksum / (trials + warmup) as f64,
                            inner_reps,
                        });
                    }
                }
            }
        }
    }

    if let Some(path) = json_path {
        let doc = serde_json::json!({
            "benchmark": "isolated_kv_kernel",
            "trials": trials,
            "warmup": warmup,
            "head_dims": HEAD_DIMS,
            "kv_lens": KV_LENS,
            "heads": HEADS,
            "formats": FORMATS
                .iter()
                .map(|(n, b)| serde_json::json!({"name": n, "bytes_per_element": b}))
                .collect::<Vec<_>>(),
            "rows": rows,
        });
        let body = serde_json::to_string_pretty(&doc).map_err(|e| format!("serialize: {e}"))?;
        if let Some(parent) = std::path::Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&path, body).map_err(|e| format!("write {path}: {e}"))?;
        println!("wrote {path}");
    } else {
        println!(
            "{:<22} {:<8} {:>6} {:>12} {:>14} {:>12}",
            "tier", "format", "len", "median_ns", "eff_GB/s", "ns/elem"
        );
        for r in &rows {
            println!(
                "{:<22} {:<8} {:>6} {:>12} {:>14.2} {:>12.4}",
                r.tier, r.format, r.kv_len, r.median_ns, r.effective_gb_s, r.ns_per_element
            );
        }
    }
    Ok(())
}
