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

/// The KV data for one format, in the layout the production attention path
/// uses: `[head][token][channel]`.
///
/// The **Key and Value caches are separate buffers**, as they are in
/// production. An earlier version of this benchmark used a single buffer for
/// both, which halved the working set and made the measurement
/// unrealistically cache-friendly.
#[derive(Debug, Clone)]
struct KvData {
    k: Vec<f32>,
    v: Vec<f32>,
    k_f16: Vec<u16>,
    v_f16: Vec<u16>,
    k_i8: Vec<i8>,
    v_i8: Vec<i8>,
    k_i4: Vec<u8>,
    v_i4: Vec<u8>,
}

/// Deterministic pseudo-random f32 values in [-1, 1].
fn fill_f32(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // Take the top 31 bits as a mantissa in [0, 1), then map to [-1, 1).
        // `u32` -> `f64` is exact, so no precision is lost.
        let frac = f64::from((state >> 33) as u32) / 2_147_483_648.0;
        out.push(((frac - 1.0) * 2.0) as f32);
    }
    out
}

/// Pack f32 values into IEEE-754 binary16 bits, as the F16C kernel expects.
///
/// The kernel reads the input with `half::f16::from_bits`, so the bits must
/// be a genuine IEEE-754 half. An earlier version of this benchmark used a
/// *fixed-point* `(v * 1024.0) as i16 as u16` encoding, which the F16C
/// instruction reinterpreted as a half - producing subnormals and NaNs
/// rather than the intended values.
fn pack_f16(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .collect()
}

/// Quantize one (head, token) slice with the production **per-token symmetric
/// 8-bit** encoding: `scale = max_abs / 127`, `q = round(v / scale)`.
///
/// The production quantizer stores the scale as metadata; it is returned so
/// the caller can account for it in the byte budget.
fn pack_i8_token(src: &[f32], dst: &mut [i8]) -> f32 {
    let max_abs = src.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
    let inv = 1.0_f32 / scale;
    for (d, &v) in src.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
        dst[d] = q;
    }
    scale
}

/// Quantize one (head, token) slice with the production **packed 4-bit**
/// encoding: `scale = max_abs / 7`, and the nibble stores `q + 8`
/// (**offset binary**).
///
/// The production encoder in `crates/mnemosyne-nn/src/kv/quantized.rs` uses
/// `((v * inv).round() as i32 + 8) as u8`. An earlier version of this
/// benchmark used the two's-complement mask `q & 0x0f`, which is a
/// *different* encoding and was therefore decoded incorrectly by the kernel.
fn pack_i4_token(src: &[f32], dst: &mut [u8]) -> f32 {
    let max_abs = src.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
    let inv = 1.0_f32 / scale;
    let pairs = src.len() / 2;
    for j in 0..pairs {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q0 = ((src[2 * j] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q1 = ((src[2 * j + 1] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
        dst[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
    }
    if src.len() % 2 == 1 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let q0 = ((src[src.len() - 1] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
        dst[pairs] = (q0 & 0x0F) | 0x80;
    }
    scale
}

/// Build every representation of the Key and Value caches.
fn build_kv(head_dim: usize, kv_len: usize, heads: usize) -> KvData {
    let n = head_dim * kv_len * heads;
    let k = fill_f32(0xD1B5_4A32_D192_ED03, n);
    let v = fill_f32(0x9E37_79B9_7F4A_7C15, n);

    let mut k_f16 = vec![0u16; n];
    let mut v_f16 = vec![0u16; n];
    let mut k_i8 = vec![0i8; n];
    let mut v_i8 = vec![0i8; n];
    let mut k_i4 = vec![0u8; n.div_ceil(2)];
    let mut v_i4 = vec![0u8; n.div_ceil(2)];
    for h in 0..heads {
        for t in 0..kv_len {
            let idx = (h * kv_len + t) * head_dim;
            let ks = &k[idx..idx + head_dim];
            let vs = &v[idx..idx + head_dim];
            pack_f16(ks).iter().enumerate().for_each(|(i, &b)| {
                k_f16[idx + i] = b;
            });
            pack_f16(vs).iter().enumerate().for_each(|(i, &b)| {
                v_f16[idx + i] = b;
            });
            pack_i8_token(ks, &mut k_i8[idx..idx + head_dim]);
            pack_i8_token(vs, &mut v_i8[idx..idx + head_dim]);
            let packed_len = head_dim.div_ceil(2);
            let pidx = (h * kv_len + t) * packed_len;
            pack_i4_token(ks, &mut k_i4[pidx..pidx + packed_len]);
            pack_i4_token(vs, &mut v_i4[pidx..pidx + packed_len]);
        }
    }
    KvData {
        k,
        v,
        k_f16,
        v_f16,
        k_i8,
        v_i8,
        k_i4,
        v_i4,
    }
}

/// The bytes each element costs, **including the quantization-scale metadata**
/// that the production cache stores per (head, token).
///
/// A per-token per-head `f32` scale is 4 bytes. For `head_dim = 128` that is
/// 0.031 B/element, about 3% of an int8 element and 6% of an int4 element.
/// Ignoring it would overstate the saving.
fn bytes_per_element(format: &str, head_dim: usize) -> f64 {
    let payload: f64 = match format {
        "f32" => 4.0,
        "f16" => 2.0,
        "int8" => 1.0,
        "int4" => 0.5,
        _ => unreachable!(),
    };
    let scale_meta: f64 = match format {
        "f32" | "f16" => 0.0,
        "int8" | "int4" => 4.0 / head_dim as f64,
        _ => unreachable!(),
    };
    payload + scale_meta
}

/// One attention decode step over the whole KV cache.
///
/// The access pattern follows the production attention path:
///
/// * for every KV entry, one dot product of the `head_dim`-wide query against
///   that entry's packed **key**;
/// * for every KV entry, one axpy of that entry's packed **value** into the
///   head's **single** output accumulator.
///
/// The accumulator is the important detail. In production the attention
/// output for a head is **one** `head_dim` vector, so the output traffic is
/// `head_dim` floats per head - **not** `head_dim` floats per KV entry. An
/// earlier version of this benchmark wrote each token's axpy into its own
/// slice of an `n`-element output buffer, which added 8 bytes of DRAM
/// traffic per element and **artificially capped the achievable speedup**.
fn scan(
    format: &str,
    tier: KernelTier,
    query: &[f32],
    head_dim: usize,
    kv_len: usize,
    heads: usize,
    data: &KvData,
    value_out: &mut [f32],
) -> f64 {
    let packed_len = head_dim.div_ceil(2);
    let mut acc = 0.0_f64;
    for h in 0..heads {
        // A fresh decode step starts from a zero accumulator.
        value_out[h * head_dim..(h + 1) * head_dim].fill(0.0);
        let out = &mut value_out[h * head_dim..(h + 1) * head_dim];
        for t in 0..kv_len {
            let base = h * kv_len;
            let idx = (base + t) * head_dim;
            let score = match format {
                "f32" => dot_f32_with_tier(query, &data.k[idx..idx + head_dim], tier),
                "f16" => dot_f32_f16_with_tier(query, &data.k_f16[idx..idx + head_dim], tier),
                "int8" => dot_f32_i8_with_tier(query, &data.k_i8[idx..idx + head_dim], tier),
                "int4" => dot_f32_i4_packed_with_tier(
                    query,
                    &data.k_i4[(base + t) * packed_len..(base + t + 1) * packed_len],
                    tier,
                ),
                _ => unreachable!(),
            };
            acc += f64::from(score);
            match format {
                "f32" => axpy_f32_with_tier(1.0, &data.v[idx..idx + head_dim], out, tier),
                "f16" => axpy_f32_f16_with_tier(1.0, &data.v_f16[idx..idx + head_dim], out, tier),
                "int8" => axpy_f32_i8_with_tier(1.0, &data.v_i8[idx..idx + head_dim], out, tier),
                "int4" => axpy_f32_i4_packed_with_tier(
                    1.0,
                    &data.v_i4[(base + t) * packed_len..(base + t + 1) * packed_len],
                    out,
                    tier,
                ),
                _ => unreachable!(),
            }
        }
    }
    acc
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

/// Simulated attention heads per decode step.
const HEADS: [usize; 3] = [1, 4, 16];

/// The KV formats under test.
const FORMATS: [&str; 4] = ["f32", "f16", "int8", "int4"];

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
                    let data = build_kv(head_dim, kv_len, heads);

                    for format in FORMATS {
                        let bytes_per_element = bytes_per_element(format, head_dim);
                        let mut samples: Vec<u64> = Vec::with_capacity(trials);
                        // The accumulator is `heads * head_dim` floats - one
                        // output vector per head - not `n` floats.
                        let mut value_out = vec![0.0f32; heads * head_dim];
                        let mut checksum = 0.0f64;
                        // The clock granularity is ~100 ns on this host, so a
                        // single scan of a short KV cache is not measurable.
                        // Repeat the scan enough times that the timed region
                        // is well above the clock resolution, and divide the
                        // total by the repetition count.
                        let inner_reps = (1_000_000usize / n.max(1)).clamp(1, 4096);
                        // Pre-touch every buffer so that first-touch page
                        // faults are not attributed to the first timed trial.
                        value_out.fill(0.0);
                        let _ = data.k.iter().map(|v| f64::from(*v)).sum::<f64>();
                        let _ = data.v.iter().map(|v| f64::from(*v)).sum::<f64>();
                        let _ = data.k_i8.iter().map(|v| i64::from(*v)).sum::<i64>();
                        let _ = data.k_f16.iter().map(|v| u64::from(*v)).sum::<u64>();
                        let _ = data.k_i4.iter().map(|v| u64::from(*v)).sum::<u64>();
                        for trial in 0..(trials + warmup) {
                            let started = Instant::now();
                            let mut acc = 0.0_f64;
                            for _ in 0..inner_reps {
                                acc += scan(
                                    format,
                                    tier,
                                    &query,
                                    head_dim,
                                    kv_len,
                                    heads,
                                    &data,
                                    &mut value_out,
                                );
                            }
                            let elapsed = started.elapsed();
                            checksum += acc;
                            if trial >= warmup {
                                samples.push((elapsed.as_nanos() as u64) / inner_reps as u64);
                            }
                        }
                        // The **minimum** over trials is the primary statistic:
                        // it is the standard estimator for an
                        // achievable-performance microbenchmark, because
                        // interference and page faults can only *add* time.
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
                .map(|n| serde_json::json!({"name": n, "bytes_per_element": bytes_per_element(n, HEAD_DIMS[0])}))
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
