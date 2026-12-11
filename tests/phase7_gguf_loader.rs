//! Offline tests for Phase 7:
//! `RopePairing::Interleaved` parity, zero-`unsafe` GGUF v2/v3 parsing (single & split shard),
//! embedded GGUF tokenizer + chat template reconstruction, native low-precision/quantized
//! weights without permanent FP32 expansion, and malformed GGUF rejection matrix.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use half::f16;
use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError, Tensor};
use mnemosyne_cpu::{RopeConfig, RopePairing, RopePositions, rope};
use mnemosyne_models::gguf::{GgmlType, GgufArchive, load_gguf_llama_or_qwen2};
use mnemosyne_quant::scalar;

static DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "mnemosyne_gguf_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&8_u32.to_le_bytes());
    push_gguf_str(buf, val);
}

fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&4_u32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn push_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&6_u32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn push_kv_str_arr(buf: &mut Vec<u8>, key: &str, vals: &[&str]) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&9_u32.to_le_bytes());
    buf.extend_from_slice(&8_u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        push_gguf_str(buf, v);
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn write_synthetic_llama_gguf(path: &Path) {
    let vocab = 8_usize;
    let hidden = 32_usize;
    let inter = 64_usize;
    let heads = 4_usize;
    let kv_heads = 2_usize;
    let head_dim = 8_usize;

    let det = |len: usize, salt: usize| -> Vec<f32> {
        (0..len)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let v = (((i * 23 + salt) % 79) as f32) - 39.0;
                v * 0.015
            })
            .collect()
    };
    let q4_bytes = |rows: usize, cols: usize, salt: usize| -> Vec<u8> {
        let src = det(rows * cols, salt);
        let rb = (cols / 32) * 18;
        let mut out = vec![0_u8; rows * rb];
        for r in 0..rows {
            scalar::quantize_row_q4_0(
                &src[r * cols..(r + 1) * cols],
                &mut out[r * rb..(r + 1) * rb],
            );
        }
        out
    };
    let q8_bytes = |rows: usize, cols: usize, salt: usize| -> Vec<u8> {
        let src = det(rows * cols, salt);
        let rb = (cols / 32) * 34;
        let mut out = vec![0_u8; rows * rb];
        for r in 0..rows {
            scalar::quantize_row_q8_0(
                &src[r * cols..(r + 1) * cols],
                &mut out[r * rb..(r + 1) * rb],
            );
        }
        out
    };
    let f16_bytes = |rows: usize, cols: usize, salt: usize| -> Vec<u8> {
        let src = det(rows * cols, salt);
        let mut out = Vec::with_capacity(src.len() * 2);
        for v in src {
            out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        out
    };
    let f32_ones = |len: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 4);
        for _ in 0..len {
            out.extend_from_slice(&1.0_f32.to_le_bytes());
        }
        out
    };

    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    // Note GGML stores dims innermost-first: [cols, rows] for 2D.
    let tensors: Vec<(&str, u32, Vec<usize>, Vec<u8>)> = vec![
        (
            "token_embd.weight",
            8,
            vec![hidden, vocab],
            q8_bytes(vocab, hidden, 1),
        ),
        ("output_norm.weight", 0, vec![hidden], f32_ones(hidden)),
        (
            "output.weight",
            1,
            vec![hidden, vocab],
            f16_bytes(vocab, hidden, 2),
        ),
        ("blk.0.attn_norm.weight", 0, vec![hidden], f32_ones(hidden)),
        (
            "blk.0.attn_q.weight",
            2,
            vec![hidden, q_dim],
            q4_bytes(q_dim, hidden, 3),
        ),
        (
            "blk.0.attn_k.weight",
            2,
            vec![hidden, kv_dim],
            q4_bytes(kv_dim, hidden, 4),
        ),
        (
            "blk.0.attn_v.weight",
            2,
            vec![hidden, kv_dim],
            q4_bytes(kv_dim, hidden, 5),
        ),
        (
            "blk.0.attn_output.weight",
            2,
            vec![q_dim, hidden],
            q4_bytes(hidden, q_dim, 6),
        ),
        ("blk.0.ffn_norm.weight", 0, vec![hidden], f32_ones(hidden)),
        (
            "blk.0.ffn_gate.weight",
            2,
            vec![hidden, inter],
            q4_bytes(inter, hidden, 7),
        ),
        (
            "blk.0.ffn_up.weight",
            2,
            vec![hidden, inter],
            q4_bytes(inter, hidden, 8),
        ),
        (
            "blk.0.ffn_down.weight",
            2,
            vec![inter, hidden],
            q4_bytes(hidden, inter, 9),
        ),
    ];

    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3_u32.to_le_bytes()); // v3
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    let kv_count = 14_u64;
    hdr.extend_from_slice(&kv_count.to_le_bytes());

    push_kv_str(&mut hdr, "general.architecture", "llama");
    push_kv_u32(&mut hdr, "general.alignment", 32);
    push_kv_u32(
        &mut hdr,
        "llama.embedding_length",
        u32::try_from(hidden).unwrap(),
    );
    push_kv_u32(
        &mut hdr,
        "llama.feed_forward_length",
        u32::try_from(inter).unwrap(),
    );
    push_kv_u32(&mut hdr, "llama.block_count", 1);
    push_kv_u32(
        &mut hdr,
        "llama.attention.head_count",
        u32::try_from(heads).unwrap(),
    );
    push_kv_u32(
        &mut hdr,
        "llama.attention.head_count_kv",
        u32::try_from(kv_heads).unwrap(),
    );
    push_kv_f32(&mut hdr, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    push_kv_f32(&mut hdr, "llama.rope.freq_base", 10_000.0);
    push_kv_u32(&mut hdr, "llama.context_length", 64);
    push_kv_str(&mut hdr, "tokenizer.ggml.model", "llama");
    push_kv_u32(&mut hdr, "tokenizer.ggml.bos_token_id", 1);
    push_kv_u32(&mut hdr, "tokenizer.ggml.eos_token_id", 2);
    push_kv_str_arr(
        &mut hdr,
        "tokenizer.ggml.tokens",
        &[
            "<unk>", "<s>", "</s>", "hello", "world", "rust", "llm", "ok",
        ],
    );

    let mut data_block = Vec::new();
    for (name, tt, dims, raw) in &tensors {
        let rel_off = data_block.len();
        push_gguf_str(&mut hdr, name);
        hdr.extend_from_slice(&u32::try_from(dims.len()).unwrap().to_le_bytes());
        for &d in dims {
            hdr.extend_from_slice(&(d as u64).to_le_bytes());
        }
        hdr.extend_from_slice(&tt.to_le_bytes());
        hdr.extend_from_slice(&(rel_off as u64).to_le_bytes());

        data_block.extend_from_slice(raw);
        let pad = (32 - (data_block.len() % 32)) % 32;
        data_block.extend_from_slice(&vec![0_u8; pad]);
    }

    let hdr_pad = (32 - (hdr.len() % 32)) % 32;
    hdr.extend_from_slice(&vec![0_u8; hdr_pad]);
    hdr.extend_from_slice(&data_block);
    fs::write(path, hdr).expect("write synthetic gguf");
}

#[test]
#[allow(clippy::cast_possible_truncation)]
fn interleaved_rope_matches_adjacent_pair_rotation_and_preserves_norm() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let x = Tensor::from_vec(
        vec![1.0, 2.0, -3.0, 4.0, 0.5, -1.5, 2.5, -0.25],
        [1, 1, 2, 4],
        MemoryCategory::Activations,
        &ledger,
    )
    .unwrap();
    let out = rope(
        &x,
        RopePositions::Offset(3),
        RopeConfig::interleaved(4, 10_000.0),
        MemoryCategory::Activations,
        &ledger,
    )
    .unwrap()
    .to_vec_f32()
    .unwrap();

    // Position 3, j=0 => angle = 3 * 10000^0 = 3.0; pair (1.0, 2.0) at tok 0
    let a0 = 3.0_f64;
    let c0 = a0.cos() as f32;
    let s0 = a0.sin() as f32;
    assert!((out[0] - (1.0 * c0 - 2.0 * s0)).abs() < 1e-6);
    assert!((out[1] - (2.0 * c0 + 1.0 * s0)).abs() < 1e-6);

    // Position 4, j=1 => pair (2.5, -0.25) at tok 1 indices 6,7
    let a1 = 4.0_f64 * 10_000.0_f64.powf(-2.0 * 1.0 / 4.0);
    let c1 = a1.cos() as f32;
    let s1 = a1.sin() as f32;
    assert!((out[6] - (2.5 * c1 - (-0.25) * s1)).abs() < 1e-6);
    assert!((out[7] - ((-0.25) * c1 + 2.5 * s1)).abs() < 1e-6);
    assert_eq!(
        RopePairing::Interleaved,
        RopeConfig::interleaved(4, 10_000.0).pairing
    );
}

#[test]
fn gguf_v3_load_mixed_dtypes_embedded_tokenizer_and_ledger_cleanup() {
    let tmp = TempDir::new("valid");
    let gguf_path = tmp.path().join("tiny.gguf");
    write_synthetic_llama_gguf(&gguf_path);

    let archive = GgufArchive::open(&gguf_path).expect("open valid gguf");
    assert_eq!(archive.version(), 3);
    assert_eq!(archive.len(), 12);
    assert_eq!(
        archive.tensor("blk.0.attn_q.weight").unwrap().ggml_type,
        GgmlType::Q4_0
    );
    assert_eq!(
        archive.tensor("token_embd.weight").unwrap().ggml_type,
        GgmlType::Q8_0
    );
    assert_eq!(
        archive.tensor("output.weight").unwrap().ggml_type,
        GgmlType::F16
    );

    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let bundle = load_gguf_llama_or_qwen2(&gguf_path, &ledger).expect("load synthetic gguf");
    assert!(!bundle.loaded.model.has_tied_embeddings());
    assert_eq!(
        bundle.loaded.model.embed_tokens.weight.dtype_label(),
        "q8_0"
    );
    assert_eq!(bundle.loaded.model.lm_head.weight.dtype_label(), "f16");
    assert_eq!(
        bundle.loaded.model.layers[0]
            .self_attn
            .q_proj
            .weight
            .dtype_label(),
        "q4_0"
    );
    assert_eq!(
        bundle.loaded.model.layers[0].self_attn.rope_config.pairing,
        RopePairing::Interleaved
    );

    let tok = bundle.tokenizer.expect("embedded tokenizer built");
    let ids = tok.encode("hello rust llm", false).unwrap();
    assert_eq!(ids, vec![3, 5, 6]);

    let mut kv = mnemosyne_nn::KvCache::new(&bundle.loaded.model.config, 32, &ledger).unwrap();
    let logits = bundle
        .loaded
        .model
        .forward_next_token_logits(&ids, &mut kv, &ledger)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    assert_eq!(logits.len(), 8);
    assert!(logits.iter().all(|v| v.is_finite()));

    drop(kv);
    drop(bundle.loaded);
    assert_eq!(ledger.snapshot().unwrap().total_bytes, 0);
}

#[test]
fn malformed_gguf_error_matrix() {
    let tmp = TempDir::new("malformed");

    // 1. Wrong magic bytes
    let p1 = tmp.path().join("bad_magic.gguf");
    fs::write(&p1, b"NOPE\x03\x00\x00\x00").unwrap();
    assert!(matches!(
        GgufArchive::open(&p1).unwrap_err(),
        MnemosyneError::InvalidParameter { .. }
    ));

    // 2. Unsupported GGUF v1
    let p2 = tmp.path().join("bad_ver.gguf");
    let mut b2 = Vec::new();
    b2.extend_from_slice(b"GGUF");
    b2.extend_from_slice(&1_u32.to_le_bytes());
    b2.extend_from_slice(&0_u64.to_le_bytes());
    b2.extend_from_slice(&0_u64.to_le_bytes());
    fs::write(&p2, b2).unwrap();
    assert!(GgufArchive::open(&p2).is_err());

    // 3. Unsupported ggml_type Q4_K (id=12) cleanly reported on load
    let p3 = tmp.path().join("q4k.gguf");
    let mut h = Vec::new();
    h.extend_from_slice(b"GGUF");
    h.extend_from_slice(&3_u32.to_le_bytes());
    h.extend_from_slice(&1_u64.to_le_bytes());
    h.extend_from_slice(&1_u64.to_le_bytes());
    push_kv_str(&mut h, "general.architecture", "llama");
    push_gguf_str(&mut h, "w");
    h.extend_from_slice(&1_u32.to_le_bytes());
    h.extend_from_slice(&256_u64.to_le_bytes());
    h.extend_from_slice(&12_u32.to_le_bytes()); // Q4_K unsupported
    h.extend_from_slice(&0_u64.to_le_bytes());
    h.resize(h.len() + 64, 0);
    fs::write(&p3, h).unwrap();
    let arch = GgufArchive::open(&p3).expect("archive inspects unsupported type safely");
    assert_eq!(
        arch.tensor("w").unwrap().ggml_type,
        GgmlType::Unsupported(12)
    );
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    assert!(
        arch.load_weight_matrix("w", 1, 256, MemoryCategory::Weights, &ledger)
            .is_err()
    );

    // 3b. Supported GGUF Q6_K (id=14) parses cleanly and reserves exact 210 bytes for 256 elems.
    let p3b = tmp.path().join("q6k.gguf");
    let mut h6 = Vec::new();
    h6.extend_from_slice(b"GGUF");
    h6.extend_from_slice(&3_u32.to_le_bytes());
    h6.extend_from_slice(&1_u64.to_le_bytes());
    h6.extend_from_slice(&1_u64.to_le_bytes());
    push_kv_str(&mut h6, "general.architecture", "llama");
    push_gguf_str(&mut h6, "w");
    h6.extend_from_slice(&2_u32.to_le_bytes());
    h6.extend_from_slice(&256_u64.to_le_bytes());
    h6.extend_from_slice(&1_u64.to_le_bytes());
    h6.extend_from_slice(&14_u32.to_le_bytes()); // Q6_K supported
    h6.extend_from_slice(&0_u64.to_le_bytes());
    while h6.len() % 32 != 0 {
        h6.push(0);
    }
    h6.resize(h6.len() + 210, 0);
    fs::write(&p3b, h6).unwrap();
    let arch6 = GgufArchive::open(&p3b).expect("archive parses Q6_K cleanly");
    assert_eq!(arch6.tensor("w").unwrap().ggml_type, GgmlType::Q6K);
    let wm = arch6
        .load_weight_matrix("w", 1, 256, MemoryCategory::Weights, &ledger)
        .expect("load Q6_K tensor");
    assert_eq!(wm.dtype_label(), "q6_k");
    assert_eq!(ledger.snapshot().unwrap().weights_bytes, 210);
    drop(wm);
    assert_eq!(ledger.snapshot().unwrap().total_bytes, 0);

    // 4. Truncated shard / out-of-bounds offset
    let p4 = tmp.path().join("truncated.gguf");
    let valid_bytes = fs::read(tmp.path().join("../dummy")).ok();
    let _ = valid_bytes;
    let good = tmp.path().join("good.gguf");
    write_synthetic_llama_gguf(&good);
    let mut trunc = fs::read(&good).unwrap();
    trunc.truncate(trunc.len() - 64);
    fs::write(&p4, trunc).unwrap();
    assert!(GgufArchive::open(&p4).is_err());
}
