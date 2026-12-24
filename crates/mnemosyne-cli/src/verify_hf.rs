//! `run --verify-json`: comparison with a reference produced by Hugging Face Transformers.

use std::sync::Arc;

use mnemosyne_core::{MemoryLedger, MnemosyneError, Result};
use mnemosyne_models::{
    chat_template::{ChatMessage, ChatTemplate},
    generate::{GenerationConfig, generate_tokens},
    tokenizer::TextTokenizer,
};
use mnemosyne_nn::{KvCache, TransformerModel};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct HfReferenceLayerSample {
    layer_idx: usize,
    output: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct HfReferenceFixture {
    model_name: String,
    prompt: String,
    add_special_tokens: bool,
    prompt_ids: Vec<i32>,
    embed_out: Vec<f32>,
    layer_samples: Vec<HfReferenceLayerSample>,
    final_norm_out: Vec<f32>,
    prefill_last_logits: Vec<f32>,
    greedy_generated_ids: Vec<i32>,
    greedy_generated_text: String,
    #[serde(default)]
    chat_messages: Vec<ChatMessage>,
    #[serde(default)]
    chat_rendered_prompt: Option<String>,
    #[serde(default)]
    chat_prompt_ids: Option<Vec<i32>>,
    #[serde(default)]
    chat_greedy_ids: Option<Vec<i32>>,
}

fn compare_slice(
    label: &str,
    got: &[f32],
    want: &[f32],
    rel_l2_tol: f64,
    cos_tol: f64,
) -> Result<f32> {
    if got.len() != want.len() {
        return Err(MnemosyneError::InvalidShape {
            reason: format!(
                "{label} length mismatch: got {} vs expected {}",
                got.len(),
                want.len()
            ),
        });
    }
    let mut max_abs = 0.0_f32;
    let mut max_mag = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    let mut diff_sq = 0.0_f64;
    for (&a, &b) in got.iter().zip(want) {
        let d = (a - b).abs();
        max_abs = max_abs.max(d);
        max_mag = max_mag.max(b.abs());
        dot += f64::from(a) * f64::from(b);
        na += f64::from(a) * f64::from(a);
        nb += f64::from(b) * f64::from(b);
        diff_sq += f64::from(d) * f64::from(d);
    }
    let denom = na.sqrt() * nb.sqrt();
    let cos = if denom > 0.0 { dot / denom } else { 1.0 };
    let rel_l2 = if nb > 0.0 {
        diff_sq.sqrt() / nb.sqrt()
    } else {
        diff_sq.sqrt()
    };
    println!(
        "  [HF check] {label:<24} len={:<6} max|x|={max_mag:<8.2} max_abs={max_abs:.4e} rel_l2={rel_l2:.4e} cos={cos:.8}",
        got.len()
    );
    if rel_l2 > rel_l2_tol || cos < cos_tol {
        return Err(MnemosyneError::InvalidParameter {
            name: "hf_verification",
            reason: format!(
                "{label} diverged: rel_l2={rel_l2:e} (tol={rel_l2_tol:e}), cos={cos:.8} (min={cos_tol:.6})"
            ),
        });
    }
    Ok(max_abs)
}

#[allow(clippy::too_many_lines)]
pub(crate) fn run_verify_against_hf(
    model_dir: &std::path::Path,
    model: &TransformerModel,
    tokenizer: &TextTokenizer,
    ref_path: &std::path::Path,
    quantized_mode: bool,
    ledger: &Arc<MemoryLedger>,
) -> Result<()> {
    let raw = std::fs::read_to_string(ref_path).map_err(|e| MnemosyneError::InvalidParameter {
        name: "verify_json",
        reason: format!("failed to read {}: {e}", ref_path.display()),
    })?;
    let fixture: HfReferenceFixture =
        serde_json::from_str(&raw).map_err(|e| MnemosyneError::InvalidParameter {
            name: "verify_json",
            reason: format!("invalid HF reference JSON: {e}"),
        })?;

    println!("Verifying against HF reference: {}", fixture.model_name);
    let tok_ids = tokenizer.encode(&fixture.prompt, fixture.add_special_tokens)?;
    if tok_ids != fixture.prompt_ids {
        return Err(MnemosyneError::InvalidParameter {
            name: "tokenizer_parity",
            reason: format!(
                "prompt token IDs mismatch: Rust={tok_ids:?} vs HF={:?}",
                fixture.prompt_ids
            ),
        });
    }
    println!("  [HF check] tokenizer_ids            PASS ({tok_ids:?})");

    let max_seq = fixture.prompt_ids.len() + fixture.greedy_generated_ids.len() + 8;
    let mut kv = KvCache::new(&model.config, max_seq, ledger)?;
    let (logits, maybe_trace) = model.forward_tokens(&tok_ids, &mut kv, true, true, ledger)?;
    let trace = maybe_trace.ok_or_else(|| MnemosyneError::InvalidParameter {
        name: "forward_trace",
        reason: "expected trace when record_trace=true".to_string(),
    })?;

    let embed_vec = trace.embed_out.to_vec_f32()?;
    let w_label = model.embed_tokens.weight.dtype_label();
    let (layer_rel_tol, layer_cos_min, logit_cos_min) = match w_label {
        "f32" => (1e-4, 0.999_99, 0.999_99),
        "f16" | "bf16" => (5e-3, 0.999, 0.999),
        "q8_0" => (0.10, 0.985, 0.985),
        "q4_0" => (0.50, 0.88, 0.90),
        _ => (0.50, 0.90, 0.90),
    };

    let _ = compare_slice(
        "embed_out",
        &embed_vec,
        &fixture.embed_out,
        if quantized_mode { 0.2 } else { 1e-5 },
        if quantized_mode { 0.98 } else { 0.999_999 },
    )?;
    for sample in &fixture.layer_samples {
        let got = trace
            .layer_outputs
            .get(sample.layer_idx)
            .ok_or_else(|| MnemosyneError::InvalidShape {
                reason: format!("layer_idx {} out of range", sample.layer_idx),
            })?
            .to_vec_f32()?;
        let _ = compare_slice(
            &format!("layer_{}_out", sample.layer_idx),
            &got,
            &sample.output,
            layer_rel_tol,
            layer_cos_min,
        )?;
    }
    let norm_vec = trace.final_norm_out.to_vec_f32()?;
    let _ = compare_slice(
        "final_norm_out",
        &norm_vec,
        &fixture.final_norm_out,
        layer_rel_tol,
        layer_cos_min,
    )?;

    let logits_vec = logits.to_vec_f32()?;
    let _ = compare_slice(
        "prefill_last_logits",
        &logits_vec,
        &fixture.prefill_last_logits,
        layer_rel_tol,
        logit_cos_min,
    )?;

    // Compute exact forward KL divergence D_KL(P_ref || P_got) on softmax logits.
    let kl_div = compute_kl_div(&fixture.prefill_last_logits, &logits_vec);
    println!("  [HF check] prefill_logits KL(ref||got) = {kl_div:.6e}");

    drop(trace);
    drop(logits);
    kv.reset();
    let gen_cfg = GenerationConfig {
        max_new_tokens: fixture.greedy_generated_ids.len(),
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 0,
        ..GenerationConfig::default()
    };
    let (rust_gen_ids, metrics) = generate_tokens(
        model,
        tokenizer,
        &mut kv,
        &tok_ids,
        &gen_cfg,
        ledger,
        |_| {},
    )?;
    let rust_text = tokenizer.decode(&rust_gen_ids, true)?;
    if !quantized_mode && rust_gen_ids != fixture.greedy_generated_ids {
        return Err(MnemosyneError::InvalidParameter {
            name: "greedy_parity",
            reason: format!(
                "greedy token sequence diverged!\n  Rust IDs: {rust_gen_ids:?}\n  HF   IDs: {:?}\n  Rust txt: {rust_text:?}\n  HF   txt: {:?}",
                fixture.greedy_generated_ids, fixture.greedy_generated_text
            ),
        });
    }
    if rust_gen_ids == fixture.greedy_generated_ids {
        println!(
            "  [HF check] greedy_tokens ({} steps)  100% EXACT MATCH",
            rust_gen_ids.len()
        );
    } else {
        let prefix_match = rust_gen_ids
            .iter()
            .zip(&fixture.greedy_generated_ids)
            .take_while(|(a, b)| a == b)
            .count();
        println!(
            "  [HF check] greedy_tokens (quant):   matched prefix {prefix_match}/{} (lossy quant tolerance)",
            fixture.greedy_generated_ids.len()
        );
    }
    println!("  [HF check] generated_text:          {rust_text:?}");
    println!(
        "  [Perf]     TTFT={:.2} ms | Prefill={:.2} tok/s | Decode={:.2} tok/s ({:.2} ms/tok)",
        metrics.ttft_ms, metrics.prefill_tok_per_sec, metrics.decode_tok_per_sec, metrics.tpot_ms
    );

    if let (Some(want_rendered), Some(want_chat_ids), Some(want_chat_gen)) = (
        &fixture.chat_rendered_prompt,
        &fixture.chat_prompt_ids,
        &fixture.chat_greedy_ids,
    ) {
        let tmpl = ChatTemplate::from_model_dir(model_dir)?;
        let rendered = tmpl.render(&fixture.chat_messages, true)?;
        if &rendered != want_rendered {
            return Err(MnemosyneError::InvalidParameter {
                name: "chat_template_parity",
                reason: format!(
                    "chat template render mismatch:\nRust: {rendered:?}\nHF:   {want_rendered:?}"
                ),
            });
        }
        let chat_ids = tokenizer.encode(&rendered, false)?;
        if &chat_ids != want_chat_ids {
            return Err(MnemosyneError::InvalidParameter {
                name: "chat_token_ids",
                reason: format!(
                    "chat token IDs mismatch: Rust={chat_ids:?} vs HF={want_chat_ids:?}"
                ),
            });
        }
        kv.reset();
        let chat_cfg = GenerationConfig {
            max_new_tokens: want_chat_gen.len(),
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            ..GenerationConfig::default()
        };
        let (chat_gen, _) = generate_tokens(
            model,
            tokenizer,
            &mut kv,
            &chat_ids,
            &chat_cfg,
            ledger,
            |_| {},
        )?;
        if !quantized_mode && &chat_gen != want_chat_gen {
            return Err(MnemosyneError::InvalidParameter {
                name: "chat_greedy_parity",
                reason: format!(
                    "chat greedy IDs diverged: Rust={chat_gen:?} vs HF={want_chat_gen:?}"
                ),
            });
        }
        println!(
            "  [HF check] chat_template+tokens     PASS ({} prompt -> {} gen, weights_dtype={})",
            chat_ids.len(),
            chat_gen.len(),
            model.embed_tokens.weight.dtype_label(),
        );
    }
    Ok(())
}

fn compute_kl_div(ref_logits: &[f32], got_logits: &[f32]) -> f64 {
    let max_r = ref_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max_g = got_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_r: f64 = ref_logits.iter().map(|&z| f64::from(z - max_r).exp()).sum();
    let sum_g: f64 = got_logits.iter().map(|&z| f64::from(z - max_g).exp()).sum();
    let lse_r = f64::from(max_r) + sum_r.ln();
    let lse_g = f64::from(max_g) + sum_g.ln();
    let mut kl = 0.0_f64;
    for (&zr, &zg) in ref_logits.iter().zip(got_logits) {
        let lp_ref = f64::from(zr) - lse_r;
        let lp_got = f64::from(zg) - lse_g;
        let pr = lp_ref.exp();
        if pr > 1e-12 {
            kl += pr * (lp_ref - lp_got);
        }
    }
    kl.max(0.0)
}
