//! `run --eval-ppl`: perplexity of the prompt.

use std::path::Path;

use mnemosyne_core::{MnemosyneError, Result};

use crate::mib;
use crate::run::{DEFAULT_PREFILL_CHUNK, RunContext, kv_stats_json};

/// Sums the negative log-likelihood and keeps the logits of selected steps.
struct Evaluation {
    nll_sum: f64,
    /// Steps whose logits are kept, in increasing order.
    dump_steps: Vec<usize>,
    dumped_logits: Vec<f32>,
    dumped_positions: usize,
}

impl Evaluation {
    const fn new(dump_steps: Vec<usize>) -> Self {
        Self {
            nll_sum: 0.0,
            dump_steps,
            dumped_logits: Vec::new(),
            dumped_positions: 0,
        }
    }

    /// Adds the logits `row` of `step`, whose correct next token is `target`.
    fn add(&mut self, step: usize, row: &[f32], target: i32) {
        let target = usize::try_from(target).unwrap_or(0);
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let log_sum_exp = f64::from(max)
            + row
                .iter()
                .map(|&z| f64::from(z - max).exp())
                .sum::<f64>()
                .ln();
        self.nll_sum -= f64::from(row[target]) - log_sum_exp;
        if self.dump_steps.get(self.dumped_positions) == Some(&step) {
            self.dumped_logits.extend_from_slice(row);
            self.dumped_positions += 1;
        }
    }
}

/// Picks `want` evenly spaced steps that include the first and the last one.
fn select_dump_steps(total_steps: usize, want: usize) -> Vec<usize> {
    if total_steps == 0 || want == 0 {
        return Vec::new();
    }
    if want == 1 || total_steps == 1 {
        return vec![total_steps - 1];
    }
    let k = want.min(total_steps);
    let mut steps: Vec<usize> = (0..k).map(|i| i * (total_steps - 1) / (k - 1)).collect();
    steps.dedup();
    steps
}

fn write_logits(path: &Path, logits: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes).map_err(|e| MnemosyneError::InvalidParameter {
        name: "dump_logits",
        reason: format!("failed to write logits to '{}': {e}", path.display()),
    })
}

/// Evaluates the prompt and prints the result.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn run(ctx: &RunContext<'_>) -> Result<()> {
    let (opts, ids, model) = (ctx.opts, ctx.prompt_ids, &ctx.loaded.model);
    if ids.len() < 2 {
        return Err(MnemosyneError::InvalidParameter {
            name: "eval_ppl",
            reason: "perplexity evaluation requires at least 2 prompt tokens".to_string(),
        });
    }
    let last = ids.len() - 1;
    let new_evaluation = |steps: usize| {
        Evaluation::new(if opts.dump_logits.is_some() {
            select_dump_steps(steps, opts.dump_logits_positions)
        } else {
            Vec::new()
        })
    };

    let (evaluation, steps, kv_stats) = if ctx.uses_managed_kv() {
        // Token by token, so every prediction reads the managed cache.
        let start = opts.eval_prefix_len.min(ids.len().saturating_sub(2));
        let mut kv = ctx.managed_kv()?;
        if start > 0 {
            let chunk = opts.prefill_chunk.unwrap_or(DEFAULT_PREFILL_CHUNK);
            model.prefill_chunked(&ids[..start], chunk, &mut kv, ctx.ledger, None)?;
        }
        let mut evaluation = new_evaluation(last - start);
        for (step, pair) in ids[start..].windows(2).enumerate() {
            let row = model
                .forward_next_token_logits_with_cache(&pair[..1], &mut kv, ctx.ledger, None)?
                .to_vec_f32()?;
            evaluation.add(step, &row, pair[1]);
        }
        (evaluation, last - start, Some(kv.stats()))
    } else {
        let mut kv = ctx.contiguous_kv()?;
        let logits = model
            .forward_prefill_all_logits(&ids[..last], &mut kv, ctx.ledger)?
            .to_vec_f32()?;
        let mut evaluation = new_evaluation(last);
        let rows = logits.chunks_exact(model.config.vocab_size);
        for (step, (row, &target)) in rows.zip(&ids[1..]).enumerate() {
            evaluation.add(step, row, target);
        }
        (evaluation, last, None)
    };

    if let Some(path) = &opts.dump_logits {
        if !evaluation.dumped_logits.is_empty() {
            write_logits(path, &evaluation.dumped_logits)?;
        }
    }

    let mean_nll = evaluation.nll_sum / (steps as f64);
    let perplexity = mean_nll.exp();
    let weights_dtype = model.embed_tokens.weight.dtype_label();
    let snap = ctx.ledger.snapshot()?;
    if opts.json_output {
        println!(
            "{}",
            serde_json::json!({
                "model": opts.model_dir.display().to_string(),
                "weights_dtype": weights_dtype,
                "tokens": ids.len(),
                "vocab_size": model.config.vocab_size,
                "eval_steps": steps,
                "eval_prefix_len": opts.eval_prefix_len,
                "dumped_logit_positions": evaluation.dumped_positions,
                "nll_sum": evaluation.nll_sum,
                "mean_nll": mean_nll,
                "perplexity": perplexity,
                "weights_bytes": snap.weights_bytes,
                "kv_cache_bytes": snap.kv_cache_bytes,
                "peak_tracked_bytes": snap.peak_bytes,
                "kv_stats": kv_stats.as_ref().map(kv_stats_json),
            })
        );
    } else {
        println!(
            "EVAL-PPL {} (weights={}, tokens={}, steps={}, mean_nll={:.6}, ppl={:.4}, weights_mib={:.2})",
            opts.model_dir.display(),
            weights_dtype,
            ids.len(),
            steps,
            mean_nll,
            perplexity,
            mib(snap.weights_bytes),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dump_steps_are_evenly_spaced_and_unique() {
        assert_eq!(select_dump_steps(0, 3), Vec::<usize>::new());
        assert_eq!(select_dump_steps(10, 0), Vec::<usize>::new());
        assert_eq!(select_dump_steps(10, 1), [9]);
        assert_eq!(select_dump_steps(10, 4), [0, 3, 6, 9]);
        assert_eq!(select_dump_steps(3, 8), [0, 1, 2]);
    }

    #[test]
    fn nll_and_dumped_rows() {
        let mut evaluation = Evaluation::new(vec![1]);
        evaluation.add(0, &[0.0, 0.0], 0);
        evaluation.add(1, &[0.0, 0.0, 0.0, 0.0], 3);
        assert!((evaluation.nll_sum - 8.0_f64.ln()).abs() < 1e-12);
        assert_eq!(evaluation.dumped_positions, 1);
        assert_eq!(evaluation.dumped_logits.len(), 4);
    }
}
