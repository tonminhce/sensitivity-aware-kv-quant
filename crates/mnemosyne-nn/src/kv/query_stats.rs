//! Query-aware calibration statistics, accumulated without storing any attention matrix.

use mnemosyne_core::{Result, Tensor};

/// Running sums for one layer (`P2`, `P3`, `P4` and the causal-prefix statistic).
#[derive(Debug, Clone, Default)]
pub(super) struct LayerQueryStats {
    q_sq_sum: f64,
    q_elems: usize,
    scale_sq_q_sq_sum: f64,
    scale_sq_q_sq_count: usize,
    /// Per KV head: sum of the squared Key scales of all tokens seen so far.
    k_scale_sq_prefix: Vec<f64>,
    causal_sum: f64,
    causal_count: usize,
}

/// `sum / count`, or zero without samples.
#[allow(clippy::cast_precision_loss)]
fn mean(sum: f64, count: usize) -> f64 {
    if count == 0 {
        0.0
    } else {
        sum / (count as f64)
    }
}

fn to_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

impl LayerQueryStats {
    /// RMS of the Queries.
    pub(super) fn q_rms(&self) -> f64 {
        mean(self.q_sq_sum, self.q_elems).sqrt()
    }

    /// Mean of `s_{t,h}^2 * mean_g ||Q_{t,g}||^2` over tokens and KV heads.
    pub(super) fn scale_sq_q_sq_mean(&self) -> f64 {
        mean(self.scale_sq_q_sq_sum, self.scale_sq_q_sq_count)
    }

    /// Same with the squared scale averaged over all Keys that the Query can see.
    pub(super) fn scale_sq_q_sq_causal_mean(&self) -> f64 {
        mean(self.causal_sum, self.causal_count)
    }

    /// Adds the Queries `q_rot` (`[1, n_q, new_len, head_dim]`) of the tokens from `past_len` on.
    ///
    /// `k_scales` holds one quantization scale per token and KV head. Queries whose head count
    /// is not a multiple of `n_kv` are ignored.
    pub(super) fn record(
        &mut self,
        q_rot: &Tensor,
        k_scales: Option<&[f32]>,
        n_kv: usize,
        past_len: usize,
    ) -> Result<()> {
        let queries = q_rot.contiguous()?;
        let &[1, n_q, new_len, head_dim] = queries.shape().dims() else {
            return Ok(());
        };
        if n_kv == 0 || n_q < n_kv || n_q % n_kv != 0 {
            return Ok(());
        }
        let Ok(q_data) = queries.as_contiguous_f32_slice() else {
            return Ok(());
        };
        let group = n_q / n_kv;
        self.k_scale_sq_prefix.resize(n_kv, 0.0);

        for step in 0..new_len {
            let tok = past_len + step;
            for kv_h in 0..n_kv {
                let mut group_q_sq = 0.0_f64;
                for q_h in kv_h * group..(kv_h + 1) * group {
                    let start = (q_h * new_len + step) * head_dim;
                    for &x in &q_data[start..start + head_dim] {
                        let x = f64::from(x);
                        group_q_sq += x * x;
                    }
                }
                self.q_sq_sum += group_q_sq;
                self.q_elems += group * head_dim;

                let Some(&scale) = k_scales.and_then(|s| s.get(tok * n_kv + kv_h)) else {
                    continue;
                };
                let mean_q_sq = group_q_sq / to_f64(group);
                let scale_sq = f64::from(scale) * f64::from(scale);
                self.scale_sq_q_sq_sum += scale_sq * mean_q_sq;
                self.scale_sq_q_sq_count += 1;
                let prefix = &mut self.k_scale_sq_prefix[kv_h];
                *prefix += scale_sq;
                self.causal_sum += mean_q_sq * (*prefix / (to_f64(head_dim) * to_f64(tok + 1)));
                self.causal_count += 1;
            }
        }
        Ok(())
    }
}
