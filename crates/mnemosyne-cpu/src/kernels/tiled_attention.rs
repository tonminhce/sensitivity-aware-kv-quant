//! Phase 8 IO-aware tiled online-softmax attention kernels (`FlashAttention-2` style).
//!
//! Uses Milakov–Gimelshein / Dao online softmax across query tiles of size `block_q`
//! and key/value tiles of size `block_kv`, bounding attention-score scratch to
//! `O(block_q * block_kv)` independent of sequence length `S`, instead of materializing
//! `[B, H_q, Q, K]` or `O(K)` score rows.

use mnemosyne_core::{MnemosyneError, Result, Tensor};
use rayon::prelude::*;

use crate::dispatch::{
    KernelTier, active_kernel_tier, axpy_f32_with_tier, dot_f32_with_tier, get_execution_config,
    with_execution_pool,
};
use crate::kernels::scalar::{ValidatedSdpa, ensure_cpu_f32, validate_out_len, validate_sdpa};

/// Tiling hyperparameters for Phase 8 IO-aware online-softmax attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TiledAttentionConfig {
    /// Query tile height `B_r`.
    pub block_q: usize,
    /// Key/value tile width `B_c`.
    pub block_kv: usize,
}

impl Default for TiledAttentionConfig {
    fn default() -> Self {
        Self {
            block_q: 32,
            block_kv: 64,
        }
    }
}

impl TiledAttentionConfig {
    /// Validates tile dimensions and checks `block_q * block_kv` overflow.
    pub fn validate(self) -> Result<usize> {
        if self.block_q == 0 || self.block_kv == 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "tiled_attention_config",
                reason: format!(
                    "block_q ({}) and block_kv ({}) must be positive",
                    self.block_q, self.block_kv
                ),
            });
        }
        self.block_q
            .checked_mul(self.block_kv)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "TiledAttentionConfig block_q * block_kv",
            })
    }
}

/// Validates inputs and tiling configuration for tiled attention.
pub(crate) fn validate_tiled_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    scale: Option<f32>,
    config: TiledAttentionConfig,
) -> Result<(ValidatedSdpa, usize)> {
    let tile_elems = config.validate()?;
    let plan = validate_sdpa(q, k, v, attn_mask, scale)?;
    Ok((plan, tile_elems))
}

#[derive(Debug, Clone, Copy)]
struct OnlineRowState {
    max_val: f32,
    exp_sum: f32,
    has_nan: bool,
    has_pos_inf: bool,
}

impl Default for OnlineRowState {
    fn default() -> Self {
        Self {
            max_val: f32::NEG_INFINITY,
            exp_sum: 0.0,
            has_nan: false,
            has_pos_inf: false,
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn process_q_tile(
    plan: &ValidatedSdpa,
    q_data: &[f32],
    k_data: &[f32],
    v_data: &[f32],
    mask_data: Option<(&[f32], usize)>,
    q_off: usize,
    k_off: usize,
    v_off: usize,
    q_st: &[usize],
    k_st: &[usize],
    v_st: &[usize],
    b: usize,
    q_h: usize,
    q_start: usize,
    br: usize,
    is_causal: bool,
    past_len: usize,
    config: TiledAttentionConfig,
    use_simd: Option<KernelTier>,
    tile_scores: &mut [f32],
    row_states: &mut [OnlineRowState],
    out_tile: &mut [f32],
) {
    let n_rep = plan.n_q_heads / plan.n_kv_heads;
    let kv_h = q_h / n_rep;
    let k_head_base = k_off + b * k_st[0] + kv_h * k_st[1];
    let v_head_base = v_off + b * v_st[0] + kv_h * v_st[1];
    let q_head_base = q_off + b * q_st[0] + q_h * q_st[1];

    let mask_st = plan
        .mask_strides
        .as_ref()
        .map(mnemosyne_core::Strides::as_slice);
    let unit_qk = q_st[3] == 1 && k_st[3] == 1;
    let unit_v = v_st[3] == 1;

    row_states[..br].fill(OnlineRowState::default());
    out_tile.fill(0.0);

    let q_end = q_start + br;
    let mut k_start = 0_usize;
    while k_start < plan.kv_len {
        let bc = (plan.kv_len - k_start).min(config.block_kv);
        // Causal suffix tiles beyond past_len + (q_end - 1) are guaranteed -inf
        // ONLY when no additive attention mask is present (an explicit NaN/+inf in
        // attn_mask on a masked position must propagate identically to standard SDPA).
        if is_causal && mask_data.is_none() && k_start > past_len.saturating_add(q_end - 1) {
            break;
        }

        // Compute score tile [br, bc] inside O(B_r * B_c) scratch.
        for r in 0..br {
            let q_pos = q_start + r;
            let q_base = q_head_base + q_pos * q_st[2];
            let allowed_max = past_len.saturating_add(q_pos);
            let mask_row_base = match (mask_st, mask_data) {
                (Some(ms), Some((_, m_off))) => m_off + b * ms[0] + q_h * ms[1] + q_pos * ms[2],
                _ => 0,
            };
            let mask_k_stride = mask_st.map_or(0, |ms| ms[3]);

            for c in 0..bc {
                let k_pos = k_start + c;
                let mut raw = if is_causal && k_pos > allowed_max {
                    f32::NEG_INFINITY
                } else {
                    let k_base = k_head_base + k_pos * k_st[2];
                    let dot = if let Some(tier) = use_simd {
                        if unit_qk {
                            dot_f32_with_tier(
                                &q_data[q_base..q_base + plan.head_dim],
                                &k_data[k_base..k_base + plan.head_dim],
                                tier,
                            )
                        } else {
                            let mut acc = 0.0_f32;
                            for d in 0..plan.head_dim {
                                acc += q_data[q_base + d * q_st[3]] * k_data[k_base + d * k_st[3]];
                            }
                            acc
                        }
                    } else {
                        let mut acc = 0.0_f32;
                        for d in 0..plan.head_dim {
                            acc += q_data[q_base + d * q_st[3]] * k_data[k_base + d * k_st[3]];
                        }
                        acc
                    };
                    dot * plan.scale
                };
                if let Some((m_slice, _)) = mask_data {
                    raw += m_slice[mask_row_base + k_pos * mask_k_stride];
                }
                tile_scores[r * bc + c] = raw;
            }
        }

        // Update online-softmax statistics and running unnormalized output O_i.
        for r in 0..br {
            let state = &mut row_states[r];
            if state.has_nan || state.has_pos_inf {
                continue;
            }
            let row_scores = &tile_scores[r * bc..(r + 1) * bc];
            let mut tile_max = f32::NEG_INFINITY;
            for &s in row_scores {
                if s.is_nan() {
                    state.has_nan = true;
                    break;
                }
                if s == f32::INFINITY {
                    state.has_pos_inf = true;
                    break;
                }
                if s > tile_max {
                    tile_max = s;
                }
            }
            if state.has_nan || state.has_pos_inf || tile_max == f32::NEG_INFINITY {
                continue;
            }

            let out_row = &mut out_tile[r * plan.head_dim_v..(r + 1) * plan.head_dim_v];
            let m_new = state.max_val.max(tile_max);
            if state.max_val == f32::NEG_INFINITY {
                state.exp_sum = 0.0;
                out_row.fill(0.0);
            } else if tile_max > state.max_val {
                let alpha = (state.max_val - m_new).exp();
                state.exp_sum *= alpha;
                for val in out_row.iter_mut() {
                    *val *= alpha;
                }
            }

            let mut tile_sum = 0.0_f32;
            for (c, &s) in row_scores.iter().enumerate() {
                let w = (s - m_new).exp();
                if w == 0.0 {
                    continue;
                }
                tile_sum += w;
                let v_base = v_head_base + (k_start + c) * v_st[2];
                if let Some(tier) = use_simd {
                    if unit_v {
                        axpy_f32_with_tier(
                            w,
                            &v_data[v_base..v_base + plan.head_dim_v],
                            out_row,
                            tier,
                        );
                    } else {
                        for (d, dst) in out_row.iter_mut().enumerate() {
                            *dst += w * v_data[v_base + d * v_st[3]];
                        }
                    }
                } else {
                    for (d, dst) in out_row.iter_mut().enumerate() {
                        *dst += w * v_data[v_base + d * v_st[3]];
                    }
                }
            }
            state.max_val = m_new;
            state.exp_sum += tile_sum;
        }

        k_start += config.block_kv;
    }

    for (r, state) in row_states[..br].iter().enumerate() {
        let out_row = &mut out_tile[r * plan.head_dim_v..(r + 1) * plan.head_dim_v];
        if state.has_nan || state.has_pos_inf {
            out_row.fill(f32::NAN);
        } else if state.max_val == f32::NEG_INFINITY || state.exp_sum == 0.0 {
            out_row.fill(0.0);
        } else {
            let inv_l = 1.0_f32 / state.exp_sum;
            for val in out_row.iter_mut() {
                *val *= inv_l;
            }
        }
    }
}

/// Scalar reference IO-aware tiled online-softmax attention using caller-supplied
/// `O(block_q * block_kv)` `scores_scratch` without allocating heap buffers.
#[allow(clippy::too_many_arguments)]
pub fn tiled_scaled_dot_product_attention_scalar_with_scratch_into(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
    past_len: usize,
    scale: Option<f32>,
    config: TiledAttentionConfig,
    scores_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<()> {
    let q_data = ensure_cpu_f32(q, "tiled_scaled_dot_product_attention")?;
    let k_data = ensure_cpu_f32(k, "tiled_scaled_dot_product_attention")?;
    let v_data = ensure_cpu_f32(v, "tiled_scaled_dot_product_attention")?;
    let (plan, tile_elems) = validate_tiled_sdpa(q, k, v, attn_mask, scale, config)?;
    let out_numel = plan.out_shape.checked_num_elements()?;
    validate_out_len(out, out_numel, "tiled_scaled_dot_product_attention")?;
    validate_out_len(scores_scratch, tile_elems, "tiled_sdpa scores_scratch")?;

    if out_numel == 0 {
        return Ok(());
    }
    if plan.kv_len == 0 {
        out.fill(f32::NAN);
        return Ok(());
    }

    let mask_data = match attn_mask {
        Some(m) => Some((
            ensure_cpu_f32(m, "tiled_scaled_dot_product_attention")?,
            m.storage_offset(),
        )),
        None => None,
    };

    let q_off = q.storage_offset();
    let k_off = k.storage_offset();
    let v_off = v.storage_offset();
    let q_st = q.strides().as_slice();
    let k_st = k.strides().as_slice();
    let v_st = v.strides().as_slice();

    let mut row_states = vec![OnlineRowState::default(); config.block_q];

    for b in 0..plan.batch {
        for q_h in 0..plan.n_q_heads {
            let head_out_base = (b * plan.n_q_heads + q_h) * plan.q_len * plan.head_dim_v;
            let mut q_start = 0_usize;
            while q_start < plan.q_len {
                let br = (plan.q_len - q_start).min(config.block_q);
                let out_off = head_out_base + q_start * plan.head_dim_v;
                let out_tile = &mut out[out_off..out_off + br * plan.head_dim_v];
                process_q_tile(
                    &plan,
                    q_data,
                    k_data,
                    v_data,
                    mask_data,
                    q_off,
                    k_off,
                    v_off,
                    q_st,
                    k_st,
                    v_st,
                    b,
                    q_h,
                    q_start,
                    br,
                    is_causal,
                    past_len,
                    config,
                    None,
                    scores_scratch,
                    &mut row_states,
                    out_tile,
                );
                q_start += config.block_q;
            }
        }
    }

    Ok(())
}

/// Scalar reference IO-aware tiled online-softmax attention allocating only
/// `O(block_q * block_kv)` scratch.
#[allow(clippy::too_many_arguments)]
pub fn tiled_scaled_dot_product_attention_scalar_into(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
    past_len: usize,
    scale: Option<f32>,
    config: TiledAttentionConfig,
    out: &mut [f32],
) -> Result<()> {
    let tile_elems = config.validate()?;
    let mut scores = vec![0.0_f32; tile_elems];
    tiled_scaled_dot_product_attention_scalar_with_scratch_into(
        q,
        k,
        v,
        attn_mask,
        is_causal,
        past_len,
        scale,
        config,
        &mut scores,
        out,
    )
}

/// SIMD-accelerated and Rayon-parallelized IO-aware tiled online-softmax attention
/// across `(batch, head, q_tile)` partitions.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn tiled_scaled_dot_product_attention_fast_into(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
    past_len: usize,
    scale: Option<f32>,
    config: TiledAttentionConfig,
    out: &mut [f32],
) -> Result<()> {
    let q_data = ensure_cpu_f32(q, "tiled_scaled_dot_product_attention")?;
    let k_data = ensure_cpu_f32(k, "tiled_scaled_dot_product_attention")?;
    let v_data = ensure_cpu_f32(v, "tiled_scaled_dot_product_attention")?;
    let (plan, tile_elems) = validate_tiled_sdpa(q, k, v, attn_mask, scale, config)?;
    let out_numel = plan.out_shape.checked_num_elements()?;
    validate_out_len(out, out_numel, "tiled_scaled_dot_product_attention")?;

    if out_numel == 0 {
        return Ok(());
    }
    if plan.kv_len == 0 {
        out.fill(f32::NAN);
        return Ok(());
    }

    let mask_data = match attn_mask {
        Some(m) => Some((
            ensure_cpu_f32(m, "tiled_scaled_dot_product_attention")?,
            m.storage_offset(),
        )),
        None => None,
    };

    let q_off = q.storage_offset();
    let k_off = k.storage_offset();
    let v_off = v.storage_offset();
    let q_st = q.strides().as_slice();
    let k_st = k.strides().as_slice();
    let v_st = v.strides().as_slice();

    let head_elems = plan.q_len * plan.head_dim_v;
    let total_work = plan.batch * plan.n_q_heads * plan.q_len * plan.kv_len * plan.head_dim;
    let active_tier = Some(active_kernel_tier());

    with_execution_pool(get_execution_config(), |parallel| {
        if !parallel || total_work < 8192 {
            let mut tile_scores = vec![0.0_f32; tile_elems];
            let mut row_states = vec![OnlineRowState::default(); config.block_q];
            for (head_idx, head_out) in out.chunks_exact_mut(head_elems).enumerate() {
                let b = head_idx / plan.n_q_heads;
                let q_h = head_idx % plan.n_q_heads;
                let mut q_start = 0_usize;
                for out_tile in head_out.chunks_mut(config.block_q * plan.head_dim_v) {
                    let br = out_tile.len() / plan.head_dim_v;
                    process_q_tile(
                        &plan,
                        q_data,
                        k_data,
                        v_data,
                        mask_data,
                        q_off,
                        k_off,
                        v_off,
                        q_st,
                        k_st,
                        v_st,
                        b,
                        q_h,
                        q_start,
                        br,
                        is_causal,
                        past_len,
                        config,
                        active_tier,
                        &mut tile_scores,
                        &mut row_states,
                        out_tile,
                    );
                    q_start += br;
                }
            }
            return;
        }

        let tiles_per_head = plan.q_len.div_ceil(config.block_q);
        let mut tasks = Vec::with_capacity(plan.batch * plan.n_q_heads * tiles_per_head);
        for (head_idx, head_out) in out.chunks_exact_mut(head_elems).enumerate() {
            let b = head_idx / plan.n_q_heads;
            let q_h = head_idx % plan.n_q_heads;
            let mut q_start = 0_usize;
            for out_tile in head_out.chunks_mut(config.block_q * plan.head_dim_v) {
                let br = out_tile.len() / plan.head_dim_v;
                tasks.push((b, q_h, q_start, br, out_tile));
                q_start += br;
            }
        }

        tasks
            .into_par_iter()
            .for_each(|(b, q_h, q_start, br, out_tile)| {
                let mut tile_scores = vec![0.0_f32; tile_elems];
                let mut row_states = vec![OnlineRowState::default(); config.block_q];
                process_q_tile(
                    &plan,
                    q_data,
                    k_data,
                    v_data,
                    mask_data,
                    q_off,
                    k_off,
                    v_off,
                    q_st,
                    k_st,
                    v_st,
                    b,
                    q_h,
                    q_start,
                    br,
                    is_causal,
                    past_len,
                    config,
                    active_tier,
                    &mut tile_scores,
                    &mut row_states,
                    out_tile,
                );
            });
    });

    Ok(())
}
