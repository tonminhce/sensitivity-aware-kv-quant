//! Causal online-softmax attention over the quantized KV cache.

use std::sync::Arc;

use mnemosyne_core::{
    DType, Device, MemoryCategory, MemoryLedger, MnemosyneError, Result, Shape, Tensor,
};
use mnemosyne_cpu::{
    KernelTier, ScratchWorkspace, active_kernel_tier, axpy_f32_tile, dot_f32_tile,
    get_execution_config, tile_kernels_available, with_execution_pool,
};
use rayon::prelude::*;

use super::super::conditioner::ConditionerMap;
use super::QuantizedLayerKvCache;
use super::payload::Payload;
use super::storage::QuantStorage;
use crate::kv::online_softmax::OnlineSoftmax;

/// Keys per attention tile. The online softmax rescales once per tile, so this value is part
/// of the numerical definition of [`QuantizedLayerKvCache::sdpa`].
const TILE_KEYS: usize = 64;
/// Query rows that share one decoded tile.
const TILE_ROWS: usize = 16;
/// Smallest query length for which decoding whole tiles is used.
const MIN_TILE_ROWS: usize = 4;
/// Smallest `rows * keys * head_dim` for which single rows are split across threads.
const PARALLEL_ROWS_MIN_WORK: usize = 8192;

/// One query row and the keys it may attend to.
#[derive(Clone, Copy)]
pub(super) struct RowQuery<'a> {
    pub(super) query: &'a [f32],
    pub(super) kv_h: usize,
    pub(super) n_kv: usize,
    /// The row sees keys `0..valid_keys`.
    pub(super) valid_keys: usize,
    pub(super) attn_scale: f32,
    pub(super) tier: KernelTier,
}

impl RowQuery<'_> {
    /// Index of the vector that this row's KV head stores for token `tok`.
    pub(super) const fn vector_index(&self, tok: usize) -> usize {
        tok * self.n_kv + self.kv_h
    }
}

/// Inputs shared by all rows of one attention call.
struct Attention<'a> {
    cache: &'a QuantizedLayerKvCache,
    /// `[n_q_heads, q_len, head_dim]`.
    queries: &'a [f32],
    q_len: usize,
    /// Query heads per KV head.
    n_rep: usize,
    past_len: usize,
    attn_scale: f32,
    tier: KernelTier,
}

impl QuantizedLayerKvCache {
    /// Executes online-softmax causal GQA attention with fused dequantization (never
    /// allocating a full `[seq_len, head_dim]` dequantized FP32 matrix).
    #[allow(clippy::cast_precision_loss)]
    pub fn sdpa(
        &self,
        q: &Tensor,
        past_len: usize,
        scale: Option<f32>,
        scratch: &mut ScratchWorkspace,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        let _ = scratch;
        let (n_q_heads, q_len) = self.validate_query(q)?;
        let q_contig = q.contiguous()?;
        let queries = q_contig.as_contiguous_f32_slice()?;
        let mapped = self
            .conditioner
            .as_ref()
            .map(|(c, layer)| c.apply_all(*layer, ConditionerMap::QueryRead, n_q_heads, queries));
        let attention = Attention {
            cache: self,
            queries: mapped.as_deref().unwrap_or(queries),
            q_len,
            n_rep: n_q_heads / self.n_kv_heads,
            past_len,
            attn_scale: scale.unwrap_or_else(|| 1.0_f32 / (self.head_dim as f32).sqrt()),
            tier: active_kernel_tier(),
        };
        Tensor::from_f32_writer(
            Shape::from([1, n_q_heads, q_len, self.head_dim]),
            category,
            ledger,
            |out| {
                attention.run(out);
                if let Some((c, layer)) = &self.conditioner {
                    let read = c.apply_all(*layer, ConditionerMap::OutputRead, n_q_heads, out);
                    out.copy_from_slice(&read);
                }
                Ok(())
            },
        )
    }

    /// Checks the query tensor and returns `(n_q_heads, q_len)`.
    fn validate_query(&self, q: &Tensor) -> Result<(usize, usize)> {
        if q.device() != Device::Cpu {
            return Err(MnemosyneError::UnsupportedDevice {
                device: q.device(),
                reason: "QuantizedLayerKvCache::sdpa requires Device::Cpu",
            });
        }
        if q.dtype() != DType::F32 {
            return Err(MnemosyneError::UnsupportedDType {
                dtype: q.dtype(),
                operation: "quantized_kv_sdpa",
            });
        }
        let qd = q.shape().dims();
        if qd.len() != 4 || qd[0] != 1 || qd[3] != self.head_dim {
            return Err(MnemosyneError::IncompatibleShape {
                from: qd.to_vec(),
                to: vec![
                    1,
                    qd.get(1).copied().unwrap_or(0),
                    qd.get(2).copied().unwrap_or(0),
                    self.head_dim,
                ],
                reason: "quantized sdpa Q must have shape [1, n_q_heads, q_len, head_dim]"
                    .to_string(),
            });
        }
        let n_q_heads = qd[1];
        if n_q_heads == 0 || n_q_heads % self.n_kv_heads != 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "n_q_heads",
                reason: format!(
                    "n_q_heads ({n_q_heads}) must be divisible by n_kv_heads ({})",
                    self.n_kv_heads
                ),
            });
        }
        Ok((n_q_heads, qd[2]))
    }
}

impl Attention<'_> {
    /// Writes the attention output `[n_q_heads, q_len, head_dim]`.
    fn run(&self, out: &mut [f32]) {
        if out.is_empty() {
            return;
        }
        if self.cache.seq_len == 0 {
            out.fill(f32::NAN);
            return;
        }
        match &self.cache.storage {
            // Several query rows share each decoded tile, so decoding pays off for prompts.
            QuantStorage::PerToken { k, v }
                if self.q_len >= MIN_TILE_ROWS
                    && tile_kernels_available(self.tier, self.cache.head_dim)
                    && k.has_tile_decoder() =>
            {
                self.run_blocks(k, v, out);
            }
            _ => self.run_rows(out),
        }
    }

    fn run_blocks(&self, k: &Payload, v: &Payload, out: &mut [f32]) {
        let hd = self.cache.head_dim;
        let head_len = self.q_len * hd;
        let block_len = TILE_ROWS * hd;
        with_execution_pool(get_execution_config(), |parallel| {
            if parallel {
                out.par_chunks_mut(head_len)
                    .enumerate()
                    .for_each(|(q_h, head)| {
                        head.par_chunks_mut(block_len)
                            .enumerate()
                            .for_each(|(i, rows)| self.attend_block(k, v, q_h, i, rows));
                    });
            } else {
                for (q_h, head) in out.chunks_mut(head_len).enumerate() {
                    for (i, rows) in head.chunks_mut(block_len).enumerate() {
                        self.attend_block(k, v, q_h, i, rows);
                    }
                }
            }
        });
    }

    fn run_rows(&self, out: &mut [f32]) {
        let hd = self.cache.head_dim;
        let work = out.len() * self.cache.seq_len;
        with_execution_pool(get_execution_config(), |parallel| {
            if !parallel || work < PARALLEL_ROWS_MIN_WORK {
                for (row_idx, out_row) in out.chunks_exact_mut(hd).enumerate() {
                    self.attend_row(row_idx, out_row);
                }
            } else {
                out.par_chunks_exact_mut(hd)
                    .enumerate()
                    .for_each(|(row_idx, out_row)| self.attend_row(row_idx, out_row));
            }
        });
    }

    /// Keys visible to the query at position `q_pos` of this call.
    fn valid_keys(&self, q_pos: usize) -> usize {
        self.past_len
            .saturating_add(q_pos)
            .saturating_add(1)
            .min(self.cache.seq_len)
    }

    /// Attention for one query row. Keys and Values are read in their stored encoding.
    fn attend_row(&self, row_idx: usize, out_row: &mut [f32]) {
        let hd = self.cache.head_dim;
        let row = RowQuery {
            query: &self.queries[row_idx * hd..(row_idx + 1) * hd],
            kv_h: row_idx / self.q_len / self.n_rep,
            n_kv: self.cache.n_kv_heads,
            valid_keys: self.valid_keys(row_idx % self.q_len),
            attn_scale: self.attn_scale,
            tier: self.tier,
        };
        out_row.fill(0.0);
        let mut softmax = OnlineSoftmax::new();
        match &self.cache.storage {
            QuantStorage::PerToken { k, v } => {
                attend_row_per_token(k, v, &row, &mut softmax, out_row);
            }
            QuantStorage::Kivi(kivi) => kivi.attend_row(&row, &mut softmax, out_row),
        }
        softmax.finish(out_row);
    }

    /// Attention for up to [`TILE_ROWS`] consecutive query rows of head `q_h`.
    ///
    /// Keys and Values are decoded once per tile and shared by all rows. Each row then performs
    /// the same operations in the same order as [`Self::attend_row`], so the output is
    /// bit-identical.
    fn attend_block(&self, k: &Payload, v: &Payload, q_h: usize, block: usize, out: &mut [f32]) {
        let hd = self.cache.head_dim;
        let n_kv = self.cache.n_kv_heads;
        let kv_h = q_h / self.n_rep;
        let first_pos = block * TILE_ROWS;
        let queries = &self.queries[(q_h * self.q_len + first_pos) * hd..][..out.len()];
        let n_rows = out.len() / hd;

        out.fill(0.0);
        let mut states = vec![OnlineSoftmax::new(); n_rows];
        let mut keys = vec![0.0_f32; TILE_KEYS * hd];
        let mut values = vec![0.0_f32; TILE_KEYS * hd];
        let mut scores = [0.0_f32; TILE_KEYS];
        let mut terms: Vec<(usize, f32)> = Vec::with_capacity(TILE_KEYS);

        let last_valid = self.valid_keys(first_pos + n_rows - 1);
        for k_start in (0..last_valid).step_by(TILE_KEYS) {
            let n_tile = (last_valid - k_start).min(TILE_KEYS);
            let index = |c: usize| (k_start + c) * n_kv + kv_h;
            let indices = (0..n_tile).map(index);
            k.decode_tile_unscaled(indices.clone(), hd, &mut keys[..n_tile * hd], self.tier);
            v.decode_tile_unscaled(indices, hd, &mut values[..n_tile * hd], self.tier);

            for (i, state) in states.iter_mut().enumerate() {
                let valid = self.valid_keys(first_pos + i);
                if state.is_invalid() || valid <= k_start {
                    continue;
                }
                let n_keys = (valid - k_start).min(TILE_KEYS);
                let scores = &mut scores[..n_keys];
                dot_f32_tile(&queries[i * hd..(i + 1) * hd], &keys[..n_keys * hd], scores);
                for (c, s) in scores.iter_mut().enumerate() {
                    *s = k.scaled(index(c), *s) * self.attn_scale;
                }
                let out_row = &mut out[i * hd..(i + 1) * hd];
                terms.clear();
                state.absorb(scores, out_row, |c, w, _| {
                    terms.push((c, v.scaled(index(c), w)));
                });
                axpy_f32_tile(&terms, &values, out_row);
            }
        }
        for (state, out_row) in states.iter().zip(out.chunks_exact_mut(hd)) {
            state.finish(out_row);
        }
    }
}

fn attend_row_per_token(
    k: &Payload,
    v: &Payload,
    row: &RowQuery<'_>,
    softmax: &mut OnlineSoftmax,
    out_row: &mut [f32],
) {
    let mut buffer = [0.0_f32; TILE_KEYS];
    for k_start in (0..row.valid_keys).step_by(TILE_KEYS) {
        let scores = &mut buffer[..(row.valid_keys - k_start).min(TILE_KEYS)];
        for (c, score) in scores.iter_mut().enumerate() {
            *score = k.dot(row.vector_index(k_start + c), row.query, row.tier) * row.attn_scale;
        }
        softmax.absorb(scores, out_row, |c, w, out| {
            v.axpy(row.vector_index(k_start + c), w, out, row.tier);
        });
        if softmax.is_invalid() {
            return;
        }
    }
}
