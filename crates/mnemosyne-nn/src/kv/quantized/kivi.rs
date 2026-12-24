//! `KIVI`-style 2-bit store: per-channel Keys, per-token Values and an FP32 residual tail.

use mnemosyne_core::{MnemosyneError, Result};
use mnemosyne_cpu::{axpy_f32_with_tier, dot_f32_with_tier};

use super::attention::RowQuery;
use super::codec::{quantize_asym_2bit_slice, unpack_2bit};
use super::storage::QuantizedKvBytes;
use crate::kv::online_softmax::OnlineSoftmax;

/// Bytes of one `(scale, zero_point)` pair.
const RANGE_BYTES: usize = 8;

/// Tokens enter an FP32 tail. Once the tail holds `residual_len` tokens it is flushed into one
/// 2-bit group.
#[derive(Debug, Clone)]
pub(super) struct KiviStorage {
    residual_len: usize,
    /// Per group: `n_kv_heads * head_dim * residual_len.div_ceil(4)` bytes.
    k_packed_groups: Vec<Vec<u8>>,
    /// Per group: `n_kv_heads * head_dim` scales.
    k_scales: Vec<Vec<f32>>,
    k_zeros: Vec<Vec<f32>>,
    /// Per flushed token and head: `head_dim.div_ceil(4)` bytes.
    v_packed: Vec<u8>,
    v_scales: Vec<f32>,
    v_zeros: Vec<f32>,
    flushed_tokens: usize,
    k_res: Vec<f32>,
    v_res: Vec<f32>,
    res_tokens: usize,
}

impl KiviStorage {
    pub(super) const fn new(residual_len: usize) -> Self {
        Self {
            residual_len,
            k_packed_groups: Vec::new(),
            k_scales: Vec::new(),
            k_zeros: Vec::new(),
            v_packed: Vec::new(),
            v_scales: Vec::new(),
            v_zeros: Vec::new(),
            flushed_tokens: 0,
            k_res: Vec::new(),
            v_res: Vec::new(),
            res_tokens: 0,
        }
    }

    pub(super) fn clear(&mut self) {
        self.k_packed_groups.clear();
        self.k_scales.clear();
        self.k_zeros.clear();
        self.v_packed.clear();
        self.v_scales.clear();
        self.v_zeros.clear();
        self.flushed_tokens = 0;
        self.k_res.clear();
        self.v_res.clear();
        self.res_tokens = 0;
    }

    pub(super) fn byte_breakdown(&self) -> QuantizedKvBytes {
        let floats = |groups: &[Vec<f32>]| groups.iter().map(Vec::len).sum::<usize>();
        let k_packed: usize = self.k_packed_groups.iter().map(Vec::len).sum();
        let ranges = floats(&self.k_scales)
            + floats(&self.k_zeros)
            + self.v_scales.len()
            + self.v_zeros.len();
        QuantizedKvBytes {
            payload_bytes: k_packed + self.v_packed.len(),
            metadata_bytes: ranges * size_of::<f32>(),
            residual_bytes: (self.k_res.len() + self.v_res.len()) * size_of::<f32>(),
        }
    }

    /// Total bytes once the store holds `tokens` tokens.
    pub(super) fn projected_bytes(&self, tokens: usize, n_kv: usize, hd: usize) -> Result<usize> {
        let g = self.residual_len;
        let groups = tokens / g;
        let flushed = groups * g;
        let vec_elems = n_kv * hd;
        let group_key_bytes = vec_elems * (g.div_ceil(4) + RANGE_BYTES);
        let token_value_bytes = n_kv * (hd.div_ceil(4) + RANGE_BYTES);
        let token_residual_bytes = vec_elems * 2 * size_of::<f32>();
        let keys = groups.checked_mul(group_key_bytes);
        let values = flushed.checked_mul(token_value_bytes);
        let residual = (tokens - flushed).checked_mul(token_residual_bytes);
        keys.zip(values)
            .and_then(|(k, v)| k.checked_add(v))
            .zip(residual)
            .and_then(|(kv, r)| kv.checked_add(r))
            .ok_or(MnemosyneError::SizeOverflow {
                context: "projected KIVI storage bytes",
            })
    }

    /// Appends the vectors of one KV head to the residual tail.
    pub(super) fn push_head(&mut self, k: &[f32], v: &[f32]) {
        self.k_res.extend_from_slice(k);
        self.v_res.extend_from_slice(v);
    }

    /// Completes the current token and flushes the tail once it is full.
    pub(super) fn end_token(&mut self, n_kv: usize, hd: usize) {
        self.res_tokens += 1;
        if self.res_tokens == self.residual_len {
            self.flush_group(n_kv, hd);
        }
    }

    fn flush_group(&mut self, n_kv: usize, hd: usize) {
        let g = self.residual_len;
        let mut channel = vec![0.0_f32; g];
        let mut k_pack = vec![0_u8; g.div_ceil(4)];
        let mut v_pack = vec![0_u8; hd.div_ceil(4)];

        let mut packed = Vec::with_capacity(n_kv * hd * k_pack.len());
        let mut scales = Vec::with_capacity(n_kv * hd);
        let mut zeros = Vec::with_capacity(n_kv * hd);
        for h in 0..n_kv {
            for d in 0..hd {
                for (r, dst) in channel.iter_mut().enumerate() {
                    *dst = self.k_res[(r * n_kv + h) * hd + d];
                }
                let (scale, zero) = quantize_asym_2bit_slice(&channel, &mut k_pack);
                packed.extend_from_slice(&k_pack);
                scales.push(scale);
                zeros.push(zero);
            }
        }
        self.k_packed_groups.push(packed);
        self.k_scales.push(scales);
        self.k_zeros.push(zeros);

        for value in self.v_res.chunks_exact(hd) {
            let (scale, zero) = quantize_asym_2bit_slice(value, &mut v_pack);
            self.v_packed.extend_from_slice(&v_pack);
            self.v_scales.push(scale);
            self.v_zeros.push(zero);
        }

        self.k_res.clear();
        self.v_res.clear();
        self.res_tokens = 0;
        self.flushed_tokens += g;
    }

    /// Decodes the Key of head `kv_h` at token `tok`.
    pub(super) fn decode_key(&self, tok: usize, kv_h: usize, n_kv: usize, out: &mut [f32]) {
        let hd = out.len();
        if tok < self.flushed_tokens {
            let g = self.residual_len;
            let (group, r) = (tok / g, tok % g);
            for (d, dst) in out.iter_mut().enumerate() {
                let ch = kv_h * hd + d;
                *dst = self.k_zeros[group][ch]
                    + self.k_scales[group][ch] * unpack_2bit(self.packed_channel(group, ch), r);
            }
        } else {
            let off = ((tok - self.flushed_tokens) * n_kv + kv_h) * hd;
            out.copy_from_slice(&self.k_res[off..off + hd]);
        }
    }

    /// Decodes the Value of head `kv_h` at token `tok`.
    pub(super) fn decode_value(&self, tok: usize, kv_h: usize, n_kv: usize, out: &mut [f32]) {
        let hd = out.len();
        if tok < self.flushed_tokens {
            let idx = tok * n_kv + kv_h;
            let packed = self.packed_value(idx, hd);
            let (zero, scale) = (self.v_zeros[idx], self.v_scales[idx]);
            for (d, dst) in out.iter_mut().enumerate() {
                *dst = zero + scale * unpack_2bit(packed, d);
            }
        } else {
            let off = ((tok - self.flushed_tokens) * n_kv + kv_h) * hd;
            out.copy_from_slice(&self.v_res[off..off + hd]);
        }
    }

    /// Adds all visible tokens to one attention row: the 2-bit groups, then the FP32 tail.
    pub(super) fn attend_row(
        &self,
        row: &RowQuery<'_>,
        softmax: &mut OnlineSoftmax,
        out_row: &mut [f32],
    ) {
        let hd = row.query.len();
        let mut buffer = vec![0.0_f32; self.residual_len];

        let visible = self.flushed_tokens.min(row.valid_keys);
        for (group, start) in (0..visible).step_by(self.residual_len).enumerate() {
            let scores = &mut buffer[..(row.valid_keys - start).min(self.residual_len)];
            self.score_group(group, row, scores);
            softmax.absorb(scores, out_row, |i, w, out| {
                self.axpy_value(row.vector_index(start + i), w, out);
            });
            if softmax.is_invalid() {
                return;
            }
        }

        if row.valid_keys <= self.flushed_tokens {
            return;
        }
        let scores = &mut buffer[..row.valid_keys - self.flushed_tokens];
        for (i, score) in scores.iter_mut().enumerate() {
            let off = row.vector_index(i) * hd;
            *score =
                dot_f32_with_tier(row.query, &self.k_res[off..off + hd], row.tier) * row.attn_scale;
        }
        softmax.absorb(scores, out_row, |i, w, out| {
            let off = row.vector_index(i) * hd;
            axpy_f32_with_tier(w, &self.v_res[off..off + hd], out, row.tier);
        });
    }

    /// Attention scores of the first `scores.len()` tokens of a flushed group.
    fn score_group(&self, group: usize, row: &RowQuery<'_>, scores: &mut [f32]) {
        let first = row.kv_h * row.query.len();
        let mut bias = 0.0_f32;
        for (d, &qv) in row.query.iter().enumerate() {
            bias += qv * self.k_zeros[group][first + d];
        }
        scores.fill(bias);

        let full_quads = scores.len() / 4;
        for (d, &qv) in row.query.iter().enumerate() {
            let ch = first + d;
            let qa = qv * self.k_scales[group][ch];
            let packed = self.packed_channel(group, ch);
            for (quad, &byte) in scores.chunks_exact_mut(4).zip(packed) {
                quad[0] += qa * f32::from(byte & 0x03);
                quad[1] += qa * f32::from((byte >> 2) & 0x03);
                quad[2] += qa * f32::from((byte >> 4) & 0x03);
                quad[3] += qa * f32::from((byte >> 6) & 0x03);
            }
            for (r, score) in scores.iter_mut().enumerate().skip(full_quads * 4) {
                *score += qa * unpack_2bit(packed, r);
            }
        }
        for score in scores.iter_mut() {
            *score *= row.attn_scale;
        }
    }

    /// Adds `weight * value[idx]` of a flushed Value to `out`.
    fn axpy_value(&self, idx: usize, weight: f32, out: &mut [f32]) {
        let hd = out.len();
        let packed = self.packed_value(idx, hd);
        let wz = weight * self.v_zeros[idx];
        let ws = weight * self.v_scales[idx];
        for (quad, &byte) in out.chunks_exact_mut(4).zip(packed) {
            quad[0] += wz + ws * f32::from(byte & 0x03);
            quad[1] += wz + ws * f32::from((byte >> 2) & 0x03);
            quad[2] += wz + ws * f32::from((byte >> 4) & 0x03);
            quad[3] += wz + ws * f32::from((byte >> 6) & 0x03);
        }
        for (d, dst) in out.iter_mut().enumerate().skip(hd / 4 * 4) {
            *dst += wz + ws * unpack_2bit(packed, d);
        }
    }

    fn packed_channel(&self, group: usize, ch: usize) -> &[u8] {
        let len = self.residual_len.div_ceil(4);
        &self.k_packed_groups[group][ch * len..(ch + 1) * len]
    }

    fn packed_value(&self, idx: usize, hd: usize) -> &[u8] {
        let len = hd.div_ceil(4);
        &self.v_packed[idx * len..(idx + 1) * len]
    }
}
