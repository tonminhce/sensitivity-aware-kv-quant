//! Fixed linear maps around the per-token KV quantizer.
//!
//! A Key `k` is stored as `Q(M k)` and scored with `(M^-T q) . Q(M k)`; a Value `v` is stored as
//! `Q(W v)` and the attention output is multiplied by `W^-1`. Without quantization nothing
//! changes. With it, a good `M` spreads outlier channels, so one scale per token is enough for 4
//! bits. The maps are fixed after calibration: the cache keeps its size per token, and the
//! attention kernels read the same encodings.

use std::path::Path;
use std::sync::Arc;

use mnemosyne_core::{
    MemoryCategory, MemoryLedger, MemoryReservation, MnemosyneError, Result, Shape,
};
use mnemosyne_cpu::{
    active_kernel_tier, dot_f32_with_tier, get_execution_config, with_execution_pool,
};
use rayon::prelude::*;

const DENSE_MAGIC: &[u8; 8] = b"MKVCOND1";
const HADAMARD_MAGIC: &[u8; 8] = b"MKVCONDH";

/// One of the four maps of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConditionerMap {
    /// `M`, applied to new Keys.
    KeyStore,
    /// `M^-T`, applied to Queries.
    QueryRead,
    /// `W`, applied to new Values.
    ValueStore,
    /// `W^-1`, applied to attention outputs.
    OutputRead,
}

/// The maps of a whole model, in one of two forms:
///
/// - dense: row-major `[layer, map, kv_head, head_dim, head_dim]` matrices, one per
///   [`ConditionerMap`];
/// - Hadamard: `[layer, side, kv_head, head_dim]` diagonals `D` (side 0 Keys, 1 Values) with
///   `M = H D`, where `H` is the orthonormal Sylvester matrix. All four maps follow from `D`.
#[derive(Debug)]
pub struct KvConditioner {
    hadamard: bool,
    num_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    data: Vec<f32>,
    _reservation: MemoryReservation,
}

fn invalid(reason: String) -> MnemosyneError {
    MnemosyneError::InvalidParameter {
        name: "kv_conditioner",
        reason,
    }
}

impl KvConditioner {
    /// Wraps dense matrices (`hadamard = false`) or diagonals in the layout described on the type.
    pub fn new(
        hadamard: bool,
        num_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        data: Vec<f32>,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let shape = if hadamard {
            [num_layers, 2, n_kv_heads, head_dim, 1]
        } else {
            [num_layers, 4, n_kv_heads, head_dim, head_dim]
        };
        let expected = Shape::from(shape).checked_num_elements()?;
        if expected == 0 || data.len() != expected {
            return Err(invalid(format!(
                "expected {expected} values, got {}",
                data.len()
            )));
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err(invalid("matrices must be finite".to_string()));
        }
        if hadamard && (!head_dim.is_power_of_two() || data.iter().any(|d| !d.recip().is_finite()))
        {
            return Err(invalid(
                "the Hadamard form needs a power-of-two head_dim and nonzero diagonals".to_string(),
            ));
        }
        let reservation =
            ledger.try_reserve(MemoryCategory::Weights, data.len() * size_of::<f32>())?;
        let maps = Self {
            hadamard,
            num_layers,
            n_kv_heads,
            head_dim,
            data,
            _reservation: reservation,
        };
        maps.check_inverses()?;
        Ok(maps)
    }

    /// Dense data holds each map and its inverse separately: a probe must survive both.
    fn check_inverses(&self) -> Result<()> {
        let probe: Vec<f32> = (0..self.head_dim)
            .map(|i| f32::from(u8::try_from(i * 37 % 101).unwrap_or(0)) / 50.0 - 1.0)
            .collect();
        let mut stored = probe.clone();
        let (mut key, mut value) = (probe.clone(), probe.clone());
        for layer in 0..self.num_layers {
            for head in 0..self.n_kv_heads {
                self.apply(layer, ConditionerMap::KeyStore, head, &probe, &mut key);
                self.unmap_key(layer, head, &mut key);
                self.apply(layer, ConditionerMap::ValueStore, head, &probe, &mut stored);
                self.apply(layer, ConditionerMap::OutputRead, head, &stored, &mut value);
                let close = |x: &[f32]| x.iter().zip(&probe).all(|(a, b)| (a - b).abs() < 1e-2);
                if !close(&key) || !close(&value) {
                    return Err(invalid(format!(
                        "maps of layer {layer}, KV head {head} are not inverse to each other"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Reads a file: `MKVCOND1` (dense) or `MKVCONDH` (Hadamard), then layers, KV heads and head
    /// dimension as `u32`, then the values as `f32`, all little-endian.
    pub fn load(path: &Path, ledger: &Arc<MemoryLedger>) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|e| invalid(format!("failed to read {}: {e}", path.display())))?;
        let hadamard = bytes.starts_with(HADAMARD_MAGIC);
        let body = bytes
            .strip_prefix(if hadamard {
                HADAMARD_MAGIC
            } else {
                DENSE_MAGIC
            })
            .filter(|b| b.len() >= 12 && b.len() % 4 == 0)
            .ok_or_else(|| invalid(format!("{} is not a conditioner file", path.display())))?;
        let word = |i: usize| [body[i], body[i + 1], body[i + 2], body[i + 3]];
        let dim = |i: usize| u32::from_le_bytes(word(4 * i)) as usize;
        let data = (12..body.len())
            .step_by(4)
            .map(|i| f32::from_le_bytes(word(i)))
            .collect();
        Self::new(hadamard, dim(0), dim(1), dim(2), data, ledger)
    }

    /// `(num_layers, n_kv_heads, head_dim)`.
    pub const fn dims(&self) -> (usize, usize, usize) {
        (self.num_layers, self.n_kv_heads, self.head_dim)
    }

    /// Bytes of the maps in the ledger.
    pub fn reserved_bytes(&self) -> usize {
        self.data.len() * size_of::<f32>()
    }

    fn matrix(&self, layer: usize, map: ConditionerMap, kv_head: usize) -> &[f32] {
        let size = self.head_dim * self.head_dim;
        let index = (layer * 4 + map as usize) * self.n_kv_heads + kv_head;
        &self.data[index * size..][..size]
    }

    /// Diagonal of the Hadamard form for Keys (`side` 0) or Values (1).
    fn diagonal(&self, layer: usize, side: usize, kv_head: usize) -> &[f32] {
        let index = (layer * 2 + side) * self.n_kv_heads + kv_head;
        &self.data[index * self.head_dim..][..self.head_dim]
    }

    /// `out = map * x` for one vector.
    pub(super) fn apply(
        &self,
        layer: usize,
        map: ConditionerMap,
        kv_head: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        if self.hadamard {
            let side = usize::from(matches!(
                map,
                ConditionerMap::ValueStore | ConditionerMap::OutputRead
            ));
            let diagonal = self.diagonal(layer, side, kv_head);
            match map {
                ConditionerMap::KeyStore | ConditionerMap::ValueStore => {
                    for ((dst, &x), &d) in out.iter_mut().zip(x).zip(diagonal) {
                        *dst = x * d;
                    }
                    hadamard_in_place(out);
                }
                ConditionerMap::QueryRead => {
                    for ((dst, &x), &d) in out.iter_mut().zip(x).zip(diagonal) {
                        *dst = x / d;
                    }
                    hadamard_in_place(out);
                }
                ConditionerMap::OutputRead => {
                    out.copy_from_slice(x);
                    unmap(diagonal, out);
                }
            }
            return;
        }
        let tier = active_kernel_tier();
        let rows = self.matrix(layer, map, kv_head).chunks_exact(self.head_dim);
        for (dst, row) in out.iter_mut().zip(rows) {
            *dst = dot_f32_with_tier(row, x, tier);
        }
    }

    /// Undoes [`ConditionerMap::KeyStore`]: `M^-1 = (M^-T)^T`.
    pub(super) fn unmap_key(&self, layer: usize, kv_head: usize, key: &mut [f32]) {
        if self.hadamard {
            unmap(self.diagonal(layer, 0, kv_head), key);
            return;
        }
        let rows = self
            .matrix(layer, ConditionerMap::QueryRead, kv_head)
            .chunks_exact(self.head_dim);
        let mut out = vec![0.0_f32; self.head_dim];
        for (&x, row) in key.iter().zip(rows) {
            for (dst, &m) in out.iter_mut().zip(row) {
                *dst += x * m;
            }
        }
        key.copy_from_slice(&out);
    }

    /// Applies `map` to every vector of `x`, laid out as `[heads, len, head_dim]`. Consecutive
    /// `heads / n_kv_heads` heads share one KV head.
    pub(super) fn apply_all(
        &self,
        layer: usize,
        map: ConditionerMap,
        heads: usize,
        x: &[f32],
    ) -> Vec<f32> {
        let hd = self.head_dim;
        let vectors_per_kv_head = x.len() / hd / heads * (heads / self.n_kv_heads);
        let mut out = vec![0.0_f32; x.len()];
        let one = |(i, (dst, src)): (usize, (&mut [f32], &[f32]))| {
            self.apply(layer, map, i / vectors_per_kv_head, src, dst);
        };
        with_execution_pool(get_execution_config(), |parallel| {
            if parallel {
                out.par_chunks_exact_mut(hd)
                    .zip(x.par_chunks_exact(hd))
                    .enumerate()
                    .for_each(one);
            } else {
                out.chunks_exact_mut(hd)
                    .zip(x.chunks_exact(hd))
                    .enumerate()
                    .for_each(one);
            }
        });
        out
    }
}

/// `x = (H D)^-1 x = D^-1 H x`.
fn unmap(diagonal: &[f32], x: &mut [f32]) {
    hadamard_in_place(x);
    for (x, &d) in x.iter_mut().zip(diagonal) {
        *x /= d;
    }
}

/// Multiplies `x` by the orthonormal Sylvester matrix in `n log2 n` additions; `n` is a power of 2.
fn hadamard_in_place(x: &mut [f32]) {
    let mut half = 1;
    while half < x.len() {
        for block in x.chunks_exact_mut(2 * half) {
            let (low, high) = block.split_at_mut(half);
            for (a, b) in low.iter_mut().zip(high) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
    #[allow(clippy::cast_precision_loss)]
    let norm = 1.0 / (x.len() as f32).sqrt();
    for v in x {
        *v *= norm;
    }
}
