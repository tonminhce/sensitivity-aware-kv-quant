//! Phase 9A: Paged KV cache (`vLLM` PagedAttention-style block pool & sequence block tables).
//!
//! Eliminates contiguous `max_seq_len` pre-allocation by dynamically allocating fixed-size
//! physical KV blocks on demand, tracking `ref_count` per physical block, reusing freed blocks,
//! isolating concurrent sequences, and performing Copy-on-Write (`COW`) when a shared block is
//! appended or forked.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use mnemosyne_core::{
    DType, Device, MemoryCategory, MemoryLedger, MemoryReservation, MnemosyneError, Result, Shape,
    Tensor,
};
use mnemosyne_cpu::{ScratchWorkspace, active_kernel_tier, axpy_f32_with_tier, dot_f32_with_tier};

/// Configuration for a [`BlockPool`] storing one layer's physical KV blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockPoolConfig {
    /// Number of token slots stored per physical block (`block_size > 0`, e.g. `16`).
    pub block_size: usize,
    /// Number of key/value attention heads.
    pub n_kv_heads: usize,
    /// Per-head dimensionality.
    pub head_dim: usize,
    /// Optional hard limit on total physical blocks allocated by this pool.
    pub max_blocks: Option<usize>,
}

impl BlockPoolConfig {
    /// Validates pool parameters and returns bytes occupied per physical block (`K + V` in `F32`).
    pub fn block_bytes(self) -> Result<usize> {
        if self.block_size == 0 || self.n_kv_heads == 0 || self.head_dim == 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "block_pool_config",
                reason: "block_size, n_kv_heads, and head_dim must all be > 0".to_string(),
            });
        }
        let per_buf = self
            .n_kv_heads
            .checked_mul(self.block_size)
            .and_then(|v| v.checked_mul(self.head_dim))
            .ok_or(MnemosyneError::SizeOverflow {
                context: "BlockPoolConfig per_buf elems",
            })?;
        per_buf
            .checked_mul(2)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .ok_or(MnemosyneError::SizeOverflow {
                context: "BlockPoolConfig block_bytes",
            })
    }
}

#[derive(Debug)]
pub(crate) struct PhysicalBlock {
    pub(crate) k: Vec<f32>,
    pub(crate) v: Vec<f32>,
    pub(crate) len: usize,
    pub(crate) ref_count: usize,
    pub(crate) _reservation: MemoryReservation,
}

/// Physical KV block allocator for a single Transformer layer, backed by [`MemoryLedger`].
#[derive(Debug)]
pub struct BlockPool {
    cfg: BlockPoolConfig,
    block_bytes: usize,
    elems_per_buf: usize,
    ledger: Arc<MemoryLedger>,
    blocks: BTreeMap<usize, PhysicalBlock>,
    free_list: Vec<usize>,
    next_block_id: usize,
    alloc_count: usize,
    reuse_count: usize,
    cow_count: usize,
}

impl BlockPool {
    /// Creates an empty block pool for one Transformer layer.
    pub fn new(cfg: BlockPoolConfig, ledger: &Arc<MemoryLedger>) -> Result<Self> {
        let block_bytes = cfg.block_bytes()?;
        let elems_per_buf = cfg.n_kv_heads * cfg.block_size * cfg.head_dim;
        Ok(Self {
            cfg,
            block_bytes,
            elems_per_buf,
            ledger: Arc::clone(ledger),
            blocks: BTreeMap::new(),
            free_list: Vec::new(),
            next_block_id: 0,
            alloc_count: 0,
            reuse_count: 0,
            cow_count: 0,
        })
    }

    /// Pool configuration.
    pub const fn config(&self) -> BlockPoolConfig {
        self.cfg
    }

    /// Byte footprint per allocated physical block (`K + V`).
    pub const fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    /// Number of currently live physical blocks (active `ref_count > 0` + cached free blocks).
    pub fn physical_block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Number of idle blocks sitting on the free list available for instant zero-syscall reuse.
    pub fn free_block_count(&self) -> usize {
        self.free_list.len()
    }

    /// Number of blocks currently referenced by at least one sequence or prefix cache entry.
    pub fn active_block_count(&self) -> usize {
        self.blocks.len().saturating_sub(self.free_list.len())
    }

    /// Total managed bytes currently reserved across all physical blocks in this pool.
    pub fn reserved_bytes(&self) -> usize {
        self.blocks.len() * self.block_bytes
    }

    /// Cumulative new physical block allocations performed.
    pub const fn total_allocations(&self) -> usize {
        self.alloc_count
    }

    /// Cumulative allocations satisfied from `free_list` reuse.
    pub const fn total_reuses(&self) -> usize {
        self.reuse_count
    }

    /// Cumulative Copy-on-Write block copies performed.
    pub const fn total_cow_copies(&self) -> usize {
        self.cow_count
    }

    /// Reference count for a physical `block_id` (`0` if freed or nonexistent).
    pub fn ref_count(&self, block_id: usize) -> usize {
        self.blocks.get(&block_id).map_or(0, |b| b.ref_count)
    }

    /// Occupied token slots in physical `block_id`.
    pub fn block_len(&self, block_id: usize) -> usize {
        self.blocks.get(&block_id).map_or(0, |b| b.len)
    }

    /// Allocates one physical block (reusing `free_list` first; reserving from `MemoryLedger`
    /// with automatic rollback if `try_reserve_exact` or `max_blocks` fails).
    pub fn allocate_block(&mut self) -> Result<usize> {
        if let Some(id) = self.free_list.pop() {
            let blk = self
                .blocks
                .get_mut(&id)
                .ok_or_else(|| MnemosyneError::InvalidParameter {
                    name: "block_id",
                    reason: format!("free_list referenced missing block {id}"),
                })?;
            blk.len = 0;
            blk.ref_count = 1;
            self.reuse_count += 1;
            return Ok(id);
        }

        if let Some(limit) = self.cfg.max_blocks
            && self.blocks.len() >= limit
        {
            return Err(MnemosyneError::MemoryBudgetExceeded {
                category: MemoryCategory::KvCache,
                requested_bytes: self.block_bytes,
                available_bytes: 0,
                limit_bytes: limit * self.block_bytes,
            });
        }

        let reservation = self
            .ledger
            .try_reserve(MemoryCategory::KvCache, self.block_bytes)?;
        let mut k = Vec::new();
        let mut v = Vec::new();
        k.try_reserve_exact(self.elems_per_buf)
            .map_err(|_| MnemosyneError::AllocationFailed {
                requested_bytes: self.block_bytes / 2,
                context: "BlockPool K buffer",
            })?;
        v.try_reserve_exact(self.elems_per_buf)
            .map_err(|_| MnemosyneError::AllocationFailed {
                requested_bytes: self.block_bytes / 2,
                context: "BlockPool V buffer",
            })?;
        k.resize(self.elems_per_buf, 0.0_f32);
        v.resize(self.elems_per_buf, 0.0_f32);

        let id = self.next_block_id;
        self.next_block_id += 1;
        self.blocks.insert(
            id,
            PhysicalBlock {
                k,
                v,
                len: 0,
                ref_count: 1,
                _reservation: reservation,
            },
        );
        self.alloc_count += 1;
        Ok(id)
    }

    /// Increments the reference count on a live physical `block_id`.
    pub fn retain_block(&mut self, block_id: usize) -> Result<usize> {
        let blk =
            self.blocks
                .get_mut(&block_id)
                .ok_or_else(|| MnemosyneError::InvalidParameter {
                    name: "block_id",
                    reason: format!("cannot retain nonexistent block {block_id}"),
                })?;
        if blk.ref_count == 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "block_id",
                reason: format!("cannot retain freed block {block_id}"),
            });
        }
        blk.ref_count += 1;
        Ok(blk.ref_count)
    }

    /// Decrements the reference count on `block_id`, returning it to `free_list` when `0`.
    pub fn release_block(&mut self, block_id: usize) -> Result<usize> {
        let blk =
            self.blocks
                .get_mut(&block_id)
                .ok_or_else(|| MnemosyneError::InvalidParameter {
                    name: "block_id",
                    reason: format!("cannot release nonexistent block {block_id}"),
                })?;
        if blk.ref_count == 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "block_id",
                reason: format!("double release on block {block_id}"),
            });
        }
        blk.ref_count -= 1;
        let rc = blk.ref_count;
        if rc == 0 {
            blk.len = 0;
            self.free_list.push(block_id);
        }
        Ok(rc)
    }

    /// Drops all idle blocks from `free_list`, releasing their [`MemoryReservation`]s
    /// immediately back to [`MemoryLedger`]. Returns number of reclaimed blocks.
    pub fn reclaim_free_blocks(&mut self) -> usize {
        let mut reclaimed = 0_usize;
        while let Some(id) = self.free_list.pop() {
            if self.blocks.remove(&id).is_some() {
                reclaimed += 1;
            }
        }
        reclaimed
    }

    /// Ensures exclusive (`ref_count == 1`) mutable ownership of `block_id` via
    /// Copy-on-Write when shared (`ref_count > 1`).
    pub fn fork_block_cow(&mut self, block_id: usize) -> Result<usize> {
        let rc = self.ref_count(block_id);
        if rc == 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "block_id",
                reason: format!("cannot COW-fork nonexistent/freed block {block_id}"),
            });
        }
        if rc == 1 {
            return Ok(block_id);
        }

        let new_id = self.allocate_block()?;
        // Clone occupied data cleanly without overlapping mutable borrows.
        let src = self
            .blocks
            .get(&block_id)
            .ok_or_else(|| MnemosyneError::InvalidParameter {
                name: "block_id",
                reason: format!("missing source block {block_id}"),
            })?;
        let src_len = src.len;
        let k_copy = src.k.clone();
        let v_copy = src.v.clone();

        if let Some(dst) = self.blocks.get_mut(&new_id) {
            dst.k.copy_from_slice(&k_copy);
            dst.v.copy_from_slice(&v_copy);
            dst.len = src_len;
        }
        let _ = self.release_block(block_id)?;
        self.cow_count += 1;
        Ok(new_id)
    }

    pub(crate) fn write_slot(
        &mut self,
        block_id: usize,
        slot: usize,
        kv_head: usize,
        k_vec: &[f32],
        v_vec: &[f32],
    ) -> Result<()> {
        let head_dim = self.cfg.head_dim;
        let block_size = self.cfg.block_size;
        let blk =
            self.blocks
                .get_mut(&block_id)
                .ok_or_else(|| MnemosyneError::InvalidParameter {
                    name: "block_id",
                    reason: format!("missing target block {block_id}"),
                })?;
        let dst_off = (kv_head * block_size + slot) * head_dim;
        blk.k[dst_off..dst_off + head_dim].copy_from_slice(k_vec);
        blk.v[dst_off..dst_off + head_dim].copy_from_slice(v_vec);
        blk.len = blk.len.max(slot + 1);
        Ok(())
    }

    pub(crate) fn block(&self, block_id: usize) -> Option<&PhysicalBlock> {
        self.blocks.get(&block_id)
    }
}

/// Logical-to-physical block table mapping one independent sequence inside one layer.
#[derive(Debug)]
pub struct SequenceBlockTable {
    seq_id: u64,
    block_ids: Vec<usize>,
    seq_len: usize,
    block_size: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

impl SequenceBlockTable {
    /// Creates an empty block table for `seq_id`.
    pub const fn new(seq_id: u64, cfg: BlockPoolConfig) -> Self {
        Self {
            seq_id,
            block_ids: Vec::new(),
            seq_len: 0,
            block_size: cfg.block_size,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
        }
    }

    /// Reconstructs a sequence table initialized with pre-retained physical `block_ids`
    /// corresponding to `prefix_len` exact tokens.
    pub fn from_prefix_blocks(
        seq_id: u64,
        cfg: BlockPoolConfig,
        block_ids: Vec<usize>,
        prefix_len: usize,
    ) -> Result<Self> {
        if prefix_len != block_ids.len() * cfg.block_size {
            return Err(MnemosyneError::InvalidParameter {
                name: "prefix_len",
                reason: format!(
                    "prefix_len ({prefix_len}) must equal block_ids.len() * block_size ({})",
                    block_ids.len() * cfg.block_size
                ),
            });
        }
        Ok(Self {
            seq_id,
            block_ids,
            seq_len: prefix_len,
            block_size: cfg.block_size,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
        })
    }

    /// Sequence identifier.
    pub const fn seq_id(&self) -> u64 {
        self.seq_id
    }

    /// Logical token count stored in this sequence's block table.
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Ordered physical block IDs backing logical tokens `0..self.seq_len`.
    pub fn block_ids(&self) -> &[usize] {
        &self.block_ids
    }

    /// Forks this sequence into a new `new_seq_id` by retaining all shared physical
    /// blocks (zero physical copy until a subsequent write triggers COW).
    pub fn fork(&self, new_seq_id: u64, pool: &mut BlockPool) -> Result<Self> {
        for (idx, &id) in self.block_ids.iter().enumerate() {
            if let Err(err) = pool.retain_block(id) {
                for &prev_id in &self.block_ids[..idx] {
                    let _ = pool.release_block(prev_id);
                }
                return Err(err);
            }
        }
        Ok(Self {
            seq_id: new_seq_id,
            block_ids: self.block_ids.clone(),
            seq_len: self.seq_len,
            block_size: self.block_size,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
        })
    }

    /// Releases every physical block referenced by this sequence back to `pool`.
    pub fn release(&mut self, pool: &mut BlockPool) -> Result<()> {
        for id in self.block_ids.drain(..) {
            let _ = pool.release_block(id)?;
        }
        self.seq_len = 0;
        Ok(())
    }

    /// Appends `[1, n_kv_heads, new_len, head_dim]` K and V slices into physical blocks,
    /// triggering Copy-on-Write if the tail block is shared with another sequence/prefix.
    /// Rolls back newly appended tokens/blocks on budget exhaustion!
    pub fn append(
        &mut self,
        pool: &mut BlockPool,
        k_new: &Tensor,
        v_new: &Tensor,
    ) -> Result<usize> {
        for (t, name) in [(k_new, "k_new"), (v_new, "v_new")] {
            if t.device() != Device::Cpu {
                return Err(MnemosyneError::UnsupportedDevice {
                    device: t.device(),
                    reason: "SequenceBlockTable::append requires Device::Cpu",
                });
            }
            if t.dtype() != DType::F32 {
                return Err(MnemosyneError::UnsupportedDType {
                    dtype: t.dtype(),
                    operation: "paged_kv_append",
                });
            }
            let d = t.shape().dims();
            if d.len() != 4 || d[0] != 1 || d[1] != self.n_kv_heads || d[3] != self.head_dim {
                return Err(MnemosyneError::IncompatibleShape {
                    from: d.to_vec(),
                    to: vec![
                        1,
                        self.n_kv_heads,
                        d.get(2).copied().unwrap_or(0),
                        self.head_dim,
                    ],
                    reason: format!(
                        "{name} must have shape [1, {}, new_len, {}]",
                        self.n_kv_heads, self.head_dim
                    ),
                });
            }
        }
        let new_len = k_new.shape().dims()[2];
        if v_new.shape().dims()[2] != new_len {
            return Err(MnemosyneError::IncompatibleShape {
                from: k_new.shape().dims().to_vec(),
                to: v_new.shape().dims().to_vec(),
                reason: "paged append k_new and v_new sequence lengths differ".to_string(),
            });
        }
        let past_len = self.seq_len;
        if new_len == 0 {
            return Ok(past_len);
        }

        let kc = k_new.contiguous()?;
        let vc = v_new.contiguous()?;
        let k_data = kc.as_contiguous_f32_slice()?;
        let v_data = vc.as_contiguous_f32_slice()?;

        let start_block_count = self.block_ids.len();
        let mut newly_allocated = Vec::new();
        for s in 0..new_len {
            let abs_pos = past_len + s;
            let blk_idx = abs_pos / self.block_size;
            let slot = abs_pos % self.block_size;

            if blk_idx == self.block_ids.len() {
                match pool.allocate_block() {
                    Ok(id) => {
                        newly_allocated.push(id);
                        self.block_ids.push(id);
                    }
                    Err(e) => {
                        for id in newly_allocated.drain(..) {
                            self.block_ids.pop();
                            let _ = pool.release_block(id);
                        }
                        self.seq_len = past_len;
                        return Err(e);
                    }
                }
            } else if slot > 0 && pool.ref_count(self.block_ids[blk_idx]) > 1 {
                let old_id = self.block_ids[blk_idx];
                match pool.fork_block_cow(old_id) {
                    Ok(cow_id) => {
                        self.block_ids[blk_idx] = cow_id;
                    }
                    Err(e) => {
                        self.block_ids.truncate(start_block_count);
                        for id in newly_allocated {
                            let _ = pool.release_block(id);
                        }
                        self.seq_len = past_len;
                        return Err(e);
                    }
                }
            }

            let target_id = self.block_ids[blk_idx];
            for h in 0..self.n_kv_heads {
                let src_off = (h * new_len + s) * self.head_dim;
                pool.write_slot(
                    target_id,
                    slot,
                    h,
                    &k_data[src_off..src_off + self.head_dim],
                    &v_data[src_off..src_off + self.head_dim],
                )?;
            }
        }
        self.seq_len = past_len + new_len;
        Ok(past_len)
    }

    /// Executes online-softmax causal GQA attention directly over scattered physical
    /// blocks in `pool` using `dot_f32_with_tier` and `axpy_f32_with_tier` without
    /// copying physical pages into a contiguous buffer.
    #[allow(
        clippy::cast_precision_loss,
        clippy::too_many_arguments,
        clippy::too_many_lines
    )]
    pub fn sdpa(
        &self,
        pool: &BlockPool,
        q: &Tensor,
        past_len: usize,
        scale: Option<f32>,
        scratch: &mut ScratchWorkspace,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        if q.device() != Device::Cpu {
            return Err(MnemosyneError::UnsupportedDevice {
                device: q.device(),
                reason: "SequenceBlockTable::sdpa requires Device::Cpu",
            });
        }
        if q.dtype() != DType::F32 {
            return Err(MnemosyneError::UnsupportedDType {
                dtype: q.dtype(),
                operation: "paged_kv_sdpa",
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
                reason: "paged sdpa Q must have shape [1, n_q_heads, q_len, head_dim]".to_string(),
            });
        }
        let n_q_heads = qd[1];
        let q_len = qd[2];
        if n_q_heads == 0 || n_q_heads % self.n_kv_heads != 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "n_q_heads",
                reason: format!(
                    "n_q_heads ({n_q_heads}) must be divisible by n_kv_heads ({})",
                    self.n_kv_heads
                ),
            });
        }

        let total_kv = self.seq_len;
        let attn_scale = scale.unwrap_or_else(|| 1.0_f32 / (self.head_dim as f32).sqrt());
        let n_rep = n_q_heads / self.n_kv_heads;
        let q_contig = q.contiguous()?;
        let q_data = q_contig.as_contiguous_f32_slice()?;
        let block_scores = scratch.as_mut_slice(self.block_size)?;
        let tier = active_kernel_tier();

        Tensor::from_f32_writer(
            Shape::from([1, n_q_heads, q_len, self.head_dim]),
            category,
            ledger,
            |out| {
                if out.is_empty() {
                    return Ok(());
                }
                if total_kv == 0 {
                    out.fill(f32::NAN);
                    return Ok(());
                }

                for q_h in 0..n_q_heads {
                    let kv_h = q_h / n_rep;
                    let kv_head_off = kv_h * self.block_size * self.head_dim;
                    for q_pos in 0..q_len {
                        let q_off = (q_h * q_len + q_pos) * self.head_dim;
                        let q_vec = &q_data[q_off..q_off + self.head_dim];
                        let valid_keys = past_len
                            .saturating_add(q_pos)
                            .saturating_add(1)
                            .min(total_kv);

                        let out_off = (q_h * q_len + q_pos) * self.head_dim;
                        let out_row = &mut out[out_off..out_off + self.head_dim];
                        out_row.fill(0.0);

                        let mut m = f32::NEG_INFINITY;
                        let mut l = 0.0_f32;
                        let mut has_nan = false;
                        let mut has_pos_inf = false;

                        let mut k_global = 0_usize;
                        for &blk_id in &self.block_ids {
                            if k_global >= valid_keys {
                                break;
                            }
                            let blk = pool.block(blk_id).ok_or_else(|| {
                                MnemosyneError::InvalidParameter {
                                    name: "block_id",
                                    reason: format!("missing block {blk_id} during paged SDPA"),
                                }
                            })?;
                            let slots_in_blk = (valid_keys - k_global).min(self.block_size);
                            let mut tile_max = f32::NEG_INFINITY;
                            for (slot, score_slot) in
                                block_scores.iter_mut().enumerate().take(slots_in_blk)
                            {
                                let k_off = kv_head_off + slot * self.head_dim;
                                let s = dot_f32_with_tier(
                                    q_vec,
                                    &blk.k[k_off..k_off + self.head_dim],
                                    tier,
                                ) * attn_scale;
                                *score_slot = s;
                                if s.is_nan() {
                                    has_nan = true;
                                } else if s == f32::INFINITY {
                                    has_pos_inf = true;
                                } else if s > tile_max {
                                    tile_max = s;
                                }
                            }
                            if has_nan || has_pos_inf {
                                break;
                            }
                            if tile_max > f32::NEG_INFINITY {
                                let m_new = m.max(tile_max);
                                if m == f32::NEG_INFINITY {
                                    l = 0.0;
                                    out_row.fill(0.0);
                                } else if tile_max > m {
                                    let alpha = (m - m_new).exp();
                                    l *= alpha;
                                    for val in out_row.iter_mut() {
                                        *val *= alpha;
                                    }
                                }
                                let mut tile_sum = 0.0_f32;
                                for (slot, &s) in block_scores[..slots_in_blk].iter().enumerate() {
                                    let w = (s - m_new).exp();
                                    if w == 0.0 {
                                        continue;
                                    }
                                    tile_sum += w;
                                    let v_off = kv_head_off + slot * self.head_dim;
                                    axpy_f32_with_tier(
                                        w,
                                        &blk.v[v_off..v_off + self.head_dim],
                                        out_row,
                                        tier,
                                    );
                                }
                                m = m_new;
                                l += tile_sum;
                            }
                            k_global += self.block_size;
                        }

                        if has_nan || has_pos_inf {
                            out_row.fill(f32::NAN);
                        } else if m == f32::NEG_INFINITY || l == 0.0 {
                            out_row.fill(0.0);
                        } else {
                            let inv_l = 1.0_f32 / l;
                            for val in out_row.iter_mut() {
                                *val *= inv_l;
                            }
                        }
                    }
                }
                Ok(())
            },
        )
    }
}

/// Multi-layer paged KV cache session sharing per-layer [`BlockPool`]s with other
/// sequences for prefix sharing and copy-on-write branching.
#[derive(Debug)]
pub struct PagedKvSession {
    pools: Vec<Arc<Mutex<BlockPool>>>,
    tables: Vec<SequenceBlockTable>,
}

impl PagedKvSession {
    /// Creates an empty paged KV session across `pools.len()` layers.
    pub fn new(seq_id: u64, pools: Vec<Arc<Mutex<BlockPool>>>) -> Result<Self> {
        let mut tables = Vec::with_capacity(pools.len());
        for p in &pools {
            let guard = p
                .lock()
                .map_err(|_| MnemosyneError::InternalStatePoisoned {
                    context: "PagedKvSession::new lock pool",
                })?;
            tables.push(SequenceBlockTable::new(seq_id, guard.config()));
        }
        Ok(Self { pools, tables })
    }

    /// Forks this session into a new `new_seq_id` retaining every shared physical block.
    pub fn fork(&self, new_seq_id: u64) -> Result<Self> {
        let mut forked_tables = Vec::with_capacity(self.tables.len());
        for (p, t) in self.pools.iter().zip(&self.tables) {
            let mut guard = p
                .lock()
                .map_err(|_| MnemosyneError::InternalStatePoisoned {
                    context: "PagedKvSession::fork lock pool",
                })?;
            forked_tables.push(t.fork(new_seq_id, &mut guard)?);
        }
        Ok(Self {
            pools: self.pools.clone(),
            tables: forked_tables,
        })
    }

    /// Populated logical sequence length.
    pub fn seq_len(&self) -> usize {
        self.tables.first().map_or(0, SequenceBlockTable::seq_len)
    }

    /// Returns shared per-layer pools.
    pub fn pools(&self) -> &[Arc<Mutex<BlockPool>>] {
        &self.pools
    }

    /// Returns per-layer sequence block tables.
    pub fn tables(&self) -> &[SequenceBlockTable] {
        &self.tables
    }

    /// Resets this sequence table by releasing all its physical blocks back to their pools.
    pub fn reset(&mut self) -> Result<()> {
        for (p, t) in self.pools.iter().zip(&mut self.tables) {
            let mut guard = p
                .lock()
                .map_err(|_| MnemosyneError::InternalStatePoisoned {
                    context: "PagedKvSession::reset lock pool",
                })?;
            t.release(&mut guard)?;
        }
        Ok(())
    }

    /// Installs pre-retained prefix blocks (`layer_idx -> block_ids`) for `prefix_len` tokens.
    pub fn install_prefix(
        &mut self,
        prefix_len: usize,
        per_layer_blocks: Vec<Vec<usize>>,
    ) -> Result<()> {
        if per_layer_blocks.len() != self.tables.len() {
            return Err(MnemosyneError::InvalidParameter {
                name: "per_layer_blocks",
                reason: format!(
                    "expected {} layers, got {}",
                    self.tables.len(),
                    per_layer_blocks.len()
                ),
            });
        }
        self.reset()?;
        for (idx, ((p, t), blk_ids)) in self
            .pools
            .iter()
            .zip(&mut self.tables)
            .zip(per_layer_blocks)
            .enumerate()
        {
            let _ = idx;
            let guard = p
                .lock()
                .map_err(|_| MnemosyneError::InternalStatePoisoned {
                    context: "PagedKvSession::install_prefix lock pool",
                })?;
            *t = SequenceBlockTable::from_prefix_blocks(
                t.seq_id(),
                guard.config(),
                blk_ids,
                prefix_len,
            )?;
        }
        Ok(())
    }

    /// Appends `k_new`, `v_new` to `layer_idx` and executes paged online-softmax SDPA.
    #[allow(clippy::too_many_arguments)]
    pub fn append_and_sdpa(
        &mut self,
        layer_idx: usize,
        q: &Tensor,
        k_new: &Tensor,
        v_new: &Tensor,
        scratch: &mut ScratchWorkspace,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        let pool_arc = self
            .pools
            .get(layer_idx)
            .ok_or(MnemosyneError::InvalidParameter {
                name: "layer_idx",
                reason: format!("invalid paged KV layer {layer_idx}"),
            })?;
        let table = self
            .tables
            .get_mut(layer_idx)
            .ok_or(MnemosyneError::InvalidParameter {
                name: "layer_idx",
                reason: format!("invalid paged KV table layer {layer_idx}"),
            })?;
        let mut pool = pool_arc
            .lock()
            .map_err(|_| MnemosyneError::InternalStatePoisoned {
                context: "PagedKvSession::append_and_sdpa",
            })?;
        let past_len = table.append(&mut pool, k_new, v_new)?;
        table.sdpa(&pool, q, past_len, None, scratch, category, ledger)
    }

    /// Total reserved bytes across all layer block pools.
    pub fn total_pool_reserved_bytes(&self) -> usize {
        self.pools
            .iter()
            .map(|p| p.lock().map_or(0, |g| g.reserved_bytes()))
            .sum()
    }
}

impl Drop for PagedKvSession {
    fn drop(&mut self) {
        let _ = self.reset();
    }
}
