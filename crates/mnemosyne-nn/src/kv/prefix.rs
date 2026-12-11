//! Phase 9B: Collision-safe Prefix KV Cache sharing immutable prefix blocks across sessions.
//!
//! Full blocks aligned to `block_size` tokens are indexed by a dual 64-bit cumulative
//! token hash `(hash_hi, hash_lo)` **and** verified via exact `tokens == entry.tokens`
//! comparison on every lookup so hash collisions never cause stale KV reuse.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use mnemosyne_core::{MnemosyneError, Result};

use crate::kv::paged::{BlockPool, SequenceBlockTable};

fn mix64(mut x: u64, tok: i32) -> u64 {
    let u = u64::from(u32::from_ne_bytes(tok.to_ne_bytes()));
    x ^= u.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = x.rotate_left(27).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^ (x >> 31)
}

fn hash_token_block(prev_hi: u64, prev_lo: u64, block_tokens: &[i32]) -> (u64, u64) {
    let mut hi = prev_hi ^ 0x517c_c1b7_2722_0a95;
    let mut lo = prev_lo ^ 0x94d0_49bb_1331_11eb;
    for &t in block_tokens {
        hi = mix64(hi, t);
        let u = u64::from(u32::from_ne_bytes(t.to_ne_bytes()));
        lo = lo
            .wrapping_mul(0x1000_0000_01b3)
            .wrapping_add(u ^ 0x243f_6a88_85a3_08d3);
    }
    (hi, lo)
}

#[derive(Debug, Clone)]
struct PrefixEntry {
    tokens: Vec<i32>,
    per_layer_block_ids: Vec<Vec<usize>>,
}

/// Telemetry counters reported by [`PrefixCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrefixCacheStats {
    /// Cached aligned prefix entries currently held.
    pub cached_entries: usize,
    /// Lookup hits matching exact token sequences.
    pub hits: usize,
    /// Lookup misses.
    pub misses: usize,
    /// Buckets where 128-bit hash matched but exact token comparison rejected a collision.
    pub collision_rejections: usize,
}

/// Multi-layer immutable prefix cache backed by ref-counted [`BlockPool`] physical blocks.
#[derive(Debug)]
pub struct PrefixCache {
    block_size: usize,
    num_layers: usize,
    buckets: HashMap<(u64, u64), Vec<PrefixEntry>>,
    hits: usize,
    misses: usize,
    collision_rejections: usize,
}

impl PrefixCache {
    /// Creates a collision-safe prefix cache for `num_layers` layers with `block_size`.
    pub fn new(num_layers: usize, block_size: usize) -> Result<Self> {
        if num_layers == 0 || block_size == 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "prefix_cache",
                reason: "num_layers and block_size must both be > 0".to_string(),
            });
        }
        Ok(Self {
            block_size,
            num_layers,
            buckets: HashMap::new(),
            hits: 0,
            misses: 0,
            collision_rejections: 0,
        })
    }

    /// Configured block size in tokens.
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    /// Inserts all full aligned blocks `[0 .. n_full * block_size]` from `tokens` and
    /// `tables`, retaining their physical block IDs in `pools`.
    /// Returns the number of aligned prefix blocks indexed for this sequence.
    pub fn insert_prefix(
        &mut self,
        pools: &[Arc<Mutex<BlockPool>>],
        tokens: &[i32],
        tables: &[SequenceBlockTable],
    ) -> Result<usize> {
        if pools.len() != self.num_layers || tables.len() != self.num_layers {
            return Err(MnemosyneError::InvalidParameter {
                name: "prefix_layers",
                reason: format!(
                    "expected {} layers, got pools={} tables={}",
                    self.num_layers,
                    pools.len(),
                    tables.len()
                ),
            });
        }
        let n_full = tokens.len() / self.block_size;
        if n_full == 0 {
            return Ok(0);
        }
        for t in tables {
            if t.seq_len() < n_full * self.block_size || t.block_ids().len() < n_full {
                return Err(MnemosyneError::InvalidParameter {
                    name: "tables",
                    reason: "sequence block table shorter than inserted token prefix".to_string(),
                });
            }
        }

        let mut hi = 0_u64;
        let mut lo = 0_u64;
        let mut indexed_blocks = 0_usize;
        for blk_idx in 0..n_full {
            let end_tok = (blk_idx + 1) * self.block_size;
            (hi, lo) = hash_token_block(hi, lo, &tokens[blk_idx * self.block_size..end_tok]);
            let prefix_slice = &tokens[..end_tok];
            let bucket = self.buckets.entry((hi, lo)).or_default();
            if bucket.iter().any(|e| e.tokens == prefix_slice) {
                indexed_blocks = blk_idx + 1;
                continue;
            }

            let mut per_layer_block_ids = Vec::with_capacity(self.num_layers);
            for (layer_idx, (p, t)) in pools.iter().zip(tables).enumerate() {
                let _ = layer_idx;
                let mut guard = p
                    .lock()
                    .map_err(|_| MnemosyneError::InternalStatePoisoned {
                        context: "PrefixCache::insert_prefix",
                    })?;
                let slice = t.block_ids()[..=blk_idx].to_vec();
                for (i, &blk_id) in slice.iter().enumerate() {
                    if let Err(err) = guard.retain_block(blk_id) {
                        for &prev in &slice[..i] {
                            let _ = guard.release_block(prev);
                        }
                        return Err(err);
                    }
                }
                per_layer_block_ids.push(slice);
            }

            bucket.push(PrefixEntry {
                tokens: prefix_slice.to_vec(),
                per_layer_block_ids,
            });
            indexed_blocks = blk_idx + 1;
        }
        Ok(indexed_blocks)
    }

    /// Inserts an explicit prefix entry under caller-supplied `(hi, lo)` bucket key for
    /// collision-resistance testing without relaxing exact token comparison.
    pub fn insert_with_forced_bucket_for_test(
        &mut self,
        forced_key: (u64, u64),
        pools: &[Arc<Mutex<BlockPool>>],
        tokens: &[i32],
        tables: &[SequenceBlockTable],
    ) -> Result<()> {
        if tokens.is_empty() || tokens.len() % self.block_size != 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "tokens",
                reason: "prefix length must be a positive multiple of block_size".to_string(),
            });
        }
        let n_blocks = tokens.len() / self.block_size;
        let mut per_layer_block_ids = Vec::with_capacity(self.num_layers);
        for (p, t) in pools.iter().zip(tables) {
            let mut guard = p
                .lock()
                .map_err(|_| MnemosyneError::InternalStatePoisoned {
                    context: "PrefixCache::insert_with_forced_bucket",
                })?;
            let slice = t.block_ids()[..n_blocks].to_vec();
            for &blk_id in &slice {
                let _ = guard.retain_block(blk_id)?;
            }
            per_layer_block_ids.push(slice);
        }
        self.buckets
            .entry(forced_key)
            .or_default()
            .push(PrefixEntry {
                tokens: tokens.to_vec(),
                per_layer_block_ids,
            });
        Ok(())
    }

    /// Finds the longest exact aligned token prefix in `tokens`, retains its physical
    /// blocks for the caller, and returns `Some((matched_tokens, per_layer_block_ids))`.
    pub fn lookup_longest_prefix(
        &mut self,
        pools: &[Arc<Mutex<BlockPool>>],
        tokens: &[i32],
    ) -> Result<Option<(usize, Vec<Vec<usize>>)>> {
        if pools.len() != self.num_layers {
            return Err(MnemosyneError::InvalidParameter {
                name: "pools",
                reason: format!(
                    "expected {} layer pools, got {}",
                    self.num_layers,
                    pools.len()
                ),
            });
        }
        let n_full = tokens.len() / self.block_size;
        if n_full == 0 {
            self.misses += 1;
            return Ok(None);
        }

        let mut keys = Vec::with_capacity(n_full);
        let mut hi = 0_u64;
        let mut lo = 0_u64;
        for blk_idx in 0..n_full {
            let end_tok = (blk_idx + 1) * self.block_size;
            (hi, lo) = hash_token_block(hi, lo, &tokens[blk_idx * self.block_size..end_tok]);
            keys.push((end_tok, (hi, lo)));
        }

        // Probe longest prefix first.
        for &(end_tok, key) in keys.iter().rev() {
            if let Some(bucket) = self.buckets.get(&key) {
                let target = &tokens[..end_tok];
                let mut matched_entry = None;
                for entry in bucket {
                    if entry.tokens == target {
                        matched_entry = Some(entry);
                        break;
                    }
                    self.collision_rejections += 1;
                }
                if let Some(entry) = matched_entry {
                    for (p, layer_blocks) in pools.iter().zip(&entry.per_layer_block_ids) {
                        let mut guard =
                            p.lock()
                                .map_err(|_| MnemosyneError::InternalStatePoisoned {
                                    context: "PrefixCache::lookup_longest_prefix",
                                })?;
                        for &blk_id in layer_blocks {
                            let _ = guard.retain_block(blk_id)?;
                        }
                    }
                    self.hits += 1;
                    return Ok(Some((end_tok, entry.per_layer_block_ids.clone())));
                }
            }
        }

        self.misses += 1;
        Ok(None)
    }

    /// Probes a forced `(hi, lo)` bucket directly to verify exact-token collision rejection.
    pub fn lookup_forced_bucket_for_test(
        &mut self,
        forced_key: (u64, u64),
        pools: &[Arc<Mutex<BlockPool>>],
        tokens: &[i32],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if let Some(bucket) = self.buckets.get(&forced_key) {
            for entry in bucket {
                if entry.tokens == tokens {
                    for (p, layer_blocks) in pools.iter().zip(&entry.per_layer_block_ids) {
                        let mut guard =
                            p.lock()
                                .map_err(|_| MnemosyneError::InternalStatePoisoned {
                                    context: "PrefixCache::lookup_forced_bucket",
                                })?;
                        for &blk_id in layer_blocks {
                            let _ = guard.retain_block(blk_id)?;
                        }
                    }
                    self.hits += 1;
                    return Ok(Some(entry.per_layer_block_ids.clone()));
                }
                self.collision_rejections += 1;
            }
        }
        self.misses += 1;
        Ok(None)
    }

    /// Invalidates every cached entry whose token sequence begins with `prefix_tokens`,
    /// releasing its held block references back to `pools`. Returns number removed.
    pub fn invalidate_prefix(
        &mut self,
        pools: &[Arc<Mutex<BlockPool>>],
        prefix_tokens: &[i32],
    ) -> Result<usize> {
        let mut removed = 0_usize;
        let mut empty_keys = Vec::new();
        for (key, bucket) in &mut self.buckets {
            let mut idx = 0_usize;
            while idx < bucket.len() {
                if bucket[idx].tokens.starts_with(prefix_tokens) {
                    let victim = bucket.remove(idx);
                    for (p, layer_blocks) in pools.iter().zip(victim.per_layer_block_ids) {
                        let mut guard =
                            p.lock()
                                .map_err(|_| MnemosyneError::InternalStatePoisoned {
                                    context: "PrefixCache::invalidate_prefix",
                                })?;
                        for blk_id in layer_blocks {
                            let _ = guard.release_block(blk_id)?;
                        }
                    }
                    removed += 1;
                } else {
                    idx += 1;
                }
            }
            if bucket.is_empty() {
                empty_keys.push(*key);
            }
        }
        for key in empty_keys {
            self.buckets.remove(&key);
        }
        Ok(removed)
    }

    /// Releases all cached prefix entries back to `pools`.
    pub fn clear(&mut self, pools: &[Arc<Mutex<BlockPool>>]) -> Result<()> {
        let _ = self.invalidate_prefix(pools, &[])?;
        Ok(())
    }

    /// Current prefix cache statistics.
    pub fn stats(&self) -> PrefixCacheStats {
        let cached_entries = self.buckets.values().map(Vec::len).sum();
        PrefixCacheStats {
            cached_entries,
            hits: self.hits,
            misses: self.misses,
            collision_rejections: self.collision_rejections,
        }
    }
}
