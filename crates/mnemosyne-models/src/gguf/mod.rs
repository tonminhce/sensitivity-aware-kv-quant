//! Zero-`unsafe` GGUF v2/v3 parser and loader (single-file and split-shard).
//!
//! Reads little-endian GGUF headers, metadata key-value pairs, tensor info descriptors,
//! embedded `tokenizer.ggml.*` BPE metadata, and `tokenizer.chat_template`, streaming
//! `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_0` weights directly into `MemoryLedger` without
//! permanent full-weight FP32 expansion.

mod header;
mod metadata;
mod model;
mod types;
mod weights;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use mnemosyne_core::{MnemosyneError, Result};

use header::ShardHeader;

pub use model::{LoadedGgufBundle, load_gguf_llama_or_qwen2};
pub use types::{GgmlType, GgufMetaValue, GgufTensorInfo};

/// Complete indexed GGUF checkpoint (single file or split shard group).
#[derive(Debug)]
pub struct GgufArchive {
    shard_paths: Vec<PathBuf>,
    version: u32,
    alignment: u64,
    meta: HashMap<String, GgufMetaValue>,
    tokens: Option<Vec<String>>,
    merges: Option<Vec<String>>,
    token_types: Option<Vec<i32>>,
    tensors: BTreeMap<String, GgufTensorInfo>,
}

/// Discovers single or split-shard `*-00001-of-MMMMM.gguf` paths from `path`.
pub fn discover_gguf_shards(path: &Path) -> Result<Vec<PathBuf>> {
    if !path.is_file() {
        return Err(MnemosyneError::InvalidParameter {
            name: "gguf_path",
            reason: format!(
                "GGUF path does not exist or is not a file: {}",
                path.display()
            ),
        });
    }
    let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
        return Ok(vec![path.to_path_buf()]);
    };
    // Pattern: <prefix>-NNNNN-of-MMMMM.gguf
    if let Some(stem) = fname.strip_suffix(".gguf")
        && let Some((prefix_part, total_str)) = stem.rsplit_once("-of-")
        && total_str.len() == 5
        && total_str.bytes().all(|b| b.is_ascii_digit())
        && let Some((base_prefix, cur_str)) = prefix_part.rsplit_once('-')
        && cur_str.len() == 5
        && cur_str.bytes().all(|b| b.is_ascii_digit())
        && let Ok(total_shards) = total_str.parse::<usize>()
        && total_shards >= 1
    {
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let mut shards = Vec::with_capacity(total_shards);
        for idx in 1..=total_shards {
            let shard_name = format!("{base_prefix}-{idx:05}-of-{total_shards:05}.gguf");
            let p = parent.join(&shard_name);
            if !p.is_file() {
                return Err(MnemosyneError::InvalidParameter {
                    name: "gguf_split_shard",
                    reason: format!("missing split GGUF shard {}", p.display()),
                });
            }
            shards.push(p);
        }
        return Ok(shards);
    }
    Ok(vec![path.to_path_buf()])
}

impl GgufArchive {
    /// Parses one `.gguf` file or split-shard `.gguf` set safely without `unsafe` or `mmap`.
    ///
    /// The metadata and the tokenizer come from the first shard.
    pub fn open(path: &Path) -> Result<Self> {
        let shard_paths = discover_gguf_shards(path)?;
        let first = ShardHeader::read(&shard_paths[0], 0)?;
        let mut tensors = first.tensors;
        for (shard_idx, shard_path) in shard_paths.iter().enumerate().skip(1) {
            tensors.extend(ShardHeader::read(shard_path, shard_idx)?.tensors);
        }
        Ok(Self {
            shard_paths,
            version: first.version,
            alignment: first.alignment,
            meta: first.meta,
            tokens: first.tokens,
            merges: first.merges,
            token_types: first.token_types,
            tensors,
        })
    }

    /// Number of shard files backing this GGUF archive.
    pub fn shard_count(&self) -> usize {
        self.shard_paths.len()
    }

    /// GGUF format version (`2` or `3`).
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// GGUF tensor payload alignment in bytes.
    pub const fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Number of indexed tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Returns `true` when zero tensors are indexed.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Iterates over indexed `(name, descriptor)` pairs.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, &GgufTensorInfo)> {
        self.tensors.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Returns descriptor for `name`.
    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.get(name)
    }

    /// Returns metadata map value.
    pub fn meta_value(&self, key: &str) -> Option<&GgufMetaValue> {
        self.meta.get(key)
    }

    /// Returns per-GGML-type `(count, bytes)` summary for `inspect-model`.
    pub fn dtype_breakdown(&self) -> BTreeMap<&'static str, (usize, usize)> {
        let mut map: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
        for info in self.tensors.values() {
            let entry = map.entry(info.ggml_type.name()).or_insert((0, 0));
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(info.nbytes);
        }
        map
    }
}
