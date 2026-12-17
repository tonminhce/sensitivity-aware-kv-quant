//! Zero-`unsafe` GGUF v2/v3 parser and loader (single-file and split-shard).
//!
//! Reads little-endian GGUF headers, metadata key-value pairs, tensor info descriptors,
//! embedded `tokenizer.ggml.*` BPE metadata, and `tokenizer.chat_template`, streaming
//! `F32`, `F16`, `BF16`, `Q8_0`, and `Q4_0` weights directly into `MemoryLedger` without
//! permanent full-weight FP32 expansion.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use half::{bf16, f16};
use mnemosyne_core::{DType, MemoryCategory, MemoryLedger, MnemosyneError, Result, Shape, Tensor};
use mnemosyne_cpu::RopeConfig;
use mnemosyne_nn::{
    DecoderLayer, Embedding, GroupedQueryAttention, Linear, ModelArchitecture, RmsNorm, SwiGluMlp,
    TransformerConfig, TransformerModel, WeightMatrix,
};
use mnemosyne_quant::{QuantFormat, QuantizedTensor};
use serde_json::{Map as JsonMap, json};

use crate::chat_template::ChatTemplate;
use crate::hf_loader::{LoadedModel, ModelLoadStats};
use crate::tokenizer::TextTokenizer;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_GGUF_ITEMS: u64 = 1_000_000;
const MAX_STRING_BYTES: u64 = 32 * 1024 * 1024;
const STREAM_CHUNK_BYTES: usize = 65_536;

/// Supported vs unsupported GGML tensor storage formats inside GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    /// 32-bit IEEE float (`id = 0`).
    F32,
    /// 16-bit IEEE float (`id = 1`).
    F16,
    /// GGML 4-bit symmetric quantization (`id = 2`, 32 elems / 18 B).
    Q4_0,
    /// GGML 4-bit asymmetric affine quantization (`id = 3`, 32 elems / 20 B).
    Q4_1,
    /// GGML 8-bit symmetric quantization (`id = 8`, 32 elems / 34 B).
    Q8_0,
    /// GGML 6-bit K-quant super-block (`id = 14`, 256 elems / 210 B).
    Q6K,
    /// Brain floating point 16-bit (`id = 30`).
    BF16,
    /// Known or unknown unsupported GGML tensor type ID (explicitly rejected on load).
    Unsupported(u32),
}

impl GgmlType {
    /// Parses numeric GGUF `ggml_type` tag.
    pub const fn from_u32(id: u32) -> Self {
        match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            8 => Self::Q8_0,
            14 => Self::Q6K,
            30 => Self::BF16,
            other => Self::Unsupported(other),
        }
    }

    /// Canonical uppercase GGUF dtype label.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q8_0 => "Q8_0",
            Self::Q6K => "Q6_K",
            Self::BF16 => "BF16",
            Self::Unsupported(id) => match id {
                6 => "Q5_0(unsupported)",
                7 => "Q5_1(unsupported)",
                10 => "Q2_K(unsupported)",
                11 => "Q3_K(unsupported)",
                12 => "Q4_K(unsupported)",
                13 => "Q5_K(unsupported)",
                _ => "UNSUPPORTED",
            },
        }
    }

    /// Block element count & byte size if supported, or `None` if unsupported.
    pub const fn block_layout(self) -> Option<(usize, usize)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q6K => Some((256, 210)),
            Self::Unsupported(_) => None,
        }
    }
}

/// Scalar metadata value stored in GGUF KV header.
#[derive(Debug, Clone)]
pub enum GgufMetaValue {
    /// Unsigned integer scalar (`u8`, `u16`, `u32`, `u64`).
    Uint(u64),
    /// Signed integer scalar (`i8`, `i16`, `i32`, `i64`).
    Int(i64),
    /// Floating-point scalar (`f32`, `f64`).
    Float(f64),
    /// Boolean flag.
    Bool(bool),
    /// UTF-8 string value.
    Str(String),
}

impl GgufMetaValue {
    fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Uint(v) => usize::try_from(*v).ok(),
            Self::Int(v) if *v >= 0 => usize::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_f32(&self) -> Option<f32> {
        match self {
            #[allow(clippy::cast_possible_truncation)]
            Self::Float(v) => Some(*v as f32),
            #[allow(clippy::cast_precision_loss)]
            Self::Uint(v) => Some(*v as f32),
            #[allow(clippy::cast_precision_loss)]
            Self::Int(v) => Some(*v as f32),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Descriptor for a single indexed GGUF tensor across shards.
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    /// Shard index into [`GgufArchive::shard_paths`].
    pub shard_idx: usize,
    /// GGML storage type.
    pub ggml_type: GgmlType,
    /// Logical row-major shape (already reversed from GGML innermost-first dims).
    pub shape: Vec<usize>,
    /// Absolute byte offset in shard file.
    pub byte_start: u64,
    /// Byte payload length in file (`checked`).
    pub nbytes: usize,
}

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

fn io_err(ctx: &'static str, err: &std::io::Error) -> MnemosyneError {
    MnemosyneError::InvalidParameter {
        name: "gguf_io",
        reason: format!("{ctx}: {err}"),
    }
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0_u8; 1];
    r.read_exact(&mut b).map_err(|e| io_err("read_u8", &e))?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0_u8; 4];
    r.read_exact(&mut b).map_err(|e| io_err("read_u32", &e))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0_u8; 8];
    r.read_exact(&mut b).map_err(|e| io_err("read_u64", &e))?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R, file_len: u64) -> Result<String> {
    let len_u64 = read_u64(r)?;
    if len_u64 > MAX_STRING_BYTES || len_u64 > file_len {
        return Err(MnemosyneError::InvalidParameter {
            name: "gguf_string",
            reason: format!("invalid GGUF string length {len_u64} (file_len={file_len})"),
        });
    }
    let len = usize::try_from(len_u64).map_err(|_| MnemosyneError::SizeOverflow {
        context: "GGUF string length",
    })?;
    let mut buf = vec![0_u8; len];
    r.read_exact(&mut buf)
        .map_err(|e| io_err("read_gguf_string", &e))?;
    String::from_utf8(buf).map_err(|e| MnemosyneError::InvalidParameter {
        name: "gguf_string",
        reason: format!("invalid UTF-8 in GGUF metadata: {e}"),
    })
}

fn read_scalar_value<R: Read>(r: &mut R, vtype: u32, file_len: u64) -> Result<GgufMetaValue> {
    match vtype {
        0 => Ok(GgufMetaValue::Uint(u64::from(read_u8(r)?))),
        1 => {
            let b = read_u8(r)?;
            Ok(GgufMetaValue::Int(i64::from(i8::from_le_bytes([b]))))
        }
        2 => {
            let mut b = [0_u8; 2];
            r.read_exact(&mut b).map_err(|e| io_err("read_u16", &e))?;
            Ok(GgufMetaValue::Uint(u64::from(u16::from_le_bytes(b))))
        }
        3 => {
            let mut b = [0_u8; 2];
            r.read_exact(&mut b).map_err(|e| io_err("read_i16", &e))?;
            Ok(GgufMetaValue::Int(i64::from(i16::from_le_bytes(b))))
        }
        4 => Ok(GgufMetaValue::Uint(u64::from(read_u32(r)?))),
        5 => {
            let mut b = [0_u8; 4];
            r.read_exact(&mut b).map_err(|e| io_err("read_i32", &e))?;
            Ok(GgufMetaValue::Int(i64::from(i32::from_le_bytes(b))))
        }
        6 => {
            let mut b = [0_u8; 4];
            r.read_exact(&mut b).map_err(|e| io_err("read_f32", &e))?;
            Ok(GgufMetaValue::Float(f64::from(f32::from_le_bytes(b))))
        }
        7 => {
            let b = read_u8(r)?;
            Ok(GgufMetaValue::Bool(b != 0))
        }
        8 => Ok(GgufMetaValue::Str(read_gguf_string(r, file_len)?)),
        10 => Ok(GgufMetaValue::Uint(read_u64(r)?)),
        11 => {
            let mut b = [0_u8; 8];
            r.read_exact(&mut b).map_err(|e| io_err("read_i64", &e))?;
            Ok(GgufMetaValue::Int(i64::from_le_bytes(b)))
        }
        12 => {
            let mut b = [0_u8; 8];
            r.read_exact(&mut b).map_err(|e| io_err("read_f64", &e))?;
            Ok(GgufMetaValue::Float(f64::from_le_bytes(b)))
        }
        other => Err(MnemosyneError::InvalidParameter {
            name: "gguf_value_type",
            reason: format!("unknown GGUF metadata type {other}"),
        }),
    }
}

const fn scalar_byte_width(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, vtype: u32, file_len: u64) -> Result<()> {
    if let Some(w) = scalar_byte_width(vtype) {
        let _ = r
            .seek(SeekFrom::Current(i64::try_from(w).map_err(|_| {
                MnemosyneError::SizeOverflow {
                    context: "GGUF scalar skip",
                }
            })?))
            .map_err(|e| io_err("seek_scalar", &e))?;
        return Ok(());
    }
    match vtype {
        8 => {
            let len = read_u64(r)?;
            if len > MAX_STRING_BYTES || len > file_len {
                return Err(MnemosyneError::InvalidParameter {
                    name: "gguf_string",
                    reason: format!("invalid skipped string len {len}"),
                });
            }
            let skip = i64::try_from(len).map_err(|_| MnemosyneError::SizeOverflow {
                context: "GGUF string skip",
            })?;
            r.seek(SeekFrom::Current(skip))
                .map_err(|e| io_err("skip_string", &e))?;
            Ok(())
        }
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if count > MAX_GGUF_ITEMS {
                return Err(MnemosyneError::InvalidParameter {
                    name: "gguf_array",
                    reason: format!("array element count {count} exceeds limit {MAX_GGUF_ITEMS}"),
                });
            }
            if let Some(w) = scalar_byte_width(elem_type) {
                let bytes = count.checked_mul(w).ok_or(MnemosyneError::SizeOverflow {
                    context: "GGUF array skip",
                })?;
                if bytes > file_len {
                    return Err(MnemosyneError::InvalidParameter {
                        name: "gguf_array",
                        reason: format!("array bytes {bytes} exceed file_len {file_len}"),
                    });
                }
                let skip = i64::try_from(bytes).map_err(|_| MnemosyneError::SizeOverflow {
                    context: "GGUF array skip seek",
                })?;
                r.seek(SeekFrom::Current(skip))
                    .map_err(|e| io_err("skip_array", &e))?;
                return Ok(());
            }
            for _ in 0..count {
                skip_gguf_value(r, elem_type, file_len)?;
            }
            Ok(())
        }
        other => Err(MnemosyneError::InvalidParameter {
            name: "gguf_value_type",
            reason: format!("unknown GGUF metadata value type {other}"),
        }),
    }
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

fn align_up(offset: u64, alignment: u64) -> Result<u64> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(MnemosyneError::InvalidParameter {
            name: "gguf_alignment",
            reason: format!("alignment {alignment} must be a positive power of two"),
        });
    }
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "GGUF data alignment",
            })
    }
}

#[derive(Debug)]
struct PendingTensor {
    name: String,
    ggml_type: GgmlType,
    shape: Vec<usize>,
    rel_offset: u64,
    nbytes: usize,
}

impl GgufArchive {
    /// Parses one `.gguf` file or split-shard `.gguf` set safely without `unsafe` or `mmap`.
    #[allow(clippy::too_many_lines)]
    pub fn open(path: &Path) -> Result<Self> {
        let shard_paths = discover_gguf_shards(path)?;
        let mut version = 0_u32;
        let mut alignment = 32_u64;
        let mut meta = HashMap::new();
        let mut tokens: Option<Vec<String>> = None;
        let mut merges: Option<Vec<String>> = None;
        let mut token_types: Option<Vec<i32>> = None;
        let mut tensors = BTreeMap::new();

        for (shard_idx, shard_path) in shard_paths.iter().enumerate() {
            let file = File::open(shard_path).map_err(|e| io_err("open_gguf", &e))?;
            let file_len = file.metadata().map_err(|e| io_err("stat_gguf", &e))?.len();
            let mut reader = BufReader::new(file);

            let mut magic = [0_u8; 4];
            reader
                .read_exact(&mut magic)
                .map_err(|e| io_err("read_magic", &e))?;
            if &magic != GGUF_MAGIC {
                return Err(MnemosyneError::InvalidParameter {
                    name: "gguf_magic",
                    reason: format!(
                        "{} does not start with GGUF magic (got {magic:?})",
                        shard_path.display()
                    ),
                });
            }
            let ver = read_u32(&mut reader)?;
            if !matches!(ver, 2 | 3) {
                return Err(MnemosyneError::InvalidParameter {
                    name: "gguf_version",
                    reason: format!("unsupported GGUF version {ver} (supported: 2, 3)"),
                });
            }
            if shard_idx == 0 {
                version = ver;
            }
            let tensor_count = read_u64(&mut reader)?;
            let kv_count = read_u64(&mut reader)?;
            if tensor_count > MAX_GGUF_ITEMS || kv_count > MAX_GGUF_ITEMS {
                return Err(MnemosyneError::InvalidParameter {
                    name: "gguf_counts",
                    reason: format!("unreasonable GGUF counts tensor={tensor_count} kv={kv_count}"),
                });
            }

            let mut shard_align = 32_u64;
            for _ in 0..kv_count {
                let key = read_gguf_string(&mut reader, file_len)?;
                let vtype = read_u32(&mut reader)?;
                if vtype == 9 {
                    if shard_idx == 0 && key == "tokenizer.ggml.tokens" {
                        let etype = read_u32(&mut reader)?;
                        let cnt = read_u64(&mut reader)?;
                        if etype != 8 || cnt > MAX_GGUF_ITEMS {
                            return Err(MnemosyneError::InvalidParameter {
                                name: "tokenizer.ggml.tokens",
                                reason: "expected string array".to_string(),
                            });
                        }
                        let mut vec = Vec::with_capacity(usize::try_from(cnt).unwrap_or(0));
                        for _ in 0..cnt {
                            vec.push(read_gguf_string(&mut reader, file_len)?);
                        }
                        tokens = Some(vec);
                    } else if shard_idx == 0 && key == "tokenizer.ggml.merges" {
                        let etype = read_u32(&mut reader)?;
                        let cnt = read_u64(&mut reader)?;
                        if etype != 8 || cnt > MAX_GGUF_ITEMS {
                            return Err(MnemosyneError::InvalidParameter {
                                name: "tokenizer.ggml.merges",
                                reason: "expected string array".to_string(),
                            });
                        }
                        let mut vec = Vec::with_capacity(usize::try_from(cnt).unwrap_or(0));
                        for _ in 0..cnt {
                            vec.push(read_gguf_string(&mut reader, file_len)?);
                        }
                        merges = Some(vec);
                    } else if shard_idx == 0 && key == "tokenizer.ggml.token_type" {
                        let etype = read_u32(&mut reader)?;
                        let cnt = read_u64(&mut reader)?;
                        if !matches!(etype, 4 | 5) || cnt > MAX_GGUF_ITEMS {
                            return Err(MnemosyneError::InvalidParameter {
                                name: "tokenizer.ggml.token_type",
                                reason: "expected integer array".to_string(),
                            });
                        }
                        let mut vec = Vec::with_capacity(usize::try_from(cnt).unwrap_or(0));
                        for _ in 0..cnt {
                            let v = read_u32(&mut reader)?;
                            #[allow(clippy::cast_possible_wrap)]
                            vec.push(v as i32);
                        }
                        token_types = Some(vec);
                    } else {
                        skip_gguf_value(&mut reader, 9, file_len)?;
                    }
                } else {
                    let val = read_scalar_value(&mut reader, vtype, file_len)?;
                    if key == "general.alignment"
                        && let Some(a) = val.as_usize()
                    {
                        shard_align = a as u64;
                        if shard_idx == 0 {
                            alignment = shard_align;
                        }
                    }
                    if shard_idx == 0 {
                        meta.insert(key, val);
                    }
                }
            }

            let mut pending = Vec::with_capacity(usize::try_from(tensor_count).unwrap_or(0));
            for _ in 0..tensor_count {
                let name = read_gguf_string(&mut reader, file_len)?;
                let n_dims = read_u32(&mut reader)?;
                if n_dims == 0 || n_dims > 4 {
                    return Err(MnemosyneError::InvalidParameter {
                        name: "gguf_tensor_dims",
                        reason: format!("tensor `{name}` invalid n_dims {n_dims}"),
                    });
                }
                let mut dims_ggml = Vec::with_capacity(n_dims as usize);
                for _ in 0..n_dims {
                    let d = usize::try_from(read_u64(&mut reader)?).map_err(|_| {
                        MnemosyneError::SizeOverflow {
                            context: "GGUF tensor dimension",
                        }
                    })?;
                    dims_ggml.push(d);
                }
                dims_ggml.reverse();

                let raw_type = read_u32(&mut reader)?;
                let ggml_type = GgmlType::from_u32(raw_type);
                let rel_offset = read_u64(&mut reader)?;

                let numel = dims_ggml.iter().try_fold(1_usize, |acc, &d| {
                    acc.checked_mul(d).ok_or(MnemosyneError::SizeOverflow {
                        context: "GGUF tensor numel",
                    })
                })?;
                let nbytes = if let Some((blk_elems, blk_bytes)) = ggml_type.block_layout() {
                    if blk_elems > 1 {
                        let inner_cols = *dims_ggml.last().unwrap_or(&0);
                        if inner_cols % blk_elems != 0 {
                            return Err(MnemosyneError::InvalidParameter {
                                name: "gguf_tensor_block_align",
                                reason: format!(
                                    "tensor `{name}` type {} requires innermost dim divisible by {blk_elems}, got {inner_cols}",
                                    ggml_type.name()
                                ),
                            });
                        }
                    }
                    if numel % blk_elems != 0 {
                        return Err(MnemosyneError::InvalidParameter {
                            name: "gguf_tensor_numel",
                            reason: format!(
                                "tensor `{name}` numel {numel} not divisible by block size {blk_elems}"
                            ),
                        });
                    }
                    (numel / blk_elems).checked_mul(blk_bytes).ok_or(
                        MnemosyneError::SizeOverflow {
                            context: "GGUF tensor byte size",
                        },
                    )?
                } else {
                    0
                };

                pending.push(PendingTensor {
                    name,
                    ggml_type,
                    shape: dims_ggml,
                    rel_offset,
                    nbytes,
                });
            }

            let header_end = reader
                .stream_position()
                .map_err(|e| io_err("gguf_header_pos", &e))?;
            let data_base = align_up(header_end, shard_align)?;
            for p in pending {
                let abs_start =
                    data_base
                        .checked_add(p.rel_offset)
                        .ok_or(MnemosyneError::SizeOverflow {
                            context: "GGUF tensor abs_start",
                        })?;
                let abs_end =
                    abs_start
                        .checked_add(p.nbytes as u64)
                        .ok_or(MnemosyneError::SizeOverflow {
                            context: "GGUF tensor abs_end",
                        })?;
                if abs_end > file_len {
                    return Err(MnemosyneError::InvalidParameter {
                        name: "gguf_tensor_bounds",
                        reason: format!(
                            "tensor `{}` [{abs_start}..{abs_end}) exceeds file size {file_len}",
                            p.name
                        ),
                    });
                }
                tensors.insert(
                    p.name,
                    GgufTensorInfo {
                        shard_idx,
                        ggml_type: p.ggml_type,
                        shape: p.shape,
                        byte_start: abs_start,
                        nbytes: p.nbytes,
                    },
                );
            }
        }

        Ok(Self {
            shard_paths,
            version,
            alignment,
            meta,
            tokens,
            merges,
            token_types,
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

    /// Parses GGUF architecture metadata into a validated [`TransformerConfig`].
    #[allow(clippy::too_many_lines)]
    pub fn transformer_config(&self) -> Result<TransformerConfig> {
        let arch_str = self
            .meta
            .get("general.architecture")
            .and_then(GgufMetaValue::as_str)
            .ok_or_else(|| MnemosyneError::InvalidParameter {
                name: "general.architecture",
                reason: "GGUF missing `general.architecture` metadata key".to_string(),
            })?;
        let architecture = match arch_str {
            "llama" => ModelArchitecture::Llama,
            "qwen2" => ModelArchitecture::Qwen2,
            "qwen3" => ModelArchitecture::Qwen3,
            "smollm3" => ModelArchitecture::SmolLm3,
            "phi3" => ModelArchitecture::Phi3,
            other => {
                return Err(MnemosyneError::InvalidParameter {
                    name: "general.architecture",
                    reason: format!(
                        "unsupported GGUF architecture `{other}` (expected llama, qwen2, qwen3, smollm3, or phi3)"
                    ),
                });
            }
        };

        let req_usize = |suffix: &str| -> Result<usize> {
            let full = format!("{arch_str}.{suffix}");
            self.meta
                .get(&full)
                .and_then(GgufMetaValue::as_usize)
                .ok_or_else(|| MnemosyneError::InvalidParameter {
                    name: "gguf_metadata",
                    reason: format!("missing or invalid GGUF metadata `{full}`"),
                })
        };

        let hidden_size = req_usize("embedding_length")?;
        let intermediate_size = req_usize("feed_forward_length")?;
        let num_hidden_layers = req_usize("block_count")?;
        let num_attention_heads = req_usize("attention.head_count")?;
        let num_key_value_heads = self
            .meta
            .get(&format!("{arch_str}.attention.head_count_kv"))
            .and_then(GgufMetaValue::as_usize)
            .unwrap_or(num_attention_heads);
        let head_dim = self
            .meta
            .get(&format!("{arch_str}.attention.key_length"))
            .and_then(GgufMetaValue::as_usize)
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(0));

        let vocab_size = self
            .meta
            .get(&format!("{arch_str}.vocab_size"))
            .and_then(GgufMetaValue::as_usize)
            .or_else(|| self.tokens.as_ref().map(Vec::len))
            .or_else(|| self.tensors.get("token_embd.weight").map(|t| t.shape[0]))
            .ok_or_else(|| MnemosyneError::InvalidParameter {
                name: "vocab_size",
                reason: "unable to determine GGUF vocab_size".to_string(),
            })?;

        let rms_norm_eps = self
            .meta
            .get(&format!("{arch_str}.attention.layer_norm_rms_epsilon"))
            .and_then(GgufMetaValue::as_f32)
            .unwrap_or(1e-5);
        let rope_theta = self
            .meta
            .get(&format!("{arch_str}.rope.freq_base"))
            .and_then(GgufMetaValue::as_f32)
            .unwrap_or(10_000.0);
        let max_position_embeddings = self
            .meta
            .get(&format!("{arch_str}.context_length"))
            .and_then(GgufMetaValue::as_usize)
            .unwrap_or(2048);

        let tie_word_embeddings = !self.tensors.contains_key("output.weight");
        let attention_bias = self.tensors.contains_key("blk.0.attn_q.bias");
        let bos_token_id = self
            .meta
            .get("tokenizer.ggml.bos_token_id")
            .and_then(GgufMetaValue::as_usize)
            .and_then(|v| i32::try_from(v).ok());
        let eos_token_id = self
            .meta
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufMetaValue::as_usize)
            .and_then(|v| i32::try_from(v).ok());

        let mut eos_token_ids = Vec::new();
        if let Some(id) = eos_token_id {
            eos_token_ids.push(id);
        }
        // Standard Qwen/ChatML end token fallback if padding differs
        if let Some(tokens) = &self.tokens {
            for special in ["<|im_end|>", "<|endoftext|>"] {
                if let Some(pos) = tokens.iter().position(|t| t == special)
                    && let Ok(id) = i32::try_from(pos)
                    && !eos_token_ids.contains(&id)
                {
                    eos_token_ids.push(id);
                }
            }
        }

        let rotary_dim = self
            .meta
            .get(&format!("{arch_str}.rope.dimension_count"))
            .and_then(GgufMetaValue::as_usize)
            .unwrap_or(head_dim);
        let qk_norm = matches!(architecture, ModelArchitecture::Qwen3)
            || self.tensors.contains_key("blk.0.attn_q_norm.weight");
        let no_rope_layers = if let Some(interval) = self
            .meta
            .get(&format!("{arch_str}.rope.no_rope_layer_interval"))
            .or_else(|| self.meta.get(&format!("{arch_str}.no_rope_layer_interval")))
            .and_then(GgufMetaValue::as_usize)
            && interval > 0
        {
            (0..num_hidden_layers)
                .map(|i| (i + 1) % interval == 0)
                .collect()
        } else if matches!(architecture, ModelArchitecture::SmolLm3) {
            // Default SmolLM3 3:1 RoPE/NoPE cadence when metadata interval is omitted.
            (0..num_hidden_layers).map(|i| (i + 1) % 4 == 0).collect()
        } else {
            Vec::new()
        };

        let rope_attention_scaling = self
            .meta
            .get(&format!("{arch_str}.rope.scaling.attn_factor"))
            .and_then(GgufMetaValue::as_f32)
            .unwrap_or(1.0);

        let cfg = TransformerConfig {
            architecture,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            max_position_embeddings,
            tie_word_embeddings,
            attention_bias,
            bos_token_id,
            eos_token_ids,
            rotary_dim,
            qk_norm,
            no_rope_layers,
            rope_attention_scaling,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Reconstructs a `TextTokenizer` directly from embedded `tokenizer.ggml.*` metadata.
    #[allow(clippy::too_many_lines)]
    pub fn build_tokenizer(&self) -> Result<TextTokenizer> {
        let tokens = self
            .tokens
            .as_ref()
            .ok_or_else(|| MnemosyneError::InvalidParameter {
                name: "tokenizer.ggml.tokens",
                reason: "GGUF does not contain embedded `tokenizer.ggml.tokens`".to_string(),
            })?;
        let merges = self.merges.as_deref().unwrap_or(&[]);

        let mut vocab = JsonMap::with_capacity(tokens.len());
        let mut added_tokens = Vec::new();
        for (idx, tok) in tokens.iter().enumerate() {
            let id_json = serde_json::Value::from(idx);
            vocab.insert(tok.clone(), id_json.clone());
            // GGUF token_type: 1=normal, 2=unknown, 3=control (special), 4=user_defined, 6=byte
            if let Some(types) = &self.token_types
                && let Some(&tt) = types.get(idx)
                && matches!(tt, 3 | 4)
            {
                added_tokens.push(json!({
                    "id": idx,
                    "content": tok,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": tt == 3
                }));
            }
        }

        let model_kind = self
            .meta
            .get("tokenizer.ggml.model")
            .and_then(GgufMetaValue::as_str)
            .unwrap_or("gpt2");
        let pre_kind = self
            .meta
            .get("tokenizer.ggml.pre")
            .and_then(GgufMetaValue::as_str)
            .unwrap_or("default");

        let (normalizer, pre_tokenizer, post_processor, decoder) = if model_kind == "gpt2" {
            let split_regex = match pre_kind {
                "qwen2" => {
                    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                }
                _ => {
                    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+"
                }
            };
            (
                json!({"type": "NFC"}),
                json!({
                    "type": "Sequence",
                    "pretokenizers": [
                        {
                            "type": "Split",
                            "pattern": {"Regex": split_regex},
                            "behavior": "Isolated",
                            "invert": false
                        },
                        {
                            "type": "ByteLevel",
                            "add_prefix_space": false,
                            "trim_offsets": false,
                            "use_regex": false
                        }
                    ]
                }),
                json!({
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false
                }),
                json!({
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false
                }),
            )
        } else {
            (
                serde_json::Value::Null,
                json!({"type": "WhitespaceSplit"}),
                serde_json::Value::Null,
                serde_json::Value::Null,
            )
        };

        let model_json = if model_kind != "gpt2" && merges.is_empty() {
            let unk = tokens
                .iter()
                .find(|t| t.as_str() == "<unk>")
                .cloned()
                .unwrap_or_else(|| tokens.first().cloned().unwrap_or_default());
            json!({
                "type": "WordLevel",
                "unk_token": unk,
                "vocab": serde_json::Value::Object(vocab),
            })
        } else {
            json!({
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": serde_json::Value::Object(vocab),
                "merges": merges,
            })
        };

        let tokenizer_doc = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": normalizer,
            "pre_tokenizer": pre_tokenizer,
            "post_processor": post_processor,
            "decoder": decoder,
            "model": model_json,
        });
        let raw_json =
            serde_json::to_vec(&tokenizer_doc).map_err(|e| MnemosyneError::InvalidParameter {
                name: "gguf_tokenizer",
                reason: format!("failed to serialize GGUF tokenizer JSON: {e}"),
            })?;
        TextTokenizer::from_bytes(&raw_json)
    }

    /// Extracts embedded `tokenizer.chat_template` if present.
    pub fn build_chat_template(&self) -> Result<ChatTemplate> {
        let tmpl = self
            .meta
            .get("tokenizer.chat_template")
            .and_then(GgufMetaValue::as_str)
            .ok_or_else(|| MnemosyneError::InvalidParameter {
                name: "tokenizer.chat_template",
                reason: "GGUF does not contain `tokenizer.chat_template` metadata".to_string(),
            })?;
        let bos = self
            .meta
            .get("tokenizer.ggml.bos_token_id")
            .and_then(GgufMetaValue::as_usize)
            .and_then(|id| self.tokens.as_ref().and_then(|t| t.get(id).cloned()));
        let eos = self
            .meta
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufMetaValue::as_usize)
            .and_then(|id| self.tokens.as_ref().and_then(|t| t.get(id).cloned()));
        Ok(ChatTemplate::from_raw(tmpl, bos, eos))
    }

    /// Streams a 1D or small GGUF tensor (`norm`/`bias`) into an `F32` [`Tensor`].
    pub fn load_f32_tensor(
        &self,
        name: &str,
        expected_shape: &[usize],
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| MnemosyneError::InvalidParameter {
                name: "gguf_tensor",
                reason: format!("missing tensor `{name}` in GGUF archive"),
            })?;
        if info.shape != expected_shape {
            return Err(MnemosyneError::IncompatibleShape {
                from: info.shape.clone(),
                to: expected_shape.to_vec(),
                reason: format!("GGUF tensor `{name}` shape mismatch"),
            });
        }
        let shard_path = &self.shard_paths[info.shard_idx];
        let byte_start = info.byte_start;
        let total_bytes = info.nbytes;
        let ggml_type = info.ggml_type;

        Tensor::from_f32_writer(Shape::new(info.shape.clone()), category, ledger, |out| {
            if out.is_empty() {
                return Ok(());
            }
            let mut file = File::open(shard_path).map_err(|e| io_err("open_gguf_shard", &e))?;
            file.seek(SeekFrom::Start(byte_start))
                .map_err(|e| io_err("seek_gguf_tensor", &e))?;
            match ggml_type {
                GgmlType::F32 => {
                    let max_chunk = (STREAM_CHUNK_BYTES / 4) * 4;
                    let mut buf = vec![0_u8; max_chunk.min(total_bytes)];
                    let mut rem = total_bytes;
                    let mut cur = 0_usize;
                    while rem > 0 {
                        let n = rem.min(buf.len());
                        file.read_exact(&mut buf[..n])
                            .map_err(|e| io_err("read_gguf_f32", &e))?;
                        for ch in buf[..n].chunks_exact(4) {
                            out[cur] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                            cur += 1;
                        }
                        rem -= n;
                    }
                }
                GgmlType::F16 | GgmlType::BF16 => {
                    let max_chunk = (STREAM_CHUNK_BYTES / 2) * 2;
                    let mut buf = vec![0_u8; max_chunk.min(total_bytes)];
                    let mut rem = total_bytes;
                    let mut cur = 0_usize;
                    while rem > 0 {
                        let n = rem.min(buf.len());
                        file.read_exact(&mut buf[..n])
                            .map_err(|e| io_err("read_gguf_16", &e))?;
                        for ch in buf[..n].chunks_exact(2) {
                            let bits = u16::from_le_bytes([ch[0], ch[1]]);
                            out[cur] = if ggml_type == GgmlType::F16 {
                                f16::from_bits(bits).to_f32()
                            } else {
                                bf16::from_bits(bits).to_f32()
                            };
                            cur += 1;
                        }
                        rem -= n;
                    }
                }
                other => {
                    return Err(MnemosyneError::InvalidParameter {
                        name: "ggml_type",
                        reason: format!(
                            "unsupported GGUF dtype {} for F32 scalar tensor `{name}`",
                            other.name()
                        ),
                    });
                }
            }
            Ok(())
        })
    }

    /// Loads a 2D weight matrix `[rows, cols]` natively in its GGUF format without
    /// expanding low-precision/quantized blocks to `F32`.
    pub fn load_weight_matrix(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<WeightMatrix> {
        self.load_weight_matrix_row_slice(name, rows, 0, rows, cols, category, ledger)
    }

    /// Streams a contiguous row slice `[row_offset .. row_offset + slice_rows]` of a 2D
    /// GGUF weight matrix `[total_rows, cols]` natively without dequantizing or loading
    /// the full parent matrix (used for fused `attn_qkv` and `ffn_up` in `phi3`).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn load_weight_matrix_row_slice(
        &self,
        name: &str,
        total_rows: usize,
        row_offset: usize,
        slice_rows: usize,
        cols: usize,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<WeightMatrix> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| MnemosyneError::InvalidParameter {
                name: "gguf_tensor",
                reason: format!("missing tensor `{name}` in GGUF archive"),
            })?;
        if info.shape != [total_rows, cols] {
            return Err(MnemosyneError::IncompatibleShape {
                from: info.shape.clone(),
                to: vec![total_rows, cols],
                reason: format!("GGUF weight `{name}` shape mismatch"),
            });
        }
        let end_row = row_offset
            .checked_add(slice_rows)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "GGUF row slice end",
            })?;
        if end_row > total_rows {
            return Err(MnemosyneError::InvalidParameter {
                name: "gguf_row_slice",
                reason: format!(
                    "row slice [{row_offset}..{end_row}) exceeds total_rows {total_rows} for `{name}`"
                ),
            });
        }
        let (blk_elems, blk_bytes) =
            info.ggml_type
                .block_layout()
                .ok_or_else(|| MnemosyneError::InvalidParameter {
                    name: "ggml_type",
                    reason: format!(
                        "tensor `{name}` uses unsupported GGUF quant type {}; supported: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q6_K",
                        info.ggml_type.name()
                    ),
                })?;
        if cols % blk_elems != 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "gguf_tensor_block_align",
                reason: format!(
                    "tensor `{name}` type {} requires cols divisible by {blk_elems}, got {cols}",
                    info.ggml_type.name()
                ),
            });
        }
        let row_bytes =
            (cols / blk_elems)
                .checked_mul(blk_bytes)
                .ok_or(MnemosyneError::SizeOverflow {
                    context: "GGUF row_bytes",
                })?;
        let slice_start = info
            .byte_start
            .checked_add(
                u64::try_from(row_offset)
                    .ok()
                    .and_then(|r| r.checked_mul(u64::try_from(row_bytes).ok()?))
                    .ok_or(MnemosyneError::SizeOverflow {
                        context: "GGUF row slice offset",
                    })?,
            )
            .ok_or(MnemosyneError::SizeOverflow {
                context: "GGUF row slice start",
            })?;
        let slice_bytes =
            slice_rows
                .checked_mul(row_bytes)
                .ok_or(MnemosyneError::SizeOverflow {
                    context: "GGUF row slice bytes",
                })?;
        let shard_path = &self.shard_paths[info.shard_idx];

        match info.ggml_type {
            GgmlType::F32 => {
                let t = Tensor::from_f32_writer(
                    Shape::from([slice_rows, cols]),
                    category,
                    ledger,
                    |out| {
                        if out.is_empty() {
                            return Ok(());
                        }
                        let mut file =
                            File::open(shard_path).map_err(|e| io_err("open_gguf_shard", &e))?;
                        file.seek(SeekFrom::Start(slice_start))
                            .map_err(|e| io_err("seek_gguf_f32", &e))?;
                        let max_chunk = (STREAM_CHUNK_BYTES / 4) * 4;
                        let mut buf = vec![0_u8; max_chunk.min(slice_bytes)];
                        let mut rem = slice_bytes;
                        let mut cur = 0_usize;
                        while rem > 0 {
                            let n = rem.min(buf.len());
                            file.read_exact(&mut buf[..n])
                                .map_err(|e| io_err("read_gguf_f32", &e))?;
                            for ch in buf[..n].chunks_exact(4) {
                                out[cur] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                                cur += 1;
                            }
                            rem -= n;
                        }
                        Ok(())
                    },
                )?;
                Ok(WeightMatrix::Tensor(t))
            }
            GgmlType::F16 | GgmlType::BF16 => {
                let dtype = if info.ggml_type == GgmlType::F16 {
                    DType::F16
                } else {
                    DType::BF16
                };
                let t = Tensor::from_u16_bits_writer(
                    dtype,
                    Shape::from([slice_rows, cols]),
                    category,
                    ledger,
                    |out| {
                        if out.is_empty() {
                            return Ok(());
                        }
                        let mut file =
                            File::open(shard_path).map_err(|e| io_err("open_gguf_shard", &e))?;
                        file.seek(SeekFrom::Start(slice_start))
                            .map_err(|e| io_err("seek_gguf_16", &e))?;
                        let max_chunk = (STREAM_CHUNK_BYTES / 2) * 2;
                        let mut buf = vec![0_u8; max_chunk.min(slice_bytes)];
                        let mut rem = slice_bytes;
                        let mut cur = 0_usize;
                        while rem > 0 {
                            let n = rem.min(buf.len());
                            file.read_exact(&mut buf[..n])
                                .map_err(|e| io_err("read_gguf_16", &e))?;
                            for ch in buf[..n].chunks_exact(2) {
                                out[cur] = u16::from_le_bytes([ch[0], ch[1]]);
                                cur += 1;
                            }
                            rem -= n;
                        }
                        Ok(())
                    },
                )?;
                Ok(WeightMatrix::Tensor(t))
            }
            GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q6K => {
                let fmt = match info.ggml_type {
                    GgmlType::Q8_0 => QuantFormat::Q8_0,
                    GgmlType::Q4_0 => QuantFormat::Q4_0,
                    GgmlType::Q4_1 => QuantFormat::Q4_1,
                    GgmlType::Q6K => QuantFormat::Q6K,
                    _ => unreachable!(),
                };
                let qt = QuantizedTensor::from_blocks_writer(
                    slice_rows,
                    cols,
                    fmt,
                    category,
                    ledger,
                    |dst, _| {
                        if dst.len() != slice_bytes {
                            return Err(MnemosyneError::IncompatibleShape {
                                from: vec![slice_bytes],
                                to: vec![dst.len()],
                                reason: format!(
                                    "GGUF `{name}` quantized block byte length mismatch"
                                ),
                            });
                        }
                        let mut file =
                            File::open(shard_path).map_err(|e| io_err("open_gguf_shard", &e))?;
                        file.seek(SeekFrom::Start(slice_start))
                            .map_err(|e| io_err("seek_gguf_quant", &e))?;
                        file.read_exact(dst)
                            .map_err(|e| io_err("read_gguf_quant", &e))?;
                        Ok(())
                    },
                )?;
                Ok(WeightMatrix::Quantized(qt))
            }
            GgmlType::Unsupported(id) => Err(MnemosyneError::InvalidParameter {
                name: "ggml_type",
                reason: format!(
                    "tensor `{name}` uses unsupported GGUF quant type {} (id={id}); supported: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q6_K",
                    info.ggml_type.name()
                ),
            }),
        }
    }
}

/// Complete GGUF model load bundle (model, telemetry, optional embedded tokenizer & chat template).
#[derive(Debug)]
pub struct LoadedGgufBundle {
    /// Loaded Transformer ready for inference without permanent FP32 expansion.
    pub loaded: LoadedModel,
    /// Optional embedded tokenizer reconstructed from `tokenizer.ggml.*`.
    pub tokenizer: Option<TextTokenizer>,
    /// Optional embedded chat template from `tokenizer.chat_template`.
    pub chat_template: Option<ChatTemplate>,
}

/// Loads a GGUF v2/v3 file (or split shard) into `TransformerModel` with native precision.
#[allow(clippy::too_many_lines)]
pub fn load_gguf_llama_or_qwen2(
    path: &Path,
    ledger: &Arc<MemoryLedger>,
) -> Result<LoadedGgufBundle> {
    let t0 = Instant::now();
    let archive = GgufArchive::open(path)?;
    let cfg = archive.transformer_config()?;
    let mut tensors_loaded = 0_usize;

    let embed_w = archive.load_weight_matrix(
        "token_embd.weight",
        cfg.vocab_size,
        cfg.hidden_size,
        MemoryCategory::Weights,
        ledger,
    )?;
    tensors_loaded += 1;
    let embed_tokens = Embedding::from_weight_matrix(embed_w.clone())?;

    let norm = RmsNorm::new(
        archive.load_f32_tensor(
            "output_norm.weight",
            &[cfg.hidden_size],
            MemoryCategory::Weights,
            ledger,
        )?,
        cfg.rms_norm_eps,
    )?;
    tensors_loaded += 1;

    let lm_head_w = if archive.tensor("output.weight").is_some() {
        tensors_loaded += 1;
        archive.load_weight_matrix(
            "output.weight",
            cfg.vocab_size,
            cfg.hidden_size,
            MemoryCategory::Weights,
            ledger,
        )?
    } else {
        embed_w
    };
    let lm_head = Linear::from_weight_matrix(lm_head_w, None)?;

    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let rot_dim = cfg.effective_rotary_dim();
    let rope_scale = cfg.effective_rope_attention_scaling();
    let rope_config = match cfg.architecture {
        ModelArchitecture::Llama | ModelArchitecture::SmolLm3 => {
            RopeConfig::interleaved(rot_dim, cfg.rope_theta).with_attention_scaling(rope_scale)
        }
        ModelArchitecture::Qwen2 | ModelArchitecture::Qwen3 | ModelArchitecture::Phi3 => {
            RopeConfig::split_half(rot_dim, cfg.rope_theta).with_attention_scaling(rope_scale)
        }
    };

    let load_opt_bias = |name: &str, len: usize, cnt: &mut usize| -> Result<Option<Tensor>> {
        if archive.tensor(name).is_none() {
            return Ok(None);
        }
        *cnt += 1;
        Ok(Some(archive.load_f32_tensor(
            name,
            &[len],
            MemoryCategory::Weights,
            ledger,
        )?))
    };

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for idx in 0..cfg.num_hidden_layers {
        let p = format!("blk.{idx}");
        let in_norm = RmsNorm::new(
            archive.load_f32_tensor(
                &format!("{p}.attn_norm.weight"),
                &[cfg.hidden_size],
                MemoryCategory::Weights,
                ledger,
            )?,
            cfg.rms_norm_eps,
        )?;
        tensors_loaded += 1;

        let fused_qkv_name = format!("{p}.attn_qkv.weight");
        let (q_w, q_b, k_w, k_b, v_w, v_b) = if archive.tensor(&fused_qkv_name).is_some() {
            let total_qkv = q_dim + 2 * kv_dim;
            let qw = archive.load_weight_matrix_row_slice(
                &fused_qkv_name,
                total_qkv,
                0,
                q_dim,
                cfg.hidden_size,
                MemoryCategory::Weights,
                ledger,
            )?;
            let kw = archive.load_weight_matrix_row_slice(
                &fused_qkv_name,
                total_qkv,
                q_dim,
                kv_dim,
                cfg.hidden_size,
                MemoryCategory::Weights,
                ledger,
            )?;
            let vw = archive.load_weight_matrix_row_slice(
                &fused_qkv_name,
                total_qkv,
                q_dim + kv_dim,
                kv_dim,
                cfg.hidden_size,
                MemoryCategory::Weights,
                ledger,
            )?;
            tensors_loaded += 1;
            (qw, None, kw, None, vw, None)
        } else {
            let qw = archive.load_weight_matrix(
                &format!("{p}.attn_q.weight"),
                q_dim,
                cfg.hidden_size,
                MemoryCategory::Weights,
                ledger,
            )?;
            tensors_loaded += 1;
            let qb = load_opt_bias(&format!("{p}.attn_q.bias"), q_dim, &mut tensors_loaded)?;

            let kw = archive.load_weight_matrix(
                &format!("{p}.attn_k.weight"),
                kv_dim,
                cfg.hidden_size,
                MemoryCategory::Weights,
                ledger,
            )?;
            tensors_loaded += 1;
            let kb = load_opt_bias(&format!("{p}.attn_k.bias"), kv_dim, &mut tensors_loaded)?;

            let vw = archive.load_weight_matrix(
                &format!("{p}.attn_v.weight"),
                kv_dim,
                cfg.hidden_size,
                MemoryCategory::Weights,
                ledger,
            )?;
            tensors_loaded += 1;
            let vb = load_opt_bias(&format!("{p}.attn_v.bias"), kv_dim, &mut tensors_loaded)?;
            (qw, qb, kw, kb, vw, vb)
        };

        let q_norm_name = format!("{p}.attn_q_norm.weight");
        let k_norm_name = format!("{p}.attn_k_norm.weight");
        let q_norm = if cfg.qk_norm || archive.tensor(&q_norm_name).is_some() {
            tensors_loaded += 1;
            Some(RmsNorm::new(
                archive.load_f32_tensor(
                    &q_norm_name,
                    &[cfg.head_dim],
                    MemoryCategory::Weights,
                    ledger,
                )?,
                cfg.rms_norm_eps,
            )?)
        } else {
            None
        };
        let k_norm = if cfg.qk_norm || archive.tensor(&k_norm_name).is_some() {
            tensors_loaded += 1;
            Some(RmsNorm::new(
                archive.load_f32_tensor(
                    &k_norm_name,
                    &[cfg.head_dim],
                    MemoryCategory::Weights,
                    ledger,
                )?,
                cfg.rms_norm_eps,
            )?)
        } else {
            None
        };

        let o_w = archive.load_weight_matrix(
            &format!("{p}.attn_output.weight"),
            cfg.hidden_size,
            q_dim,
            MemoryCategory::Weights,
            ledger,
        )?;
        tensors_loaded += 1;
        let o_b = load_opt_bias(
            &format!("{p}.attn_output.bias"),
            cfg.hidden_size,
            &mut tensors_loaded,
        )?;

        let post_norm = RmsNorm::new(
            archive.load_f32_tensor(
                &format!("{p}.ffn_norm.weight"),
                &[cfg.hidden_size],
                MemoryCategory::Weights,
                ledger,
            )?,
            cfg.rms_norm_eps,
        )?;
        tensors_loaded += 1;

        let gate_name = format!("{p}.ffn_gate.weight");
        let up_name = format!("{p}.ffn_up.weight");
        let (gate_w, up_w) = if archive.tensor(&gate_name).is_none()
            && archive
                .tensor(&up_name)
                .is_some_and(|info| info.shape == [2 * cfg.intermediate_size, cfg.hidden_size])
        {
            let total_gu = 2 * cfg.intermediate_size;
            let gw = archive.load_weight_matrix_row_slice(
                &up_name,
                total_gu,
                0,
                cfg.intermediate_size,
                cfg.hidden_size,
                MemoryCategory::Weights,
                ledger,
            )?;
            let uw = archive.load_weight_matrix_row_slice(
                &up_name,
                total_gu,
                cfg.intermediate_size,
                cfg.intermediate_size,
                cfg.hidden_size,
                MemoryCategory::Weights,
                ledger,
            )?;
            tensors_loaded += 1;
            (gw, uw)
        } else {
            let gw = archive.load_weight_matrix(
                &gate_name,
                cfg.intermediate_size,
                cfg.hidden_size,
                MemoryCategory::Weights,
                ledger,
            )?;
            let uw = archive.load_weight_matrix(
                &up_name,
                cfg.intermediate_size,
                cfg.hidden_size,
                MemoryCategory::Weights,
                ledger,
            )?;
            tensors_loaded += 2;
            (gw, uw)
        };
        let down_w = archive.load_weight_matrix(
            &format!("{p}.ffn_down.weight"),
            cfg.hidden_size,
            cfg.intermediate_size,
            MemoryCategory::Weights,
            ledger,
        )?;
        tensors_loaded += 1;

        layers.push(DecoderLayer {
            input_layernorm: in_norm,
            self_attn: GroupedQueryAttention {
                q_proj: Linear::from_weight_matrix(q_w, q_b)?,
                k_proj: Linear::from_weight_matrix(k_w, k_b)?,
                v_proj: Linear::from_weight_matrix(v_w, v_b)?,
                o_proj: Linear::from_weight_matrix(o_w, o_b)?,
                n_heads: cfg.num_attention_heads,
                n_kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                rope_config,
                q_norm,
                k_norm,
                apply_rope: cfg.layer_uses_rope(idx),
            },
            post_attention_layernorm: post_norm,
            mlp: SwiGluMlp {
                gate_proj: Linear::from_weight_matrix(gate_w, None)?,
                up_proj: Linear::from_weight_matrix(up_w, None)?,
                down_proj: Linear::from_weight_matrix(down_w, None)?,
            },
        });
    }

    let model = TransformerModel::new(cfg, embed_tokens, layers, norm, lm_head)?;
    let tied_embeddings = model.has_tied_embeddings();
    let weights_bytes = ledger.snapshot()?.weights_bytes;
    let stats = ModelLoadStats {
        elapsed: t0.elapsed(),
        tensors_loaded,
        weights_bytes,
        tied_embeddings,
    };
    let tokenizer = archive.build_tokenizer().ok();
    let chat_template = archive.build_chat_template().ok();
    Ok(LoadedGgufBundle {
        loaded: LoadedModel { model, stats },
        tokenizer,
        chat_template,
    })
}
