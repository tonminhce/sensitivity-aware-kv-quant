//! Parser for the header of one GGUF file.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use mnemosyne_core::{MnemosyneError, Result};

use super::types::{GgmlType, GgufMetaValue, GgufTensorInfo};
use crate::stream::io_error;

const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const MAX_ITEMS: u64 = 1_000_000;
const MAX_STRING_BYTES: u64 = 32 * 1024 * 1024;
const DEFAULT_ALIGNMENT: u64 = 32;

const TYPE_STRING: u32 = 8;
const TYPE_ARRAY: u32 = 9;

fn invalid(name: &'static str, reason: String) -> MnemosyneError {
    MnemosyneError::InvalidParameter { name, reason }
}

const fn overflow(context: &'static str) -> MnemosyneError {
    MnemosyneError::SizeOverflow { context }
}

/// Header of one shard.
#[derive(Debug)]
pub(super) struct ShardHeader {
    pub(super) version: u32,
    pub(super) alignment: u64,
    /// All metadata that is not an array.
    pub(super) meta: HashMap<String, GgufMetaValue>,
    pub(super) tokens: Option<Vec<String>>,
    pub(super) merges: Option<Vec<String>>,
    pub(super) token_types: Option<Vec<i32>>,
    pub(super) tensors: BTreeMap<String, GgufTensorInfo>,
}

impl ShardHeader {
    /// Reads and checks the header of `path`, which is shard number `shard_idx`.
    pub(super) fn read(path: &Path, shard_idx: usize) -> Result<Self> {
        let file = File::open(path).map_err(|e| io_error("open_gguf", path, &e))?;
        let file_len = file
            .metadata()
            .map_err(|e| io_error("stat_gguf", path, &e))?
            .len();
        let mut reader = Reader {
            inner: BufReader::new(file),
            path,
            file_len,
        };

        let magic: [u8; 4] = reader.array()?;
        if magic != GGUF_MAGIC {
            return Err(invalid(
                "gguf_magic",
                format!(
                    "{} does not start with GGUF magic (got {magic:?})",
                    path.display()
                ),
            ));
        }
        let version = reader.u32()?;
        if !matches!(version, 2 | 3) {
            return Err(invalid(
                "gguf_version",
                format!("unsupported GGUF version {version} (supported: 2, 3)"),
            ));
        }
        let tensor_count = reader.u64()?;
        let kv_count = reader.u64()?;
        if tensor_count > MAX_ITEMS || kv_count > MAX_ITEMS {
            return Err(invalid(
                "gguf_counts",
                format!("unreasonable GGUF counts tensor={tensor_count} kv={kv_count}"),
            ));
        }

        let mut header = Self {
            version,
            alignment: DEFAULT_ALIGNMENT,
            meta: HashMap::new(),
            tokens: None,
            merges: None,
            token_types: None,
            tensors: BTreeMap::new(),
        };
        for _ in 0..kv_count {
            header.read_metadata_entry(&mut reader)?;
        }
        header.read_tensor_index(&mut reader, tensor_count, shard_idx)?;
        Ok(header)
    }

    fn read_metadata_entry(&mut self, reader: &mut Reader<'_>) -> Result<()> {
        let key = reader.string()?;
        let value_type = reader.u32()?;
        if value_type != TYPE_ARRAY {
            let value = reader.scalar(value_type)?;
            if key == "general.alignment"
                && let Some(alignment) = value.as_usize()
            {
                self.alignment = alignment as u64;
            }
            self.meta.insert(key, value);
            return Ok(());
        }
        match key.as_str() {
            "tokenizer.ggml.tokens" => {
                self.tokens = Some(reader.string_array("tokenizer.ggml.tokens")?);
            }
            "tokenizer.ggml.merges" => {
                self.merges = Some(reader.string_array("tokenizer.ggml.merges")?);
            }
            "tokenizer.ggml.token_type" => {
                self.token_types = Some(reader.i32_array("tokenizer.ggml.token_type")?);
            }
            _ => reader.skip(TYPE_ARRAY)?,
        }
        Ok(())
    }

    /// Reads the tensor index; the tensor data starts at the next aligned offset behind it.
    fn read_tensor_index(
        &mut self,
        reader: &mut Reader<'_>,
        count: u64,
        shard_idx: usize,
    ) -> Result<()> {
        for _ in 0..count {
            let name = reader.string()?;
            let mut info = reader.tensor_info(&name)?;
            info.shard_idx = shard_idx;
            self.tensors.insert(name, info);
        }
        let data_start = align_up(reader.position()?, self.alignment)?;
        for (name, info) in &mut self.tensors {
            info.byte_start = data_start
                .checked_add(info.byte_start)
                .ok_or(overflow("GGUF tensor abs_start"))?;
            let end = info
                .byte_start
                .checked_add(info.nbytes as u64)
                .ok_or(overflow("GGUF tensor abs_end"))?;
            if end > reader.file_len {
                return Err(invalid(
                    "gguf_tensor_bounds",
                    format!(
                        "tensor `{name}` [{}..{end}) exceeds file size {}",
                        info.byte_start, reader.file_len
                    ),
                ));
            }
        }
        Ok(())
    }
}

fn align_up(offset: u64, alignment: u64) -> Result<u64> {
    if !alignment.is_power_of_two() {
        return Err(invalid(
            "gguf_alignment",
            format!("alignment {alignment} must be a positive power of two"),
        ));
    }
    offset
        .checked_next_multiple_of(alignment)
        .ok_or(overflow("GGUF data alignment"))
}

/// Payload size of a tensor; zero for types that are not supported.
fn tensor_bytes(name: &str, ggml_type: GgmlType, shape: &[usize]) -> Result<usize> {
    let elements = shape
        .iter()
        .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
        .ok_or(overflow("GGUF tensor numel"))?;
    let Some((block_elements, block_bytes)) = ggml_type.block_layout() else {
        return Ok(0);
    };
    let row_elements = shape.last().copied().unwrap_or(0);
    if row_elements % block_elements != 0 {
        return Err(invalid(
            "gguf_tensor_block_align",
            format!(
                "tensor `{name}` type {} requires innermost dim divisible by {block_elements}, got {row_elements}",
                ggml_type.name()
            ),
        ));
    }
    (elements / block_elements)
        .checked_mul(block_bytes)
        .ok_or(overflow("GGUF tensor byte size"))
}

/// Size of a metadata value with a fixed width.
const fn scalar_bytes(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

struct Reader<'a> {
    inner: BufReader<File>,
    path: &'a Path,
    file_len: u64,
}

impl Reader<'_> {
    fn bytes(&mut self, out: &mut [u8]) -> Result<()> {
        self.inner
            .read_exact(out)
            .map_err(|e| io_error("read_gguf_header", self.path, &e))
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0_u8; N];
        self.bytes(&mut out)?;
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn position(&mut self) -> Result<u64> {
        self.inner
            .stream_position()
            .map_err(|e| io_error("gguf_header_pos", self.path, &e))
    }

    fn string_len(&mut self) -> Result<u64> {
        let len = self.u64()?;
        if len > MAX_STRING_BYTES || len > self.file_len {
            return Err(invalid(
                "gguf_string",
                format!(
                    "invalid GGUF string length {len} (file_len={})",
                    self.file_len
                ),
            ));
        }
        Ok(len)
    }

    fn string(&mut self) -> Result<String> {
        let len =
            usize::try_from(self.string_len()?).map_err(|_| overflow("GGUF string length"))?;
        let mut bytes = vec![0_u8; len];
        self.bytes(&mut bytes)?;
        String::from_utf8(bytes).map_err(|e| {
            invalid(
                "gguf_string",
                format!("invalid UTF-8 in GGUF metadata: {e}"),
            )
        })
    }

    fn scalar(&mut self, value_type: u32) -> Result<GgufMetaValue> {
        Ok(match value_type {
            0 => GgufMetaValue::Uint(u8::from_le_bytes(self.array()?).into()),
            1 => GgufMetaValue::Int(i8::from_le_bytes(self.array()?).into()),
            2 => GgufMetaValue::Uint(u16::from_le_bytes(self.array()?).into()),
            3 => GgufMetaValue::Int(i16::from_le_bytes(self.array()?).into()),
            4 => GgufMetaValue::Uint(self.u32()?.into()),
            5 => GgufMetaValue::Int(i32::from_le_bytes(self.array()?).into()),
            6 => GgufMetaValue::Float(f32::from_le_bytes(self.array()?).into()),
            7 => GgufMetaValue::Bool(self.array::<1>()? != [0]),
            TYPE_STRING => GgufMetaValue::Str(self.string()?),
            10 => GgufMetaValue::Uint(self.u64()?),
            11 => GgufMetaValue::Int(i64::from_le_bytes(self.array()?)),
            12 => GgufMetaValue::Float(f64::from_le_bytes(self.array()?)),
            other => {
                return Err(invalid(
                    "gguf_value_type",
                    format!("unknown GGUF metadata type {other}"),
                ));
            }
        })
    }

    /// Reads the element type and the length of an array.
    fn array_header(&mut self) -> Result<(u32, u64)> {
        let element_type = self.u32()?;
        let count = self.u64()?;
        if count > MAX_ITEMS {
            return Err(invalid(
                "gguf_array",
                format!("array element count {count} exceeds limit {MAX_ITEMS}"),
            ));
        }
        Ok((element_type, count))
    }

    fn string_array(&mut self, key: &'static str) -> Result<Vec<String>> {
        let (element_type, count) = self.array_header()?;
        if element_type != TYPE_STRING {
            return Err(invalid(key, "expected string array".to_string()));
        }
        (0..count).map(|_| self.string()).collect()
    }

    fn i32_array(&mut self, key: &'static str) -> Result<Vec<i32>> {
        let (element_type, count) = self.array_header()?;
        if !matches!(element_type, 4 | 5) {
            return Err(invalid(key, "expected integer array".to_string()));
        }
        (0..count)
            .map(|_| Ok(i32::from_le_bytes(self.array()?)))
            .collect()
    }

    /// Moves behind a metadata value without reading it.
    fn skip(&mut self, value_type: u32) -> Result<()> {
        if let Some(width) = scalar_bytes(value_type) {
            return self.skip_bytes(width);
        }
        match value_type {
            TYPE_STRING => {
                let len = self.string_len()?;
                self.skip_bytes(len)
            }
            TYPE_ARRAY => {
                let (element_type, count) = self.array_header()?;
                if let Some(width) = scalar_bytes(element_type) {
                    return self.skip_bytes(count * width);
                }
                for _ in 0..count {
                    self.skip(element_type)?;
                }
                Ok(())
            }
            other => Err(invalid(
                "gguf_value_type",
                format!("unknown GGUF metadata value type {other}"),
            )),
        }
    }

    fn skip_bytes(&mut self, count: u64) -> Result<()> {
        if count > self.file_len {
            return Err(invalid(
                "gguf_array",
                format!("value of {count} bytes exceeds file_len {}", self.file_len),
            ));
        }
        let offset = i64::try_from(count).map_err(|_| overflow("GGUF value skip"))?;
        self.inner
            .seek(SeekFrom::Current(offset))
            .map_err(|e| io_error("skip_gguf_value", self.path, &e))?;
        Ok(())
    }

    /// Reads one entry of the tensor index. `byte_start` is still relative to the data section.
    fn tensor_info(&mut self, name: &str) -> Result<GgufTensorInfo> {
        let n_dims = self.u32()?;
        if n_dims == 0 || n_dims > 4 {
            return Err(invalid(
                "gguf_tensor_dims",
                format!("tensor `{name}` invalid n_dims {n_dims}"),
            ));
        }
        let mut shape = (0..n_dims)
            .map(|_| usize::try_from(self.u64()?).map_err(|_| overflow("GGUF tensor dimension")))
            .collect::<Result<Vec<_>>>()?;
        shape.reverse();
        let ggml_type = GgmlType::from_u32(self.u32()?);
        let byte_start = self.u64()?;
        Ok(GgufTensorInfo {
            shard_idx: 0,
            ggml_type,
            nbytes: tensor_bytes(name, ggml_type, &shape)?,
            shape,
            byte_start,
        })
    }
}
