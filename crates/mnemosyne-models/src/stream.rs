//! Chunked reads of little-endian tensor payloads, shared by the checkpoint loaders.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use half::{bf16, f16};
use mnemosyne_core::{DType, MemoryCategory, MemoryLedger, MnemosyneError, Result, Shape, Tensor};

const CHUNK_BYTES: usize = 65_536;

/// Converts an I/O error on `path`.
pub(crate) fn io_error(action: &'static str, path: &Path, err: &std::io::Error) -> MnemosyneError {
    MnemosyneError::InvalidParameter {
        name: action,
        reason: format!("{action} {}: {err}", path.display()),
    }
}

/// Checks that `rows` lies inside a matrix with `total_rows` rows.
pub(crate) fn check_row_range(name: &str, rows: &Range<usize>, total_rows: usize) -> Result<()> {
    if rows.start <= rows.end && rows.end <= total_rows {
        return Ok(());
    }
    Err(MnemosyneError::InvalidParameter {
        name: "row_slice",
        reason: format!(
            "row slice [{}..{}) exceeds total_rows {total_rows} for `{name}`",
            rows.start, rows.end
        ),
    })
}

/// Fills `out` with the raw bytes at `offset`.
pub(crate) fn read_bytes(path: &Path, offset: u64, out: &mut [u8]) -> Result<()> {
    open_at(path, offset)?
        .read_exact(out)
        .map_err(|e| io_error("read_tensor", path, &e))
}

fn open_at(path: &Path, offset: u64) -> Result<File> {
    let mut file = File::open(path).map_err(|e| io_error("open_shard", path, &e))?;
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| io_error("seek_tensor", path, &e))?;
    Ok(file)
}

/// Floating-point element type of a payload on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FloatType {
    F32,
    F16,
    Bf16,
}

impl FloatType {
    /// Bytes per element.
    pub(crate) const fn byte_width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }

    /// The tensor type that stores these elements without conversion.
    pub(crate) const fn native_dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::F16 => DType::F16,
            Self::Bf16 => DType::BF16,
        }
    }

    /// Decodes `bytes` element by element and stores `convert(x)`.
    fn decode<T>(self, bytes: &[u8], out: &mut [T], convert: impl Fn(f32) -> T) {
        let elements = bytes.chunks_exact(self.byte_width());
        match self {
            Self::F32 => {
                for (x, b) in out.iter_mut().zip(elements) {
                    *x = convert(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                }
            }
            Self::F16 => {
                for (x, b) in out.iter_mut().zip(elements) {
                    *x = convert(f16::from_le_bytes([b[0], b[1]]).to_f32());
                }
            }
            Self::Bf16 => {
                for (x, b) in out.iter_mut().zip(elements) {
                    *x = convert(bf16::from_le_bytes([b[0], b[1]]).to_f32());
                }
            }
        }
    }
}

/// Floating-point elements that start at `offset` in the file `path`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FloatPayload<'a> {
    pub(crate) path: &'a Path,
    pub(crate) offset: u64,
    pub(crate) dtype: FloatType,
}

impl FloatPayload<'_> {
    /// Loads the payload as a tensor of type `dtype` (`F32`, `F16` or `BF16`).
    ///
    /// The file is read in small chunks, so the peak memory is the tensor itself.
    pub(crate) fn load(
        &self,
        dtype: DType,
        shape: Shape,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        if dtype == DType::F32 {
            Tensor::from_f32_writer(shape, category, ledger, |out| self.read_f32(out))
        } else {
            Tensor::from_u16_bits_writer(dtype, shape, category, ledger, |out| {
                self.read_half(dtype, out)
            })
        }
    }

    /// Passes `rows` rows of `cols` elements to `visit` as `f32`.
    pub(crate) fn for_each_row(
        &self,
        rows: usize,
        cols: usize,
        mut visit: impl FnMut(usize, &[f32]),
    ) -> Result<()> {
        let mut file = open_at(self.path, self.offset)?;
        let mut bytes = vec![0_u8; cols * self.dtype.byte_width()];
        let mut row = vec![0.0_f32; cols];
        for r in 0..rows {
            file.read_exact(&mut bytes)
                .map_err(|e| io_error("read_tensor", self.path, &e))?;
            self.dtype.decode(&bytes, &mut row, |x| x);
            visit(r, &row);
        }
        Ok(())
    }

    fn read_f32(&self, out: &mut [f32]) -> Result<()> {
        self.fill(out, |bytes, out| self.dtype.decode(bytes, out, |x| x))
    }

    fn read_half(&self, target: DType, out: &mut [u16]) -> Result<()> {
        if self.dtype.native_dtype() == target {
            return self.fill(out, |bytes, out| {
                for (x, b) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                    *x = u16::from_le_bytes([b[0], b[1]]);
                }
            });
        }
        let to_bits: fn(f32) -> u16 = match target {
            DType::F16 => |x| f16::from_f32(x).to_bits(),
            DType::BF16 => |x| bf16::from_f32(x).to_bits(),
            dtype => {
                return Err(MnemosyneError::UnsupportedDType {
                    dtype,
                    operation: "FloatPayload::read_half",
                });
            }
        };
        self.fill(out, |bytes, out| self.dtype.decode(bytes, out, to_bits))
    }

    /// Fills `out` chunk by chunk; `decode` converts the bytes of one chunk.
    fn fill<T>(&self, out: &mut [T], decode: impl Fn(&[u8], &mut [T])) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        let width = self.dtype.byte_width();
        let chunk_len = CHUNK_BYTES / width;
        let mut file = open_at(self.path, self.offset)?;
        let mut buffer = vec![0_u8; chunk_len.min(out.len()) * width];
        for chunk in out.chunks_mut(chunk_len) {
            let bytes = &mut buffer[..chunk.len() * width];
            file.read_exact(bytes)
                .map_err(|e| io_error("read_tensor", self.path, &e))?;
            decode(bytes, chunk);
        }
        Ok(())
    }
}
