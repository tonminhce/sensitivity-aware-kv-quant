//! Loads tensors of a [`GgufArchive`] without expanding low-precision or quantized data.

use std::ops::Range;
use std::sync::Arc;

use mnemosyne_core::{DType, MemoryCategory, MemoryLedger, MnemosyneError, Result, Shape, Tensor};
use mnemosyne_nn::WeightMatrix;
use mnemosyne_quant::{QuantFormat, QuantizedTensor};

use super::{GgmlType, GgufArchive, GgufTensorInfo};
use crate::stream::{FloatPayload, FloatType, check_row_range, read_bytes};

/// How the elements of a tensor are stored.
enum Encoding {
    Float(FloatType),
    Blocks(QuantFormat),
}

impl GgmlType {
    const fn encoding(self) -> Option<Encoding> {
        match self {
            Self::F32 => Some(Encoding::Float(FloatType::F32)),
            Self::F16 => Some(Encoding::Float(FloatType::F16)),
            Self::BF16 => Some(Encoding::Float(FloatType::Bf16)),
            Self::Q8_0 => Some(Encoding::Blocks(QuantFormat::Q8_0)),
            Self::Q4_0 => Some(Encoding::Blocks(QuantFormat::Q4_0)),
            Self::Q4_1 => Some(Encoding::Blocks(QuantFormat::Q4_1)),
            Self::Q6K => Some(Encoding::Blocks(QuantFormat::Q6K)),
            Self::Unsupported(_) => None,
        }
    }
}

impl GgufArchive {
    fn checked_info(&self, name: &str, expected_shape: &[usize]) -> Result<&GgufTensorInfo> {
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
        Ok(info)
    }

    /// Streams a 1D or small GGUF tensor (`norm`/`bias`) into an `F32` [`Tensor`].
    pub fn load_f32_tensor(
        &self,
        name: &str,
        expected_shape: &[usize],
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        let info = self.checked_info(name, expected_shape)?;
        let Some(Encoding::Float(dtype)) = info.ggml_type.encoding() else {
            return Err(MnemosyneError::InvalidParameter {
                name: "ggml_type",
                reason: format!(
                    "unsupported GGUF dtype {} for F32 scalar tensor `{name}`",
                    info.ggml_type.name()
                ),
            });
        };
        let payload = FloatPayload {
            path: &self.shard_paths[info.shard_idx],
            offset: info.byte_start,
            dtype,
        };
        payload.load(DType::F32, Shape::new(info.shape.clone()), category, ledger)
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
        self.load_weight_rows(name, [rows, cols], 0..rows, category, ledger)
    }

    /// Streams some `rows` of a 2D GGUF weight matrix with the full size `shape` natively,
    /// without dequantizing or loading the full matrix (used for the fused `attn_qkv` and
    /// `ffn_up` of `phi3`).
    pub fn load_weight_rows(
        &self,
        name: &str,
        shape: [usize; 2],
        rows: Range<usize>,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<WeightMatrix> {
        let info = self.checked_info(name, &shape)?;
        let [total_rows, cols] = shape;
        check_row_range(name, &rows, total_rows)?;
        let encoding =
            info.ggml_type
                .encoding()
                .ok_or_else(|| MnemosyneError::InvalidParameter {
                    name: "ggml_type",
                    reason: format!(
                        "tensor `{name}` uses unsupported GGUF quant type {}; supported: F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q6_K",
                        info.ggml_type.name()
                    ),
                })?;
        let path = &self.shard_paths[info.shard_idx];
        let row_bytes = info.nbytes.checked_div(total_rows).unwrap_or(0);
        let offset = info.byte_start + (rows.start * row_bytes) as u64;

        match encoding {
            Encoding::Float(dtype) => {
                let payload = FloatPayload {
                    path,
                    offset,
                    dtype,
                };
                let shape = Shape::from([rows.len(), cols]);
                let tensor = payload.load(dtype.native_dtype(), shape, category, ledger)?;
                Ok(WeightMatrix::Tensor(tensor))
            }
            Encoding::Blocks(format) => {
                let tensor = QuantizedTensor::from_blocks_writer(
                    rows.len(),
                    cols,
                    format,
                    category,
                    ledger,
                    |blocks, _| {
                        if blocks.len() != rows.len() * row_bytes {
                            return Err(MnemosyneError::IncompatibleShape {
                                from: vec![rows.len() * row_bytes],
                                to: vec![blocks.len()],
                                reason: format!(
                                    "GGUF `{name}` quantized block byte length mismatch"
                                ),
                            });
                        }
                        read_bytes(path, offset, blocks)
                    },
                )?;
                Ok(WeightMatrix::Quantized(tensor))
            }
        }
    }
}
