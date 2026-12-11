//! Native low-precision (`F16`, `BF16`) and GGML block-quantized (`Q8_0`, `Q4_0`)
//! weight storage and fused matvec/matmul kernels for Project Mnemosyne.

use std::fmt;
use std::sync::Arc;

use half::{bf16, f16};
use mnemosyne_core::{
    DType, Device, MemoryCategory, MemoryLedger, MemoryReservation, MnemosyneError, Result, Shape,
    Tensor,
};
use mnemosyne_cpu::{KernelTier, get_execution_config, with_execution_pool};
use rayon::prelude::*;

pub mod scalar;
#[cfg(target_arch = "aarch64")]
pub mod simd_arm;
#[cfg(target_arch = "x86_64")]
pub mod simd_x86;

use scalar::{
    Q4_0_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK_K, QK4_0, QK8_0, dequantize_row_q4_0,
    dequantize_row_q6_k, dequantize_row_q8_0, dot_bf16_f32, dot_f16_f32, dot_q4_0_f32,
    dot_q4_0_q8_0, dot_q6_k_f32, dot_q8_0_f32, dot_q8_0_q8_0, quantize_row_q4_0, quantize_row_q6_k,
    quantize_row_q8_0,
};

/// Supported block-quantized weight storage formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantFormat {
    /// GGML 8-bit symmetric block quantization (`32` elements, `34` bytes/block).
    Q8_0,
    /// GGML 4-bit symmetric zero-point-8 block quantization (`32` elements, `18` bytes/block).
    Q4_0,
    /// GGML 6-bit K-quant super-block quantization (`256` elements, `210` bytes/block).
    Q6K,
}

impl QuantFormat {
    /// Number of logical weights encoded per quantization block.
    pub const fn block_len(self) -> usize {
        match self {
            Self::Q8_0 => QK8_0,
            Self::Q4_0 => QK4_0,
            Self::Q6K => QK_K,
        }
    }

    /// Physical byte size of one quantization block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
            Self::Q4_0 => Q4_0_BLOCK_BYTES,
            Self::Q6K => Q6_K_BLOCK_BYTES,
        }
    }

    /// Canonical lowercase identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q6K => "q6_k",
        }
    }

    /// Row payload byte count for a row of `cols` weights (`cols % block_len() == 0`).
    pub fn row_bytes(self, cols: usize) -> Result<usize> {
        let blk = self.block_len();
        if cols % blk != 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "cols",
                reason: format!(
                    "quantized format {} requires columns divisible by {blk}, got {cols}",
                    self.as_str()
                ),
            });
        }
        (cols / blk)
            .checked_mul(self.block_bytes())
            .ok_or(MnemosyneError::SizeOverflow {
                context: "QuantFormat::row_bytes",
            })
    }
}

impl fmt::Display for QuantFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Owned, RAII-accounted packed block storage for quantized 2D weight matrices.
#[derive(Debug)]
pub struct QuantizedStorage {
    format: QuantFormat,
    data: Vec<u8>,
    reservation: MemoryReservation,
}

/// Shareable 2D quantized weight tensor `[rows, cols]` (`[out_features, in_features]`).
///
/// Cloning shares the backing `Arc<QuantizedStorage>` without copying data or
/// duplicating `MemoryLedger` accounting (important for tied embeddings).
#[derive(Debug, Clone)]
pub struct QuantizedTensor {
    storage: Arc<QuantizedStorage>,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

impl QuantizedTensor {
    /// Allocates quantized storage directly inside `ledger` and populates it via `fill`.
    pub fn from_blocks_writer<F>(
        rows: usize,
        cols: usize,
        format: QuantFormat,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
        fill: F,
    ) -> Result<Self>
    where
        F: FnOnce(&mut [u8], usize) -> Result<()>,
    {
        let row_bytes = format.row_bytes(cols)?;
        let total_bytes = rows
            .checked_mul(row_bytes)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "QuantizedTensor total_bytes",
            })?;
        let mut reservation = ledger.try_reserve(category, total_bytes)?;
        let mut data = Vec::new();
        if data.try_reserve_exact(total_bytes).is_err() {
            return Err(MnemosyneError::AllocationFailed {
                requested_bytes: total_bytes,
                context: "QuantizedTensor::from_blocks_writer",
            });
        }
        data.resize(total_bytes, 0_u8);
        let actual_bytes = data.capacity();
        if actual_bytes > reservation.reserved_bytes() {
            reservation.try_grow(actual_bytes - reservation.reserved_bytes())?;
        }
        fill(&mut data, row_bytes)?;
        Ok(Self {
            storage: Arc::new(QuantizedStorage {
                format,
                data,
                reservation,
            }),
            rows,
            cols,
            row_bytes,
        })
    }

    /// Creates a [`QuantizedTensor`] from pre-packed GGML block bytes (e.g., streamed from GGUF).
    pub fn from_raw_blocks(
        data: Vec<u8>,
        rows: usize,
        cols: usize,
        format: QuantFormat,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let row_bytes = format.row_bytes(cols)?;
        let expected = rows
            .checked_mul(row_bytes)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "QuantizedTensor expected bytes",
            })?;
        if data.len() != expected {
            return Err(MnemosyneError::IncompatibleShape {
                from: vec![data.len()],
                to: vec![rows, cols],
                reason: format!(
                    "{} buffer length {} != expected {} bytes",
                    format.as_str(),
                    data.len(),
                    expected
                ),
            });
        }
        let reservation = ledger.try_reserve(category, data.capacity())?;
        Ok(Self {
            storage: Arc::new(QuantizedStorage {
                format,
                data,
                reservation,
            }),
            rows,
            cols,
            row_bytes,
        })
    }

    /// Quantizes an `f32` row-major `[rows, cols]` slice into a `QuantizedTensor`.
    pub fn quantize_from_f32(
        src: &[f32],
        rows: usize,
        cols: usize,
        format: QuantFormat,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let expected_elems = rows.checked_mul(cols).ok_or(MnemosyneError::SizeOverflow {
            context: "QuantizedTensor::quantize_from_f32",
        })?;
        if src.len() != expected_elems {
            return Err(MnemosyneError::IncompatibleShape {
                from: vec![src.len()],
                to: vec![rows, cols],
                reason: "source float buffer length mismatch".to_string(),
            });
        }
        Self::from_blocks_writer(rows, cols, format, category, ledger, |dst, rb| {
            for r in 0..rows {
                let src_row = &src[r * cols..(r + 1) * cols];
                let dst_row = &mut dst[r * rb..(r + 1) * rb];
                quantize_row_dispatch(format, src_row, dst_row);
            }
            Ok(())
        })
    }

    /// Quantization format.
    pub fn format(&self) -> QuantFormat {
        self.storage.format
    }

    /// Number of matrix rows (`out_features` or `vocab_size`).
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of matrix columns (`in_features` or `hidden_size`).
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Bytes per encoded row.
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Total physical payload bytes.
    pub fn allocated_bytes(&self) -> usize {
        self.storage.reservation.reserved_bytes()
    }

    /// Byte count of an equivalent `F32` matrix.
    pub fn equivalent_f32_bytes(&self) -> usize {
        self.rows.saturating_mul(self.cols).saturating_mul(4)
    }

    /// Opaque allocation identifier derived from `Arc<QuantizedStorage>` pointer.
    pub fn storage_id(&self) -> usize {
        Arc::as_ptr(&self.storage) as usize
    }

    /// Returns `true` when `other` shares the exact same `Arc<QuantizedStorage>`.
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.storage, &other.storage)
    }

    /// Returns the `Arc` strong reference count for the backing quantized storage.
    pub fn storage_ref_count(&self) -> usize {
        Arc::strong_count(&self.storage)
    }

    /// Borrows the raw packed block bytes.
    pub fn raw_blocks(&self) -> &[u8] {
        &self.storage.data
    }

    /// Borrows row `r` packed blocks.
    pub fn row_slice(&self, row: usize) -> Result<&[u8]> {
        if row >= self.rows {
            return Err(MnemosyneError::StorageOutOfBounds {
                required_elements: row + 1,
                storage_elements: self.rows,
            });
        }
        Ok(&self.storage.data[row * self.row_bytes..(row + 1) * self.row_bytes])
    }

    /// Dequantizes a single row into `dst` (temporary activation / embedding slice only).
    pub fn dequantize_row(&self, row: usize, dst: &mut [f32]) -> Result<()> {
        if dst.len() != self.cols {
            return Err(MnemosyneError::IncompatibleShape {
                from: vec![dst.len()],
                to: vec![self.cols],
                reason: "dequantize_row destination length mismatch".to_string(),
            });
        }
        let src_row = self.row_slice(row)?;
        match self.format() {
            QuantFormat::Q8_0 => dequantize_row_q8_0(src_row, dst),
            QuantFormat::Q4_0 => dequantize_row_q4_0(src_row, dst),
            QuantFormat::Q6K => dequantize_row_q6_k(src_row, dst),
        }
        Ok(())
    }
}

/// Quantizes a single `F32` slice (`cols % block_len() == 0`) into `dst` in `format`.
pub fn quantize_row_dispatch(format: QuantFormat, src: &[f32], dst: &mut [u8]) {
    match format {
        QuantFormat::Q8_0 => quantize_row_q8_0(src, dst),
        QuantFormat::Q4_0 => quantize_row_q4_0(src, dst),
        QuantFormat::Q6K => quantize_row_q6_k(src, dst),
    }
}

/// Dispatched `dot(bf16, f32)` using `get_execution_config()`.
pub fn dispatched_dot_bf16_f32(w_bits: &[u16], x: &[f32], tier: KernelTier) -> f32 {
    match tier {
        KernelTier::ScalarReference | KernelTier::BlockedSafe => dot_bf16_f32(w_bits, x),
        KernelTier::Avx2Fma => {
            #[cfg(target_arch = "x86_64")]
            if let Some(v) = simd_x86::try_dot_bf16_f32(w_bits, x) {
                return v;
            }
            dot_bf16_f32(w_bits, x)
        }
        KernelTier::ArmNeon => {
            #[cfg(target_arch = "aarch64")]
            if let Some(v) = simd_arm::try_dot_bf16_f32(w_bits, x) {
                return v;
            }
            dot_bf16_f32(w_bits, x)
        }
    }
}

/// Dispatched `dot(f16, f32)` using `get_execution_config()`.
pub fn dispatched_dot_f16_f32(w_bits: &[u16], x: &[f32], tier: KernelTier) -> f32 {
    match tier {
        KernelTier::ScalarReference | KernelTier::BlockedSafe => dot_f16_f32(w_bits, x),
        KernelTier::Avx2Fma => {
            #[cfg(target_arch = "x86_64")]
            if let Some(v) = simd_x86::try_dot_f16_f32(w_bits, x) {
                return v;
            }
            dot_f16_f32(w_bits, x)
        }
        KernelTier::ArmNeon => {
            #[cfg(target_arch = "aarch64")]
            if let Some(v) = simd_arm::try_dot_f16_f32(w_bits, x) {
                return v;
            }
            dot_f16_f32(w_bits, x)
        }
    }
}

fn dispatched_dot_quant_f32(format: QuantFormat, w_blk: &[u8], x: &[f32], tier: KernelTier) -> f32 {
    match (format, tier) {
        (QuantFormat::Q6K, _) => dot_q6_k_f32(w_blk, x),
        (QuantFormat::Q8_0, KernelTier::ScalarReference | KernelTier::BlockedSafe) => {
            dot_q8_0_f32(w_blk, x)
        }
        (QuantFormat::Q4_0, KernelTier::ScalarReference | KernelTier::BlockedSafe) => {
            dot_q4_0_f32(w_blk, x)
        }
        (QuantFormat::Q8_0, KernelTier::Avx2Fma) => {
            #[cfg(target_arch = "x86_64")]
            if let Some(v) = simd_x86::try_dot_q8_0_f32(w_blk, x) {
                return v;
            }
            dot_q8_0_f32(w_blk, x)
        }
        (QuantFormat::Q4_0, KernelTier::Avx2Fma) => {
            #[cfg(target_arch = "x86_64")]
            if let Some(v) = simd_x86::try_dot_q4_0_f32(w_blk, x) {
                return v;
            }
            dot_q4_0_f32(w_blk, x)
        }
        (QuantFormat::Q8_0, KernelTier::ArmNeon) => {
            #[cfg(target_arch = "aarch64")]
            if let Some(v) = simd_arm::try_dot_q8_0_f32(w_blk, x) {
                return v;
            }
            dot_q8_0_f32(w_blk, x)
        }
        (QuantFormat::Q4_0, KernelTier::ArmNeon) => {
            #[cfg(target_arch = "aarch64")]
            if let Some(v) = simd_arm::try_dot_q4_0_f32(w_blk, x) {
                return v;
            }
            dot_q4_0_f32(w_blk, x)
        }
    }
}

fn dispatched_dot_quant_q8(
    format: QuantFormat,
    w_blk: &[u8],
    x_blk: &[u8],
    tier: KernelTier,
) -> f32 {
    match (format, tier) {
        (QuantFormat::Q6K, _) => unreachable!("Q6K dispatches directly via dot_q6_k_f32"),
        (QuantFormat::Q8_0, KernelTier::ScalarReference | KernelTier::BlockedSafe) => {
            dot_q8_0_q8_0(w_blk, x_blk)
        }
        (QuantFormat::Q4_0, KernelTier::ScalarReference | KernelTier::BlockedSafe) => {
            dot_q4_0_q8_0(w_blk, x_blk)
        }
        (QuantFormat::Q8_0, KernelTier::Avx2Fma) => {
            #[cfg(target_arch = "x86_64")]
            if let Some(v) = simd_x86::try_dot_q8_0_q8_0(w_blk, x_blk) {
                return v;
            }
            dot_q8_0_q8_0(w_blk, x_blk)
        }
        (QuantFormat::Q4_0, KernelTier::Avx2Fma) => {
            #[cfg(target_arch = "x86_64")]
            if let Some(v) = simd_x86::try_dot_q4_0_q8_0(w_blk, x_blk) {
                return v;
            }
            dot_q4_0_q8_0(w_blk, x_blk)
        }
        (QuantFormat::Q8_0, KernelTier::ArmNeon) => {
            #[cfg(target_arch = "aarch64")]
            if let Some(v) = simd_arm::try_dot_q8_0_q8_0(w_blk, x_blk) {
                return v;
            }
            dot_q8_0_q8_0(w_blk, x_blk)
        }
        (QuantFormat::Q4_0, KernelTier::ArmNeon) => {
            #[cfg(target_arch = "aarch64")]
            if let Some(v) = simd_arm::try_dot_q4_0_q8_0(w_blk, x_blk) {
                return v;
            }
            dot_q4_0_q8_0(w_blk, x_blk)
        }
    }
}

fn validate_linear_shapes(
    input: &Tensor,
    rows: usize,
    cols: usize,
    bias: Option<&Tensor>,
) -> Result<(Shape, usize, usize)> {
    if input.device() != Device::Cpu {
        return Err(MnemosyneError::UnsupportedDevice {
            device: input.device(),
            reason: "mnemosyne_quant requires Device::Cpu activations",
        });
    }
    if input.dtype() != DType::F32 {
        return Err(MnemosyneError::UnsupportedDType {
            dtype: input.dtype(),
            operation: "linear_quant_input",
        });
    }
    if input.rank() < 1 {
        return Err(MnemosyneError::IncompatibleShape {
            from: input.shape().dims().to_vec(),
            to: vec![1],
            reason: "linear input requires rank >= 1".to_string(),
        });
    }
    let in_dims = input.shape().dims();
    let k = *in_dims.last().unwrap_or(&0);
    if k != cols {
        return Err(MnemosyneError::IncompatibleShape {
            from: in_dims.to_vec(),
            to: vec![rows, cols],
            reason: format!("input feature dim {k} != weight in_features {cols}"),
        });
    }
    if let Some(b) = bias {
        if b.device() != Device::Cpu || b.dtype() != DType::F32 {
            return Err(MnemosyneError::UnsupportedDType {
                dtype: b.dtype(),
                operation: "linear_bias",
            });
        }
        if b.rank() != 1 || b.shape().dims()[0] != rows {
            return Err(MnemosyneError::IncompatibleShape {
                from: b.shape().dims().to_vec(),
                to: vec![rows],
                reason: "bias must be 1D [out_features]".to_string(),
            });
        }
    }
    let mut out_dims = in_dims[..in_dims.len() - 1].to_vec();
    out_dims.push(rows);
    let m_rows: usize = in_dims[..in_dims.len() - 1].iter().product();
    Ok((
        Shape::new(out_dims),
        m_rows.max(usize::from(in_dims.len() == 1 && !in_dims.is_empty())),
        rows,
    ))
}

/// Fused low-precision linear projection (`F16` or `BF16` weights `[out_features, in_features]`
/// without expanding weights to `F32` in RAM).
#[allow(clippy::too_many_lines)]
pub fn linear_low_precision(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    if weight.device() != Device::Cpu {
        return Err(MnemosyneError::UnsupportedDevice {
            device: weight.device(),
            reason: "linear_low_precision requires Device::Cpu weight",
        });
    }
    if weight.rank() != 2 {
        return Err(MnemosyneError::ShapeRankMismatch {
            expected: 2,
            actual: weight.rank(),
        });
    }
    let w_dtype = weight.dtype();
    if !matches!(w_dtype, DType::F16 | DType::BF16) {
        return Err(MnemosyneError::UnsupportedDType {
            dtype: w_dtype,
            operation: "linear_low_precision",
        });
    }
    let w_dims = weight.shape().dims();
    let out_features = w_dims[0];
    let in_features = w_dims[1];
    let (out_shape, _, _) = validate_linear_shapes(input, out_features, in_features, bias)?;

    let w_contig = weight.contiguous()?;
    let w_bits = w_contig.as_contiguous_u16_bits_slice()?;
    let in_contig = input.contiguous()?;
    let x_data = in_contig.as_contiguous_f32_slice()?;
    let bias_contig = bias.map(Tensor::contiguous).transpose()?;
    let bias_slice = bias_contig
        .as_ref()
        .map(Tensor::as_contiguous_f32_slice)
        .transpose()?;

    let cfg = get_execution_config();
    let tier = mnemosyne_cpu::dispatch::resolve_tier(cfg);
    let total_out_elems = out_shape.checked_num_elements()?;
    let m_rows = if total_out_elems == 0 || out_features == 0 {
        0
    } else {
        total_out_elems / out_features
    };

    Tensor::from_f32_writer(out_shape, category, ledger, |out| {
        if out.is_empty() {
            return Ok(());
        }
        let work_items = m_rows.saturating_mul(out_features);
        let mut run = |parallel: bool| {
            if m_rows == 1 && parallel && work_items >= 512 {
                let x_vec = &x_data[..in_features];
                out.par_chunks_mut(32)
                    .enumerate()
                    .for_each(|(blk_i, chunk)| {
                        let base = blk_i * 32;
                        for (j, slot) in chunk.iter_mut().enumerate() {
                            let o = base + j;
                            let row_bits = &w_bits[o * in_features..(o + 1) * in_features];
                            let acc = match w_dtype {
                                DType::F16 => dispatched_dot_f16_f32(row_bits, x_vec, tier),
                                DType::BF16 => dispatched_dot_bf16_f32(row_bits, x_vec, tier),
                                _ => unreachable!(),
                            };
                            let b = bias_slice.map_or(0.0_f32, |bs| bs[o]);
                            *slot = acc + b;
                        }
                    });
            } else if parallel && work_items >= 1024 {
                out.par_chunks_mut(out_features)
                    .enumerate()
                    .for_each(|(m, out_row)| {
                        let x_vec = &x_data[m * in_features..(m + 1) * in_features];
                        for o in 0..out_features {
                            let row_bits = &w_bits[o * in_features..(o + 1) * in_features];
                            let acc = match w_dtype {
                                DType::F16 => dispatched_dot_f16_f32(row_bits, x_vec, tier),
                                DType::BF16 => dispatched_dot_bf16_f32(row_bits, x_vec, tier),
                                _ => unreachable!(),
                            };
                            let b = bias_slice.map_or(0.0_f32, |bs| bs[o]);
                            out_row[o] = acc + b;
                        }
                    });
            } else {
                for (m, out_row) in out.chunks_exact_mut(out_features).enumerate() {
                    let x_vec = &x_data[m * in_features..(m + 1) * in_features];
                    for o in 0..out_features {
                        let row_bits = &w_bits[o * in_features..(o + 1) * in_features];
                        let acc = match w_dtype {
                            DType::F16 => dispatched_dot_f16_f32(row_bits, x_vec, tier),
                            DType::BF16 => dispatched_dot_bf16_f32(row_bits, x_vec, tier),
                            _ => unreachable!(),
                        };
                        let b = bias_slice.map_or(0.0_f32, |bs| bs[o]);
                        out_row[o] = acc + b;
                    }
                }
            }
        };
        if work_items >= 512 {
            with_execution_pool(cfg, run);
        } else {
            run(false);
        }
        Ok(())
    })
}

/// Fused quantized linear projection (`Q8_0` or `Q4_0` weights `[out_features, in_features]`)
/// using on-the-fly `Q8_0` activation quantization for SIMD integer dot products when
/// dispatching to SIMD tiers, or direct scalar quantized dot for `ScalarReference`.
#[allow(clippy::too_many_lines)]
pub fn linear_quantized(
    input: &Tensor,
    weight: &QuantizedTensor,
    bias: Option<&Tensor>,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let out_features = weight.rows();
    let in_features = weight.cols();
    let (out_shape, _, _) = validate_linear_shapes(input, out_features, in_features, bias)?;

    let in_contig = input.contiguous()?;
    let x_data = in_contig.as_contiguous_f32_slice()?;
    let bias_contig = bias.map(Tensor::contiguous).transpose()?;
    let bias_slice = bias_contig
        .as_ref()
        .map(Tensor::as_contiguous_f32_slice)
        .transpose()?;

    let cfg = get_execution_config();
    let tier = mnemosyne_cpu::dispatch::resolve_tier(cfg);
    let total_out_elems = out_shape.checked_num_elements()?;
    let m_rows = if total_out_elems == 0 || out_features == 0 {
        0
    } else {
        total_out_elems / out_features
    };
    let fmt = weight.format();
    let raw_w = weight.raw_blocks();
    let rb = weight.row_bytes();

    // Pre-quantize input rows to Q8_0 once per token when running on SIMD tiers
    // (or blocked tier) with integer dot paths; Q6_K and ScalarReference use FP32 activations directly.
    let use_q8_act =
        !matches!(tier, KernelTier::ScalarReference) && in_features > 0 && fmt != QuantFormat::Q6K;
    let x_q8_row_bytes = if use_q8_act {
        QuantFormat::Q8_0.row_bytes(in_features)?
    } else {
        0
    };
    let mut x_q8_buf = if use_q8_act && m_rows > 0 {
        vec![0_u8; m_rows * x_q8_row_bytes]
    } else {
        Vec::new()
    };
    if use_q8_act {
        for m in 0..m_rows {
            let x_row = &x_data[m * in_features..(m + 1) * in_features];
            let q_row = &mut x_q8_buf[m * x_q8_row_bytes..(m + 1) * x_q8_row_bytes];
            quantize_row_q8_0(x_row, q_row);
        }
    }

    Tensor::from_f32_writer(out_shape, category, ledger, |out| {
        if out.is_empty() {
            return Ok(());
        }
        let work_items = m_rows.saturating_mul(out_features);
        let mut run = |parallel: bool| {
            if m_rows == 1 && parallel && work_items >= 512 {
                let x_vec = &x_data[..in_features];
                let x_q8 = &x_q8_buf;
                out.par_chunks_mut(32)
                    .enumerate()
                    .for_each(|(blk_i, chunk)| {
                        let base = blk_i * 32;
                        for (j, slot) in chunk.iter_mut().enumerate() {
                            let o = base + j;
                            let w_row = &raw_w[o * rb..(o + 1) * rb];
                            let acc = if use_q8_act {
                                dispatched_dot_quant_q8(fmt, w_row, x_q8, tier)
                            } else {
                                dispatched_dot_quant_f32(fmt, w_row, x_vec, tier)
                            };
                            let b = bias_slice.map_or(0.0_f32, |bs| bs[o]);
                            *slot = acc + b;
                        }
                    });
            } else if parallel && work_items >= 1024 {
                out.par_chunks_mut(out_features)
                    .enumerate()
                    .for_each(|(m, out_row)| {
                        let x_vec = &x_data[m * in_features..(m + 1) * in_features];
                        let x_q8 = if use_q8_act {
                            &x_q8_buf[m * x_q8_row_bytes..(m + 1) * x_q8_row_bytes]
                        } else {
                            &[]
                        };
                        for o in 0..out_features {
                            let w_row = &raw_w[o * rb..(o + 1) * rb];
                            let acc = if use_q8_act {
                                dispatched_dot_quant_q8(fmt, w_row, x_q8, tier)
                            } else {
                                dispatched_dot_quant_f32(fmt, w_row, x_vec, tier)
                            };
                            let b = bias_slice.map_or(0.0_f32, |bs| bs[o]);
                            out_row[o] = acc + b;
                        }
                    });
            } else {
                for (m, out_row) in out.chunks_exact_mut(out_features).enumerate() {
                    let x_vec = &x_data[m * in_features..(m + 1) * in_features];
                    let x_q8 = if use_q8_act {
                        &x_q8_buf[m * x_q8_row_bytes..(m + 1) * x_q8_row_bytes]
                    } else {
                        &[]
                    };
                    for o in 0..out_features {
                        let w_row = &raw_w[o * rb..(o + 1) * rb];
                        let acc = if use_q8_act {
                            dispatched_dot_quant_q8(fmt, w_row, x_q8, tier)
                        } else {
                            dispatched_dot_quant_f32(fmt, w_row, x_vec, tier)
                        };
                        let b = bias_slice.map_or(0.0_f32, |bs| bs[o]);
                        out_row[o] = acc + b;
                    }
                }
            }
        };
        if work_items >= 512 {
            with_execution_pool(cfg, run);
        } else {
            run(false);
        }
        Ok(())
    })
}

/// Embedding row lookup returning an `F32` `[..., hidden_size]` activation tensor
/// from native `F16`/`BF16` embedding weights without expanding the entire vocabulary table.
pub fn embedding_lookup_low_precision(
    weight: &Tensor,
    indices: &Tensor,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    if weight.device() != Device::Cpu || indices.device() != Device::Cpu {
        return Err(MnemosyneError::UnsupportedDevice {
            device: Device::Cpu,
            reason: "embedding_lookup_low_precision requires Device::Cpu",
        });
    }
    if weight.rank() != 2 {
        return Err(MnemosyneError::ShapeRankMismatch {
            expected: 2,
            actual: weight.rank(),
        });
    }
    let w_dtype = weight.dtype();
    if !matches!(w_dtype, DType::F16 | DType::BF16) {
        return Err(MnemosyneError::UnsupportedDType {
            dtype: w_dtype,
            operation: "embedding_lookup_low_precision",
        });
    }
    if indices.dtype() != DType::I32 {
        return Err(MnemosyneError::UnsupportedDType {
            dtype: indices.dtype(),
            operation: "embedding_lookup_indices",
        });
    }
    let vocab_size = weight.shape().dims()[0];
    let hidden_size = weight.shape().dims()[1];
    let w_contig = weight.contiguous()?;
    let w_bits = w_contig.as_contiguous_u16_bits_slice()?;
    let idx_contig = indices.contiguous()?;
    let idx_slice = idx_contig.as_contiguous_i32_slice()?;

    let mut out_dims = indices.shape().dims().to_vec();
    out_dims.push(hidden_size);
    let out_shape = Shape::new(out_dims);

    Tensor::from_f32_writer(out_shape, category, ledger, |out| {
        if out.is_empty() || hidden_size == 0 {
            return Ok(());
        }
        for (pos, &tok) in idx_slice.iter().enumerate() {
            let row_idx = usize::try_from(tok).map_err(|_| MnemosyneError::InvalidParameter {
                name: "token_id",
                reason: format!("negative token ID {tok}"),
            })?;
            if row_idx >= vocab_size {
                return Err(MnemosyneError::InvalidParameter {
                    name: "token_id",
                    reason: format!("token ID {row_idx} out of bounds for vocab_size {vocab_size}"),
                });
            }
            let src_row = &w_bits[row_idx * hidden_size..(row_idx + 1) * hidden_size];
            let dst_row = &mut out[pos * hidden_size..(pos + 1) * hidden_size];
            match w_dtype {
                DType::F16 => {
                    for (d, &b) in dst_row.iter_mut().zip(src_row) {
                        *d = f16::from_bits(b).to_f32();
                    }
                }
                DType::BF16 => {
                    for (d, &b) in dst_row.iter_mut().zip(src_row) {
                        *d = bf16::from_bits(b).to_f32();
                    }
                }
                _ => unreachable!(),
            }
        }
        Ok(())
    })
}

/// Embedding row lookup returning an `F32` `[..., hidden_size]` activation tensor
/// from a `QuantizedTensor` (`Q8_0`/`Q4_0`) weight table, dequantizing only indexed rows.
pub fn embedding_lookup_quantized(
    weight: &QuantizedTensor,
    indices: &Tensor,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    if indices.device() != Device::Cpu {
        return Err(MnemosyneError::UnsupportedDevice {
            device: indices.device(),
            reason: "embedding_lookup_quantized requires Device::Cpu indices",
        });
    }
    if indices.dtype() != DType::I32 {
        return Err(MnemosyneError::UnsupportedDType {
            dtype: indices.dtype(),
            operation: "embedding_lookup_indices",
        });
    }
    let vocab_size = weight.rows();
    let hidden_size = weight.cols();
    let idx_contig = indices.contiguous()?;
    let idx_slice = idx_contig.as_contiguous_i32_slice()?;

    let mut out_dims = indices.shape().dims().to_vec();
    out_dims.push(hidden_size);
    let out_shape = Shape::new(out_dims);

    Tensor::from_f32_writer(out_shape, category, ledger, |out| {
        if out.is_empty() || hidden_size == 0 {
            return Ok(());
        }
        for (pos, &tok) in idx_slice.iter().enumerate() {
            let row_idx = usize::try_from(tok).map_err(|_| MnemosyneError::InvalidParameter {
                name: "token_id",
                reason: format!("negative token ID {tok}"),
            })?;
            if row_idx >= vocab_size {
                return Err(MnemosyneError::InvalidParameter {
                    name: "token_id",
                    reason: format!("token ID {row_idx} out of bounds for vocab_size {vocab_size}"),
                });
            }
            let dst_row = &mut out[pos * hidden_size..(pos + 1) * hidden_size];
            weight.dequantize_row(row_idx, dst_row)?;
        }
        Ok(())
    })
}
