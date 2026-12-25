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
    Q4_0_BLOCK_BYTES, Q4_1_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK_K, QK4_0, QK4_1,
    QK8_0, dequantize_row_q4_0, dequantize_row_q4_1, dequantize_row_q6_k, dequantize_row_q8_0,
    dot_bf16_f32, dot_f16_f32, dot_q4_0_f32, dot_q4_0_q8_act, dot_q4_1_f32, dot_q4_1_q8_act,
    dot_q6_k_f32, dot_q6_k_q8_act, dot_q8_0_f32, dot_q8_0_q8_act, quantize_row_q4_0,
    quantize_row_q4_1, quantize_row_q6_k, quantize_row_q8_0,
};
pub use scalar::{Q8ActBlock, quantize_row_q8_act};

/// Quantizes activations with AVX2 or NEON when available, bit-identical to
/// [`quantize_row_q8_act`].
#[inline]
pub fn dispatched_quantize_q8_act(src: &[f32], dst: &mut [Q8ActBlock]) {
    #[cfg(target_arch = "x86_64")]
    if simd_x86::try_quantize_row_q8_act(src, dst) {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    simd_arm::quantize_row_q8_act(src, dst);
    #[cfg(not(target_arch = "aarch64"))]
    quantize_row_q8_act(src, dst);
}

/// Dispatches single-row integer quantized dot against [`Q8ActBlock`].
pub fn dispatched_dot_q8_act_pub(
    format: QuantFormat,
    w_blk: &[u8],
    x_blk: &[Q8ActBlock],
    tier: KernelTier,
) -> f32 {
    dispatched_dot_q8_act(format, w_blk, x_blk, tier)
}

/// Supported block-quantized weight storage formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantFormat {
    /// GGML 8-bit symmetric block quantization (`32` elements, `34` bytes/block).
    Q8_0,
    /// GGML 4-bit symmetric zero-point-8 block quantization (`32` elements, `18` bytes/block).
    Q4_0,
    /// GGML 4-bit asymmetric affine block quantization (`32` elements, `20` bytes/block).
    Q4_1,
    /// GGML 6-bit K-quant super-block quantization (`256` elements, `210` bytes/block).
    Q6K,
}

impl QuantFormat {
    /// Number of logical weights encoded per quantization block.
    pub const fn block_len(self) -> usize {
        match self {
            Self::Q8_0 => QK8_0,
            Self::Q4_0 => QK4_0,
            Self::Q4_1 => QK4_1,
            Self::Q6K => QK_K,
        }
    }

    /// Physical byte size of one quantization block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
            Self::Q4_0 => Q4_0_BLOCK_BYTES,
            Self::Q4_1 => Q4_1_BLOCK_BYTES,
            Self::Q6K => Q6_K_BLOCK_BYTES,
        }
    }

    /// Canonical lowercase identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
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
            QuantFormat::Q4_1 => dequantize_row_q4_1(src_row, dst),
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
        QuantFormat::Q4_1 => quantize_row_q4_1(src, dst),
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
        (QuantFormat::Q4_1, _) => dot_q4_1_f32(w_blk, x),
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

fn dispatched_dot_q8_act(
    format: QuantFormat,
    w_blk: &[u8],
    x_blk: &[Q8ActBlock],
    tier: KernelTier,
) -> f32 {
    match (format, tier) {
        (QuantFormat::Q8_0, KernelTier::ScalarReference | KernelTier::BlockedSafe) => {
            dot_q8_0_q8_act(w_blk, x_blk)
        }
        (QuantFormat::Q4_0, KernelTier::ScalarReference | KernelTier::BlockedSafe) => {
            dot_q4_0_q8_act(w_blk, x_blk)
        }
        (QuantFormat::Q4_1, _) => dot_q4_1_q8_act(w_blk, x_blk),
        (QuantFormat::Q6K, KernelTier::ScalarReference | KernelTier::BlockedSafe) => {
            dot_q6_k_q8_act(w_blk, x_blk)
        }
        (QuantFormat::Q8_0, KernelTier::Avx2Fma) => {
            #[cfg(target_arch = "x86_64")]
            if let Some(v) = simd_x86::try_dot_q8_0_q8_act(w_blk, x_blk) {
                return v;
            }
            dot_q8_0_q8_act(w_blk, x_blk)
        }
        (QuantFormat::Q4_0, KernelTier::Avx2Fma) => {
            #[cfg(target_arch = "x86_64")]
            if let Some(v) = simd_x86::try_dot_q4_0_q8_act(w_blk, x_blk) {
                return v;
            }
            dot_q4_0_q8_act(w_blk, x_blk)
        }
        (QuantFormat::Q6K, KernelTier::Avx2Fma) => {
            #[cfg(target_arch = "x86_64")]
            if let Some(v) = simd_x86::try_dot_q6_k_q8_act(w_blk, x_blk) {
                return v;
            }
            dot_q6_k_q8_act(w_blk, x_blk)
        }
        (QuantFormat::Q8_0, KernelTier::ArmNeon) => {
            #[cfg(target_arch = "aarch64")]
            if let Some(v) = simd_arm::try_dot_q8_0_q8_act(w_blk, x_blk) {
                return v;
            }
            dot_q8_0_q8_act(w_blk, x_blk)
        }
        (QuantFormat::Q4_0, KernelTier::ArmNeon) => {
            #[cfg(target_arch = "aarch64")]
            if let Some(v) = simd_arm::try_dot_q4_0_q8_act(w_blk, x_blk) {
                return v;
            }
            dot_q4_0_q8_act(w_blk, x_blk)
        }
        (QuantFormat::Q6K, KernelTier::ArmNeon) => {
            #[cfg(target_arch = "aarch64")]
            if let Some(v) = simd_arm::try_dot_q6_k_q8_act(w_blk, x_blk) {
                return v;
            }
            dot_q6_k_q8_act(w_blk, x_blk)
        }
    }
}

fn dispatched_dot_q8_act_slab(
    format: QuantFormat,
    raw_slab: &[u8],
    row_bytes: usize,
    slab_rows: usize,
    x_blk: &[Q8ActBlock],
    tier: KernelTier,
    out_slab: &mut [f32],
) {
    let mut r = 0_usize;
    if matches!(tier, KernelTier::Avx2Fma) {
        #[cfg(target_arch = "x86_64")]
        match format {
            QuantFormat::Q4_0 => {
                while r + 4 <= slab_rows {
                    let rows = [
                        &raw_slab[r * row_bytes..(r + 1) * row_bytes],
                        &raw_slab[(r + 1) * row_bytes..(r + 2) * row_bytes],
                        &raw_slab[(r + 2) * row_bytes..(r + 3) * row_bytes],
                        &raw_slab[(r + 3) * row_bytes..(r + 4) * row_bytes],
                    ];
                    if let Some(vals) = simd_x86::try_dot_q4_0_q8_act_4rows(rows, x_blk) {
                        out_slab[r..r + 4].copy_from_slice(&vals);
                        r += 4;
                        continue;
                    }
                    break;
                }
            }
            QuantFormat::Q8_0 => {
                while r + 4 <= slab_rows {
                    let rows = [
                        &raw_slab[r * row_bytes..(r + 1) * row_bytes],
                        &raw_slab[(r + 1) * row_bytes..(r + 2) * row_bytes],
                        &raw_slab[(r + 2) * row_bytes..(r + 3) * row_bytes],
                        &raw_slab[(r + 3) * row_bytes..(r + 4) * row_bytes],
                    ];
                    if let Some(vals) = simd_x86::try_dot_q8_0_q8_act_4rows(rows, x_blk) {
                        out_slab[r..r + 4].copy_from_slice(&vals);
                        r += 4;
                        continue;
                    }
                    break;
                }
            }
            QuantFormat::Q4_1 => {}
            QuantFormat::Q6K => {
                while r + 2 <= slab_rows {
                    let rows = [
                        &raw_slab[r * row_bytes..(r + 1) * row_bytes],
                        &raw_slab[(r + 1) * row_bytes..(r + 2) * row_bytes],
                    ];
                    if let Some(vals) = simd_x86::try_dot_q6_k_q8_act_2rows(rows, x_blk) {
                        out_slab[r..r + 2].copy_from_slice(&vals);
                        r += 2;
                        continue;
                    }
                    break;
                }
            }
        }
    }
    while r < slab_rows {
        let w_row = &raw_slab[r * row_bytes..(r + 1) * row_bytes];
        out_slab[r] = dispatched_dot_q8_act(format, w_row, x_blk, tier);
        r += 1;
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn dispatched_gemm_q8_act_slab(
    format: QuantFormat,
    raw_slab: &[u8],
    row_bytes: usize,
    slab_rows: usize,
    x_blocks: &[Q8ActBlock],
    blocks_per_row: usize,
    m_chunk: usize,
    tier: KernelTier,
    out_slab: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    use simd_arm as simd;
    #[cfg(target_arch = "x86_64")]
    use simd_x86 as simd;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let (raw_slab, slab_rows, out_slab) = if matches!(
        (format, tier),
        (QuantFormat::Q4_0, KernelTier::Avx2Fma | KernelTier::ArmNeon)
    ) && m_chunk <= simd::Q4_0_GEMM_MAX_TOKENS
    {
        const ROWS: usize = simd::Q4_0_GEMM_ROWS;
        let mut done = 0_usize;
        while done + ROWS <= slab_rows
            && simd::try_gemm_q4_0_q8_act_8rows(
                &raw_slab[done * row_bytes..(done + ROWS) * row_bytes],
                row_bytes,
                x_blocks,
                blocks_per_row,
                m_chunk,
                &mut out_slab[done * m_chunk..(done + ROWS) * m_chunk],
            )
        {
            done += ROWS;
        }
        if done == slab_rows {
            return;
        }
        (
            &raw_slab[done * row_bytes..],
            slab_rows - done,
            &mut out_slab[done * m_chunk..],
        )
    } else {
        (raw_slab, slab_rows, out_slab)
    };
    let mut m0 = 0_usize;
    while m0 < m_chunk {
        let mr = (m_chunk - m0).min(4);
        let x0 = &x_blocks[m0 * blocks_per_row..(m0 + 1) * blocks_per_row];
        let x1 = if mr > 1 {
            &x_blocks[(m0 + 1) * blocks_per_row..(m0 + 2) * blocks_per_row]
        } else {
            x0
        };
        let x2 = if mr > 2 {
            &x_blocks[(m0 + 2) * blocks_per_row..(m0 + 3) * blocks_per_row]
        } else {
            x0
        };
        let x3 = if mr > 3 {
            &x_blocks[(m0 + 3) * blocks_per_row..(m0 + 4) * blocks_per_row]
        } else {
            x0
        };

        // Only x86-64 has the four-token kernels, so other targets never reassign this.
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut handled = false;
        if matches!(tier, KernelTier::Avx2Fma) {
            #[cfg(target_arch = "x86_64")]
            {
                let x_arr = [x0, x1, x2, x3];
                handled = match format {
                    QuantFormat::Q4_0 => simd_x86::try_gemm_q4_0_q8_act_mr4(
                        raw_slab,
                        row_bytes,
                        slab_rows,
                        x_arr,
                        mr,
                        &mut out_slab[m0..],
                        m_chunk,
                    ),
                    QuantFormat::Q8_0 => simd_x86::try_gemm_q8_0_q8_act_mr4(
                        raw_slab,
                        row_bytes,
                        slab_rows,
                        x_arr,
                        mr,
                        &mut out_slab[m0..],
                        m_chunk,
                    ),
                    QuantFormat::Q4_1 => false,
                    QuantFormat::Q6K => simd_x86::try_gemm_q6_k_q8_act_mr4(
                        raw_slab,
                        row_bytes,
                        slab_rows,
                        x_arr,
                        mr,
                        &mut out_slab[m0..],
                        m_chunk,
                    ),
                };
            }
        }
        if !handled {
            let x_arr = [x0, x1, x2, x3];
            for r in 0..slab_rows {
                let w_row = &raw_slab[r * row_bytes..(r + 1) * row_bytes];
                for m_rel in 0..mr {
                    out_slab[r * m_chunk + m0 + m_rel] =
                        dispatched_dot_q8_act(format, w_row, x_arr[m_rel], tier);
                }
            }
        }
        m0 += mr;
    }
}

/// Smallest number of outputs for which activation quantization and gathering run in parallel.
const PARALLEL_COPY_MIN: usize = 1 << 16;
/// Tokens per parallel gather task.
const GATHER_TOKENS: usize = 8;

/// Quantizes activations with the kernel that belongs to `tier`.
fn quantize_activations(src: &[f32], dst: &mut [Q8ActBlock], tier: KernelTier) {
    if matches!(tier, KernelTier::Avx2Fma | KernelTier::ArmNeon) {
        dispatched_quantize_q8_act(src, dst);
    } else {
        quantize_row_q8_act(src, dst);
    }
}

/// Copies tokens `m0..` from the transposed slabs `t[o * bm_len + m]` into row-major `rows`,
/// in blocks of 16 outputs so that each cache line of `t` is read once.
fn gather_rows(
    t: &[f32],
    bm_len: usize,
    m0: usize,
    out_features: usize,
    bias: Option<&[f32]>,
    rows: &mut [f32],
) {
    const BLOCK: usize = 16;
    for o0 in (0..out_features).step_by(BLOCK) {
        let o1 = (o0 + BLOCK).min(out_features);
        for (m_rel, row) in rows.chunks_exact_mut(out_features).enumerate() {
            for (o, slot) in (o0..o1).zip(&mut row[o0..o1]) {
                let v = t[o * bm_len + m0 + m_rel];
                *slot = bias.map_or(v, |bs| v + bs[o]);
            }
        }
    }
}

/// Fused quantized linear projection (`Q8_0`, `Q4_0`, or `Q6_K` weights `[out_features, in_features]`)
/// using 64-byte aligned `Q8ActBlock` activations for SIMD GEMV and `MR = 4` tiled L2-resident
/// slab GEMM across prompt tokens, or direct scalar quantized dot for `ScalarReference`.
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
    let use_q8_act = !matches!(tier, KernelTier::ScalarReference) && in_features > 0;
    let blocks_per_row = in_features / QK8_0;

    Tensor::from_f32_writer(out_shape, category, ledger, |out| {
        if out.is_empty() {
            return Ok(());
        }
        let work_items = m_rows.saturating_mul(out_features);

        if m_rows == 1 && use_q8_act {
            let mut x_q8 = vec![Q8ActBlock::default(); blocks_per_row];
            quantize_activations(&x_data[..in_features], &mut x_q8, tier);
            let mut run = |parallel: bool| {
                const SLAB: usize = 32;
                if parallel && work_items >= 512 {
                    out.par_chunks_mut(SLAB)
                        .enumerate()
                        .for_each(|(slab_idx, out_slab)| {
                            let base = slab_idx * SLAB;
                            let n = out_slab.len();
                            let w_slab = &raw_w[base * rb..(base + n) * rb];
                            dispatched_dot_q8_act_slab(fmt, w_slab, rb, n, &x_q8, tier, out_slab);
                            if let Some(bs) = bias_slice {
                                for (j, slot) in out_slab.iter_mut().enumerate() {
                                    *slot += bs[base + j];
                                }
                            }
                        });
                } else {
                    dispatched_dot_q8_act_slab(fmt, raw_w, rb, out_features, &x_q8, tier, out);
                    if let Some(bs) = bias_slice {
                        for (j, slot) in out.iter_mut().enumerate() {
                            *slot += bs[j];
                        }
                    }
                }
            };
            if work_items >= 512 {
                with_execution_pool(cfg, run);
            } else {
                run(false);
            }
            return Ok(());
        }

        if m_rows > 1 && use_q8_act {
            const BM: usize = 64;
            const SLAB: usize = 16;
            let max_bm = m_rows.min(BM);
            let scratch_elems = out_features.saturating_mul(max_bm);
            let scratch_bytes = scratch_elems.saturating_mul(std::mem::size_of::<f32>());
            let mut x_q8_chunk = vec![Q8ActBlock::default(); max_bm * blocks_per_row];

            if let Ok(_scratch_guard) = ledger.try_reserve(MemoryCategory::Scratch, scratch_bytes) {
                let mut t_scratch = vec![0.0_f32; scratch_elems];
                for m_start in (0..m_rows).step_by(BM) {
                    let bm_len = (m_rows - m_start).min(BM);
                    let x_src = &x_data[m_start * in_features..(m_start + bm_len) * in_features];
                    let x_dst = &mut x_q8_chunk[..bm_len * blocks_per_row];
                    let mut quantize = |parallel: bool| {
                        if parallel && work_items >= PARALLEL_COPY_MIN {
                            x_dst
                                .par_chunks_mut(blocks_per_row)
                                .zip(x_src.par_chunks(in_features))
                                .for_each(|(dst, src)| quantize_activations(src, dst, tier));
                        } else {
                            quantize_activations(x_src, x_dst, tier);
                        }
                    };
                    if work_items >= PARALLEL_COPY_MIN {
                        with_execution_pool(cfg, quantize);
                    } else {
                        quantize(false);
                    }
                    let t_active = &mut t_scratch[..out_features * bm_len];
                    let x_active = &x_q8_chunk[..bm_len * blocks_per_row];

                    let mut run_gemm = |parallel: bool| {
                        if parallel && work_items >= 1024 {
                            t_active.par_chunks_mut(SLAB * bm_len).enumerate().for_each(
                                |(slab_idx, out_slab)| {
                                    let o_base = slab_idx * SLAB;
                                    let slab_rows = out_slab.len() / bm_len;
                                    let w_slab = &raw_w[o_base * rb..(o_base + slab_rows) * rb];
                                    dispatched_gemm_q8_act_slab(
                                        fmt,
                                        w_slab,
                                        rb,
                                        slab_rows,
                                        x_active,
                                        blocks_per_row,
                                        bm_len,
                                        tier,
                                        out_slab,
                                    );
                                },
                            );
                        } else {
                            dispatched_gemm_q8_act_slab(
                                fmt,
                                raw_w,
                                rb,
                                out_features,
                                x_active,
                                blocks_per_row,
                                bm_len,
                                tier,
                                t_active,
                            );
                        }
                    };
                    if work_items >= 1024 {
                        with_execution_pool(cfg, run_gemm);
                    } else {
                        run_gemm(false);
                    }

                    // Gather transposed L2 slabs [out_features, bm_len] into row-major [bm_len, out_features]
                    let t_done = &t_scratch[..out_features * bm_len];
                    let dst = &mut out[m_start * out_features..(m_start + bm_len) * out_features];
                    let mut gather = |parallel: bool| {
                        if parallel && work_items >= PARALLEL_COPY_MIN {
                            dst.par_chunks_mut(GATHER_TOKENS * out_features)
                                .enumerate()
                                .for_each(|(i, rows)| {
                                    let m0 = i * GATHER_TOKENS;
                                    gather_rows(t_done, bm_len, m0, out_features, bias_slice, rows);
                                });
                        } else {
                            gather_rows(t_done, bm_len, 0, out_features, bias_slice, dst);
                        }
                    };
                    if work_items >= PARALLEL_COPY_MIN {
                        with_execution_pool(cfg, gather);
                    } else {
                        gather(false);
                    }
                }
                return Ok(());
            }
        }

        // ScalarReference fallback OR tight-budget zero-scratch fallback
        let mut run_scalar = |parallel: bool| {
            if m_rows == 1 && parallel && work_items >= 512 {
                let x_vec = &x_data[..in_features];
                out.par_chunks_mut(32)
                    .enumerate()
                    .for_each(|(blk_i, chunk)| {
                        let base = blk_i * 32;
                        for (j, slot) in chunk.iter_mut().enumerate() {
                            let o = base + j;
                            let w_row = &raw_w[o * rb..(o + 1) * rb];
                            let acc = dispatched_dot_quant_f32(fmt, w_row, x_vec, tier);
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
                            let w_row = &raw_w[o * rb..(o + 1) * rb];
                            let acc = dispatched_dot_quant_f32(fmt, w_row, x_vec, tier);
                            let b = bias_slice.map_or(0.0_f32, |bs| bs[o]);
                            out_row[o] = acc + b;
                        }
                    });
            } else {
                for (m, out_row) in out.chunks_exact_mut(out_features).enumerate() {
                    let x_vec = &x_data[m * in_features..(m + 1) * in_features];
                    for o in 0..out_features {
                        let w_row = &raw_w[o * rb..(o + 1) * rb];
                        let acc = dispatched_dot_quant_f32(fmt, w_row, x_vec, tier);
                        let b = bias_slice.map_or(0.0_f32, |bs| bs[o]);
                        out_row[o] = acc + b;
                    }
                }
            }
        };
        if work_items >= 512 {
            with_execution_pool(cfg, run_scalar);
        } else {
            run_scalar(false);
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
