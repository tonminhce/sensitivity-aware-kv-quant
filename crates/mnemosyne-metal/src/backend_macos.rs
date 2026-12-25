//! macOS-only `objc2-metal` runtime backend (compiled when `target_os = "macos"` + `feature = "metal"`).
//!
//! Hardware execution, kernel numerical parity against `mnemosyne-cpu` scalar reference,
//! and unified-memory benchmarks are explicitly marked `Pending (macOS ARM64 / Mac mini M4)`.

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use mnemosyne_core::{MemoryCategory, MemoryLedger, MnemosyneError, Result};
use objc2::rc::Retained;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
    MTLResourceOptions, MTLSize,
};

use crate::{
    EXPECTED_KERNEL_NAMES, MSL_KERNELS_SOURCE, MetalAllocationGuard, MetalCapabilities,
    MetalStorageMode, MetalTransferStats,
};

/// Probes the default Apple Silicon Metal device when running on macOS with `metal` feature.
pub fn probe_capabilities() -> MetalCapabilities {
    // SAFETY: `MTLCreateSystemDefaultDevice` returns null or a valid device pointer
    // with +1 retain count (`NS_RETURNS_RETAINED`); `Retained::from_raw` takes over
    // that count and maps null to `None`.
    let device = unsafe { Retained::from_raw(MTLCreateSystemDefaultDevice()) };
    if let Some(dev) = device {
        MetalCapabilities {
            available: true,
            device_name: dev.name().to_string(),
            unified_memory: dev.hasUnifiedMemory(),
            kernel_count: EXPECTED_KERNEL_NAMES.len(),
            verification_status: "Metal device detected on macOS",
        }
    } else {
        MetalCapabilities {
            available: false,
            device_name: "no-metal-device".to_string(),
            unified_memory: false,
            kernel_count: EXPECTED_KERNEL_NAMES.len(),
            verification_status: "MTLCreateSystemDefaultDevice returned None",
        }
    }
}

/// Owned Metal buffer paired with `MemoryLedger` RAII budget enforcement.
pub struct MetalBuffer {
    raw: Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>>,
    bytes: usize,
    guard: MetalAllocationGuard,
}

impl MetalBuffer {
    /// Allocates a Metal buffer in `mode` (`Shared` or `Private`), charging `ledger` upfront.
    pub fn allocate(
        ctx: &MetalContext,
        bytes: usize,
        mode: MetalStorageMode,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let guard = MetalAllocationGuard::try_reserve(bytes, mode, category, ledger)?;
        let opts = match mode {
            MetalStorageMode::Shared => MTLResourceOptions::MTLResourceStorageModeShared,
            MetalStorageMode::Private => MTLResourceOptions::MTLResourceStorageModePrivate,
        };
        let raw = ctx
            .device
            .newBufferWithLength_options(bytes.max(4), opts)
            .ok_or(MnemosyneError::AllocationFailed {
                requested_bytes: bytes,
                context: "MetalBuffer::allocate",
            })?;
        Ok(Self { raw, bytes, guard })
    }

    /// Reserved logical buffer byte size.
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Backing `MemoryLedger` allocation guard.
    pub const fn guard(&self) -> &MetalAllocationGuard {
        &self.guard
    }

    /// Reference to the underlying Metal buffer protocol object.
    pub fn raw(&self) -> &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer> {
        &self.raw
    }

    /// Allocates a `Shared` unified-memory buffer and copies `src` bytes into it,
    /// recording host-to-device byte transfer telemetry.
    pub fn from_bytes_shared(
        ctx: &MetalContext,
        src: &[u8],
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let buf = Self::allocate(ctx, src.len(), MetalStorageMode::Shared, category, ledger)?;
        if !src.is_empty() {
            // SAFETY: `buf.raw` was allocated with `src.len().max(4)` bytes in
            // `MTLResourceStorageModeShared`, so CPU mapping is valid before GPU use.
            unsafe {
                let dst = buf.raw.contents().as_ptr().cast::<u8>();
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
            }
            ctx.stats.record_h2d(src.len());
        }
        Ok(buf)
    }

    /// Reads `dst.len()` bytes back from a `Shared` Metal buffer after GPU completion,
    /// recording device-to-host transfer telemetry.
    pub fn read_bytes_shared(&self, ctx: &MetalContext, dst: &mut [u8]) -> Result<()> {
        if self.guard.storage_mode() != MetalStorageMode::Shared {
            return Err(MnemosyneError::InvalidParameter {
                name: "storage_mode",
                reason: "read_bytes_shared requires MetalStorageMode::Shared".to_string(),
            });
        }
        if dst.len() > self.bytes {
            return Err(MnemosyneError::InvalidShape {
                reason: format!(
                    "read_bytes_shared length {} exceeds buffer size {}",
                    dst.len(),
                    self.bytes
                ),
            });
        }
        if !dst.is_empty() {
            // SAFETY: caller synchronizes command queue prior to readback; `dst.len() <= self.bytes`.
            unsafe {
                let src = self.raw.contents().as_ptr().cast::<u8>();
                std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
            }
            ctx.stats.record_d2h(dst.len());
        }
        Ok(())
    }
}

/// Initialized Apple Metal device, command queue, compiled MSL library, and pipeline cache.
pub struct MetalContext {
    device: Retained<objc2::runtime::ProtocolObject<dyn MTLDevice>>,
    queue: Retained<objc2::runtime::ProtocolObject<dyn MTLCommandQueue>>,
    #[allow(dead_code)]
    library: Retained<objc2::runtime::ProtocolObject<dyn MTLLibrary>>,
    pipelines: HashMap<
        &'static str,
        Retained<objc2::runtime::ProtocolObject<dyn MTLComputePipelineState>>,
    >,
    stats: Arc<MetalTransferStats>,
}

impl MetalContext {
    /// Initializes Metal device, compiles `MSL_KERNELS_SOURCE`, and pre-caches pipelines.
    pub fn new() -> Result<Self> {
        // SAFETY: `MTLCreateSystemDefaultDevice` returns null or a valid device pointer
        // with +1 retain count (`NS_RETURNS_RETAINED`); `Retained::from_raw` takes over
        // that count and maps null to `None`.
        let device = unsafe { Retained::from_raw(MTLCreateSystemDefaultDevice()) }.ok_or(
            MnemosyneError::InvalidParameter {
                name: "metal_device",
                reason: "MTLCreateSystemDefaultDevice returned None".to_string(),
            },
        )?;
        let queue = device
            .newCommandQueue()
            .ok_or(MnemosyneError::AllocationFailed {
                requested_bytes: 0,
                context: "MTLCommandQueue",
            })?;
        let src = NSString::from_str(MSL_KERNELS_SOURCE);
        let library = device
            .newLibraryWithSource_options_error(&src, None)
            .map_err(|e| MnemosyneError::InvalidParameter {
                name: "msl_library",
                reason: format!("MSL compilation failed: {e}"),
            })?;

        let mut pipelines = HashMap::new();
        for &name in EXPECTED_KERNEL_NAMES {
            let fn_name = NSString::from_str(name);
            let func = library.newFunctionWithName(&fn_name).ok_or_else(|| {
                MnemosyneError::InvalidParameter {
                    name: "msl_function",
                    reason: format!("missing MSL function `{name}`"),
                }
            })?;
            let pso = device
                .newComputePipelineStateWithFunction_error(&func)
                .map_err(|e| MnemosyneError::InvalidParameter {
                    name: "msl_pso",
                    reason: format!("PSO creation failed for `{name}`: {e}"),
                })?;
            pipelines.insert(name, pso);
        }

        Ok(Self {
            device,
            queue,
            library,
            pipelines,
            stats: Arc::new(MetalTransferStats::new()),
        })
    }

    /// Returns cached compute pipeline state for `name`.
    pub fn pipeline(
        &self,
        name: &str,
    ) -> Option<&objc2::runtime::ProtocolObject<dyn MTLComputePipelineState>> {
        self.pipelines.get(name).map(|p| &**p)
    }

    /// Begins a batched command buffer (avoiding per-op CPU-GPU synchronization).
    pub fn begin_batch(&self) -> Result<MetalCommandBatch<'_>> {
        MetalCommandBatch::new(self)
    }

    /// Commits an empty synchronization fence command buffer and waits for completion.
    pub fn commit_empty_sync_fence(&self) -> Result<()> {
        let cb = self
            .queue
            .commandBuffer()
            .ok_or(MnemosyneError::AllocationFailed {
                requested_bytes: 0,
                context: "MTLCommandBuffer",
            })?;
        cb.commit();
        // SAFETY: `cb` is exclusively owned here and has been committed.
        unsafe {
            cb.waitUntilCompleted();
        }
        self.stats.record_commit();
        Ok(())
    }

    /// Returns shared transfer & dispatch telemetry.
    pub fn stats(&self) -> &Arc<MetalTransferStats> {
        &self.stats
    }
}

/// Typed linear/matvec Metal weight dispatch selector matching `mnemosyne_kernels.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalMatvecKernel {
    /// FP32 weight matrix.
    F32,
    /// IEEE FP16 weight matrix.
    F16,
    /// Brain Float16 weight matrix.
    BF16,
    /// GGML `Q8_0` quantized blocks (34 bytes per 32 elements).
    Q8_0,
    /// GGML `Q4_0` quantized blocks (18 bytes per 32 elements).
    Q4_0,
}

/// Batched Metal command buffer + compute encoder minimizing per-operator CPU/GPU sync.
pub struct MetalCommandBatch<'a> {
    ctx: &'a MetalContext,
    cb: Retained<objc2::runtime::ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

impl<'a> MetalCommandBatch<'a> {
    fn new(ctx: &'a MetalContext) -> Result<Self> {
        let cb = ctx
            .queue
            .commandBuffer()
            .ok_or(MnemosyneError::AllocationFailed {
                requested_bytes: 0,
                context: "MTLCommandBuffer",
            })?;
        let enc = cb
            .computeCommandEncoder()
            .ok_or(MnemosyneError::AllocationFailed {
                requested_bytes: 0,
                context: "MTLComputeCommandEncoder",
            })?;
        Ok(Self { ctx, cb, enc })
    }

    fn set_pso(&self, name: &str) -> Result<()> {
        let pso = self
            .ctx
            .pipeline(name)
            .ok_or_else(|| MnemosyneError::InvalidParameter {
                name: "msl_pipeline",
                reason: format!("missing cached pipeline `{name}`"),
            })?;
        self.enc.setComputePipelineState(pso);
        Ok(())
    }

    fn set_buf(&self, buf: &MetalBuffer, idx: usize) {
        // SAFETY: MetalBuffer keeps `MTLBuffer` alive at least until caller commits/waits;
        // `idx` binds to kernel argument slot `[[buffer(idx)]]`.
        unsafe {
            self.enc.setBuffer_offset_atIndex(Some(buf.raw()), 0, idx);
        }
    }

    fn set_pod<T: Copy>(&self, val: &T, idx: usize) {
        let ptr = NonNull::from(val).cast::<c_void>();
        // SAFETY: `setBytes` copies `size_of::<T>()` bytes immediately into command encoder.
        unsafe {
            self.enc
                .setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), idx);
        }
    }

    /// Encodes `add_f32` or `mul_f32` (`len` elements).
    pub fn encode_binary_f32(
        &self,
        kernel: &str,
        a: &MetalBuffer,
        b: &MetalBuffer,
        out: &MetalBuffer,
        len: u32,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.set_pso(kernel)?;
        self.set_buf(a, 0);
        self.set_buf(b, 1);
        self.set_buf(out, 2);
        self.set_pod(&len, 3);
        let tg = 256_usize;
        let groups = (len as usize).div_ceil(tg);
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: groups,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
        self.ctx.stats.record_dispatch();
        Ok(())
    }

    /// Encodes `silu_f32` (`len` elements).
    pub fn encode_silu_f32(&self, a: &MetalBuffer, out: &MetalBuffer, len: u32) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.set_pso("silu_f32")?;
        self.set_buf(a, 0);
        self.set_buf(out, 1);
        self.set_pod(&len, 2);
        let tg = 256_usize;
        let groups = (len as usize).div_ceil(tg);
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: groups,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
        self.ctx.stats.record_dispatch();
        Ok(())
    }

    /// Encodes `rmsnorm_f32` over `rows` rows of width `hidden`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rmsnorm_f32(
        &self,
        x: &MetalBuffer,
        weight: &MetalBuffer,
        out: &MetalBuffer,
        rows: usize,
        hidden: u32,
        eps: f32,
        has_weight: bool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        self.set_pso("rmsnorm_f32")?;
        self.set_buf(x, 0);
        self.set_buf(weight, 1);
        self.set_buf(out, 2);
        self.set_pod(&hidden, 3);
        self.set_pod(&eps, 4);
        let hw = u32::from(has_weight);
        self.set_pod(&hw, 5);
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        self.ctx.stats.record_dispatch();
        Ok(())
    }

    /// Encodes `softmax_f32` over `rows` rows of length `axis_len`.
    pub fn encode_softmax_f32(
        &self,
        x: &MetalBuffer,
        out: &MetalBuffer,
        rows: usize,
        axis_len: u32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        self.set_pso("softmax_f32")?;
        self.set_buf(x, 0);
        self.set_buf(out, 1);
        self.set_pod(&axis_len, 2);
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rows,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        self.ctx.stats.record_dispatch();
        Ok(())
    }

    /// Encodes `rope_split_half_f32` or `rope_interleaved_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_rope_f32(
        &self,
        interleaved: bool,
        data: &MetalBuffer,
        n_heads: u32,
        seq_len: u32,
        head_dim: u32,
        rotary_dim: u32,
        pos_offset: u32,
        base_theta: f32,
    ) -> Result<()> {
        let half_dim = (rotary_dim / 2) as usize;
        if half_dim == 0 || seq_len == 0 || n_heads == 0 {
            return Ok(());
        }
        let name = if interleaved {
            "rope_interleaved_f32"
        } else {
            "rope_split_half_f32"
        };
        self.set_pso(name)?;
        self.set_buf(data, 0);
        self.set_pod(&n_heads, 1);
        self.set_pod(&seq_len, 2);
        self.set_pod(&head_dim, 3);
        self.set_pod(&rotary_dim, 4);
        self.set_pod(&pos_offset, 5);
        self.set_pod(&base_theta, 6);
        let tg_x = half_dim.min(64);
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: half_dim.div_ceil(tg_x),
                height: seq_len as usize,
                depth: n_heads as usize,
            },
            MTLSize {
                width: tg_x,
                height: 1,
                depth: 1,
            },
        );
        self.ctx.stats.record_dispatch();
        Ok(())
    }

    /// Encodes `matmul_f32` (`[M, K] x [K, N]`).
    #[allow(clippy::many_single_char_names)]
    pub fn encode_matmul_f32(
        &self,
        a: &MetalBuffer,
        b: &MetalBuffer,
        c: &MetalBuffer,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        self.set_pso("matmul_f32")?;
        self.set_buf(a, 0);
        self.set_buf(b, 1);
        self.set_buf(c, 2);
        self.set_pod(&m, 3);
        self.set_pod(&n, 4);
        self.set_pod(&k, 5);
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (n as usize).div_ceil(16),
                height: (m as usize).div_ceil(16),
                depth: 1,
            },
            MTLSize {
                width: 16,
                height: 16,
                depth: 1,
            },
        );
        self.ctx.stats.record_dispatch();
        Ok(())
    }

    /// Encodes typed `matvec_*` (F32/F16/BF16 use `in_features`; `Q8_0`/`Q4_0` use `blocks_per_row`).
    pub fn encode_matvec_typed(
        &self,
        kind: MetalMatvecKernel,
        weights: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        out_features: u32,
        stride_param: u32,
    ) -> Result<()> {
        if out_features == 0 {
            return Ok(());
        }
        let name = match kind {
            MetalMatvecKernel::F32 => "matvec_f32",
            MetalMatvecKernel::F16 => "matvec_f16_f32",
            MetalMatvecKernel::BF16 => "matvec_bf16_f32",
            MetalMatvecKernel::Q8_0 => "matvec_q8_0_f32",
            MetalMatvecKernel::Q4_0 => "matvec_q4_0_f32",
        };
        self.set_pso(name)?;
        self.set_buf(weights, 0);
        self.set_buf(x, 1);
        self.set_buf(y, 2);
        self.set_pod(&out_features, 3);
        self.set_pod(&stride_param, 4);
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: out_features as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        self.ctx.stats.record_dispatch();
        Ok(())
    }

    /// Encodes `kv_cache_append_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_kv_cache_append_f32(
        &self,
        k_new: &MetalBuffer,
        v_new: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        n_kv_heads: u32,
        max_seq_len: u32,
        head_dim: u32,
        past_len: u32,
        new_len: u32,
    ) -> Result<()> {
        if new_len == 0 || n_kv_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        self.set_pso("kv_cache_append_f32")?;
        self.set_buf(k_new, 0);
        self.set_buf(v_new, 1);
        self.set_buf(k_cache, 2);
        self.set_buf(v_cache, 3);
        self.set_pod(&n_kv_heads, 4);
        self.set_pod(&max_seq_len, 5);
        self.set_pod(&head_dim, 6);
        self.set_pod(&past_len, 7);
        self.set_pod(&new_len, 8);
        let tg_x = (head_dim as usize).min(64);
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (head_dim as usize).div_ceil(tg_x),
                height: new_len as usize,
                depth: n_kv_heads as usize,
            },
            MTLSize {
                width: tg_x,
                height: 1,
                depth: 1,
            },
        );
        self.ctx.stats.record_dispatch();
        Ok(())
    }

    /// Encodes `gqa_sdpa_decode_f32` (`head_dim <= 256`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_gqa_sdpa_decode_f32(
        &self,
        q: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out: &MetalBuffer,
        n_q_heads: u32,
        n_kv_heads: u32,
        max_seq_len: u32,
        kv_len: u32,
        head_dim: u32,
        scale: f32,
    ) -> Result<()> {
        if n_q_heads == 0 || kv_len == 0 {
            return Ok(());
        }
        self.set_pso("gqa_sdpa_decode_f32")?;
        self.set_buf(q, 0);
        self.set_buf(k_cache, 1);
        self.set_buf(v_cache, 2);
        self.set_buf(out, 3);
        self.set_pod(&n_q_heads, 4);
        self.set_pod(&n_kv_heads, 5);
        self.set_pod(&max_seq_len, 6);
        self.set_pod(&kv_len, 7);
        self.set_pod(&head_dim, 8);
        self.set_pod(&scale, 9);
        let tg = (head_dim as usize).next_power_of_two().clamp(32, 256);
        self.enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_q_heads as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: tg,
                height: 1,
                depth: 1,
            },
        );
        self.ctx.stats.record_dispatch();
        Ok(())
    }

    /// Ends encoding, commits the command buffer, and waits for GPU completion.
    pub fn commit_and_wait(self) {
        self.enc.endEncoding();
        self.cb.commit();
        // SAFETY: `self.cb` is exclusively owned here and has been committed.
        unsafe {
            self.cb.waitUntilCompleted();
        }
        self.ctx.stats.record_commit();
    }
}
