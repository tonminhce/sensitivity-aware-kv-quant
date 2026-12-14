//! Hardware-aware runtime dispatch and thread-pool execution configuration (Phase 3B).
//!
//! Keeps [`crate::kernels::scalar`] intact as the Tier-2 numerical reference while
//! routing public [`crate::ops`] and [`dot_f32`] / [`axpy_f32`] calls to the
//! selected [`KernelTier`] (`Avx2Fma`, `ArmNeon`, `BlockedSafe`, or `ScalarReference`).

use std::fmt;
use std::sync::{Mutex, OnceLock, RwLock};

use mnemosyne_core::{LayoutOdometer, Result, Tensor};

#[cfg(target_arch = "aarch64")]
use crate::kernels::simd_arm;
#[cfg(target_arch = "x86_64")]
use crate::kernels::simd_x86;
use crate::kernels::{blocked, scalar};
use crate::{CpuFeatures, detect_cpu_features};

/// Selectable CPU kernel execution tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelTier {
    /// Portable scalar reference loops (`kernels::scalar`).
    ScalarReference,
    /// Portable 100% safe cache-blocked and unrolled loops (`kernels::blocked`).
    BlockedSafe,
    /// Isolated `x86_64` AVX2 + FMA kernels (`kernels::simd_x86`).
    Avx2Fma,
    /// Isolated `aarch64` NEON kernels (`kernels::simd_arm`).
    ArmNeon,
}

impl KernelTier {
    /// Stable human-readable label for CLI diagnostics and benchmark JSONs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ScalarReference => "scalar-reference",
            Self::BlockedSafe => "blocked-safe",
            Self::Avx2Fma => "x86_64-avx2-fma",
            Self::ArmNeon => "aarch64-neon",
        }
    }
}

impl fmt::Display for KernelTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Runtime kernel tier & parallelism configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExecutionConfig {
    /// Explicit tier override (`None` auto-detects highest supported tier).
    pub tier: Option<KernelTier>,
    /// Optional thread limit (`None` uses default Rayon pool; `Some(1)` runs single-threaded).
    pub num_threads: Option<usize>,
}

static HOST_FEATURES: OnceLock<CpuFeatures> = OnceLock::new();
static DEFAULT_CONFIG: RwLock<ExecutionConfig> = RwLock::new(ExecutionConfig {
    tier: None,
    num_threads: None,
});
static CACHED_POOL: OnceLock<Mutex<Option<(usize, rayon::ThreadPool)>>> = OnceLock::new();

/// Returns cached host CPU feature flags.
pub fn cached_cpu_features() -> &'static CpuFeatures {
    HOST_FEATURES.get_or_init(detect_cpu_features)
}

/// Auto-detects the highest supported [`KernelTier`] on this host.
pub fn detect_best_tier() -> KernelTier {
    let f = cached_cpu_features();
    if cfg!(target_arch = "x86_64") && f.avx2 && f.fma {
        KernelTier::Avx2Fma
    } else if cfg!(target_arch = "aarch64") && f.neon {
        KernelTier::ArmNeon
    } else {
        KernelTier::BlockedSafe
    }
}

/// Resolves `config.tier` into an executable [`KernelTier`] on the current host,
/// falling back safely if an incompatible architecture tier was requested.
pub fn resolve_tier(config: ExecutionConfig) -> KernelTier {
    let f = cached_cpu_features();
    match config.tier {
        None => detect_best_tier(),
        Some(KernelTier::ScalarReference) => KernelTier::ScalarReference,
        Some(KernelTier::BlockedSafe) => KernelTier::BlockedSafe,
        Some(KernelTier::Avx2Fma) => {
            if cfg!(target_arch = "x86_64") && f.avx2 && f.fma {
                KernelTier::Avx2Fma
            } else {
                detect_best_tier()
            }
        }
        Some(KernelTier::ArmNeon) => {
            if cfg!(target_arch = "aarch64") && f.neon {
                KernelTier::ArmNeon
            } else {
                detect_best_tier()
            }
        }
    }
}

/// Returns the global default [`ExecutionConfig`].
pub fn get_execution_config() -> ExecutionConfig {
    *DEFAULT_CONFIG
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Updates the global default [`ExecutionConfig`].
pub fn set_execution_config(config: ExecutionConfig) {
    let mut guard = DEFAULT_CONFIG
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = config;
}

/// Returns the currently active [`KernelTier`] using the global config.
pub fn active_kernel_tier() -> KernelTier {
    resolve_tier(get_execution_config())
}

/// Executes `func(parallel_enabled)` inside the configured thread count without
/// spawning Rayon pools when `num_threads == Some(1)`.
pub fn with_execution_pool<T, F>(config: ExecutionConfig, func: F) -> T
where
    T: Send,
    F: FnOnce(bool) -> T + Send,
{
    match config.num_threads {
        Some(0 | 1) => func(false),
        None => func(true),
        Some(n) => {
            let lock = CACHED_POOL.get_or_init(|| Mutex::new(None));
            let mut guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let rebuild = match &*guard {
                Some((cached_n, _)) => *cached_n != n,
                None => true,
            };
            if rebuild {
                if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(n).build() {
                    *guard = Some((n, pool));
                } else {
                    drop(guard);
                    return func(true);
                }
            }
            if let Some((_, pool)) = guard.as_ref() {
                pool.install(|| func(true))
            } else {
                func(true)
            }
        }
    }
}

/// Dispatched slice dot product (`a.len() == b.len()`).
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    dot_f32_with_tier(a, b, active_kernel_tier())
}

/// Slice dot product under an explicit [`KernelTier`].
#[inline]
pub fn dot_f32_with_tier(a: &[f32], b: &[f32], tier: KernelTier) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32 length mismatch");
    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        return simd_x86::dot_f32(a, b);
    }
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon {
        return simd_arm::dot_f32(a, b);
    }
    let _ = tier;
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let ca = a.chunks_exact(4);
    let cb = b.chunks_exact(4);
    let ra = ca.remainder();
    let rb = cb.remainder();
    for (va, vb) in ca.zip(cb) {
        s0 += va[0] * vb[0];
        s1 += va[1] * vb[1];
        s2 += va[2] * vb[2];
        s3 += va[3] * vb[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in ra.iter().zip(rb) {
        sum += x * y;
    }
    sum
}

/// Dispatched `y[i] += alpha * x[i]`.
#[inline]
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    axpy_f32_with_tier(alpha, x, y, active_kernel_tier());
}

/// `y[i] += alpha * x[i]` under an explicit [`KernelTier`].
#[inline]
pub fn axpy_f32_with_tier(alpha: f32, x: &[f32], y: &mut [f32], tier: KernelTier) {
    assert_eq!(x.len(), y.len(), "axpy_f32 length mismatch");
    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        simd_x86::axpy_f32(alpha, x, y);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon {
        simd_arm::axpy_f32(alpha, x, y);
        return;
    }
    let _ = tier;
    for (dst, &xv) in y.iter_mut().zip(x) {
        *dst += alpha * xv;
    }
}

/// `f32 . i8` dot product under an explicit [`KernelTier`].
#[inline]
pub fn dot_f32_i8_with_tier(q: &[f32], k_q: &[i8], tier: KernelTier) -> f32 {
    assert_eq!(q.len(), k_q.len(), "dot_f32_i8 length mismatch");
    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        let f = cached_cpu_features();
        if f.avx2 && f.fma {
            return simd_x86::dot_f32_i8(q, k_q);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon && cached_cpu_features().neon {
        return simd_arm::dot_f32_i8(q, k_q);
    }
    let _ = tier;
    scalar::dot_f32_i8_scalar(q, k_q)
}

/// `out[i] += alpha * (v_q[i] as f32)` under an explicit [`KernelTier`].
#[inline]
pub fn axpy_f32_i8_with_tier(alpha: f32, v_q: &[i8], out: &mut [f32], tier: KernelTier) {
    assert_eq!(v_q.len(), out.len(), "axpy_f32_i8 length mismatch");
    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        let f = cached_cpu_features();
        if f.avx2 && f.fma {
            simd_x86::axpy_f32_i8(alpha, v_q, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon && cached_cpu_features().neon {
        simd_arm::axpy_f32_i8(alpha, v_q, out);
        return;
    }
    let _ = tier;
    scalar::axpy_f32_i8_scalar(alpha, v_q, out);
}

/// `f32 . f16` dot product under an explicit [`KernelTier`].
#[inline]
pub fn dot_f32_f16_with_tier(q: &[f32], k_bits: &[u16], tier: KernelTier) -> f32 {
    assert_eq!(q.len(), k_bits.len(), "dot_f32_f16 length mismatch");
    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        let f = cached_cpu_features();
        if f.avx2 && f.fma && f.f16c {
            return simd_x86::dot_f32_f16(q, k_bits);
        }
    }
    let _ = tier;
    scalar::dot_f32_f16_scalar(q, k_bits)
}

/// `out[i] += alpha * f16::from_bits(v_bits[i])` under an explicit [`KernelTier`].
#[inline]
pub fn axpy_f32_f16_with_tier(alpha: f32, v_bits: &[u16], out: &mut [f32], tier: KernelTier) {
    assert_eq!(v_bits.len(), out.len(), "axpy_f32_f16 length mismatch");
    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        let f = cached_cpu_features();
        if f.avx2 && f.fma && f.f16c {
            simd_x86::axpy_f32_f16(alpha, v_bits, out);
            return;
        }
    }
    let _ = tier;
    scalar::axpy_f32_f16_scalar(alpha, v_bits, out);
}

/// `f32 . bf16` dot product under an explicit [`KernelTier`].
#[inline]
pub fn dot_f32_bf16_with_tier(q: &[f32], k_bits: &[u16], tier: KernelTier) -> f32 {
    assert_eq!(q.len(), k_bits.len(), "dot_f32_bf16 length mismatch");
    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        let f = cached_cpu_features();
        if f.avx2 && f.fma {
            return simd_x86::dot_f32_bf16(q, k_bits);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon && cached_cpu_features().neon {
        return simd_arm::dot_f32_bf16(q, k_bits);
    }
    let _ = tier;
    scalar::dot_f32_bf16_scalar(q, k_bits)
}

/// `out[i] += alpha * bf16::from_bits(v_bits[i])` under an explicit [`KernelTier`].
#[inline]
pub fn axpy_f32_bf16_with_tier(alpha: f32, v_bits: &[u16], out: &mut [f32], tier: KernelTier) {
    assert_eq!(v_bits.len(), out.len(), "axpy_f32_bf16 length mismatch");
    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        let f = cached_cpu_features();
        if f.avx2 && f.fma {
            simd_x86::axpy_f32_bf16(alpha, v_bits, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon && cached_cpu_features().neon {
        simd_arm::axpy_f32_bf16(alpha, v_bits, out);
        return;
    }
    let _ = tier;
    scalar::axpy_f32_bf16_scalar(alpha, v_bits, out);
}

/// `f32 . packed-i4` dot product under an explicit [`KernelTier`].
#[inline]
pub fn dot_f32_i4_packed_with_tier(q: &[f32], k_packed: &[u8], tier: KernelTier) -> f32 {
    assert_eq!(
        k_packed.len(),
        q.len().div_ceil(2),
        "dot_f32_i4_packed length mismatch"
    );
    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        let f = cached_cpu_features();
        if f.avx2 && f.fma {
            return simd_x86::dot_f32_i4_packed(q, k_packed);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon && cached_cpu_features().neon {
        return simd_arm::dot_f32_i4_packed(q, k_packed);
    }
    let _ = tier;
    scalar::dot_f32_i4_packed_scalar(q, k_packed)
}

/// `out[i] += alpha * unpack_i4(v_packed, i)` under an explicit [`KernelTier`].
#[inline]
pub fn axpy_f32_i4_packed_with_tier(
    alpha: f32,
    v_packed: &[u8],
    out: &mut [f32],
    tier: KernelTier,
) {
    assert_eq!(
        v_packed.len(),
        out.len().div_ceil(2),
        "axpy_f32_i4_packed length mismatch"
    );
    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        let f = cached_cpu_features();
        if f.avx2 && f.fma {
            simd_x86::axpy_f32_i4_packed(alpha, v_packed, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon && cached_cpu_features().neon {
        simd_arm::axpy_f32_i4_packed(alpha, v_packed, out);
        return;
    }
    let _ = tier;
    scalar::axpy_f32_i4_packed_scalar(alpha, v_packed, out);
}

/// Dispatched elementwise addition.
pub fn add_with_config_into(
    lhs: &Tensor,
    rhs: &Tensor,
    out: &mut [f32],
    config: ExecutionConfig,
) -> Result<()> {
    let tier = resolve_tier(config);
    if tier == KernelTier::ScalarReference
        || !lhs.is_contiguous()
        || !rhs.is_contiguous()
        || lhs.shape() != rhs.shape()
    {
        return scalar::add_into(lhs, rhs, out);
    }
    let a = scalar::ensure_cpu_f32(lhs, "add")?;
    let b = scalar::ensure_cpu_f32(rhs, "add")?;
    let numel = lhs.numel();
    if out.len() != numel || numel == 0 {
        return scalar::add_into(lhs, rhs, out);
    }
    let a_s = &a[lhs.storage_offset()..lhs.storage_offset() + numel];
    let b_s = &b[rhs.storage_offset()..rhs.storage_offset() + numel];
    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        simd_x86::add_contig(a_s, b_s, out);
        return Ok(());
    }
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon {
        simd_arm::add_contig(a_s, b_s, out);
        return Ok(());
    }
    for ((dst, &va), &vb) in out.iter_mut().zip(a_s).zip(b_s) {
        *dst = va + vb;
    }
    Ok(())
}

/// Dispatched elementwise multiplication.
pub fn mul_with_config_into(
    lhs: &Tensor,
    rhs: &Tensor,
    out: &mut [f32],
    config: ExecutionConfig,
) -> Result<()> {
    let tier = resolve_tier(config);
    if tier == KernelTier::ScalarReference
        || !lhs.is_contiguous()
        || !rhs.is_contiguous()
        || lhs.shape() != rhs.shape()
    {
        return scalar::mul_into(lhs, rhs, out);
    }
    let a = scalar::ensure_cpu_f32(lhs, "mul")?;
    let b = scalar::ensure_cpu_f32(rhs, "mul")?;
    let numel = lhs.numel();
    if out.len() != numel || numel == 0 {
        return scalar::mul_into(lhs, rhs, out);
    }
    let a_s = &a[lhs.storage_offset()..lhs.storage_offset() + numel];
    let b_s = &b[rhs.storage_offset()..rhs.storage_offset() + numel];
    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        simd_x86::mul_contig(a_s, b_s, out);
        return Ok(());
    }
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon {
        simd_arm::mul_contig(a_s, b_s, out);
        return Ok(());
    }
    for ((dst, &va), &vb) in out.iter_mut().zip(a_s).zip(b_s) {
        *dst = va * vb;
    }
    Ok(())
}

/// Dispatched `RMSNorm`.
pub fn rmsnorm_with_config_into(
    input: &Tensor,
    weight: Option<&Tensor>,
    eps: f32,
    out: &mut [f32],
    config: ExecutionConfig,
) -> Result<()> {
    let tier = resolve_tier(config);
    if tier == KernelTier::ScalarReference {
        return scalar::rmsnorm_into(input, weight, eps, out);
    }
    let (outer_count, last_dim) = scalar::validate_rmsnorm(input, weight, eps)?;
    let numel = outer_count * last_dim;
    if out.len() != numel
        || numel == 0
        || !input.is_contiguous()
        || weight.is_some_and(|w| !w.is_contiguous())
    {
        return scalar::rmsnorm_into(input, weight, eps, out);
    }
    let src = scalar::ensure_cpu_f32(input, "rmsnorm")?;
    let x_all = &src[input.storage_offset()..input.storage_offset() + numel];
    let w_slice = match weight {
        Some(w) => {
            let ws = scalar::ensure_cpu_f32(w, "rmsnorm")?;
            Some(&ws[w.storage_offset()..w.storage_offset() + last_dim])
        }
        None => None,
    };

    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        simd_x86::rmsnorm_contig(x_all, w_slice, eps, out, outer_count, last_dim);
        return Ok(());
    }
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon {
        simd_arm::rmsnorm_contig(x_all, w_slice, eps, out, outer_count, last_dim);
        return Ok(());
    }
    blocked::rmsnorm_fast_into(input, weight, eps, out)
}

/// Dispatched softmax.
pub fn softmax_with_config_into(
    input: &Tensor,
    axis: usize,
    out: &mut [f32],
    config: ExecutionConfig,
) -> Result<()> {
    if resolve_tier(config) == KernelTier::ScalarReference {
        return scalar::softmax_into(input, axis, out);
    }
    blocked::softmax_fast_into(input, axis, out)
}

/// Dispatched matrix-vector multiplication (`matvec`).
pub fn matvec_with_config_into(
    weight: &Tensor,
    input: &Tensor,
    out: &mut [f32],
    config: ExecutionConfig,
) -> Result<()> {
    let tier = resolve_tier(config);
    if tier == KernelTier::ScalarReference {
        return scalar::matvec_into(weight, input, out);
    }
    let w_data = scalar::ensure_cpu_f32(weight, "matvec")?;
    let x_data = scalar::ensure_cpu_f32(input, "matvec")?;
    let (out_features, in_features) = scalar::validate_matvec(weight, input)?;
    if out.len() != out_features || out_features == 0 || in_features == 0 {
        return scalar::matvec_into(weight, input, out);
    }
    let w_col_stride = weight.strides().as_slice()[1];
    let x_stride = input.strides().as_slice()[0];
    if in_features > 1 && (w_col_stride != 1 || x_stride != 1) {
        return scalar::matvec_into(weight, input, out);
    }
    let w_row_stride = weight.strides().as_slice()[0];
    let w_slice = &w_data[weight.storage_offset()..];
    let x_slice = &x_data[input.storage_offset()..input.storage_offset() + in_features];

    with_execution_pool(config, |parallel| {
        #[cfg(target_arch = "x86_64")]
        if tier == KernelTier::Avx2Fma {
            simd_x86::matvec_unit_rows(
                w_slice,
                w_row_stride,
                x_slice,
                out,
                out_features,
                in_features,
                parallel,
            );
            return Ok(());
        }
        #[cfg(target_arch = "aarch64")]
        if tier == KernelTier::ArmNeon {
            simd_arm::matvec_unit_rows(
                w_slice,
                w_row_stride,
                x_slice,
                out,
                out_features,
                in_features,
                parallel,
            );
            return Ok(());
        }
        let _ = parallel;
        blocked::matvec_unit_rows_into(
            w_slice,
            w_row_stride,
            x_slice,
            out,
            out_features,
            in_features,
        );
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn dispatch_2d_matmul(
    lhs_data: &[f32],
    lhs_off: usize,
    lhs_row_stride: usize,
    lhs_col_stride: usize,
    rhs_data: &[f32],
    rhs_off: usize,
    rhs_row_stride: usize,
    rhs_col_stride: usize,
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
    tier: KernelTier,
    parallel: bool,
) {
    let lhs_contig = (rows <= 1 || lhs_row_stride == inner) && (inner <= 1 || lhs_col_stride == 1);
    let rhs_contig = (inner <= 1 || rhs_row_stride == cols) && (cols <= 1 || rhs_col_stride == 1);
    let rhs_trans_contig =
        (inner <= 1 || rhs_row_stride == 1) && (cols <= 1 || rhs_col_stride == inner);

    if lhs_contig && rhs_contig {
        let a = &lhs_data[lhs_off..lhs_off + rows * inner];
        let b = &rhs_data[rhs_off..rhs_off + inner * cols];
        #[cfg(target_arch = "x86_64")]
        if tier == KernelTier::Avx2Fma {
            simd_x86::matmul_2d_contig(a, b, out, rows, inner, cols, parallel);
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if tier == KernelTier::ArmNeon {
            simd_arm::matmul_2d_contig(a, b, out, rows, inner, cols, parallel);
            return;
        }
        let _ = (tier, parallel);
        blocked::matmul_2d_contig_into(a, b, out, rows, inner, cols);
    } else if lhs_contig && rhs_trans_contig {
        let a = &lhs_data[lhs_off..lhs_off + rows * inner];
        let b = &rhs_data[rhs_off..rhs_off + cols * inner];
        #[cfg(target_arch = "x86_64")]
        if tier == KernelTier::Avx2Fma {
            simd_x86::matmul_2d_transposed_rhs(a, b, out, rows, inner, cols, parallel);
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if tier == KernelTier::ArmNeon {
            simd_arm::matmul_2d_transposed_rhs(a, b, out, rows, inner, cols, parallel);
            return;
        }
        let _ = (tier, parallel);
        blocked::matmul_2d_transposed_rhs_into(a, b, out, rows, inner, cols);
    } else {
        for i in 0..rows {
            let lr = lhs_off + i * lhs_row_stride;
            let orow = i * cols;
            for j in 0..cols {
                let rc = rhs_off + j * rhs_col_stride;
                let mut acc = 0.0_f32;
                for p in 0..inner {
                    acc += lhs_data[lr + p * lhs_col_stride] * rhs_data[rc + p * rhs_row_stride];
                }
                out[orow + j] = acc;
            }
        }
    }
}

/// Dispatched batched matrix multiplication.
pub fn matmul_with_config_into(
    lhs: &Tensor,
    rhs: &Tensor,
    out: &mut [f32],
    config: ExecutionConfig,
) -> Result<()> {
    let tier = resolve_tier(config);
    if tier == KernelTier::ScalarReference {
        return scalar::matmul_into(lhs, rhs, out);
    }
    let lhs_data = scalar::ensure_cpu_f32(lhs, "matmul")?;
    let rhs_data = scalar::ensure_cpu_f32(rhs, "matmul")?;
    let plan = scalar::validate_matmul(lhs, rhs)?;
    let out_numel = plan.out_shape.checked_num_elements()?;
    if out.len() != out_numel || out_numel == 0 || plan.k == 0 {
        return scalar::matmul_into(lhs, rhs, out);
    }

    let l_rank = lhs.rank();
    let r_rank = rhs.rank();
    let lhs_rs = lhs.strides().as_slice()[l_rank - 2];
    let lhs_cs = lhs.strides().as_slice()[l_rank - 1];
    let rhs_rs = rhs.strides().as_slice()[r_rank - 2];
    let rhs_cs = rhs.strides().as_slice()[r_rank - 1];

    with_execution_pool(config, |parallel| {
        if plan.batch_shape.rank() == 0 {
            dispatch_2d_matmul(
                lhs_data,
                lhs.storage_offset(),
                lhs_rs,
                lhs_cs,
                rhs_data,
                rhs.storage_offset(),
                rhs_rs,
                rhs_cs,
                out,
                plan.m,
                plan.k,
                plan.n,
                tier,
                parallel,
            );
            return Ok(());
        }

        let batch_dims = plan.batch_shape.dims();
        let l_bst = plan.lhs_batch_strides.as_slice();
        let r_bst = plan.rhs_batch_strides.as_slice();
        let mut lhs_off = lhs.storage_offset();
        let mut rhs_off = rhs.storage_offset();
        let mut odom = LayoutOdometer::new(batch_dims.len());
        let mat_out_stride = plan.m * plan.n;

        for b in 0..plan.batch_numel {
            let out_slice = &mut out[b * mat_out_stride..(b + 1) * mat_out_stride];
            dispatch_2d_matmul(
                lhs_data, lhs_off, lhs_rs, lhs_cs, rhs_data, rhs_off, rhs_rs, rhs_cs, out_slice,
                plan.m, plan.k, plan.n, tier, parallel,
            );
            let _ = odom.advance_pair(batch_dims, l_bst, &mut lhs_off, r_bst, &mut rhs_off);
        }
        Ok(())
    })
}

/// Dispatched `linear` projection (`[..., in_features] x [out_features, in_features]^T (+ bias)`).
pub fn linear_with_config_into(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &mut [f32],
    config: ExecutionConfig,
) -> Result<()> {
    let tier = resolve_tier(config);
    if tier == KernelTier::ScalarReference {
        return scalar::linear_into(input, weight, bias, out);
    }
    let x_data = scalar::ensure_cpu_f32(input, "linear")?;
    let w_data = scalar::ensure_cpu_f32(weight, "linear")?;
    let (out_shape, out_features, in_features) = scalar::validate_linear(input, weight, bias)?;
    let out_numel = out_shape.checked_num_elements()?;
    if out.len() != out_numel || out_numel == 0 || in_features == 0 {
        return scalar::linear_into(input, weight, bias, out);
    }
    if !input.is_contiguous() || !weight.is_contiguous() || bias.is_some_and(|b| !b.is_contiguous())
    {
        return scalar::linear_into(input, weight, bias, out);
    }

    let outer_count = out_numel / out_features;
    let x_slice =
        &x_data[input.storage_offset()..input.storage_offset() + outer_count * in_features];
    let w_slice =
        &w_data[weight.storage_offset()..weight.storage_offset() + out_features * in_features];

    with_execution_pool(config, |parallel| {
        if outer_count == 1 {
            match tier {
                #[cfg(target_arch = "x86_64")]
                KernelTier::Avx2Fma => simd_x86::matvec_unit_rows(
                    w_slice,
                    in_features,
                    x_slice,
                    out,
                    out_features,
                    in_features,
                    parallel,
                ),
                #[cfg(target_arch = "aarch64")]
                KernelTier::ArmNeon => simd_arm::matvec_unit_rows(
                    w_slice,
                    in_features,
                    x_slice,
                    out,
                    out_features,
                    in_features,
                    parallel,
                ),
                _ => blocked::matvec_unit_rows_into(
                    w_slice,
                    in_features,
                    x_slice,
                    out,
                    out_features,
                    in_features,
                ),
            }
        } else {
            match tier {
                #[cfg(target_arch = "x86_64")]
                KernelTier::Avx2Fma => simd_x86::matmul_2d_transposed_rhs(
                    x_slice,
                    w_slice,
                    out,
                    outer_count,
                    in_features,
                    out_features,
                    parallel,
                ),
                #[cfg(target_arch = "aarch64")]
                KernelTier::ArmNeon => simd_arm::matmul_2d_transposed_rhs(
                    x_slice,
                    w_slice,
                    out,
                    outer_count,
                    in_features,
                    out_features,
                    parallel,
                ),
                _ => blocked::matmul_2d_transposed_rhs_into(
                    x_slice,
                    w_slice,
                    out,
                    outer_count,
                    in_features,
                    out_features,
                ),
            }
        }
    });

    if let Some(b) = bias {
        let b_data = scalar::ensure_cpu_f32(b, "linear")?;
        let b_slice = &b_data[b.storage_offset()..b.storage_offset() + out_features];
        for row in 0..outer_count {
            let row_slice = &mut out[row * out_features..(row + 1) * out_features];
            for (dst, &bv) in row_slice.iter_mut().zip(b_slice) {
                *dst += bv;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        KernelTier, axpy_f32_bf16_with_tier, axpy_f32_f16_with_tier, axpy_f32_i4_packed_with_tier,
        axpy_f32_i8_with_tier, detect_best_tier, dot_f32_bf16_with_tier, dot_f32_f16_with_tier,
        dot_f32_i4_packed_with_tier, dot_f32_i8_with_tier,
    };

    fn assert_close(actual: f32, expected: f32, tol: f32, ctx: &str) {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "{ctx}: actual={actual}, expected={expected}, diff={diff} > tol={tol}"
        );
    }

    fn make_q_and_out(len: usize) -> (Vec<f32>, Vec<f32>) {
        let q = (0..len)
            .map(|i| (f32::from(u8::try_from(i % 13).unwrap()) - 6.0) * 0.25)
            .collect();
        let out = (0..len)
            .map(|i| (f32::from(u8::try_from(i % 7).unwrap()) - 3.0) * 0.125)
            .collect();
        (q, out)
    }

    fn active_tiers() -> [KernelTier; 3] {
        [
            KernelTier::ScalarReference,
            KernelTier::BlockedSafe,
            detect_best_tier(),
        ]
    }

    #[test]
    fn i8_tiers_match_scalar() {
        let alpha = 0.375_f32;
        for len in 0..=67_usize {
            let (q, base_out) = make_q_and_out(len);
            let k_i8: Vec<i8> = (0..len)
                .map(|i| {
                    let v = i16::try_from((i * 19) % 255).unwrap() - 128;
                    i8::try_from(v).unwrap()
                })
                .collect();
            let ref_dot = dot_f32_i8_with_tier(&q, &k_i8, KernelTier::ScalarReference);
            let mut ref_axpy = base_out.clone();
            axpy_f32_i8_with_tier(alpha, &k_i8, &mut ref_axpy, KernelTier::ScalarReference);

            for tier in active_tiers() {
                assert_close(
                    dot_f32_i8_with_tier(&q, &k_i8, tier),
                    ref_dot,
                    1e-4,
                    &format!("dot_i8 len={len} tier={tier}"),
                );
                let mut out = base_out.clone();
                axpy_f32_i8_with_tier(alpha, &k_i8, &mut out, tier);
                for (i, (&actual, &expected)) in out.iter().zip(&ref_axpy).enumerate() {
                    assert_close(
                        actual,
                        expected,
                        1e-5,
                        &format!("axpy_i8 len={len} i={i} tier={tier}"),
                    );
                }
            }
        }
    }

    #[test]
    fn f16_tiers_match_scalar() {
        let alpha = 0.375_f32;
        for len in 0..=67_usize {
            let (q, base_out) = make_q_and_out(len);
            let k_bits: Vec<u16> = (0..len)
                .map(|i| {
                    let v = (f32::from(u8::try_from(i % 17).unwrap()) - 8.0) * 0.15;
                    half::f16::from_f32(v).to_bits()
                })
                .collect();
            let ref_dot = dot_f32_f16_with_tier(&q, &k_bits, KernelTier::ScalarReference);
            let mut ref_axpy = base_out.clone();
            axpy_f32_f16_with_tier(alpha, &k_bits, &mut ref_axpy, KernelTier::ScalarReference);

            for tier in active_tiers() {
                assert_close(
                    dot_f32_f16_with_tier(&q, &k_bits, tier),
                    ref_dot,
                    1e-4,
                    &format!("dot_f16 len={len} tier={tier}"),
                );
                let mut out = base_out.clone();
                axpy_f32_f16_with_tier(alpha, &k_bits, &mut out, tier);
                for (i, (&actual, &expected)) in out.iter().zip(&ref_axpy).enumerate() {
                    assert_close(
                        actual,
                        expected,
                        1e-5,
                        &format!("axpy_f16 len={len} i={i} tier={tier}"),
                    );
                }
            }
        }
    }

    #[test]
    fn bf16_tiers_match_scalar() {
        let alpha = 0.375_f32;
        for len in 0..=67_usize {
            let (q, base_out) = make_q_and_out(len);
            let k_bits: Vec<u16> = (0..len)
                .map(|i| {
                    let v = (f32::from(u8::try_from(i % 19).unwrap()) - 9.0) * 0.2;
                    half::bf16::from_f32(v).to_bits()
                })
                .collect();
            let ref_dot = dot_f32_bf16_with_tier(&q, &k_bits, KernelTier::ScalarReference);
            let mut ref_axpy = base_out.clone();
            axpy_f32_bf16_with_tier(alpha, &k_bits, &mut ref_axpy, KernelTier::ScalarReference);

            for tier in active_tiers() {
                assert_close(
                    dot_f32_bf16_with_tier(&q, &k_bits, tier),
                    ref_dot,
                    1e-4,
                    &format!("dot_bf16 len={len} tier={tier}"),
                );
                let mut out = base_out.clone();
                axpy_f32_bf16_with_tier(alpha, &k_bits, &mut out, tier);
                for (i, (&actual, &expected)) in out.iter().zip(&ref_axpy).enumerate() {
                    assert_close(
                        actual,
                        expected,
                        1e-5,
                        &format!("axpy_bf16 len={len} i={i} tier={tier}"),
                    );
                }
            }
        }
    }

    #[test]
    fn i4_packed_tiers_match_scalar() {
        let alpha = 0.375_f32;
        for len in 0..=67_usize {
            let (q, base_out) = make_q_and_out(len);
            let packed_len = len.div_ceil(2);
            let k_i4: Vec<u8> = (0..packed_len)
                .map(|j| {
                    let lo = u8::try_from((j * 3) % 16).unwrap();
                    let hi = if 2 * j + 1 < len {
                        u8::try_from((j * 7 + 5) % 16).unwrap()
                    } else {
                        8_u8
                    };
                    (lo & 0x0F) | ((hi & 0x0F) << 4)
                })
                .collect();
            let ref_dot = dot_f32_i4_packed_with_tier(&q, &k_i4, KernelTier::ScalarReference);
            let mut ref_axpy = base_out.clone();
            axpy_f32_i4_packed_with_tier(alpha, &k_i4, &mut ref_axpy, KernelTier::ScalarReference);

            for tier in active_tiers() {
                assert_close(
                    dot_f32_i4_packed_with_tier(&q, &k_i4, tier),
                    ref_dot,
                    1e-4,
                    &format!("dot_i4 len={len} tier={tier}"),
                );
                let mut out = base_out.clone();
                axpy_f32_i4_packed_with_tier(alpha, &k_i4, &mut out, tier);
                for (i, (&actual, &expected)) in out.iter().zip(&ref_axpy).enumerate() {
                    assert_close(
                        actual,
                        expected,
                        1e-5,
                        &format!("axpy_i4 len={len} i={i} tier={tier}"),
                    );
                }
            }
        }
    }
}
