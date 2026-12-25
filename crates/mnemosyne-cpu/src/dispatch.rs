//! Hardware-aware runtime dispatch and thread-pool execution configuration (Phase 3B).
//!
//! Keeps [`crate::kernels::scalar`] intact as the Tier-2 numerical reference while
//! routing public [`crate::ops`] and [`dot_f32`] / [`axpy_f32`] calls to the
//! selected [`KernelTier`] (`Avx2Fma`, `ArmNeon`, `BlockedSafe`, or `ScalarReference`).

use std::fmt;
use std::sync::{Mutex, OnceLock, RwLock};

use mnemosyne_core::{LayoutOdometer, Result, Tensor};
use rayon::prelude::*;

use crate::kernels::scalar::{RopeConfig, RopePairing, RopePositions};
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
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon && cached_cpu_features().neon {
        return simd_arm::dot_f32_f16(q, k_bits);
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
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon && cached_cpu_features().neon {
        simd_arm::axpy_f32_f16(alpha, v_bits, out);
        return;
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

/// Whether [`dot_f32_tile`] and [`axpy_f32_tile`] reproduce the low-precision row kernels
/// (`dot_f32_i8_with_tier`, `axpy_f32_i4_packed_with_tier`, ...) bit for bit under `tier`,
/// given rows of `width` decoded floats.
pub fn tile_kernels_available(tier: KernelTier, width: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    if tier == KernelTier::Avx2Fma {
        let f = cached_cpu_features();
        return f.avx2 && f.fma && width > 0 && width % 16 == 0;
    }
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon {
        return cached_cpu_features().neon && width > 0 && width % 16 == 0;
    }
    let _ = (tier, width);
    false
}

/// Computes `scores[r] = q . rows[r]` for consecutive decoded rows of `q.len()` floats.
///
/// Requires [`tile_kernels_available`]; without it the portable loop is used, whose rounding
/// differs from the row kernels.
pub fn dot_f32_tile(q: &[f32], rows: &[f32], scores: &mut [f32]) {
    assert_eq!(
        rows.len(),
        q.len() * scores.len(),
        "dot_f32_tile length mismatch"
    );
    #[cfg(target_arch = "x86_64")]
    if tile_kernels_available(KernelTier::Avx2Fma, q.len()) {
        simd_x86::dot_f32_tile(q, rows, scores);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if tile_kernels_available(KernelTier::ArmNeon, q.len()) {
        simd_arm::dot_f32_tile(q, rows, scores);
        return;
    }
    for (score, row) in scores.iter_mut().zip(rows.chunks_exact(q.len())) {
        *score = q.iter().zip(row).map(|(&a, &b)| a * b).sum();
    }
}

/// Computes `out += alpha * rows[r]` for each `(r, alpha)` in `terms`, in order.
///
/// Same requirement as [`dot_f32_tile`].
pub fn axpy_f32_tile(terms: &[(usize, f32)], rows: &[f32], out: &mut [f32]) {
    let width = out.len();
    assert!(
        terms.iter().all(|&(r, _)| (r + 1) * width <= rows.len()),
        "axpy_f32_tile row out of range"
    );
    #[cfg(target_arch = "x86_64")]
    if tile_kernels_available(KernelTier::Avx2Fma, width) {
        simd_x86::axpy_f32_tile(terms, rows, out);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if tile_kernels_available(KernelTier::ArmNeon, width) {
        simd_arm::axpy_f32_tile(terms, rows, out);
        return;
    }
    for &(r, alpha) in terms {
        for (dst, &v) in out.iter_mut().zip(&rows[r * width..]) {
            *dst += alpha * v;
        }
    }
}

/// Smallest output for which elementwise kernels are split across threads.
const PARALLEL_ELEMENTWISE_MIN: usize = 1 << 15;
/// Elements per parallel elementwise task.
const ELEMENTWISE_CHUNK: usize = 1 << 13;

/// Runs `kernel(first_index, chunk)` over consecutive chunks of `out`, in parallel for large
/// outputs. The kernel must compute each element (or row of `chunk` elements) independently,
/// so the split does not change any result.
fn for_each_chunk<F>(config: ExecutionConfig, out: &mut [f32], chunk: usize, kernel: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    if out.len() < PARALLEL_ELEMENTWISE_MIN {
        kernel(0, out);
        return;
    }
    with_execution_pool(config, |parallel| {
        if parallel {
            out.par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(i, part)| kernel(i * chunk, part));
        } else {
            kernel(0, out);
        }
    });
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
        for_each_chunk(config, out, ELEMENTWISE_CHUNK, |i, part| {
            let end = i + part.len();
            simd_x86::add_contig(&a_s[i..end], &b_s[i..end], part);
        });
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
        for_each_chunk(config, out, ELEMENTWISE_CHUNK, |i, part| {
            let end = i + part.len();
            simd_x86::mul_contig(&a_s[i..end], &b_s[i..end], part);
        });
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
        let rows = ELEMENTWISE_CHUNK.div_ceil(last_dim);
        for_each_chunk(config, out, rows * last_dim, |i, part| {
            let x = &x_all[i..i + part.len()];
            simd_x86::rmsnorm_contig(x, w_slice, eps, part, part.len() / last_dim, last_dim);
        });
        return Ok(());
    }
    #[cfg(target_arch = "aarch64")]
    if tier == KernelTier::ArmNeon {
        simd_arm::rmsnorm_contig(x_all, w_slice, eps, out, outer_count, last_dim);
        return Ok(());
    }
    blocked::rmsnorm_fast_into(input, weight, eps, out)
}

/// Dispatched `SiLU`, applying the scalar function in parallel for large contiguous inputs.
pub fn silu_with_config_into(
    input: &Tensor,
    out: &mut [f32],
    config: ExecutionConfig,
) -> Result<()> {
    let numel = input.numel();
    if resolve_tier(config) == KernelTier::ScalarReference
        || !input.is_contiguous()
        || out.len() != numel
    {
        return scalar::silu_into(input, out);
    }
    let src = scalar::ensure_cpu_f32(input, "silu")?;
    let x = &src[input.storage_offset()..input.storage_offset() + numel];
    for_each_chunk(config, out, ELEMENTWISE_CHUNK, |i, part| {
        let end = i + part.len();
        for (dst, &v) in part.iter_mut().zip(&x[i..end]) {
            *dst = scalar::silu_f32(v);
        }
    });
    Ok(())
}

/// Dispatched `RoPE`: evaluates the rotation table once, then rotates the heads in parallel.
///
/// Every angle and product is computed as in [`scalar::rope_into`], which remains the
/// reference and handles the layouts that this path does not (position IDs, other pairings,
/// strided last axes).
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn rope_with_config_into(
    input: &Tensor,
    positions: RopePositions<'_>,
    rope: RopeConfig,
    out: &mut [f32],
    config: ExecutionConfig,
) -> Result<()> {
    let st = input.strides().as_slice();
    let RopePositions::Offset(start) = positions else {
        return scalar::rope_into(input, positions, rope, out);
    };
    if resolve_tier(config) == KernelTier::ScalarReference
        || rope.pairing != RopePairing::SplitHalf
        || st.len() != 4
        || st[3] != 1
        || out.len() != input.numel()
        || out.len() < PARALLEL_ELEMENTWISE_MIN
    {
        return scalar::rope_into(input, positions, rope, out);
    }
    let src = scalar::ensure_cpu_f32(input, "rope")?;
    let (_, n_heads, seq_len, head_dim) = scalar::validate_rope(input, positions, rope)?;
    let half = rope.rotary_dim / 2;
    let theta = f64::from(rope.base_theta);
    let mscale = if rope.attention_scaling > 0.0 && rope.attention_scaling.is_finite() {
        f64::from(rope.attention_scaling)
    } else {
        1.0
    };
    let inv_freq: Vec<f64> = (0..half)
        .map(|j| theta.powf(-2.0 * (j as f64) / (rope.rotary_dim as f64)))
        .collect();
    // Row `s` holds `cos_0..cos_{half-1}` followed by `sin_0..sin_{half-1}`.
    let mut table = vec![0.0_f32; seq_len * 2 * half];
    let fill_row = |s: usize, row: &mut [f32]| {
        let (cos, sin) = row.split_at_mut(half);
        for ((c, n), &f) in cos.iter_mut().zip(sin).zip(&inv_freq) {
            let angle = ((start + s) as f64) * f;
            *c = (angle.cos() * mscale) as f32;
            *n = (angle.sin() * mscale) as f32;
        }
    };
    let rotate_head = |table: &[f32], idx: usize, head: &mut [f32]| {
        let base = input.storage_offset() + (idx / n_heads) * st[0] + (idx % n_heads) * st[1];
        for (s, dst) in head.chunks_exact_mut(head_dim).enumerate() {
            let x = &src[base + s * st[2]..base + s * st[2] + head_dim];
            let (cos, sin) = table[s * 2 * half..(s + 1) * 2 * half].split_at(half);
            let (x1, rest) = x.split_at(half);
            let x2 = &rest[..half];
            let (d1, d_rest) = dst.split_at_mut(half);
            for j in 0..half {
                d1[j] = x1[j] * cos[j] - x2[j] * sin[j];
                d_rest[j] = x2[j] * cos[j] + x1[j] * sin[j];
            }
            d_rest[half..].copy_from_slice(&rest[half..]);
        }
    };
    with_execution_pool(config, |parallel| {
        if parallel {
            table
                .par_chunks_mut(2 * half)
                .enumerate()
                .for_each(|(s, row)| fill_row(s, row));
            out.par_chunks_mut(seq_len * head_dim)
                .enumerate()
                .for_each(|(i, head)| rotate_head(&table, i, head));
        } else {
            for (s, row) in table.chunks_mut(2 * half).enumerate() {
                fill_row(s, row);
            }
            for (i, head) in out.chunks_mut(seq_len * head_dim).enumerate() {
                rotate_head(&table, i, head);
            }
        }
    });
    Ok(())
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

    fn wave(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = u16::try_from((i * 7919) % 4001).unwrap();
                (f32::from(x) - 2000.0) * 0.0017
            })
            .collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Inputs above the parallel threshold must give the same bits as the serial kernels.
    #[test]
    fn parallel_elementwise_kernels_match_serial_bits() {
        use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, Tensor};
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let cat = MemoryCategory::Activations;
        let (rows, dim) = (37, 2048);
        let n = rows * dim;
        assert!(n > super::PARALLEL_ELEMENTWISE_MIN);
        let x = Tensor::from_vec(wave(n), [rows, dim], cat, &ledger).unwrap();
        let mut shifted = wave(n + 13);
        let y = Tensor::from_vec(shifted.split_off(13), [rows, dim], cat, &ledger).unwrap();
        let w = Tensor::from_vec(wave(dim), [dim], cat, &ledger).unwrap();
        let config = super::ExecutionConfig {
            num_threads: Some(4),
            ..super::ExecutionConfig::default()
        };
        let (mut fast, mut slow) = (vec![0.0_f32; n], vec![0.0_f32; n]);

        super::silu_with_config_into(&x, &mut fast, config).unwrap();
        super::scalar::silu_into(&x, &mut slow).unwrap();
        assert_eq!(bits(&fast), bits(&slow), "silu");
        super::add_with_config_into(&x, &y, &mut fast, config).unwrap();
        super::scalar::add_into(&x, &y, &mut slow).unwrap();
        assert_eq!(bits(&fast), bits(&slow), "add");
        super::mul_with_config_into(&x, &y, &mut fast, config).unwrap();
        super::scalar::mul_into(&x, &y, &mut slow).unwrap();
        assert_eq!(bits(&fast), bits(&slow), "mul");

        super::rmsnorm_with_config_into(&x, Some(&w), 1e-6, &mut fast, config).unwrap();
        for (r, row) in slow.chunks_exact_mut(dim).enumerate() {
            let one = Tensor::from_vec(
                wave(n)[r * dim..(r + 1) * dim].to_vec(),
                [1, dim],
                cat,
                &ledger,
            );
            super::rmsnorm_with_config_into(&one.unwrap(), Some(&w), 1e-6, row, config).unwrap();
        }
        assert_eq!(bits(&fast), bits(&slow), "rmsnorm");
    }

    #[test]
    fn parallel_rope_matches_scalar_bits() {
        use super::{RopeConfig, RopePairing, RopePositions};
        use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, Tensor};
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let cat = MemoryCategory::Activations;
        let (seq, heads, hd) = (61, 12, 64);
        let n = seq * heads * hd;
        // `[1, seq, heads, hd]` transposed to `[1, heads, seq, hd]`, as in the attention block.
        let x = Tensor::from_vec(wave(n), [1, seq, heads, hd], cat, &ledger)
            .unwrap()
            .transpose(1, 2)
            .unwrap();
        for rotary_dim in [64, 48] {
            let rope = RopeConfig {
                rotary_dim,
                base_theta: 1_000_000.0,
                pairing: RopePairing::SplitHalf,
                attention_scaling: 1.19,
            };
            let config = super::ExecutionConfig {
                num_threads: Some(4),
                ..super::ExecutionConfig::default()
            };
            let (mut fast, mut slow) = (vec![0.0_f32; n], vec![0.0_f32; n]);
            let pos = RopePositions::Offset(777);
            super::rope_with_config_into(&x, pos, rope, &mut fast, config).unwrap();
            super::scalar::rope_into(&x, pos, rope, &mut slow).unwrap();
            assert_eq!(bits(&fast), bits(&slow), "rotary_dim {rotary_dim}");
        }
    }

    #[test]
    fn tile_kernels_match_row_kernels_bits() {
        let tier = detect_best_tier();
        for width in [16_usize, 48, 128] {
            if !super::tile_kernels_available(tier, width) {
                continue;
            }
            let n_rows = 9;
            let q = wave(width);
            let packed: Vec<u8> = (0..n_rows * width / 2)
                .map(|i| u8::try_from(i * 89 % 256).unwrap())
                .collect();
            let mut rows = vec![0.0_f32; n_rows * width];
            for (row, p) in rows
                .chunks_exact_mut(width)
                .zip(packed.chunks_exact(width / 2))
            {
                axpy_f32_i4_packed_with_tier(1.0, p, row, tier);
            }
            let mut scores = vec![0.0_f32; n_rows];
            super::dot_f32_tile(&q, &rows, &mut scores);
            let mut serial_out = wave(width);
            let mut tile_out = serial_out.clone();
            let mut terms = Vec::new();
            for (r, p) in packed.chunks_exact(width / 2).enumerate() {
                let dot = dot_f32_i4_packed_with_tier(&q, p, tier);
                assert_eq!(scores[r].to_bits(), dot.to_bits(), "row {r}");
                if r != 4 {
                    axpy_f32_i4_packed_with_tier(dot * 0.01, p, &mut serial_out, tier);
                    terms.push((r, dot * 0.01));
                }
            }
            super::axpy_f32_tile(&terms, &rows, &mut tile_out);
            assert_eq!(bits(&tile_out), bits(&serial_out), "width {width}");

            // The other encodings must use the same lanes.
            let ints: Vec<i8> = packed.iter().map(|&b| b.cast_signed()).collect();
            let halves: Vec<u16> = wave(width)
                .iter()
                .map(|&x| half::f16::from_f32(x).to_bits())
                .collect();
            let brains: Vec<u16> = wave(width)
                .iter()
                .map(|&x| half::bf16::from_f32(x).to_bits())
                .collect();
            let mut row = vec![0.0_f32; width];
            let mut score = [0.0_f32];
            axpy_f32_i8_with_tier(1.0, &ints[..width], &mut row, tier);
            super::dot_f32_tile(&q, &row, &mut score);
            let dot = dot_f32_i8_with_tier(&q, &ints[..width], tier);
            assert_eq!(score[0].to_bits(), dot.to_bits(), "i8 width {width}");
            row.fill(0.0);
            axpy_f32_f16_with_tier(1.0, &halves, &mut row, tier);
            super::dot_f32_tile(&q, &row, &mut score);
            let dot = dot_f32_f16_with_tier(&q, &halves, tier);
            assert_eq!(score[0].to_bits(), dot.to_bits(), "f16 width {width}");
            row.fill(0.0);
            axpy_f32_bf16_with_tier(1.0, &brains, &mut row, tier);
            super::dot_f32_tile(&q, &row, &mut score);
            let dot = dot_f32_bf16_with_tier(&q, &brains, tier);
            assert_eq!(score[0].to_bits(), dot.to_bits(), "bf16 width {width}");
        }
    }
}
