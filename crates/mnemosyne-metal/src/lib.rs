//! Apple Metal GPU compute backend for Project Mnemosyne (Phase 6 & 7).
//!
//! This crate exposes a portable cross-platform API on all hosts (Windows, Linux,
//! macOS): querying capabilities, reserving Metal buffers in [`MemoryLedger`],
//! accounting CPU↔GPU transfers, inspecting the embedded Metal Shading Language
//! (`shaders/mnemosyne_kernels.metal`) catalog, and returning explicit
//! [`MnemosyneError::UnsupportedDevice`] errors whenever Metal execution is
//! requested on non-macOS hosts—never falling back silently to CPU.
//!
//! Real GPU dispatch behind `#[cfg(all(target_os = "macos", feature = "metal"))]`
//! requires verification on physical Apple Silicon (`Mac mini M4`).

use std::sync::{
    Arc,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

use mnemosyne_core::{
    Device, MemoryCategory, MemoryLedger, MemoryReservation, MnemosyneError, Result,
};

#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod backend_macos;

/// Returns `true` only when compiled on macOS with the `metal` feature enabled.
#[must_use]
pub const fn is_metal_backend_compiled() -> bool {
    cfg!(all(target_os = "macos", feature = "metal"))
}

/// Embedded Apple Metal compute kernel source (`shaders/mnemosyne_kernels.metal`).
pub const MSL_KERNELS_SOURCE: &str = include_str!("../shaders/mnemosyne_kernels.metal");

/// Canonical entry-point names expected in `MSL_KERNELS_SOURCE`.
pub const EXPECTED_KERNEL_NAMES: &[&str] = &[
    "add_f32",
    "mul_f32",
    "silu_f32",
    "rmsnorm_f32",
    "softmax_f32",
    "rope_split_half_f32",
    "rope_interleaved_f32",
    "matmul_f32",
    "matvec_f32",
    "matvec_f16_f32",
    "matvec_bf16_f32",
    "matvec_q8_0_f32",
    "matvec_q4_0_f32",
    "kv_cache_append_f32",
    "gqa_sdpa_decode_f32",
    "gqa_tiled_attention_f32",
];

/// Metal resource storage mode mapping Apple Silicon unified memory semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalStorageMode {
    /// Unified CPU+GPU shared memory (`MTLResourceStorageModeShared`): zero-copy staging
    /// on Apple Silicon where CPU writes and GPU reads map to the same physical pages.
    Shared,
    /// GPU-private memory (`MTLResourceStorageModePrivate`): fastest GPU bandwidth for
    /// long-lived intermediates, KV cache pages, or private weight copies.
    Private,
}

/// Host Metal runtime availability and verified hardware metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalCapabilities {
    /// Whether physical Metal execution is compiled & available on this host.
    pub available: bool,
    /// Host device name if initialized on Apple Silicon, or diagnostic status on other OSes.
    pub device_name: String,
    /// Whether the target GPU uses unified CPU+GPU memory.
    pub unified_memory: bool,
    /// Number of MSL compute kernels present in `MSL_KERNELS_SOURCE`.
    pub kernel_count: usize,
    /// Verification note distinguishing portable compile vs physical Apple Silicon testing.
    pub verification_status: &'static str,
}

impl MetalCapabilities {
    /// Probes Metal backend status without silently falling back to CPU execution.
    pub fn probe() -> Self {
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            backend_macos::probe_capabilities()
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        {
            Self {
                available: false,
                device_name: "unavailable-on-host".to_string(),
                unified_memory: false,
                kernel_count: EXPECTED_KERNEL_NAMES.len(),
                verification_status: if cfg!(target_os = "macos") {
                    "Pending (build with --features metal on Apple Silicon)"
                } else {
                    "Unsupported on non-macOS host (no silent CPU fallback)"
                },
            }
        }
    }
}

/// Atomic CPU↔GPU transfer, buffer lifetime, and command-batch telemetry.
#[derive(Debug, Default)]
pub struct MetalTransferStats {
    host_to_gpu_bytes: AtomicUsize,
    gpu_to_host_bytes: AtomicUsize,
    dispatched_kernels: AtomicU64,
    command_commits: AtomicU64,
}

/// Immutable point-in-time snapshot of [`MetalTransferStats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalTransferSnapshot {
    /// Cumulative bytes copied or mapped CPU -> GPU.
    pub host_to_gpu_bytes: usize,
    /// Cumulative bytes copied GPU -> CPU (e.g., sampled logits/tokens).
    pub gpu_to_host_bytes: usize,
    /// Total compute dispatches encoded into command buffers.
    pub dispatched_kernels: u64,
    /// Total Metal command buffer commits + synchronization barriers.
    pub command_commits: u64,
}

impl MetalTransferStats {
    /// Creates zeroed transfer accounting counters.
    pub const fn new() -> Self {
        Self {
            host_to_gpu_bytes: AtomicUsize::new(0),
            gpu_to_host_bytes: AtomicUsize::new(0),
            dispatched_kernels: AtomicU64::new(0),
            command_commits: AtomicU64::new(0),
        }
    }

    /// Records CPU->GPU staging or upload bytes.
    pub fn record_h2d(&self, bytes: usize) {
        self.host_to_gpu_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Records GPU->CPU readback bytes.
    pub fn record_d2h(&self, bytes: usize) {
        self.gpu_to_host_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Records compute kernel dispatch encoding (batched into a command buffer).
    pub fn record_dispatch(&self) {
        self.dispatched_kernels.fetch_add(1, Ordering::Relaxed);
    }

    /// Records command-buffer submission / synchronization point.
    pub fn record_commit(&self) {
        self.command_commits.fetch_add(1, Ordering::Relaxed);
    }

    /// Captures a consistent snapshot of transfer and dispatch telemetry.
    pub fn snapshot(&self) -> MetalTransferSnapshot {
        MetalTransferSnapshot {
            host_to_gpu_bytes: self.host_to_gpu_bytes.load(Ordering::Relaxed),
            gpu_to_host_bytes: self.gpu_to_host_bytes.load(Ordering::Relaxed),
            dispatched_kernels: self.dispatched_kernels.load(Ordering::Relaxed),
            command_commits: self.command_commits.load(Ordering::Relaxed),
        }
    }
}

/// Tracks a logical Metal buffer allocation inside [`MemoryLedger`] with RAII cleanup.
#[derive(Debug)]
pub struct MetalAllocationGuard {
    storage_mode: MetalStorageMode,
    reservation: MemoryReservation,
}

impl MetalAllocationGuard {
    /// Reserves `bytes` in `ledger` for a Metal GPU buffer (returns `MemoryBudgetExceeded`
    /// before hardware buffer allocation if `bytes` exceeds the budget).
    pub fn try_reserve(
        bytes: usize,
        storage_mode: MetalStorageMode,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Self> {
        let reservation = ledger.try_reserve(category, bytes)?;
        Ok(Self {
            storage_mode,
            reservation,
        })
    }

    /// Configured Metal resource storage mode.
    pub const fn storage_mode(&self) -> MetalStorageMode {
        self.storage_mode
    }

    /// Reserved bytes tracked in `MemoryLedger`.
    pub const fn reserved_bytes(&self) -> usize {
        self.reservation.reserved_bytes()
    }
}

/// Ensures physical Metal execution is active on the current host, or returns
/// an explicit [`MnemosyneError::UnsupportedDevice`] error (no silent CPU fallback).
pub fn require_metal_device(device_index: usize) -> Result<()> {
    let caps = MetalCapabilities::probe();
    if !caps.available {
        return Err(MnemosyneError::UnsupportedDevice {
            device: Device::Metal {
                index: device_index,
            },
            reason: "Apple Metal execution is only available on macOS Apple Silicon built with `--features metal` (no silent CPU fallback)",
        });
    }
    Ok(())
}

/// Validates that every expected compute kernel entry point exists in [`MSL_KERNELS_SOURCE`].
pub fn verify_embedded_msl_catalog() -> Result<Vec<&'static str>> {
    let mut missing = Vec::new();
    for &name in EXPECTED_KERNEL_NAMES {
        if !MSL_KERNELS_SOURCE.contains(name) {
            missing.push(name);
        }
    }
    if !missing.is_empty() {
        return Err(MnemosyneError::InvalidParameter {
            name: "msl_kernels",
            reason: format!("missing MSL kernel entry points: {missing:?}"),
        });
    }
    Ok(EXPECTED_KERNEL_NAMES.to_vec())
}
