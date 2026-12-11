//! Cross-platform verification for Stage M2.4 (`mnemosyne-metal`).
//!
//! Confirms zero silent CPU fallback on non-macOS hosts, valid embedded MSL kernel
//! entry points, and RAII `MemoryLedger` + transfer telemetry invariants.
//! Actual Apple Silicon GPU execution is explicitly marked `Pending (macOS ARM64)`.

use std::sync::Arc;

use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError};
use mnemosyne_metal::{
    EXPECTED_KERNEL_NAMES, MetalAllocationGuard, MetalCapabilities, MetalStorageMode,
    MetalTransferStats, is_metal_backend_compiled, require_metal_device,
    verify_embedded_msl_catalog,
};

#[test]
fn metal_embedded_msl_catalog_and_no_silent_cpu_fallback() {
    let kernels = verify_embedded_msl_catalog().expect("MSL kernel catalog valid");
    assert_eq!(kernels.len(), EXPECTED_KERNEL_NAMES.len());

    let caps = MetalCapabilities::probe();
    if is_metal_backend_compiled() {
        // Real device probe expected on Apple Silicon macOS with `--features metal`.
        let _ = caps.device_name;
    } else {
        assert!(!caps.available);
        let err = require_metal_device(0).unwrap_err();
        assert!(matches!(err, MnemosyneError::UnsupportedDevice { .. }));
    }
}

#[test]
fn metal_ledger_guards_and_transfer_telemetry() {
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::new(1024)));
    let guard = MetalAllocationGuard::try_reserve(
        512,
        MetalStorageMode::Private,
        MemoryCategory::Weights,
        &ledger,
    )
    .expect("reserve 512 B private Metal buffer");
    assert_eq!(guard.reserved_bytes(), 512);
    assert_eq!(guard.storage_mode(), MetalStorageMode::Private);
    assert_eq!(ledger.snapshot().unwrap().weights_bytes, 512);

    let over = MetalAllocationGuard::try_reserve(
        768,
        MetalStorageMode::Shared,
        MemoryCategory::KvCache,
        &ledger,
    )
    .unwrap_err();
    assert!(matches!(over, MnemosyneError::MemoryBudgetExceeded { .. }));

    drop(guard);
    assert_eq!(ledger.snapshot().unwrap().total_bytes, 0);

    let stats = MetalTransferStats::new();
    stats.record_h2d(4096);
    stats.record_dispatch();
    stats.record_dispatch();
    stats.record_commit();
    stats.record_d2h(256);
    let snap = stats.snapshot();
    assert_eq!(snap.host_to_gpu_bytes, 4096);
    assert_eq!(snap.gpu_to_host_bytes, 256);
    assert_eq!(snap.dispatched_kernels, 2);
    assert_eq!(snap.command_commits, 1);
}
