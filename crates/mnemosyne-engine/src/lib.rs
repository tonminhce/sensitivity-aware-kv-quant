//! Closed-loop adaptive memory budgeting controller and session runner
//! (`Phase 12`).
//!
//! Coordinates [`AdaptiveMemoryController`] and [`AdaptiveSession`] to monitor
//! live [`mnemosyne_core::MemoryLedger`] occupancy and projected delta demand,
//! dynamically adjusting chunked prefill size, tiled online-softmax attention,
//! paged block reclamation, layer-by-layer KV precision transcoding, and
//! opt-in `SnapKV` retention under strict [`mnemosyne_nn::QualityConstraints`].

pub mod controller;
pub mod session;

pub use controller::{
    AdaptationAction, AdaptationEvent, AdaptiveControllerConfig, AdaptiveMemoryController,
    LadderOrdering, PressureLevel, PressureMetric,
};
pub use session::{AdaptiveRunReport, AdaptiveSession};
