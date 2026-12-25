//! Unified Phase 9 KV-cache subsystem (`Contiguous`, `Paged`, `Prefix`, `Quantized`/`KIVI`, `SnapKV`).

mod conditioner;
mod config;
mod managed;
mod online_softmax;
pub mod paged;
pub mod prefix;
pub mod quantized;
mod query_stats;
pub mod range;
mod schedule;
pub mod snapkv;

pub use conditioner::{ConditionerMap, KvConditioner};
pub use config::{KvCacheConfig, KvMode};
pub use managed::{KvRuntimeStats, ManagedKvCache};
pub use paged::{BlockPool, BlockPoolConfig, PagedKvSession, SequenceBlockTable};
pub use prefix::{PrefixCache, PrefixCacheStats};
pub use quantized::{KvPrecision, MidBits, QuantizedKvBytes, QuantizedLayerKvCache};
pub use range::{
    KvSelectionStatistic, LayerKvRange, schedule_from_dynamic_range, schedule_from_statistic,
    selected_layers,
};
pub use schedule::{KvPrecisionSchedule, MAX_TRACKED_LAYERS};
pub use snapkv::{CompressionTelemetry, SnapKvConfig, SnapKvLayerKvCache};
