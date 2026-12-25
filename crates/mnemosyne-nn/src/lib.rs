//! Explicit decoder-only Transformer architecture and managed KV cache (Phase 4).

pub mod config;
pub mod kv;
pub mod kv_cache;
pub mod modules;
pub mod policy;

pub use config::{ModelArchitecture, TransformerConfig};
pub use kv::{
    BlockPool, BlockPoolConfig, CompressionTelemetry, KvCacheConfig, KvConditioner, KvMode,
    KvPrecision, KvPrecisionSchedule, KvRuntimeStats, KvSelectionStatistic, LayerKvRange,
    ManagedKvCache, PagedKvSession, PrefixCache, PrefixCacheStats, QuantizedKvBytes,
    QuantizedLayerKvCache, SequenceBlockTable, SnapKvConfig, SnapKvLayerKvCache,
    schedule_from_dynamic_range, schedule_from_statistic, selected_layers,
};
pub use kv_cache::{AttentionMode, KvCache, LayerKvCache};
pub use modules::{
    DecoderLayer, Embedding, ForwardProfile, ForwardTrace, GroupedQueryAttention, Linear, RmsNorm,
    SwiGluMlp, TransformerModel, WeightMatrix,
};
pub use policy::{
    ExecutionPlanRecommendation, KernelCapabilityMetadata, KvQualityCalibration,
    MemoryBudgetSnapshot, MemoryPolicyAdvisor, PolicyTelemetry, QualityCalibration,
    QualityConstraints, StaticPolicyAdvisor, WorkloadCharacteristics,
};
