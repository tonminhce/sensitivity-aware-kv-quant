# Project Mnemosyne — Learning Curriculum

Every major algorithm and systems component in Project Mnemosyne has a dedicated
mentor-grade study guide in `docs/learning/`.

## Mandatory 8-Part Structure for Every Guide

To ensure deep mechanical understanding rather than shallow code copying, each
document in this directory must explain:

1. **Mathematical Foundations** — Exact equations and derivations.
2. **Tensor Dimensions** — Input, weight, intermediate, and output shapes.
3. **Memory Representation** — Byte layouts, strides, alignments, and block packing.
4. **Numerical Stability** — Overflow/underflow risks, accumulation width, epsilon guards.
5. **Computational Complexity** — Exact FLOP counts and asymptotic scaling.
6. **Memory Bandwidth Implications** — Bytes moved vs arithmetic intensity (roofline analysis).
7. **Hardware-Specific Optimization Opportunities** — x86-64 AVX2/FMA vs Apple Silicon NEON & Metal.
8. **Trade-Offs (Speed, Memory, Accuracy)** — Concrete engineering compromises.

## Curriculum Index

- [00 — Memory Roofline & Strided Tensor Layouts](00-memory-roofline-and-tensor-layouts.md) *(Phase 0 — Active)*
- [01 — Tensor Storage, Views, Reference Counting, & Memory Accounting](01-tensor-storage-and-arenas.md) *(Phase 1 — Active)*
- [02 — Scalar Tensor Operators, Numerical Stability, and Arithmetic Intensity](02-scalar-tensor-operators.md) *(Phase 2A — Active)*
- [02b — Batched Matmul, Causal Masking, GQA, and Scaled Dot-Product Attention](02b-batched-matmul-masking-and-attention.md) *(Phase 2B — Active)*
- [03a — Profiling, Cache Blocking, Memory Locality, and Scratch Workspaces](03a-profiling-cache-blocking-and-locality.md) *(Phase 3A — Active)*
- [03b — AVX2+FMA, ARM64 NEON, Runtime Dispatch, and Hybrid-Core Parallelism](03b-simd-avx2-neon-and-dispatch.md) *(Phase 3B — Active)*
- [04 — Explicit Transformer Architecture, Residual Stream, SwiGLU, and KV Cache](04-transformer-architecture-and-kv-cache.md) *(Phase 4 — Active)*
- [05 — Model Loading, BPE Tokenization, and Autoregressive Generation](05-model-loading-tokenization-and-generation.md) *(Phase 5 — Active)*
- [06 — Apple Metal Compute Shaders & Unified Memory](06-apple-metal-unified-memory-and-gpu-kernels.md) *(Phase 6 — Portable Active; M4 Hardware Pending)*
- [07 — Weight Quantization (`Q8_0`, `Q4_0`, `Q6_K`), Native Low-Precision, and GGUF](07-quantization-q8-q4-and-gguf-formats.md) *(Phase 7 — Active)*
- [07b — Quantized GEMM, 64-Byte `Q8ActBlock` Activations, and AVX2/NEON `Q6_K` Kernels](07b-quantized-gemm-and-q6k-kernels.md) *(Milestone 3 P0 — Active)*
- [08 — IO-Aware Tiled Online-Softmax Attention (`FlashAttention-2` Style)](08-io-aware-tiled-online-softmax-attention.md) *(Phase 8 — Active)*
- [09 — Paged, Prefix-Cached, Quantized/KIVI, & SnapKV Caches + Policy Interfaces](09-paged-prefix-quantized-and-snapkv-caches.md) *(Phase 9A–9D — Active)*
- [10 — Closed-Loop Adaptive Memory Budgeting, `Int8KInt4V`, Pyramid KV, & SIMD KV Attention](10-adaptive-memory-budgeting-and-mixed-kv.md) *(Phase 12 — Active)*
- [10b — Conditioned KV Quantization: Fixed Maps Before a Per-Token Quantizer](10b-conditioned-kv-quantization.md) *(Exploratory)*
- `11 — Graph Fusion, Speculative Decoding, & Continuous Batching` *(Phases 13–15 — Planned)*
