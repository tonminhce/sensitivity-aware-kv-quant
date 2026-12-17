# Project Mnemosyne

## The Workshop Paper

This repository also carries a **workshop paper** built from the committed
measurement artifacts:

- **Working title:** *Where Should the Bits Go? One-Pass Layer Sensitivity
  Estimation from Existing KV-Cache Quantization Scales*
- **Central question:** can existing quantization metadata predict layer-wise
  KV-cache sensitivity without gradients, attention-map extraction, or
  configuration search?
- **Source:** [`paper/workshop_draft.tex`](paper/workshop_draft.tex) — a 4-page
  main body plus references and an appendix
- **Compiled PDF:** [`paper/build/workshop_draft.pdf`](paper/build/workshop_draft.pdf)
- **Evidence index:** [`research/RESULTS.md`](research/RESULTS.md), whose
  Workshop Executive Summary opens with the claims that answer the central
  question, each with its artifact and its section
- **Rebuild:** `python paper/build_paper.py` (it regenerates every figure and
  table from the artifacts and **fails if a number in the paper has drifted**
  from the artifact it comes from)

Every number in the paper is checked against its artifact by
`research/check_paper_claims.py`, which is wired into the build.

> A research-grade, memory-aware, observable LLM inference runtime written from scratch in Rust for commodity hardware.

Project Mnemosyne is an educational and research-driven systems engineering project focused on understanding and advancing LLM inference internals—tensor memory layouts, numerical stability, SIMD/GPU kernel execution, KV cache compression, and **adaptive inference under strict memory budgets**—without wrapping `llama.cpp` or relying on Python in the production runtime.

## Mission & Core Principles

- **Rust-first, CPU-first:** Portable scalar reference implementations first, followed by explicit x86-64/ARM64 SIMD kernels and optional Apple Metal acceleration.
- **Correctness before optimization:** Every operator and transformer block is verified against a deterministic PyTorch oracle (`reference-python/`) and scalar Rust reference.
- **Explicit everything:** Tensor shapes, strides, data types, device placement, memory budgets, and numerical errors are always explicit—never silently truncated or hidden behind magic defaults.
- **Memory as a first-class constraint:** Every allocation passes through `MemoryLedger` so the runtime can enforce hard memory ceilings and adapt precision, KV retention, tiling, and placement.
- **Reproducible science:** Zero fabricated benchmarks, zero unverified novelty claims, and full session-to-session continuity via `DEVLOG.md` and ADRs.

## Dual-Machine Target Hardware

Development alternates between two independent 16 GB machines (not clustered):

| Profile | Machine | CPU / ISA | Memory | GPU |
| :--- | :--- | :--- | :--- | :--- |
| **Home** | Apple Mac mini M4 | ARM64 (Apple Silicon, NEON/FP16/DotProd) | 16 GB unified memory | Apple Metal GPU (Phase 6+) |
| **Work (Inspected)** | Windows 11 x86-64 | Intel Core i5-14600K (14C / 20T; AVX2, FMA, F16C, AVX-VNNI) | 15.77 GB RAM (~16 GB) | Integrated UHD 770 (treat as CPU-only) |

Both machines compile and run the exact same repository.

## Rust Ecosystem & Differentiation

In our [Technical Landscape Review](docs/landscape-review.md), we evaluate `candle`, `mistral.rs`, `burn`, `tract`, `ort`, `ratchet`, `kalosm`, `llama-cpp-2`, and `minfer`, alongside `llama.cpp`, `mlx`, `vllm`, `mini-sglang`, `KIVI`, `SnapKV`, `MInference`, and `FlexLLMGen`.

Mnemosyne differentiates itself by combining:
1. **Budget-first unified memory controller** (`MemoryLedger` + Phase 12 adaptive policy planner) tailored for 16 GB commodity hardware rather than datacenter HBM assumptions.
2. **Joint adaptation** across weight precision, KIVI-style KV quantization, SnapKV-style eviction, FlashAttention tiling, and CPU vs Metal placement.
3. **Three-tier numerical oracle verification** (PyTorch FP64/FP32 -> Rust scalar -> SIMD/Metal/quantized).
4. **First-class observability & learning curriculum** built into every phase (`docs/learning/`, `DEVLOG.md`, and future profiling studio).

## Repository Layout

```text
.
├── Cargo.toml                 # Workspace manifest & strict lint policy
├── rust-toolchain.toml        # Pinned stable toolchain + rustfmt + clippy
├── rustfmt.toml               # Formatting rules (edition 2024)
├── crates/
│   ├── mnemosyne-core/        # DType, Layout, broadcast_shapes, MemoryLedger, CpuStorage, Tensor
│   ├── mnemosyne-cpu/         # Dispatch + scalar/blocked/AVX2+FMA/NEON + Phase 8 tiled online-softmax attention
│   ├── mnemosyne-quant/       # F16/BF16, Q8_0, Q4_0, Q6_K, 64B Q8ActBlock GEMV & MR=4 L2-slab GEMM
│   ├── mnemosyne-metal/       # Modular Apple Metal backend, MemoryLedger guards, & 16 MSL 3.1 kernels
│   ├── mnemosyne-nn/          # Explicit Llama/Qwen2 decoder, KvCache, Phase 9A-9D kv::* caches, & policy interfaces
│   ├── mnemosyne-models/      # Zero-unsafe Safetensors + GGUF v2/v3 loaders, BPE/chat templates, generation loops
│   ├── mnemosyne-engine/      # Phase 12 closed-loop AdaptiveMemoryController, AdaptiveSession, run reports
│   └── mnemosyne-cli/         # `mnemosyne` CLI & `mnemosyne-bench` benchmark harness
├── tests/                     # Integration, Phase 1-12 PyTorch/HF/GGUF/Metal/KV/adaptive parity, & proptest suites
├── reference-python/          # Deterministic PyTorch/HF correctness oracle (`requirements.lock.txt`)
├── benchmarks/                # Benchmark protocol, JSON schema, & Windows x86-64 baselines
│   ├── baselines/             # phase1, phase2a, phase2b, phase3a, phase3b, & phase5_smollm2_135m
│   │                          # + Milestone 2-4 quant/thread/engine/long-context/adaptive JSON baselines
├── docs/
│   ├── landscape-review.md    # Rust & systems LLM inference landscape analysis
│   ├── methodology.md         # Correctness tolerances & reproducible benchmark rules
│   ├── release-0.1-plan.md    # Detailed plan for Release v0.1.0 (Phases 1–3)
│   ├── adr/                   # Architecture Decision Records (0001–0017)
│   └── learning/              # Algorithm math, complexity, bandwidth, & hardware guides (00–10)
├── .github/workflows/ci.yml   # Cross-platform CI (Linux, Windows, macOS ARM64)
├── ARCHITECTURE.md            # System architecture & portability contracts
├── ROADMAP.md                 # Phases 0–17 mapped to working releases
├── DEVLOG.md                  # Chronological engineering log for cross-machine continuity
├── AGENTS.md                  # Operational guide for coding agents
└── GEMINI.md                  # Gemini-specific collaboration guide
```

## Quickstart

### Windows (PowerShell 5.1)

```powershell
# If cargo is installed in %USERPROFILE%\.cargo\bin and not on default PATH:
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"

cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --release
cargo bench -p mnemosyne-core --bench phase1_runtime
cargo bench -p mnemosyne-cpu --bench phase2a_scalar
cargo run -p mnemosyne-cli -- info
cargo run -p mnemosyne-cli -- self-check
cargo run -p mnemosyne-cli -- verify-tiny
# Optional with downloaded HF weights in models/SmolLM2-135M-Instruct:
cargo run --release -p mnemosyne-cli -- run --model-dir models/SmolLM2-135M-Instruct --prompt "The capital of France is" --max-tokens 32 --temperature 0.0 --no-special-tokens
python reference-python/mnemosyne_ref/verify_env.py
python reference-python/mnemosyne_ref/phase1_oracle.py --check
python reference-python/mnemosyne_ref/phase2_oracle.py --check
python reference-python/mnemosyne_ref/phase2b_oracle.py --check
python reference-python/mnemosyne_ref/phase4_transformer_oracle.py --check
```

### Adaptive Memory Budget Example (Phase 12)

Lossy KV compression and eviction are strictly opt-in; without them the controller only applies lossless mitigations or returns `MnemosyneError::MemoryBudgetExceeded`.

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
# Tight fixed ceiling: static F32 KV rejects, adaptive lossy survives with auditable events:
cargo run --release -p mnemosyne-cli -- run `
  --model models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf `
  --tokenizer-dir models/Qwen2.5-0.5B-Instruct `
  --prompt "Explain KV cache quantization." --max-tokens 32 --max-context 4096 `
  --budget-mb 432 --adaptive --allow-lossy-kv --kv-profile pyramid-int8-4v --json
```

### macOS (Apple Silicon / zsh)

```zsh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --release
cargo bench -p mnemosyne-core --bench phase1_runtime
cargo bench -p mnemosyne-cpu --bench phase2a_scalar
cargo run -p mnemosyne-cli -- info
cargo run -p mnemosyne-cli -- self-check
cargo run -p mnemosyne-cli -- verify-tiny
python3 reference-python/mnemosyne_ref/verify_env.py
python3 reference-python/mnemosyne_ref/phase1_oracle.py --check
python3 reference-python/mnemosyne_ref/phase2_oracle.py --check
python3 reference-python/mnemosyne_ref/phase2b_oracle.py --check
python3 reference-python/mnemosyne_ref/phase4_transformer_oracle.py --check
```

## Current Status: Milestone 3 Complete on Windows x86-64 (`Phases 0–9`; Apple Silicon Verification Pending)

- **Phases 1–7:** Complete Tensor runtime (`MemoryLedger`, RAII guards, views), portable scalar + cache-blocked + AVX2+FMA CPU kernels, explicit `Llama`/`Qwen2` Transformer architecture, streaming Safetensors & GGUF v2/v3 loaders, HF chat templates, exact HF greedy parity (`SmolLM2-135M`, `Qwen2.5-0.5B`), `mnemosyne-quant` (`F16`/`BF16`, `Q8_0`/`Q4_0`/`Q6_K`, 64-byte `Q8ActBlock` AVX2/F16C GEMV & `MR=4` L2-slab GEMM), and fair `mnemosyne-bench` vs `llama-bench` comparisons.
- **Phase 8 (`tiled_attention.rs` + `gqa_tiled_attention_f32`):** IO-aware `(B_r=32, B_c=64)` online-softmax attention bounding score scratch to constant `8,192 B` (`<= 5.44e-7` error vs standard SDPA; `99.30 GFLOP/s` at `seq=2048`).
- **Phase 9A–9D (`mnemosyne-nn/src/kv/` + `policy.rs`):** Paged KV (`BlockPool`, COW, reuse), collision-safe `PrefixCache`, quantized & `Kivi2Bit` KV (`F16`, `Bf16`, `Int8`, `Int4`, per-channel K + per-token V + residual tail), `SnapKvLayerKvCache` with exact monotonic `RoPE` position tracking, `prefill_chunked`, and `MemoryPolicyAdvisor` policy contracts ahead of Milestone 4.
- **Pending Platform Verification (`Pending (macOS ARM64 / Mac mini M4)`):** Physical ARM64 NEON verification (`simd_arm.rs`) and `mnemosyne-metal --features metal` GPU compilation, kernel parity, and real-model benchmarks vs `llama.cpp Metal` and `mlx-lm`.

## License

Dual-licensed under `Apache-2.0 OR MIT`. See [Landscape Review](docs/landscape-review.md) for license notes on external reference projects.
