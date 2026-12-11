# Project Mnemosyne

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
│   ├── mnemosyne-cpu/         # Host ISA dispatch + scalar ref, cache-blocked, & AVX2+FMA/NEON kernels
│   ├── mnemosyne-quant/       # F16/BF16, Q8_0, Q4_0, Q6_K quantized storage & fused dot kernels
│   ├── mnemosyne-metal/       # Modular Apple Metal backend, MemoryLedger guards, & MSL 3.1 kernels
│   ├── mnemosyne-nn/          # Explicit Transformer architecture (Llama/Qwen2), WeightMatrix, KvCache
│   ├── mnemosyne-models/      # Zero-unsafe Safetensors + GGUF v2/v3 loaders, BPE/chat templates, generator
│   └── mnemosyne-cli/         # `mnemosyne` CLI (`info`, `self-check`, `verify-tiny`, `inspect-model`, `run`)
├── tests/                     # Integration, Phase 1–7 PyTorch/HF/GGUF/Metal parity, & proptest suites
├── reference-python/          # Deterministic PyTorch/HF correctness oracle (`requirements.lock.txt`)
├── benchmarks/                # Benchmark protocol, JSON schema, & Windows x86-64 baselines
│   ├── baselines/             # phase1, phase2a, phase2b, phase3a, phase3b, & phase5_smollm2_135m
├── docs/
│   ├── landscape-review.md    # Rust & systems LLM inference landscape analysis
│   ├── methodology.md         # Correctness tolerances & reproducible benchmark rules
│   ├── release-0.1-plan.md    # Detailed plan for Release v0.1.0 (Phases 1–3)
│   ├── adr/                   # Architecture Decision Records (0001–0011)
│   └── learning/              # Algorithm math, complexity, bandwidth, & hardware guides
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

## Current Status: Milestone 2 Complete on Windows x86-64 (`Phases 0–7`; Apple Silicon Verification Pending)

- **Phases 1–5:** Complete Tensor runtime (`MemoryLedger`, RAII guards, views), portable scalar + cache-blocked + AVX2+FMA CPU kernels, explicit `Llama`/`Qwen2` Transformer architecture, streaming Safetensors loader, HF chat templates (`--chat`), and exact greedy parity on both `SmolLM2-135M-Instruct` and `Qwen2.5-0.5B-Instruct`.
- **Phase 6 (`mnemosyne-metal`):** Modular Apple Metal backend (`MetalCapabilities`, `MetalStorageMode::{Shared,Private}`, `MetalAllocationGuard`, `MetalTransferStats`, 15 MSL 3.1 compute shaders, batched `MetalCommandBatch`) with strict `UnsupportedDevice` errors (zero silent CPU fallback) on non-macOS hosts. macOS `--features metal` compilation & GPU benchmarks remain `Pending (macOS ARM64 / Mac mini M4)`.
- **Phase 7 (`mnemosyne-quant` + GGUF v2/v3):** Native `F16`/`BF16` storage, `Q8_0`/`Q4_0`/`Q6_K` quantized linear/embedding execution (scalar + AVX2+FMA/F16C/`maddubs_epi16`; ARM64 NEON pending Mac mini M4), zero-`unsafe` single & split-shard GGUF loader, `--eval-ppl`, `--prefill-threads`/`--decode-threads`, validated across `SmolLM2-135M/360M` and `Qwen2.5-0.5B/1.5B/3B/7B-Q4_0` (`4.22 GiB` within 6 GiB ledger budget on 16 GB RAM), plus reproducible `llama.cpp` `b13171` & HF CPU comparison baselines.
- **Next milestone:** Verify ARM64 NEON + compile/run `mnemosyne-metal --features metal` on Home Mac mini M4 (`benchmarks` vs `llama.cpp Metal` & `mlx-lm`), then begin **Phase 8 (FlashAttention-Style Tiled Attention)**.

## License

Dual-licensed under `Apache-2.0 OR MIT`. See [Landscape Review](docs/landscape-review.md) for license notes on external reference projects.
