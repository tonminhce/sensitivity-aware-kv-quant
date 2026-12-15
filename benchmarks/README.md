# Mnemosyne Benchmarks

All performance claims in Project Mnemosyne must follow the reproducible
measurement protocol defined in `docs/methodology.md`.

- `benchmarks/baselines/` stores committed, reproducible measured hardware baselines
  emitted directly by `cargo bench` binaries (never hand-edited or fabricated).
- `benchmarks/results/` is gitignored for ad-hoc local experiment JSON runs conforming
  to `benchmarks/schema/benchmark_record.schema.json`.

## Core Rules

1. **Zero Fabricated Numbers:** Never interpolate, estimate, or copy numbers
   across machines or commits.
2. **Release Builds Only:** All performance benchmarks run with `--release` / `cargo bench`
   and record exact `git_commit`, `rustc`, OS, CPU, and build profile metadata.
3. **Warmup & Distribution:** Report warmup iterations, timed sample count,
   `median`, `p95`, `min`, and `max` rather than cherry-picking a single run.
4. **Memory & Quality Together:** Memory-saving optimizations (quantization,
   KV eviction, adaptive budgets) must always be reported alongside output
   quality metrics (e.g., logit cosine similarity, KL divergence, or perplexity).

## Running Phase 1 Benchmarks

Recorded baseline: `benchmarks/baselines/phase1_windows_x86_64.json`.
Note on Phase 1 `tensor_from_vec` timing boundary: `tensor_from_vec` constructs/fills the input `Vec<f32>` **outside** the timed closure and times `Tensor::from_vec` ownership transfer, `MemoryLedger` reservation, and drop of the resulting `Tensor`.

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo bench -p mnemosyne-core --bench phase1_runtime
```

## Running Phase 2A Scalar Benchmarks

Recorded baseline: `benchmarks/baselines/phase2a_scalar_windows_x86_64.json`.
`phase2a_scalar` reports two modes separately for every workload:
- `kernel_only`: times `mnemosyne_cpu::kernels::scalar::*_into` writing into a pre-allocated output slice (pure scalar kernel latency).
- `alloc_inclusive`: times `mnemosyne_cpu::ops::*` end-to-end, including `MemoryLedger` reservation, `Vec<f32>` output allocation, kernel execution, and drop.

*(Note: `cargo bench -p mnemosyne-cpu` executes with CWD `crates/mnemosyne-cpu/`, so pass an absolute path to `--write-baseline`.)*

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo bench -p mnemosyne-cpu --bench phase2a_scalar -- --write-baseline "$PWD\benchmarks\baselines\phase2a_scalar_windows_x86_64.json"
```

## Running Phase 2B Attention & Batched Matmul Benchmarks

Recorded baseline: `benchmarks/baselines/phase2b_attention_windows_x86_64.json`.

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo bench -p mnemosyne-cpu --bench phase2b_attention -- --write-baseline "$PWD\benchmarks\baselines\phase2b_attention_windows_x86_64.json"
```

## Running Phase 3A Cache-Blocked Benchmarks

Recorded baseline: `benchmarks/baselines/phase3a_blocked_windows_x86_64.json`.

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo bench -p mnemosyne-cpu --bench phase3a_blocked -- --write-baseline "$PWD\benchmarks\baselines\phase3a_blocked_windows_x86_64.json"
```

## Running Phase 3B SIMD vs Blocked vs Scalar Benchmarks

Recorded baseline: `benchmarks/baselines/phase3b_simd_windows_x86_64.json` (records `scalar`, `blocked_1t`, `simd_1t`, `simd_6t`, and `simd_all` with exact thread counts).

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo bench -p mnemosyne-cpu --bench phase3b_simd -- --write-baseline "$PWD\benchmarks\baselines\phase3b_simd_windows_x86_64.json"
```

## Running Phase 5 End-to-End `SmolLM2-135M-Instruct` Benchmarks

Recorded baseline: `benchmarks/baselines/phase5_smollm2_135m_windows_x86_64.json` (records cold Safetensors BF16->F32 streaming load time, TTFT, prefill tok/s, decode tok/s & TPOT ms/tok, `MemoryLedger` tracked peak bytes, and OS process `PeakWorkingSetSize` across `scalar`, `blocked`, and `simd` 1T/6T/default threads).

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo build --release -p mnemosyne-cli
python benchmarks\run_phase5_smollm2_bench.py --out "$PWD\benchmarks\baselines\phase5_smollm2_135m_windows_x86_64.json"
```

## Running Milestone 2 (Phases 6–7) Quantization, Hybrid-Thread, & Engine Comparisons

Recorded baselines:
- `benchmarks/baselines/m2_quant_quality_windows_x86_64.json`: Held-out technical passage perplexity & weight sizes across `SmolLM2-135M/360M` and `Qwen2.5-0.5B/1.5B/3B/7B-Q4_0` (`f32`, `bf16`, `q8_0`, `q4_0`).
- `benchmarks/baselines/m2_adaptive_threads_windows_x86_64.json`: Intel Core i5-14600K hybrid P/E-core thread sweep (`1..20` threads) + split `--prefill-threads` / `--decode-threads` runs (`warmup=1`, `repeats=3`, median & p95).
- `benchmarks/baselines/m2_engine_comparison_windows_x86_64.json`: Matched-thread (`t=6`, `t=14`) comparisons of `Mnemosyne` vs official `llama.cpp b13171` (`llama-bench.exe`) and `Hugging Face Transformers` CPU, including `MemoryLedger` managed peak bytes and OS `PeakWorkingSetSize`.

```powershell
python reference-python/mnemosyne_ref/m2_quant_ppl_sweep.py
python -u benchmarks/run_m2_adaptive_and_engine_bench.py
```

## Running Milestone 3 Benchmarks (`mnemosyne-bench`, Phase 7 GEMM, Phase 8 Tiled Attention, Phase 9 Long-Context)

Recorded baselines:
- `benchmarks/baselines/m3_quant_kernels_windows_x86_64.json`: Scalar vs AVX2+F16C `Q8ActBlock` kernel-only benchmarks (`Q4_0`, `Q8_0`, `Q6_K`, `M=1..64`).
- `benchmarks/baselines/m3_engine_bench_windows_x86_64.json`: Fair engine comparisons using `mnemosyne-bench` (`load once -> pp -> tg`) vs `tools/llama-cpp/llama-bench.exe` (`b13171`) across `Qwen2.5-0.5B..7B-Q4_0/Q8_0`, with OS `PeakWorkingSetSize` and `ForwardProfile` breakdown.
- `benchmarks/baselines/phase8_tiled_attention_windows_x86_64.json`: Mnemosyne's $O(K)$-scratch scalar SDPA vs IO-aware `(block_q=32, block_kv=64)` tiled online-softmax attention (`8,192 B` constant scratch, `seq_len = 128..4096`).
- `benchmarks/baselines/m3_long_context_eval_windows_x86_64.json`: Long-context throughput/KV-byte scaling (`512..16384+`), 3-passage PPL & logit divergence (`--eval-prefix-len` / `--dump-logits`), and needle-in-a-haystack retrieval across `F32`, `F16`, `Bf16`, `Int8`, `Int4`, `Kivi2Bit`, and `SnapKV`.

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo bench -p mnemosyne-quant --bench phase7_quant_kernels
cargo bench -p mnemosyne-cpu --bench phase8_tiled_attention
cargo build --release --bin mnemosyne --bin mnemosyne-bench
python -u benchmarks/run_m3_engine_bench.py
python -u benchmarks/run_m3_long_context_eval.py
```

## Running Milestone 4 Benchmarks (Phase 12: Adaptive Memory Budgeting, Mixed/Pyramid KV, SIMD KV Kernels)

Recorded baseline: `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json`.

The script performs three experiments on Windows x86-64 with a PSAPI `PeakWorkingSetSize` guard (11 GiB):

1. **Exp 1 — SIMD quantized KV throughput** (`Qwen2.5-1.5B-Q4_0`, `t=14`, prefill chunk 256, ctx 2048/4096): F32 contiguous vs F16 / BF16 / Int8 / Int8KInt4V / Pyramid(Int8, Int8KInt4V) / Int4 quantized KV caches, reporting prefill tok/s, decode tok/s, KV bytes per logical token, and OS peak RSS.
2. **Exp 2 — quality** (2A: 3-passage perplexity + logit divergence on `Qwen2.5-0.5B-Q4_0`; 2B: needle-in-a-haystack retrieval on `Qwen2.5-1.5B-Q4_0`) across F32/F16/Int8/Int8KInt4V/Pyramid/Int4/Kivi2Bit.
3. **Exp 3 — hard-budget survival** under fixed `--budget-mb` ceilings: static F32 vs lossless-only `--adaptive` vs `--adaptive --allow-lossy-kv`, asserting explicit rejection (no silent lossy downgrade) for the non-authorized modes.

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo build --release -p mnemosyne-cli --bin mnemosyne --bin mnemosyne-bench
python -u benchmarks/run_m4_adaptive_eval.py
```

Survival ceilings (amended 2026-12-15 after pilot runs showed the original values were below actual Q4_0 weight payloads): `0.5B_ctx4096_432mb`, `1.5B_ctx4096_1056mb`, `7B_ctx1024_4288mb`.

Research framing, hypotheses, protocol, results, limitations, and AI-usage disclosure live in [`research/`](../research/README.md). Measurements in this directory are inputs to those documents, not conclusions.
