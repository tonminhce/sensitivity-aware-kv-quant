# ADR-0013: Phase 7 Native Low-Precision Storage, Block Quantization, and Zero-`unsafe` GGUF Loading

- **Status:** Accepted and Verified on Windows x86-64 (`Pending (macOS ARM64 / Mac mini M4)` for NEON dot paths)
- **Date:** 2026-12-11
- **Phase:** Phase 7 (Milestone 2 Stages M2.2–M2.3)

## Context

Loading 0.5B–7B models in FP32 exceeds tight consumer RAM ceilings (e.g., Qwen2.5-7B in FP32 requires ~28 GB before KV cache) and saturates DRAM memory bandwidth during single-sequence autoregressive decode. To run real models cleanly within 16 GB consumer hardware while remaining free of `unsafe` memory mapping tricks and external runtimes (`llama.cpp` bindings), Mnemosyne needs native packed low-precision storage, quantized matvec kernels, and a safe parser for official GGUF model files.

## Decision

1. **Native 16-bit bit-packed storage in `mnemosyne-core` without full FP32 expansion:**
   Extend `CpuStorage` and `Tensor` with `from_u16_bits_writer` and `as_contiguous_u16_bits_slice` so `F16` and `BF16` weights stay packed at 2 bytes/element in `MemoryLedger` and stream row-by-row from Safetensors or GGUF directly into their final allocation.
2. **Dedicated `mnemosyne-quant` crate for quantized storage and fused matvec/embedding kernels:**
   - Introduce `QuantFormat::{Q8_0, Q4_0, Q6K}` (`32` weights / `34` bytes, `32` weights / `18` bytes, and `256` weights / `210` bytes respectively) inside RAII-accounted `QuantizedTensor` (`Arc<QuantizedStorage>`).
   - Provide clean safe scalar references (`scalar.rs`) verified first, followed by isolated x86-64 AVX2+FMA+F16C/`maddubs_epi16` SIMD kernels (`simd_x86.rs`, on-the-fly `Q8_0` activation quantization per token row for `Q8_0` and `Q4_0` weights) and cfg-gated ARM64 NEON kernels (`simd_arm.rs`).
   - Support official GGML `Q6_K` (`id = 14`, 210 B/256 weights) alongside `Q4_0`/`Q8_0` because upstream `Qwen/Qwen2.5-3B-Instruct-GGUF` and `Qwen/Qwen2.5-7B-Instruct-GGUF` checkpoints quantize `output.weight` to `Q6_K`.
   - Keep FP32 accumulation throughout all reductions and fused dot products.
3. **`WeightMatrix` enum in `mnemosyne-nn`:**
   Allow `Linear` and `Embedding` layers to hold `WeightMatrix::Tensor(Tensor)` (`F32`, `F16`, `BF16`) or `WeightMatrix::Quantized(QuantizedTensor)` (`Q8_0`, `Q4_0`, `Q6_K`) uniformly, dequantizing *at most* single rows on embedding lookup or scalar dot accumulation on linear projection.
4. **Zero-`unsafe` GGUF v2/v3 parser and loader (`mnemosyne-models/src/gguf.rs`):**
   - Implement explicit bounds-checked, endian-safe `BufReader<File>` streaming for both single-file and `*-NNNNN-of-MMMMM.gguf` split-shard archives (no `mmap`, zero `unsafe`).
   - Reverse GGML innermost-first shape metadata safely into row-major Mnemosyne `[rows, cols]`, enforce alignment (`general.alignment`, default 32), validate string/array item ceilings, reject truncated offsets or `usize` overflows, and return explicit `MnemosyneError::InvalidParameter` naming any unsupported GGML quant type (e.g., `Q4_K`, id=12).
   - Reconstruct embedded `tokenizer.ggml.*` BPE/WordLevel vocabularies and `tokenizer.chat_template` automatically when present, and support both Llama (`RopePairing::Interleaved`) and Qwen2 (`RopePairing::SplitHalf`) rotary conventions.

## Consequences

### Positive
- Real `Qwen2.5-7B-Instruct-Q4_0` (2 GGUF split shards, 4,220.43 MiB weights, 4,249.71 MiB peak tracked) runs completely inside a `--budget-mb 6144` ceiling on a 16 GB Windows machine without temporary FP32 weight expansion.
- Mixed-precision GGUFs (`F32` norms/biases + `Q4_0` hidden layers + `Q6_K` `output.weight`) load seamlessly with deterministic greedy quality and verified perplexity scaling (`7B Q4_0` PPL=22.39 vs `3B Q4_0` PPL=26.97 vs `0.5B Q4_0` PPL=53.35).

### Trade-offs & Future Work
- `Q6_K` currently executes through the portable scalar dot path parallelized across Rayon threads rather than a custom AVX2/NEON `Q6_K` kernel, making LM-head projection (`151,936+` vocab rows) a measurable fraction of decode time on 3B/7B. Adding `AVX2`/`NEON` `Q6_K` dot kernels and K-quant (`Q4_K`/`Q5_K`) block support is straightforward in future phases.
- ARM64 NEON integer dot kernels (`simd_arm.rs`) cannot execute on Windows x86-64 and remain marked `Pending (macOS ARM64 / Mac mini M4)`.
