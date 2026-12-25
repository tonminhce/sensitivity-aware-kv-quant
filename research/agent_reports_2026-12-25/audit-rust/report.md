# Audit of the uncommitted Rust changes

Base: `fd7efb3` plus the working tree of 2026-12-25 (Rust files last changed 2026-12-24 19:15). Nothing in
the repository was changed. All runs were made on a copy, 2 threads, on the Mac mini M4. Paths are relative
to `/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/`; `kv/` means `crates/mnemosyne-nn/src/kv/`.
Fixes: `/private/tmp/claude-501/s/395372284326/scratchpad/swarm/audit-rust/fixes.patch` (all but finding 5) and
`/private/tmp/claude-501/s/395372284326/scratchpad/swarm/audit-rust/rotary_order_after_stage8.patch` (finding 5,
on top of the first).

## Findings, most important first

### 1. `mid` rows and prompts use different sums on x86-64; an existing test will fail there
`kv/quantized/payload.rs:219`. The single-row path calls `dot_f32_with_tier`. On AVX2 that sums in 32 lanes
(`crates/mnemosyne-cpu/src/kernels/simd_x86.rs:45`), the tile kernel used for prompts in 16 (`:135`). On
NEON both use 16, so the Mac does not show it.
- Failing input: `shared_tile_attention_matches_row_attention_bits` (head_dim 32) with `mid4k3v`.
- Evidence: no x86 machine was available. With the two AVX2 layouts copied into the ARM build as scalar fused
  operations, that test fails at head 3, position 1 (1062073731 against 1062073728 as bit patterns). With the
  fix it passes. So this is an emulation, not an x86 run.
- Effect: CI on Ubuntu and Windows would fail. Accuracy: last bits only. Mac results are not affected.
```diff
-                dot_f32_with_tier(query, &row, tier) * scale[idx]
+                let mut score = [0.0_f32];
+                if tile_kernels_available(tier, hd) {
+                    dot_f32_tile(query, &row, &mut score);
+                } else {
+                    score[0] = dot_f32_with_tier(query, &row, tier);
+                }
+                score[0] * scale[idx]
```
(plus the two imports)

### 2. The automatic layer schedule silently becomes "first layers" with `mid`
`kv/range.rs:366`, reached from `crates/mnemosyne-cli/src/run.rs:206`. `mid` caches report no scale, so every
layer scores 0 and ties are broken by layer index.
- Failing input: `run --kv-profile auto --kv-dtype mid4k4v`. Reproduced at library level with 4 layers whose
  Keys grow with depth: `int8` protects layers [2, 3]; `mid4k4v`, `mid8k8v` and `f16` protect [0, 1], no error.
- `f16` had this before the change; `mid` adds a new way in.
```diff
+    if ranges.len() > 1 && ranges.iter().all(|r| r.k_scale_mean == 0.0) {
+        return Err("the calibration precision stores no max-abs scales".to_string());
+    }
     let mut ordered = scores;
```

### 3. NaN in a Key is stored as a finite number (AGENTS.md rule 3)
`kv/quantized/mod.rs:189-211`, `kv/quantized/codec.rs` (`encode_mid`). `append` returns Ok and the attention
output is finite. Old `int4`/`int8` codes do the same; the new code makes it worse in two ways:
- `mid4k4v`: a NaN becomes the most negative code (Key[0] = -1.71), not 0.
- With a Hadamard map one NaN spreads to the whole vector, which is then stored as a constant. A Key that
  starts with `inf, -inf, inf, inf` gives a NaN output without a map and a finite one with a map.
- Checked for `int8`, `int4`, `mid4k4v`, `mid2k2v`, with and without a map. `f32` passes NaN on.
```diff
+        if k_data.iter().chain(v_data).any(|x| !x.is_finite()) {
+            return Err(MnemosyneError::InvalidParameter {
+                name: "quantized_kv_append",
+                reason: "Keys and Values must be finite".to_string(),
+            });
+        }
```
after the mapping, with the `projected`/`try_grow` block moved below it, so a rejected call reserves nothing.

### 4. Query statistics mix raw Queries with mapped Key scales
`kv/managed.rs:543-551`. Failing input: a `kv_stats` job with `record_query_stats` and `kv_conditioner`.
Constant diagonals 1, 2, 4 give the same attention output, but `scale_sq_q_sq_mean` is 2.51, 10.03, 40.11.
Fix in the patch: return an error for that combination.

### 5. A map file does not say which rotary order it uses
`kv/conditioner.rs:103-125`. SmolLM3 as GGUF uses interleaved pairs, the Hugging Face loader split halves
(`crates/mnemosyne-models/src/hf_loader.rs:322`), and `smollm3-3b_diag_diag.mkvc` is exported for GGUF. With
the Hugging Face folder as `--model` it loads without a message. Read from the code, not run with a model. On the real file the Key diagonal is then
off by a factor of 2^0.18 (median) and up to 2^3.27. `research/explore_kv_transforms.py:499` decides the order
by the name `smollm3-3b`, so a Llama GGUF would get the wrong one. This is the bug already met once (DEVLOG).
Fix in the second patch: a fourth header word plus a check in the evaluator. The exporter must then write
`MKVCNDH2`/`MKVCOND2`, `<4I` and `int(rotary_pairs)`. It changes the file format, so the maps
must be exported again and their SHA-256 changes: **do this only after stage 8, which locks the current files.**

### 6. Dense map files are not checked for consistency
`kv/conditioner.rs:84`. Accepted today: `M = I` with `M^-T = 3 I`, and `W = I` with `W^-1 = 0`. Also a
Hadamard diagonal of 1e-40, which gives NaN outputs. Fix in the patch: one probe vector per head must survive
map and inverse, and `1/d` must be finite. The four real dense files have round-trip errors below 7e-6, far
under the 1e-2 limit. Truncated, oversized, wrong-magic and overflowing files are already rejected (10 cases).

### 7. `mid` precisions have another JSON form than all others
`kv/quantized/precision.rs:44`. `int4` is written as `"int4"`, `mid4k3v` as `{"mid":{"k":"B4","v":"B3"}}`, and
the label `"mid4k3v"` cannot be read back (unknown variant). This reaches the `layers` list of `kv_stats` and
quality calibration files. Fix in the patch: serde through `parse` and `as_str`; all nine labels then round-trip.

### 8. Map bytes are missing from the results
`crates/mnemosyne-cli/src/bin/mnemosyne_batch_eval.rs:511`. The cache byte counts are right, but the maps are
booked as weights and no output field shows them: 58,720,256 B dense or 229,376 B compact on Qwen3-1.7B. The
dense maps equal 1,928 tokens of the 4-bit cache (30,464 B per token). Fix in the patch: `kv_conditioner_bytes`.

### 9. A refused downgrade leaves the cache half converted
`kv/managed.rs:443`. With a map set, `pyramid-int8-kivi2` is refused by the inner layers after the first one was
converted. Replayed per layer: ok, error, error, ok. The real function stops at the first error and leaves layer
0 in `int8`. No command sets both today. Fix in the patch: check before converting.

### 10. Smaller points
- `Cargo.toml` declares `rust-version = "1.85"`, but the new NEON code does not compile on ARM with 1.91.1
  (`stdarch_neon_f16` unstable). The pinned 1.100.1 is fine. Raise the declared version.
- `apply_all` allocates full copies of Keys, Values, Queries and outputs outside the memory ledger. Not fixed.
- The stage 8 lock stores the hash of the evaluator binary but no commit or source hash, and the sources are
  uncommitted. Commit them, or store a hash of the diff, so that the binary can be traced.

## Missing tests
`KvConditioner::load` (no test at all), `ManagedKvCache::set_conditioner`, NaN/inf input, all 16 `mid` labels
and their byte counts, chunked appends with a map, rotary order, and a stored PyTorch fixture for `encode_mid`
(AGENTS.md rule 2 asks for one; the present test compares with a formula typed again in Rust).

## Checked and correct
- Packing at 2/3/4/8 bits: 4,000 vectors of 128 decode bit for bit as `quant` in `explore_kv_transforms.py`.
- Bytes: reserved = estimated = formula for all 16 `mid` pairs at head_dim 1, 7, 40, 64, 128, scales included.
- Maps: appends of 1, 64 and 150 tokens give identical bits (5 precisions). The SmolLM3 column order is right.
- NEON against scalar: activation quantizer 0 mismatches in 200,000 random bit-pattern blocks; F16 and BF16
  decoding exact for all 65,536 codes; I8 and F16 dot products within 4.9e-8 relative for lengths 0 to 199.
- x86-64: `mnemosyne-cpu`, `-quant`, `-nn` with tests pass `cargo check` for Linux (toolchain 1.91.1).
- Schedules: malformed `mid` tags are rejected. `single-mid4k4v@99` is accepted and then has no effect on a
  smaller model (older behaviour).
- No invented numbers were found in the Rust changes; result files were not audited.

## Not checked
Real x86-64 hardware, the CLI crate for x86-64 (a dependency is not available offline), Windows, Metal,
stage 8 outputs (they come from sealed documents), speed.

## State of the fixes
On the copy, both states (first patch; first plus second) pass `cargo test --workspace` in debug with 153 tests, 0
failed: the 151 of the repository and two new ones (map files, non-finite input). `cargo clippy --all-targets -D
warnings` is clean for `mnemosyne-nn` and `mnemosyne-cli`, and `cargo fmt` is clean. `git apply --check` accepts the
first patch on the current tree. With it, all existing map files (4 compact, 5 in `target/conditioners/`) still load.
Findings 2, 4 and 9 have no new regression test. No model was run with the fixes. Neither patch touches the frozen
evaluators, but any new evaluator build gets a new hash.

One slip: a copy of `range.rs` was placed for a moment in `/tmp/claude-501/`, outside this folder, and removed.
