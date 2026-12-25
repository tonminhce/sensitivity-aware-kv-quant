# Runtime of the conditioned 4-bit KV cache on CPU

Paths `kv/`, `cpu/` mean `crates/mnemosyne-nn/src/kv/` and `crates/mnemosyne-cpu/src/`. I did not change the repository. Line numbers are those after the edits of
2026-12-25 09:37, which left the decoder and the per-Key allocation in place.

**How to read the numbers.** "Instructions" are retired instructions per (Query row, stored token), counted with
`/usr/bin/time -l` on the Mac (`instr.py`, output in `instructions.txt`); repeated runs moved by up to about 5%
while other studies ran. They are not times. "Today" columns come from copies of the engine's kernels
inside the prototype, not from the engine binary, and leave out its per-call dispatch. Every wall time in
`results/*_smoke.json` and every cycle count is an anecdote from a loaded machine and supports nothing.

## 1. Findings

1. **The conditioned 4-bit format is today the slowest path of the engine.** One-token decode needs 1,971 instructions
   with `mid4k4v`, 512 with K4V4, 485 with K8V4, 348 with F16. For every Key, `kv/quantized/payload.rs:217-219`
   allocates a `Vec` and decodes it with the scalar `decode_mid` (`codec.rs:136`); Values decode at `payload.rs:274-284`.
2. **A 6-line change removes 58% of that with identical bits.** `mid4` has the nibble order of `Int4`, and its value is
   `0.5 + (u - 8)`. Fill a buffer with 0.5 and add the codes with the existing `Int4` kernel: 827 instructions. The test
   `mid4_through_the_int4_kernel_is_bit_identical` compares 50 Queries over 1,000 tokens.
3. **An integer path on the same stored bytes needs 177 (15-bit Query, 16-bit weights) or 129 (8/8 bits).** That is 11 or
   15 times fewer than `mid4` today, 2.0 or 2.7 times fewer than F16 today.
4. **It is not faster than an equally good K8V4.** K8V4 on the same integer path needs 169. F16 with only a vector softmax
   and register accumulators needs 219, and could go lower with `fmlal` (not tried). Conditioning buys bytes (1,088 against
   1,600 and 4,096 per token and layer on Qwen3-1.7B), not arithmetic. A speed claim against today's K8V4 or F16
   kernels would be a claim about unoptimized baselines.
5. **Dense maps do not fit a small cache.** They read 2.10 MB per layer and token (Qwen3-1.7B); the whole 4-bit cache of a
   layer is 1.11 MB at 1K tokens. The diagonal with a Hadamard transform reads 8 KB.
6. **`benchmarks/host_load.py` does not measure the machine on macOS or Linux.** It uses `os.times()`, which counts only the
   calling process: its counters showed 0.04 CPU seconds when the machine had used 478,140. "Idle" is taken from the
   children's system time, so the result is close to 1.0 whatever happens. Rule 11(c) cannot be met on the Mac with it. No
   macOS artifact in `benchmarks/baselines` or `benchmarks/exploratory` contains a `busy_fraction`, so no stored result
   is affected. `bench.py` has a replacement (`host_statistics`).

## 2. Cost per layer and token (Qwen3-1.7B; other models in `cost_model.txt`)

16 Query heads, 8 KV heads, head_dim 128. Attention does `2 * 16 * T * 128` multiply-adds in every format.

| tokens | multiply-adds | F16 MB | K8V4 MB | 4-bit MB | 3-bit MB | dense maps: bytes / 4-bit cache, multiply-adds / attention |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 4.2 M | 4.19 | 1.64 | 1.11 | 0.85 | 1.88, 19% |
| 4,096 | 16.8 M | 16.78 | 6.55 | 4.46 | 3.41 | 0.47, 4.7% |
| 32,768 | 134.2 M | 134.22 | 52.43 | 35.65 | 27.26 | 0.06, 0.6% |

MB are distinct bytes. Two Query heads share a KV head and read it separately, so loads are twice that; how many reach DRAM
depends on the caches and was not measured.

| map | vectors per token | dense multiply-adds | diagonal + Hadamard add/mul |
|---|---:|---:|---:|
| Key (store) | 8 | 131 K | 9.2 K |
| Value (store) | 8 | 131 K | 9.2 K |
| Query (read) | 16 | 262 K | 18.4 K |
| output (read) | 16 | 262 K | 18.4 K |

Share of maps and encoder in instructions, relative to attention on the new 15/16-bit path:

| tokens | dense maps | Hadamard today | Hadamard new | encoder |
|---:|---:|---:|---:|---:|
| 1,024 | 19.2% | 8.6% | 1.4% | 3.2% |
| 4,096 | 4.8% | 2.2% | 0.3% | 0.8% |
| 32,768 | 0.6% | 0.3% | <0.1% | 0.1% |

## 3. Instructions by format

| format | today | new, 15-bit Query and 16-bit weights | new, 8/8 bits |
|---|---:|---:|---:|
| F16 | 348 | 219 (float arithmetic, vector softmax) | - |
| K8V4 | 485 | 169 | - |
| K4V4 | 512 | same kernels, offset 8 instead of 7.5 (not built) | |
| 4-bit conditioned | 1,971 (827 with the 6-line fix) | 177 (165 head-major) | 129 |
| 3-bit conditioned | not counted (same scalar decoder) | 217 (203 head-major) | 139 |

**Compute or memory?** With *assumed* 4 cores at 4.4 GHz, 4 instructions per cycle and 120 GB/s, one row and token takes
2.4 ns of compute and 0.8 ns of memory for the new K8V4, 2.5 and 0.6 for 4-bit, 3.1 and 2.1 for the better F16. All
are compute-bound. Under these assumptions 4-bit gains nothing over K8V4 and at most about 1.25 times over F16 on this Mac.
K8V4 becomes memory-bound below about 42 GB/s for all cores together; only there can fewer bytes show up as
speed. This is arithmetic, not a measurement.

**Whole model.** In the one stored stage profile (Qwen2.5-1.5B, F16, 4K tokens, Windows, one repetition,
`m4_roofline_profile_windows_x86_64.json`) attention is 30% of decode time. If that held here, attention twice as fast would
make decode 1.18 times as fast.

## 4. Kernel design

**No format change.** Today codes are unpacked into element order. The new path permutes the *Query* once per row into the
order in which codes fall out of the bytes:

- 4 bits: low nibbles are even elements, high nibbles odd ones. 4 loads, 4 masks, 4 shifts, 8 `sdot` per plane.
- 3 bits: eight codes fill 3 bytes, so `ld3` leaves codes `j, j+8, ...` in fixed bit positions: 16 bit operations. No `tbl`.
- Values: 8-bit weight times code with `umlal` into 16-bit sums (16 tokens fit), then widened. 16-bit weights take two passes.
- AVX2: `maddubs` for both. Keys two at a time, one per 128-bit lane, `8*2*15*127 = 30,480 < 32,767`. Values four tokens at a
  time, interleaved, `4*2*255*15 = 30,600`. `pshufb` replaces `ld3` for 3 bits.
- Softmax: polynomial `exp`, relative error below 2.4e-7 on [-87, 0], fixed lanes; bit patterns compared as integers for the
  maximum, because float `max` did not vectorize.

All sums are exact integers, so scalar, NEON and AVX2 return the same bits, softmax and output included. That would remove
one source of the host differences recorded in `DEVLOG.md` (summation order moved NLL by up to 0.14); only for this stage,
and not tested on a model.

**Checks (all pass, `cargo test --release`).** Every kernel against scalar code for both widths, both precisions, 3 strides, 8
lengths, extreme values; all 256 byte values in every position; whole attention rows bit-equal across tiers; Hadamard
bit-equal to the engine's code. AVX2 runs through a software version of the intrinsics on this Mac. The 12 operations with
non-trivial semantics match real AVX2 instructions under Rosetta on 1,000 random inputs (`emu_check/`). **The
AVX2 file was never compiled for x86-64** (that Rust target is not installed), and its speed is unknown.

**Accuracy on real tensors** (`realcheck.py`; Qwen3-1.7B, development articles tune0/tune1, 512 tokens, all 28 layers, maps
fitted on other articles). Error of the layer output after the output projection, relative to its norm:

| arm | error of the codes, median / worst layer | total error, 8/8 path / codes alone | added by 15/16 path / codes |
|---|---:|---:|---:|
| `diag` 4 bits, tune0 | 0.117 / 0.145 | 1.0024 / 1.0058 | 0.0005 / 0.0006 |
| `diag` 4 bits, tune1 | 0.117 / 0.147 | 1.0022 / 1.0049 | 0.0005 / 0.0006 |
| `diag` 3 bits, tune0 | 0.225 / 0.308 | 1.0005 / 1.0026 | 0.0003 / 0.0003 |
| no map, 4 bits, tune0 | 1.072 / 2.390 | 0.9994 / 1.0017 | 0.0002 / 0.0004 |

The 8/8 path adds an error of 0.0084 of the output norm with the maps and 0.025 without: conditioning also makes 8-bit
Queries about 3 times more accurate. This is one model and an offline proxy, not a loss. With 8-bit weights 24-25% of the
Values have weight 0 and are never read (at most 512 tokens; longer contexts not tested).

## 5. Ranked changes

Effects are instruction counts for one-token decode on Qwen3-1.7B. Lines are those of the prototype or estimates (~).

| # | change | effect and calculation | lines | risk |
|---:|---|---|---:|---|
| 1 | `mid4` decode through the `Int4` kernel (`payload.rs:219`, `:282`) | 1,971 to 827 (-58%); also helps prompt tiles and the PPL evaluator, which use the same decoder | ~6 | none for results (bit-identical); a new binary needs a new hash |
| 2 | Integer attention for `mid3`/`mid4`, 15/16 bits | 827 to 177 (4.7x); 3-bit 217 | 115 NEON, 163 AVX2, ~250 scalar and glue | medium: changes last bits, so NLL must be checked again; head_dim 128 only; x86 build untested |
| 3 | The same path for K8V4, vector softmax for F16 | K8V4 485 to 169 (2.9x), F16 348 to 219 (1.6x). Needed before any speed claim | ~60 more | low; without it the comparison is unfair |
| 4 | Vectorizable Hadamard | 250 K to 37-40 K per layer and token: 8.6% to 1.4% of attention at 1K once #2 is in | 35 | none, bit-identical, plain Rust |
| 5 | Ship only the Hadamard form | dense maps cost 19% at 1K and read 2.10 MB per layer and token | 0 | none for `diag`; `full` (WUSH-KV) stays offline |
| 6 | 8-bit Query and weights | 177 to 129 (-27%); total error +0.2% median, +0.6% worst layer | 0 after #2 | medium: needs an NLL test on all models |
| 7 | Fix `host_load.py` for macOS and Linux | makes rule 11(c) possible | ~15 | none |
| 8 | No thread pool for small maps (`conditioner.rs:248`) | one decode step makes 4 parallel calls per layer, 112 per token, each for 8 or 16 vectors. Cost not measured | 2 | none |
| 9 | Head-major blocks of 64 tokens | 177 to 165; one head's Keys become contiguous instead of 64 bytes out of every 512 | ~30 | medium: indexing in append, transcode, byte accounting |
| 10 | One pass per KV head for all its Query heads | saves at most ~20 of 177 with 2 Query heads, more with 4; each byte loaded once | ~30 | low |

Not worth doing: folding the Value map into the weights (saves 0.7% at 1K after #4, needs requantized weights); a vector
encoder (tried: same bytes, more instructions); `smmla` (saves about 11 of 177); interleaved Value storage (format change).

Order: 1, 4, 7 now, since they change no result. 2 and 3 together under a new evaluator hash, after the locked runs.

## 6. Benchmark for an idle machine

`python bench.py` (after `cargo build --release` in `kvkern/`): 11 formats, 1K / 4K / 32K tokens, 28 layers, 4 threads, 10
repetitions, a new random order in every repetition, one process per format, every sample stored, system-wide load of other
processes for every window, planned paired ratios with 95% t intervals, no overwriting. It refuses to start above 5%
load and writes `claim_allowed: false` if a condition fails. F16 at 32K needs 3.8 GB. My guess is 20 minutes; it has only been
run with `--smoke`. It measures attention alone: threads start once per step, so barriers between layers are missing, and
codes are random, so no weights are skipped for sparsity. Time per output token of the full engine needs a second benchmark
after integration, and the CLI cannot load maps yet (only `mnemosyne-batch-eval` can).

A claim the evidence could support, if the benchmark agrees: "conditioned 4-bit decodes as fast as an equally optimized K8V4 at
32% fewer bytes, and the maps cost about 1% of attention at 1K tokens."

## 7. Not checked

Any wall time; the x86-64 build; prompt tiles (`attend_block`) in instructions; NLL with the integer path; models other than
Qwen3-1.7B; contexts above 512 tokens for accuracy; the thread-pool cost of #8; clock rate, bandwidth and instructions per
cycle of the M4 (assumed). Whether other engines already permute the Query this way was not searched: do not call it new.
