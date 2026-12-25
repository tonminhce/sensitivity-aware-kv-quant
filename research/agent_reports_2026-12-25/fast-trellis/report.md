# fast-trellis: a trellis code that is read by table lookup

Offline proxy on one model (Qwen3-1.7B, 28 layers, two articles). No model was run, nothing ran on the GPU. All times are anecdotes: the machine was at about 780-810% CPU from all processes, load average 10.5.

## 1. Result
- `new32` (32 states, 16-entry table at 2 bits, 32-entry table at 3 bits, same 36 / 52 bytes) against `tcqw`, Keys and Values together: **2 bits 0.964 / 0.962, 3 bits 1.013 / 1.010** (tune1 / tune0). The limit was 1.03.
- Reading a Key (decode + int8 dot product, 128 values): **75 instructions at 2 bits, 101 at 3 bits**. The earlier kernel for today's code (`algo-codes/dot.c`, without its 20 extra bits) needs 142 and 218. Plain integer codes need 28 (2 bits), 32 (3 bits), 25 (4 bits).
- So the read path is about 2 times cheaper than before and still 3 to 4 times dearer than plain codes.
- The price is paid when writing: 32 states double the search (1.08 M against 0.55 M instructions per vector in `enc.c`).

## 2. A correction to the premise
Today's 16-state code already has no serial decoder: a value depends on 5 neighbouring coded bits and its own symbol. What was slow is the layout (three bit planes that must be spread to bytes) and the table (64 entries at 2 bits, 128 at 3 bits). Both are changed here.

## 3. Design (exact layout in `kern.h`)
- Value t = 32 f + a sits in byte a, bits 2f (coded bit c) and 2f+1 (free bit u0). "k values earlier" is then "k bytes earlier", one `ext` for 64 values. For lane 0 the bytes before the vector are the last bytes shifted left by 2, plus the start state.
- Table index = (c0^c2^c5) + 2 u0 + 4 c3 + 8 (c1^c2) + 16 u1 + 32 u2 (ck = coded bit k values earlier). The three parities are computed for 64 values at once and leave two 4-bit indices per byte, as in plain 4-bit codes.
- Bytes at 2 bits: 32 pairs + 3 (5 bits start state, 19 values with one more bit) + 1 scale = 36. At 3 bits: 16 more bytes for u1 = 52.
- Why three parities: with the usual two (8 levels at 2 bits, 16 at 3) all states share one level set and the error is 8.5% / 15.4% higher (`tied`, tune1). All 155 choices of three parities for 16 states were ranked by the variance they lose, the best six were trained.
- Why 32 states: the decoder cost does not change with the number of states here (four `ext` in both cases). 32 states win back what the small table loses at 3 bits.

Tables are trained on synthetic Gaussian vectors only. The number of states was chosen on Gaussian error, after I had seen that 16 states miss the 3% limit at 3 bits on tune1.

## 4. Quality
Gaussian, whole vectors, scale and start state included, fresh sample of 20,000 (error / energy): 2 bits 0.06578 against 0.06686 (ratio 0.984), 3 bits 0.01728 against 0.01719 (1.005).

Yardstick, output error x 1000, geometric mean over 28 layers; ratio to `tcqw`; layers improved. The control reproduces the table of the brief (57.14 / 12.52 / 3.09).

| arm | fold | K+V 2 bits | K+V 3 bits | K 2 | K 3 | V 2 | V 3 |
|---|---|---|---|---|---|---|---|
| tcqw | tune1 | 57.14 | 12.52 | 24.53 | 5.07 | 29.84 | 7.09 |
| tcqw | tune0 | 56.55 | 12.30 | 24.57 | 5.09 | 28.92 | 6.82 |
| **new32** | tune1 | 55.11, 0.964, 24 | 12.69, 1.013, 9 | 0.954, 22 | 1.026, 11 | 0.980, 25 | 1.003, 10 |
| **new32** | tune0 | 54.41, 0.962, 26 | 12.42, 1.010, 12 | 0.948, 24 | 1.015, 11 | 0.982, 25 | 1.008, 7 |
| 16 states, small table (`semi`) | tune1 | 57.04, 0.998, 14 | 13.09, 1.045, 0 | 0.994 | 1.059 | 1.006 | 1.032 |
| 16 states, small table | tune0 | 56.70, 1.003, 13 | 12.85, 1.045, 2 | 0.999 | 1.066 | 1.011 | 1.034 |
| 64 states, small table (`semi64`) | tune1 | 53.15, 0.930, 28 | 12.32, 0.983, 20 | 0.912 | 0.984 | 0.952 | 0.982 |
| 64 states, small table | tune0 | 52.56, 0.929, 28 | 12.01, 0.977, 22 | 0.911 | 0.976 | 0.953 | 0.985 |

- 95% t intervals over layers for `new32`, K+V: 2 bits [0.952, 0.977] and [0.952, 0.973]; 3 bits [1.001, 1.026] and [0.996, 1.024]. Keys at 3 bits: [0.999, 1.054] and [0.987, 1.045], worst layer 1.27. "Less than 3%" holds for the means; for Keys alone at 3 bits the interval reaches above it.
- At equal search effort (16 states) the small table costs nothing at 2 bits and 4.5% at 3 bits. The gain of `new32` at 2 bits comes from the longer search, not from the layout. Today's code with 32 states and a large table was not run.
- 4 bits (tables included, no kernel): 1.013 and 1.017.
- Dropping the stored start state (24 values with one more bit instead) costs 2 to 4% (`semi0`, `old0`). Leaving out the four odd extra bits (`semi16x`) costs 3% or more.

## 5. Reading cost, 128 values (instr.json, bench_raw.jsonl)
Instructions are the median of 5 differences of two `time -l` runs. Times: best sample of 3 x 15; medians were up to 2 times higher because of the load.

| kernel | instructions | ns, best (anecdote) |
|---|---:|---:|
| plain 2 / 3 / 4 bits, int8 Query | 28 / 32 / 25 | 1.3 / 1.8 / 1.1 |
| plain 4 bits with a level table | 33 | 1.6 |
| **new32, 2 bits / 3 bits** | **75 / 101** | 4.3 / 5.8 |
| new32, 2 bits, 15-bit Query | 91 | 5.0 |
| today's code, algo-codes kernel, 2 / 3 bits | 142 / 218 | 8.8 / 14.4 |
| engine's 4-bit float kernel (my copy of the loop) | 170 | 9.6 |
| new32, 2 bits, float Query | 212 | 11.5 |
| Values: plain 4 bits / new32 2 bits | 37 / 111 | 1.7 / 5.7 |

- Key + Value per Query row and token: 186 instructions at 2 bits against 62 for plain 4 bits on the integer path. This leaves out softmax. The engine today spends 827 on the whole row for conditioned 4 bits (perf/report.md).
- About 62 of the 75 instructions are decoding. Query heads that share a KV head could share it: computed, not built.
- Values need 32-bit sums because the levels are int8; four tokens are interleaved for `sdot`.

## 6. Scoring without decoding
Not faster in instructions, and not clearly in time.
- 16 Keys interleaved, one 16-entry table of products per value and Query (`lut16`): 100 instructions, products rounded to 8 bits; best 3.5 ns against 4.3 ns (anecdote). It needs blocks of 16 Keys.
- Exact 512-entry tables for pairs of values (`lut512`): 2,070 instructions, 128 KB of tables per Query. Part of this is regrouping bits (share not measured), so a layout made for it would do better; 64 scalar loads per Key remain.
- Reason: each 2-bit value depends on 6 stored bits, so one table step per value is the minimum, and the decoder already has just one.

## 7. Other hardware (design only, nothing built)
- AVX2: the 32 pair bytes are one register, the lags are one `vperm2i128` and four `vpalignr`, and `vpshufb` does 32 lookups at 2 bits; 3 bits need two `vpshufb` and a blend. `vpmaddubsw` needs levels of 7 bits to avoid saturation, and the cost was not counted.
- GPU: the same shifts and XORs work on 32-bit words (8 words per vector, a lag is a shift by 8k bits with the neighbouring word), so all values decode independently. The table is 16 or 32 bytes and fits into registers or constant memory; the search is the heavy part (feedback array 8 x 512 x 32 x 128 floats = 67 MB, twice today's).

## 8. Costs
Extra bytes per token: 0. Static tables: 48 bytes at 2 bits, 96 at 3 bits (`tcqw`: 192 and 384). Search: about 2 x `tcqw`, 32 x 8,128 = 260 K feedback multiplications per vector; 62 us against 30 us per vector in `enc.c` on the loaded machine.

## 9. Checks
- `kern check`: 50 rounds of 2,048 random vectors per width. Scalar and NEON give the same levels and dot products; 15-bit and float Query, Values and both lookup scorers agree with the scalar code.
- `fast_trellis.py`: packed bytes reproduce `trellis.compact(x, bits, 5, root)` (relative 1e-5); scalar C and NEON read the same int8 levels from those bytes.
- `ft.py`: the C encoder gave the same vectors as the torch encoder (16 states in `ft.py`, 32 states in `cmp32.py`, 2 and 3 bits, with and without W). The yardstick ran on the C encoder.

## 10. Literature
Not checked by me on the web. From the brief: QTIP has the bit-shift trellis with parallel decoding, MiSTiQ has trellis codes for KV caches. The window idea is therefore not new. The byte layout, the 16/32-entry index of three parities and the use with the W search are engineering; I did not search for them.

## 11. Files
`fast_trellis.py` (encode, decode, install, self-check), `kern.h` + `kern.c` (scalar, NEON, bench), `enc.c` (search in C), `yard.py`, `yard4.py` (yardstick), `ft.py`, `search.py`, `final_tables.py` (tables), `instr.py`. Data: `yard*.json`, `instr.json`, `bench_raw.jsonl`. `kern.h` uses `bcax` (SHA3 extension, all Apple M chips); elsewhere replace it by `and` + `eor`.
