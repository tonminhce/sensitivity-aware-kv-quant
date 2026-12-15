## Provenance

- source JSON: `benchmarks\baselines\m4_adaptive_memory_windows_x86_64.json`
- git commit: `a389ae1`
- rustc: `rustc 1.100.1 (20ddd0171 2026-11-25)`
- host: `Windows-11-10.0.26300-SP0` / `AMD64`
- python: `3.14.8`
- timestamp (UTC): `2026-12-15T06:47:45.594832+00:00`
- working tree at run time: DIRTY (see JSON field git_status_porcelain)

## Exp 1 — SIMD quantized KV throughput (Qwen2.5-1.5B-Q4_0, t=14, chunk 256)

| Variant | ctx | pp tok/s | tg tok/s | TTFT ms | TPOT ms | KV B/token | tracked peak B | OS RSS MiB | reps | pp stddev |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `f32` | 2,048 | 71.44 | 20.78 | 28808.7 | 52.30 | 58237.0 | 1,212,721,664 | 1197.52 | 2 | 0.18 |
| `f16` | 2,048 | 69.25 | 20.64 | 29700.1 | 48.98 | 28672.0 | 1,151,240,704 | 1146.76 | 2 | 0.15 |
| `bf16` | 2,048 | 68.32 | 20.45 | 30060.2 | 49.40 | 28672.0 | 1,151,240,704 | 1146.86 | 2 | 0.09 |
| `int8` | 2,048 | 68.46 | 20.82 | 30145.6 | 48.36 | 14784.0 | 1,122,798,080 | 1146.88 | 2 | 0.26 |
| `int8k4v` | 2,048 | 67.30 | 20.48 | 30506.1 | 51.68 | 11200.0 | 1,115,458,048 | 1146.83 | 2 | 0.08 |
| `pyramid_int8_4v` | 2,048 | 67.28 | 20.07 | 30495.7 | 49.86 | 11456.0 | 1,115,982,336 | 1146.77 | 2 | 0.06 |
| `int4` | 2,048 | 66.34 | 20.76 | 31147.6 | 50.34 | 7616.0 | 1,108,118,016 | 1146.83 | 2 | 0.29 |
| `f32` | 4,096 | 65.83 | 17.32 | 62224.2 | 57.73 | 57792.2 | 1,330,162,176 | 1309.83 | 1 | 0.00 |
| `f16` | 4,096 | 62.28 | 17.48 | 65770.5 | 57.20 | 28672.0 | 1,209,960,960 | 1193.38 | 1 | 0.00 |
| `bf16` | 4,096 | 62.69 | 17.08 | 65341.3 | 58.55 | 28672.0 | 1,209,960,960 | 1193.35 | 1 | 0.00 |
| `int8` | 4,096 | 62.44 | 17.52 | 65597.9 | 57.09 | 14784.0 | 1,153,075,712 | 1146.83 | 1 | 0.00 |
| `int8k4v` | 4,096 | 57.54 | 17.21 | 71186.8 | 58.09 | 11200.0 | 1,138,395,648 | 1146.77 | 1 | 0.00 |
| `pyramid_int8_4v` | 4,096 | 59.50 | 16.58 | 68836.9 | 60.32 | 11456.0 | 1,139,444,224 | 1146.80 | 1 | 0.00 |
| `int4` | 4,096 | 58.05 | 17.88 | 70559.0 | 55.93 | 7616.0 | 1,123,715,584 | 1146.77 | 1 | 0.00 |

## Exp 2A — perplexity and logit divergence (Qwen2.5-0.5B-Q4_0)

| Passage | Variant | PPL | dPPL | max_abs_err | rel_l2 | cos | KL(ref||got) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ml_systems_kv_cache` | `f32_exact` | 177.7347 | 0.0000 | 0.00 | 0.00 | 1.000000 | 0.00 |
| `ml_systems_kv_cache` | `f16` | 178.6940 | 0.9593 | 0.38 | 0.03 | 0.999542 | 0.00 |
| `ml_systems_kv_cache` | `int8` | 175.5482 | -2.1864 | 1.31 | 0.11 | 0.994552 | 0.02 |
| `ml_systems_kv_cache` | `pyramid_int8_4v` | 173.6613 | -4.0734 | 1.64 | 0.11 | 0.993679 | 0.02 |
| `ml_systems_kv_cache` | `int8k4v` | 166.9574 | -10.7773 | 1.85 | 0.12 | 0.992729 | 0.03 |
| `ml_systems_kv_cache` | `pyramid_int8_4` | 272.0972 | 94.3625 | 7.67 | 0.65 | 0.821970 | 0.73 |
| `ml_systems_kv_cache` | `int4` | 563.4606 | 385.7259 | 6.46 | 0.46 | 0.889535 | 0.82 |
| `ml_systems_kv_cache` | `kivi2` | 380.4196 | 202.6849 | 7.81 | 0.58 | 0.839728 | 0.55 |
| `astrophysics_observational` | `f32_exact` | 44.8009 | 0.0000 | 0.00 | 0.00 | 1.000000 | 0.00 |
| `astrophysics_observational` | `f16` | 44.5306 | -0.2703 | 0.47 | 0.03 | 0.999625 | 0.00 |
| `astrophysics_observational` | `int8` | 46.6210 | 1.8202 | 1.17 | 0.08 | 0.996632 | 0.02 |
| `astrophysics_observational` | `pyramid_int8_4v` | 48.0151 | 3.2142 | 2.28 | 0.16 | 0.987003 | 0.02 |
| `astrophysics_observational` | `int8k4v` | 49.3477 | 4.5468 | 2.26 | 0.16 | 0.986971 | 0.03 |
| `astrophysics_observational` | `pyramid_int8_4` | 93.2621 | 48.4613 | 7.44 | 0.52 | 0.855385 | 0.36 |
| `astrophysics_observational` | `int4` | 559.3926 | 514.5917 | 10.60 | 0.62 | 0.797689 | 0.97 |
| `astrophysics_observational` | `kivi2` | 117.1500 | 72.3492 | 9.15 | 0.60 | 0.840359 | 0.67 |
| `rust_lockfree_systems` | `f32_exact` | 245.2143 | 0.0000 | 0.00 | 0.00 | 1.000000 | 0.00 |
| `rust_lockfree_systems` | `f16` | 243.7390 | -1.4753 | 0.34 | 0.02 | 0.999768 | 0.00 |
| `rust_lockfree_systems` | `int8` | 258.3485 | 13.1342 | 2.27 | 0.17 | 0.987715 | 0.01 |
| `rust_lockfree_systems` | `pyramid_int8_4v` | 258.9877 | 13.7734 | 3.39 | 0.24 | 0.974234 | 0.03 |
| `rust_lockfree_systems` | `int8k4v` | 268.0041 | 22.7898 | 3.63 | 0.26 | 0.968491 | 0.02 |
| `rust_lockfree_systems` | `pyramid_int8_4` | 559.5584 | 314.3441 | 7.20 | 0.46 | 0.902706 | 0.68 |
| `rust_lockfree_systems` | `int4` | 783.5739 | 538.3596 | 8.76 | 0.54 | 0.854636 | 1.50 |
| `rust_lockfree_systems` | `kivi2` | 650.8958 | 405.6814 | 5.38 | 0.37 | 0.930312 | 0.22 |

### Exp 2A summary by variant

| Variant | passages | mean KL | mean dPPL | worst cos | max abs dPPL |
| --- | --- | --- | --- | --- | --- |
| `f32_exact` | 3 | 0.0000 | 0.00 | 1.000000 | 0.00 |
| `f16` | 3 | 0.0011 | -0.26 | 0.999542 | 1.48 |
| `int8` | 3 | 0.0158 | 4.26 | 0.987715 | 13.13 |
| `pyramid_int8_4v` | 3 | 0.0248 | 4.30 | 0.974234 | 13.77 |
| `int8k4v` | 3 | 0.0281 | 5.52 | 0.968491 | 22.79 |
| `pyramid_int8_4` | 3 | 0.5877 | 152.39 | 0.821970 | 314.34 |
| `int4` | 3 | 1.0984 | 479.56 | 0.797689 | 538.36 |
| `kivi2` | 3 | 0.4779 | 226.91 | 0.839728 | 405.68 |

## Exp 2B — needle retrieval (Qwen2.5-1.5B-Q4_0)

| Variant | target ctx | actual tokens | depth | pass | TTFT ms | decode tok/s | OS RSS MiB | generated (truncated) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `f32` | 512 | 528 | 0.15 | true | 7913.8 | 19.41 | 1146.86 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.15 | true | 7715.2 | 21.45 | 1146.87 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `pyramid_int8_4v` | 512 | 528 | 0.15 | true | 7372.8 | 22.93 | 1146.84 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `int8k4v` | 512 | 528 | 0.15 | true | 7245.9 | 18.85 | 1146.86 | `ALPHA-7492-MNEMO.` |
| `kivi2` | 512 | 528 | 0.15 | false | 8072.1 | 20.61 | 1146.88 | `791.
Answer provided: The secret vault passkey is 791.
You` |
| `int4` | 512 | 528 | 0.15 | false | 7392.2 | 22.38 | 1146.91 | `` |
| `f32` | 512 | 528 | 0.50 | true | 7767.6 | 16.60 | 1146.92 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.50 | true | 7660.6 | 19.32 | 1146.86 | `ALPHA-7492-MNEMO.` |
| `pyramid_int8_4v` | 512 | 528 | 0.50 | true | 7539.1 | 20.11 | 1146.84 | `ALPHA-7492-MNEMO.` |
| `int8k4v` | 512 | 528 | 0.50 | true | 7590.1 | 19.98 | 1147.03 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `kivi2` | 512 | 528 | 0.50 | false | 8235.8 | 20.15 | 1146.78 | `707-288-168-288.
Answer: The` |
| `int4` | 512 | 528 | 0.50 | false | 7546.1 | 21.80 | 1146.90 | `4   4   to4` |
| `f32` | 512 | 528 | 0.85 | true | 7333.1 | 20.26 | 1147.08 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.85 | true | 7382.0 | 22.31 | 1146.77 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `pyramid_int8_4v` | 512 | 528 | 0.85 | true | 7502.0 | 20.82 | 1146.88 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `int8k4v` | 512 | 528 | 0.85 | true | 7770.1 | 21.87 | 1146.86 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `kivi2` | 512 | 528 | 0.85 | false | 8054.2 | 18.96 | 1146.81 | `ALPHA-789-234-678-900.
The secret` |
| `int4` | 512 | 528 | 0.85 | false | 7494.6 | 22.37 | 1146.88 | `background



 background

 background



 background

 back` |
| `f32` | 1,024 | 1,068 | 0.50 | true | 15056.0 | 20.95 | 1154.23 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `int8` | 1,024 | 1,068 | 0.50 | true | 16566.8 | 21.49 | 1146.93 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `pyramid_int8_4v` | 1,024 | 1,068 | 0.50 | true | 16409.3 | 20.68 | 1146.89 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `int8k4v` | 1,024 | 1,068 | 0.50 | true | 16679.0 | 20.03 | 1146.80 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `kivi2` | 1,024 | 1,068 | 0.50 | false | 18471.3 | 18.01 | 1146.82 | `stated above is the ALPHA-7-89-200-1234-M` |

## Exp 3 — hard-budget survival

| Scenario | Mode | metric | succeeded | exit | pp tok/s | tg tok/s | final KV | events | tracked peak B | compliant | OS RSS MiB | error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.5B_ctx4096_432mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 538.33 | `FAIL: memory budget exceeded for kv_cache: requested 4243456 bytes, av` |
| `0.5B_ctx4096_432mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 538.32 | `FAIL: memory budget exceeded for kv_cache: requested 4227072 bytes, av` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy` | total | true | n/a | 89.33 | 21.03 | kivi2 | 6 | 437,315,072 | true | 538.29 | `` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 136.79 | 30.95 | int8k4v | 3 | 452,273,664 | true | 538.30 | `` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_quality_ladder` | headroom | true | n/a | 134.10 | 30.10 | int8k4v | 3 | 452,273,664 | true | 538.36 | `` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_quality_guard` | headroom | true | n/a | 135.25 | 31.12 | int8k4v | 3 | 452,273,664 | true | 538.40 | `` |
| `1.5B_ctx4096_1056mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.85 | `FAIL: memory budget exceeded for kv_cache: requested 8486912 bytes, av` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.75 | `FAIL: memory budget exceeded for kv_cache: requested 8454144 bytes, av` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy` | total | true | n/a | 39.68 | 12.68 | kivi2 | 5 | 1,090,783,744 | true | 1146.79 | `` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 55.53 | 17.02 | int4 | 4 | 1,104,265,728 | true | 1146.78 | `` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_quality_ladder` | headroom | true | n/a | 49.55 | 12.47 | kivi2 | 4 | 1,104,265,728 | true | 1146.81 | `` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_quality_guard` | headroom | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.73 | `FAIL: memory budget exceeded for activations: requested 1146880 bytes,` |
| `7B_ctx1024_4288mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 4356.20 | `FAIL: memory budget exceeded for kv_cache: requested 4358144 bytes, av` |
| `7B_ctx1024_4288mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 4356.18 | `FAIL: memory budget exceeded for kv_cache: requested 4292608 bytes, av` |
| `7B_ctx1024_4288mb` | `adaptive_lossy` | total | true | n/a | 16.68 | 6.21 | kivi2 | 6 | 4,447,326,208 | true | 4356.16 | `` |
| `7B_ctx1024_4288mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 18.55 | 7.08 | int8 | 1 | 4,490,317,824 | true | 4356.16 | `` |
| `7B_ctx1024_4288mb` | `adaptive_lossy_quality_ladder` | headroom | true | n/a | 18.55 | 6.40 | int8 | 1 | 4,490,317,824 | true | 4356.14 | `` |
| `7B_ctx1024_4288mb` | `adaptive_lossy_quality_guard` | headroom | true | n/a | 18.23 | 6.34 | int8 | 1 | 4,490,317,824 | true | 4356.14 | `` |

