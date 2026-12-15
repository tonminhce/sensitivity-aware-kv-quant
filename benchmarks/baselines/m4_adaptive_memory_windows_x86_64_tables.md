## Provenance

- source JSON: `benchmarks\baselines\m4_adaptive_memory_windows_x86_64.json`
- git commit: `cc85af5`
- rustc: `rustc 1.100.1 (20ddd0171 2026-11-25)`
- host: `Windows-11-10.0.26300-SP0` / `AMD64`
- python: `3.14.8`
- timestamp (UTC): `2026-12-15T05:28:11.398682+00:00`
- working tree at run time: DIRTY (see JSON field git_status_porcelain)

## Exp 1 — SIMD quantized KV throughput (Qwen2.5-1.5B-Q4_0, t=14, chunk 256)

| Variant | ctx | pp tok/s | tg tok/s | TTFT ms | TPOT ms | KV B/token | tracked peak B | OS RSS MiB | reps | pp stddev |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `f32` | 2,048 | 69.20 | 20.33 | 29773.0 | 50.52 | 58237.0 | 1,212,721,664 | 1197.45 | 2 | 0.21 |
| `f16` | 2,048 | 69.09 | 20.93 | 30481.3 | 48.90 | 28672.0 | 1,151,240,704 | 1146.85 | 2 | 0.95 |
| `bf16` | 2,048 | 69.12 | 20.21 | 29759.0 | 53.40 | 28672.0 | 1,151,240,704 | 1146.82 | 2 | 0.15 |
| `int8` | 2,048 | 69.67 | 21.16 | 29805.9 | 51.44 | 14784.0 | 1,122,798,080 | 1146.78 | 2 | 0.48 |
| `int8k4v` | 2,048 | 70.49 | 20.04 | 29297.6 | 50.58 | 11200.0 | 1,115,458,048 | 1146.79 | 2 | 0.29 |
| `pyramid_int8_4v` | 2,048 | 66.93 | 19.94 | 30695.1 | 50.32 | 11456.0 | 1,115,982,336 | 1146.79 | 2 | 0.11 |
| `int4` | 2,048 | 65.98 | 18.68 | 31260.4 | 55.33 | 7616.0 | 1,108,118,016 | 1146.73 | 2 | 0.23 |
| `f32` | 4,096 | 63.27 | 16.63 | 64740.7 | 60.15 | 57792.2 | 1,330,162,176 | 1309.74 | 1 | 0.00 |
| `f16` | 4,096 | 58.08 | 16.96 | 70521.4 | 58.97 | 28672.0 | 1,209,960,960 | 1192.18 | 1 | 0.00 |
| `bf16` | 4,096 | 60.60 | 16.11 | 67586.7 | 62.06 | 28672.0 | 1,209,960,960 | 1193.37 | 1 | 0.00 |
| `int8` | 4,096 | 59.33 | 17.09 | 69039.3 | 58.53 | 14784.0 | 1,153,075,712 | 1146.90 | 1 | 0.00 |
| `int8k4v` | 4,096 | 58.28 | 17.19 | 70286.6 | 58.16 | 11200.0 | 1,138,395,648 | 1146.74 | 1 | 0.00 |
| `pyramid_int8_4v` | 4,096 | 60.42 | 17.23 | 67791.7 | 58.05 | 11456.0 | 1,139,444,224 | 1146.88 | 1 | 0.00 |
| `int4` | 4,096 | 58.77 | 18.32 | 69690.8 | 54.59 | 7616.0 | 1,123,715,584 | 1146.90 | 1 | 0.00 |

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
| `f32` | 512 | 528 | 0.15 | true | 7415.1 | 19.98 | 1146.88 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.15 | true | 7368.7 | 22.25 | 1146.82 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `pyramid_int8_4v` | 512 | 528 | 0.15 | true | 7558.7 | 20.89 | 1146.84 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `int8k4v` | 512 | 528 | 0.15 | true | 7760.0 | 19.55 | 1146.89 | `ALPHA-7492-MNEMO.` |
| `kivi2` | 512 | 528 | 0.15 | false | 8778.7 | 18.72 | 1146.86 | `791.
Answer provided: The secret vault passkey is 791.
You` |
| `int4` | 512 | 528 | 0.15 | false | 7595.8 | 22.04 | 1146.86 | `` |
| `f32` | 512 | 528 | 0.50 | true | 7408.5 | 19.35 | 1146.80 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.50 | true | 7399.1 | 20.01 | 1146.91 | `ALPHA-7492-MNEMO.` |
| `pyramid_int8_4v` | 512 | 528 | 0.50 | true | 7593.0 | 18.35 | 1146.88 | `ALPHA-7492-MNEMO.` |
| `int8k4v` | 512 | 528 | 0.50 | true | 7550.7 | 19.97 | 1146.85 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `kivi2` | 512 | 528 | 0.50 | false | 8058.3 | 19.48 | 1146.95 | `707-288-168-288.
Answer: The` |
| `int4` | 512 | 528 | 0.50 | false | 7852.1 | 20.14 | 1146.82 | `4   4   to4` |
| `f32` | 512 | 528 | 0.85 | true | 7681.9 | 18.77 | 1146.89 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.85 | true | 7618.3 | 19.53 | 1146.90 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `pyramid_int8_4v` | 512 | 528 | 0.85 | true | 8108.0 | 21.83 | 1146.96 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `int8k4v` | 512 | 528 | 0.85 | true | 7648.3 | 20.60 | 1146.88 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `kivi2` | 512 | 528 | 0.85 | false | 8319.6 | 19.82 | 1146.89 | `ALPHA-789-234-678-900.
The secret` |
| `int4` | 512 | 528 | 0.85 | false | 7609.9 | 21.61 | 1146.92 | `background



 background

 background



 background

 back` |
| `f32` | 1,024 | 1,068 | 0.50 | true | 15336.9 | 18.56 | 1154.57 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `int8` | 1,024 | 1,068 | 0.50 | true | 16024.9 | 19.87 | 1146.82 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `pyramid_int8_4v` | 1,024 | 1,068 | 0.50 | true | 15991.5 | 20.47 | 1146.92 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `int8k4v` | 1,024 | 1,068 | 0.50 | true | 15622.1 | 20.99 | 1146.92 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `kivi2` | 1,024 | 1,068 | 0.50 | false | 17971.8 | 18.79 | 1146.85 | `stated above is the ALPHA-7-89-200-1234-M` |

## Exp 3 — hard-budget survival

| Scenario | Mode | metric | succeeded | exit | pp tok/s | tg tok/s | final KV | events | tracked peak B | compliant | OS RSS MiB | error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.5B_ctx4096_432mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 538.43 | `FAIL: memory budget exceeded for kv_cache: requested 4243456 bytes, av` |
| `0.5B_ctx4096_432mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 538.36 | `FAIL: memory budget exceeded for kv_cache: requested 4227072 bytes, av` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy` | total | true | n/a | 91.40 | 21.36 | kivi2 | 6 | 437,315,072 | true | 538.41 | `` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 137.05 | 31.37 | int8k4v | 3 | 452,273,664 | true | 538.40 | `` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_quality_ladder` | headroom | true | n/a | 133.67 | 29.64 | int8k4v | 3 | 452,273,664 | true | 538.39 | `` |
| `1.5B_ctx4096_1056mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.83 | `FAIL: memory budget exceeded for kv_cache: requested 8486912 bytes, av` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.81 | `FAIL: memory budget exceeded for kv_cache: requested 8454144 bytes, av` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy` | total | true | n/a | 40.08 | 13.71 | kivi2 | 5 | 1,090,783,744 | true | 1146.86 | `` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 53.33 | 12.88 | int4 | 4 | 1,104,265,728 | true | 1146.85 | `` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_quality_ladder` | headroom | true | n/a | 43.41 | 10.11 | kivi2 | 4 | 1,104,265,728 | true | 1146.80 | `` |
| `7B_ctx1024_4288mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 3720.46 | `FAIL: memory budget exceeded for kv_cache: requested 4358144 bytes, av` |
| `7B_ctx1024_4288mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 4270.73 | `FAIL: memory budget exceeded for kv_cache: requested 4292608 bytes, av` |
| `7B_ctx1024_4288mb` | `adaptive_lossy` | total | true | n/a | 15.62 | 4.54 | kivi2 | 6 | 4,447,326,208 | true | 4356.15 | `` |
| `7B_ctx1024_4288mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 15.18 | 4.08 | int8 | 1 | 4,490,317,824 | true | 4356.27 | `` |
| `7B_ctx1024_4288mb` | `adaptive_lossy_quality_ladder` | headroom | true | n/a | 15.23 | 4.95 | int8 | 1 | 4,490,317,824 | true | 4356.22 | `` |

