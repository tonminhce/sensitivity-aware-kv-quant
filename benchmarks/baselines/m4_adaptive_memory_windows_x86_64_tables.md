## Provenance

- source JSON: `benchmarks\baselines\m4_adaptive_memory_windows_x86_64.json`
- git commit: `ac913ef`
- rustc: `rustc 1.100.1 (20ddd0171 2026-11-25)`
- host: `Windows-11-10.0.26300-SP0` / `AMD64`
- python: `3.14.8`
- timestamp (UTC): `2026-12-15T04:10:12.324623+00:00`
- working tree at run time: DIRTY (see JSON field git_status_porcelain)

## Exp 1 — SIMD quantized KV throughput (Qwen2.5-1.5B-Q4_0, t=14, chunk 256)

| Variant | ctx | pp tok/s | tg tok/s | TTFT ms | TPOT ms | KV B/token | tracked peak B | OS RSS MiB | reps | pp stddev |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `f32` | 2,048 | 79.66 | 21.42 | 25881.8 | 47.47 | 58237.0 | 1,212,721,664 | 1197.64 | 2 | 0.27 |
| `f16` | 2,048 | 73.10 | 20.89 | 30298.5 | 48.62 | 28672.0 | 1,151,240,704 | 1146.83 | 2 | 2.75 |
| `bf16` | 2,048 | 68.61 | 21.31 | 30722.0 | 49.83 | 28672.0 | 1,151,240,704 | 1146.85 | 2 | 0.98 |
| `int8` | 2,048 | 61.10 | 17.22 | 33619.8 | 58.84 | 14784.0 | 1,122,798,080 | 1146.88 | 2 | 0.09 |
| `int8k4v` | 2,048 | 65.90 | 20.66 | 34388.6 | 51.13 | 11200.0 | 1,115,458,048 | 1146.84 | 2 | 3.17 |
| `pyramid_int8_4v` | 2,048 | 66.21 | 19.98 | 33227.9 | 56.45 | 11456.0 | 1,115,982,336 | 1146.76 | 2 | 2.29 |
| `int4` | 2,048 | 64.80 | 20.51 | 32861.4 | 55.99 | 7616.0 | 1,108,118,016 | 1146.93 | 2 | 1.24 |
| `f32` | 4,096 | 62.46 | 16.03 | 65573.4 | 62.37 | 57792.2 | 1,330,162,176 | 1309.68 | 1 | 0.00 |
| `f16` | 4,096 | 59.17 | 16.05 | 69227.2 | 62.29 | 28672.0 | 1,209,960,960 | 1193.43 | 1 | 0.00 |
| `bf16` | 4,096 | 59.59 | 16.28 | 68738.1 | 61.42 | 28672.0 | 1,209,960,960 | 1193.40 | 1 | 0.00 |
| `int8` | 4,096 | 60.30 | 16.22 | 67932.4 | 61.64 | 14784.0 | 1,153,075,712 | 1146.88 | 1 | 0.00 |
| `int8k4v` | 4,096 | 56.82 | 15.73 | 72090.0 | 63.58 | 11200.0 | 1,138,395,648 | 1146.82 | 1 | 0.00 |
| `pyramid_int8_4v` | 4,096 | 58.33 | 16.18 | 70221.6 | 61.80 | 11456.0 | 1,139,444,224 | 1146.89 | 1 | 0.00 |
| `int4` | 4,096 | 56.32 | 16.82 | 72732.1 | 59.47 | 7616.0 | 1,123,715,584 | 1146.74 | 1 | 0.00 |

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
| `f32` | 512 | 528 | 0.15 | true | 7343.5 | 19.44 | 1146.86 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.15 | true | 7529.1 | 21.10 | 1146.82 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `pyramid_int8_4v` | 512 | 528 | 0.15 | true | 7512.1 | 21.70 | 1146.82 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `int8k4v` | 512 | 528 | 0.15 | true | 7384.8 | 19.53 | 1146.86 | `ALPHA-7492-MNEMO.` |
| `int4` | 512 | 528 | 0.15 | false | 7640.8 | 21.67 | 1146.88 | `` |
| `f32` | 512 | 528 | 0.50 | true | 7412.2 | 19.81 | 1146.88 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.50 | true | 7432.6 | 20.29 | 1146.93 | `ALPHA-7492-MNEMO.` |
| `pyramid_int8_4v` | 512 | 528 | 0.50 | true | 7335.9 | 20.35 | 1146.95 | `ALPHA-7492-MNEMO.` |
| `int8k4v` | 512 | 528 | 0.50 | true | 7468.7 | 22.26 | 1146.90 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `int4` | 512 | 528 | 0.50 | false | 7535.4 | 21.44 | 1146.86 | `4   4   to4` |
| `f32` | 512 | 528 | 0.85 | true | 7371.8 | 19.74 | 1146.91 | `ALPHA-7492-MNEMO.` |
| `int8` | 512 | 528 | 0.85 | true | 7572.5 | 21.32 | 1146.82 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `pyramid_int8_4v` | 512 | 528 | 0.85 | true | 7528.2 | 21.83 | 1146.89 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `int8k4v` | 512 | 528 | 0.85 | true | 7457.3 | 22.01 | 1146.83 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |
| `int4` | 512 | 528 | 0.85 | false | 7497.6 | 22.03 | 1146.80 | `background



 background

 background



 background

 back` |
| `f32` | 1,024 | 1,068 | 0.50 | true | 15255.5 | 20.68 | 1152.79 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `int8` | 1,024 | 1,068 | 0.50 | true | 15193.2 | 21.11 | 1146.82 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `pyramid_int8_4v` | 1,024 | 1,068 | 0.50 | true | 15527.0 | 20.52 | 1146.83 | `ALPHA-7492-MNEMO. 

This answer is derived from the informat` |
| `int8k4v` | 1,024 | 1,068 | 0.50 | true | 15508.9 | 17.80 | 1146.89 | `ALPHA-7492-MNEMO. The secret vault passkey is ALPHA-7` |

## Exp 3 — hard-budget survival

| Scenario | Mode | succeeded | exit | pp tok/s | tg tok/s | final KV | events | tracked peak B | compliant | OS RSS MiB | error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.5B_ctx4096_432mb` | `static_f32` | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 538.38 | `FAIL: memory budget exceeded for kv_cache: requested 4243456 bytes, av` |
| `0.5B_ctx4096_432mb` | `adaptive_lossless_only` | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 538.36 | `FAIL: memory budget exceeded for kv_cache: requested 4227072 bytes, av` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy` | true | n/a | 84.00 | 23.08 | kivi2 | 6 | 437,315,072 | true | 538.30 | `` |
| `1.5B_ctx4096_1056mb` | `static_f32` | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.80 | `FAIL: memory budget exceeded for kv_cache: requested 8486912 bytes, av` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossless_only` | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.86 | `FAIL: memory budget exceeded for kv_cache: requested 8454144 bytes, av` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy` | true | n/a | 39.36 | 13.36 | kivi2 | 5 | 1,090,783,744 | true | 1146.79 | `` |
| `7B_ctx1024_4288mb` | `static_f32` | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 4356.15 | `FAIL: memory budget exceeded for kv_cache: requested 4358144 bytes, av` |
| `7B_ctx1024_4288mb` | `adaptive_lossless_only` | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 4356.26 | `FAIL: memory budget exceeded for kv_cache: requested 4292608 bytes, av` |
| `7B_ctx1024_4288mb` | `adaptive_lossy` | true | n/a | 18.52 | 6.68 | kivi2 | 6 | 4,447,326,208 | true | 4355.09 | `` |

