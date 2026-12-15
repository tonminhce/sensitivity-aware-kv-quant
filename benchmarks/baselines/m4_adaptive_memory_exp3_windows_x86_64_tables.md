## Provenance

- source JSON: `benchmarks\baselines\m4_adaptive_memory_exp3_windows_x86_64.json`
- git commit: `5ebb997`
- rustc: `rustc 1.100.1 (20ddd0171 2026-11-25)`
- host: `Windows-11-10.0.26300-SP0` / `AMD64`
- python: `3.14.8`
- timestamp (UTC): `2026-12-15T04:30:05.071598+00:00`
- working tree at run time: DIRTY (see JSON field git_status_porcelain)

## Exp 1 — SIMD quantized KV throughput (Qwen2.5-1.5B-Q4_0, t=14, chunk 256)

| Variant | ctx | pp tok/s | tg tok/s | TTFT ms | TPOT ms | KV B/token | tracked peak B | OS RSS MiB | reps | pp stddev |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Exp 2A — perplexity and logit divergence (Qwen2.5-0.5B-Q4_0)

| Passage | Variant | PPL | dPPL | max_abs_err | rel_l2 | cos | KL(ref||got) |
| --- | --- | --- | --- | --- | --- | --- | --- |

### Exp 2A summary by variant

| Variant | passages | mean KL | mean dPPL | worst cos | max abs dPPL |
| --- | --- | --- | --- | --- | --- |

## Exp 2B — needle retrieval (Qwen2.5-1.5B-Q4_0)

| Variant | target ctx | actual tokens | depth | pass | TTFT ms | decode tok/s | OS RSS MiB | generated (truncated) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Exp 3 — hard-budget survival

| Scenario | Mode | metric | succeeded | exit | pp tok/s | tg tok/s | final KV | events | tracked peak B | compliant | OS RSS MiB | error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.5B_ctx4096_432mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 538.45 | `FAIL: memory budget exceeded for kv_cache: requested 4243456 bytes, av` |
| `0.5B_ctx4096_432mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 538.37 | `FAIL: memory budget exceeded for kv_cache: requested 4227072 bytes, av` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy` | total | true | n/a | 97.29 | 23.26 | kivi2 | 6 | 437,315,072 | true | 538.33 | `` |
| `0.5B_ctx4096_432mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 142.10 | 33.48 | int8k4v | 3 | 452,273,664 | true | 538.45 | `` |
| `1.5B_ctx4096_1056mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.77 | `FAIL: memory budget exceeded for kv_cache: requested 8486912 bytes, av` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 1146.84 | `FAIL: memory budget exceeded for kv_cache: requested 8454144 bytes, av` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy` | total | true | n/a | 41.78 | 14.43 | kivi2 | 5 | 1,090,783,744 | true | 1146.75 | `` |
| `1.5B_ctx4096_1056mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 61.19 | 18.35 | int4 | 4 | 1,104,265,728 | true | 1146.80 | `` |
| `7B_ctx1024_4288mb` | `static_f32` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 4356.22 | `FAIL: memory budget exceeded for kv_cache: requested 4358144 bytes, av` |
| `7B_ctx1024_4288mb` | `adaptive_lossless_only` | total | false | 1 | n/a | n/a | n/a | 0 | n/a | n/a | 4355.00 | `FAIL: memory budget exceeded for kv_cache: requested 4292608 bytes, av` |
| `7B_ctx1024_4288mb` | `adaptive_lossy` | total | true | n/a | 18.73 | 6.87 | kivi2 | 6 | 4,447,326,208 | true | 4356.16 | `` |
| `7B_ctx1024_4288mb` | `adaptive_lossy_headroom` | headroom | true | n/a | 20.32 | 6.96 | int8 | 1 | 4,490,317,824 | true | 4356.19 | `` |

