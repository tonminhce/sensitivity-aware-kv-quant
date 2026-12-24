# Amendment: the remaining extension runs move to a second machine

Written 2026-12-24, before any result was computed on the second machine.

**Decision (author):** the Windows workstation is often in use or switched off, so every run that is not finished moves to the Mac mini M4 (macOS, ARM64). The locks of stages 4, 5 and 6 are not changed.

**Reason for this file:** the Mac uses NEON instead of AVX2 kernels and another PyTorch build. Values can differ in the last digits, and a greedy answer can then change. Numbers from the two machines must not meet inside one paired comparison.

| Work | Finished on the workstation, kept as is | On the Mac |
|---|---|---|
| Stage 4 perplexity (five cells) | all | nothing |
| Stage 4 tasks | `qa:qwen3-1.7b`, `qa:qwen3-4b` | `ret:1024`, `ret:2048`, `ret:4096`, `qa:phi4-mini`, `qa:smollm3-3b` |
| Stage 5 mechanism, four models | all | nothing |
| Stage 5 sensitivity on Qwen3.5-4B | nothing | all |
| Stage 6 Qwen3.5-4B | nothing (2 of 12 blocks were computed) | all 12 blocks, from the start |

**Rules**

1. A task part is made completely on one machine. The Mac generates all jobs of its parts from the prompt with the locked cap of 48 tokens. It does not reuse outputs that the workstation stored with a shorter cap, so the reuse rule of the stage 4 lock does not apply there. Arms, prompts, scoring, contrasts and tests stay as locked.
2. The unfinished workstation outputs (`stage4_ret_1024_*` with 406 of 574 jobs, and two blocks of `stage6_hybrid_qwen35.json`) stay in `raw_runs/` and are not used in any table. The runner had not scored them when the runs were stopped.
3. Mac results have their own files (`..._macos_arm64.json`, `raw_runs_macos_arm64/`). No workstation file is overwritten.
4. Before the first run, the evaluator is built, tested and frozen on the Mac, and `compare_evaluators.py` reports how far it is from the stored workstation values. That report is descriptive and selects nothing. The evaluator is not changed between the first and the last job of a part.
5. Retrieval was already scored on the workstation with a cap of 16 tokens. If the Mac result differs in direction, both are reported.
6. New experiments (second quantizer, RateQuant schedules) get their own locks before their first held-out value, and run completely on the Mac.
