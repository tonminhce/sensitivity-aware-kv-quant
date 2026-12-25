# Long-context evaluation plan (eval-design)

Written 2026-12-25. No model was run for this report (GPU busy). Everything about how the four models score on the new
tasks is unknown until the pilot. Script: `long_tasks.py` in this folder; output of its self-check: `selfcheck.log`.

## 1. What decides the design

1. **A plain 4K needle test cannot separate the arms.** F16 is at the ceiling:
   - own locked data, Qwen3-1.7B: F16 60/60, 48/48, 30/30 at 1K, 2K, 4K (`benchmarks/baselines/j7_ext_tasks_macos_arm64.json`);
   - own exploratory data at 2K / 4K: F16 17/18 and 18/18, conditioned 3-bit 17/18 and 18/18 (`dr_qwen3-1.7b.out`, recounted here);
   - WUSH-KV (2609.38121) Table 4, Qwen3-8B, RULER needle tasks: BF16 99.71% at 4K, 97.79% at 8K, and 2-bit WUSH-KV still 97.44% at 4K.
   Stage 8 is a needle test. It can show that the old 4-bit quantizer fails, not whether allocation matters.
2. **Counting tasks are below the ceiling.** arXiv 2611.24809, Table 7, unmodified Qwen3-1.7B: needle tasks 98.2-100, variable
   tracking 95.7, common words 88.6, frequent words 66.3, QA 51.9 / 41.0, mean 87.66. (The context length of that table was not
   found in the text I read; 2605.12227 Table 2 gives a mean of 87.4 at 4K and 84.2 at 8K for the same model, which fits 4K.)
3. **Retrieval sees what perplexity does not.** KV-COBRA (2609.24298) Appendix J: RULER "separates the two objectives far more
   than PPL does", and the best Key/Value split reverses: V-heavy on perplexity, balanced to K-heavy on RULER-4K (Table A11).
   So a schedule chosen by perplexity or short-text KL may be the wrong one for retrieval. This is the strongest reason for this study.
4. **An allocation test needs a loss to recover.** Where the uniform arm equals F16, "allocation gains nothing" cannot fail
   (the DEVLOG notes this for 4 bits). Read the contrast only at bit widths where uniform is measurably worse than F16.
5. **Empty answers can fake a result.** SmolLM3 QA: F16 48/80, K4V4 71/80, because F16 stopped at once in 29 items (DEVLOG,
   stage 4). The script gives an answer prefix and bans the end-of-text token in every arm.

## 2. What recent papers use

Read by me in the arXiv HTML text (keyword search and the passages around it, not whole papers). URL: arxiv.org/abs/<id>.

| Paper | Long-context / generation evaluation | Samples or statistics stated |
|---|---|---|
| KIVI 2402.02750 | CoQA, TruthfulQA, GSM8K; LongBench (8 tasks); needle | - |
| KVQuant 2401.18079 | perplexity, passkey, LongBench, RULER (up to 32K) | passkey: 50 samples |
| GEAR 2403.05527 | GSM8K, AQuA, BBH with chain of thought; LongBench | - |
| QuaRot 2404.00456 | perplexity (WikiText-2), zero-shot tasks | - |
| RotateKV 2501.16383 | perplexity, GSM8K 8-shot, LongBench + MileBench (8 tasks), needle 40K | - |
| SQuat 2503.24358 | GSM8K, MMLU-Pro, IFEval, GPQA, BBH, LongBench (8 tasks), MATH-500 | - |
| TurboQuant 2504.19874 | needle, LongBench-E | - |
| KVTuner 2502.04420 | GSM8K few-shot and as multi-turn, LongBench (20 sets) | Pareto search on 200 GSM8K prompts |
| Quantize What Counts 2502.15075 | GSM8K, CoQA, EQ-Bench, LongBench | - |
| PM-KVQ 2505.18610 | AIME 2024/2025, CMIMC, LiveCodeBench, IFEval | - |
| RateQuant 2605.06675 | WikiText-2 perplexity, multiple-choice tasks; **says itself that RULER and LongBench are missing** | - |
| Block-GTQ 2606.24033 | six RULER-like needle tasks 4K-128K, LongBench-EN, AIME; PG19 only as calibration text | three haystacks per cell, same needles for all methods |
| SemKV 2608.28911 | LongBench (10 subsets), MT-Eval multi-turn | n = 900, paired t test, 95% interval about +/-0.011 |
| WUSH-KV 2609.38121 | AIME, MATH-500, GPQA, LiveCodeBench; RULER needle 4K-128K; MRCR | three seeds |
| KV-COBRA 2609.24298 | perplexity, LongBench, RULER-4K (13 tasks) | LongBench 50 per task; RULER 5 seeds, but a single seed at 2 bits per dimension |
| CoMixKV 2611.10096 | Bamboogle, GAIA, AIME25, GPQA | - |
| DEFECT 2612.22714 | RULER 32K/64K/128K, AIME 2026, LiveCodeBench, GPQA, InfiniteBench | RULER 100 per subtask; most runs once |

"-" means I did not look for or find a number; it does not mean the paper gives none.
Most of these compare point estimates. Only SemKV was seen to use a paired test with a stated resolution. A paired design with
equivalence limits would be a real strength of this paper. In SemKV, multi-turn shows a small deficit that single-turn does not.

Benchmark sources: RULER 2404.06654 (code Apache-2.0, github.com/NVIDIA/RULER; 500 examples per length and task in the paper);
SCBench 2412.10319 (many requests on one shared context, the same idea as the shared prefill below).

## 3. Proposed evaluation

**Tasks** (built from word lists and a seed; no download; exact length, `--ctx` minus 128 tokens for the shared part):

| Task | What it is | Levels, easiest first |
|---|---|---|
| `kv` | every line is a record "The code of amber falcon is 48213."; a key can be overwritten; ask for the current code | 1, 2, 3, 4 versions per key |
| `vt` | interleaved assignment chains; name all variables with a given value | 1 hop with 75% filler, then 1, 2, 4 hops without filler |
| `agg` | purchases of many people; what did one person buy most often | answer bought 6 of 12, 4 of 12, 3 of 12, 2 of 12 times |

- Scores by greedy generation from the quantized cache. The second score is the NLL of the right answer on the same cache; it is
  continuous and should have more power than hit or miss.
- `agg` has a guess rate: naming any item of the right person gives 50 / 33 / 25 / 17%. Prefer level 1 or above.
- One context is prefilled once per arm; 8 questions branch off it. Questions of one context are correlated, so intervals and tests
  resample whole contexts.

**Pilot (F16 and layer-uniform arms only, seeds 9000+).** For every model and task take the hardest level with F16 accuracy between
60% and 90%. If no level reaches 60%, drop the task for that model and say so. Then find the bit width where layer-uniform `diag`
loses at least 5 points against F16. `dp` arms are not looked at in the pilot, so the choice cannot favour allocation.

**Main run:** 4,096 tokens, 3 tasks x 40 contexts x 8 questions = 960 questions per arm and model, fresh seeds, arms:
F16; `rot` K3V3 and dp3; `diag` K3V3 and dp3; `diag` K3V2 and dp2.5; a neutral copy of `diag` K3V3 (`x1.1`). Optional: K8V4,
dp4 with the paper quantizer, `diag` K4V4, KIVI. The neutral copy is equal in exact arithmetic; its discordant share is the noise
floor that every other contrast must beat.

**Contrasts to fix before the run**
1. Loss of layer-uniform `diag` against F16 (must be above 0, else the next contrast is not read).
2. Allocation with a good quantizer: dp minus uniform under `diag`, equivalence within +/-5 points.
3. Quantizer against allocation at equal bits: `diag` uniform minus `rot` dp.
4. Interaction: (dp minus uniform under `rot`) minus (dp minus uniform under `diag`). The script prints both parts, not the difference.

**Extension:** 8,192 tokens with four arms and 20 contexts per task.

## 4. Power

`long_tasks.py --power`: 4,000 simulated studies per cell, 8 questions per context, t interval over context means, two-sided 5%.
psi = share of questions where exactly one arm is right; the two values are for a correlation of 0.05 / 0.2 inside a context.

| Contexts | psi | find 3 points | find 5 points | find 10 points | show difference < 5 points when it is 0 |
|---|---|---|---|---|---|
| 40 (one task) | 0.10 | 0.32 / 0.21 | 0.72 / 0.49 | 1.00 / 1.00 | 0.56 / 0.24 |
| 40 (one task) | 0.20 | 0.17 / 0.13 | 0.39 / 0.26 | 0.93 / 0.76 | 0.11 / 0.01 |
| 120 (all tasks) | 0.10 | 0.72 / 0.48 | 0.99 / 0.91 | 1.00 / 1.00 | 0.99 / 0.85 |
| 120 (all tasks) | 0.20 | 0.42 / 0.26 | 0.85 / 0.61 | 1.00 / 1.00 | 0.81 / 0.44 |
| 120 (all tasks) | 0.30 | 0.31 / 0.20 | 0.68 / 0.45 | 1.00 / 0.96 | 0.57 / 0.15 |
| 240 | 0.20 | 0.71 / 0.47 | 0.99 / 0.89 | 1.00 / 1.00 | 0.99 / 0.86 |

- One task alone finds only differences near 10 points. The equivalence claim needs all tasks pooled, and 240 contexts if psi is near 0.2.
- Rule of thumb for independent questions: n = (1.96 sqrt(psi) + 0.84 sqrt(psi - d^2))^2 / d^2, times 1 + 7 rho here.
- psi is not known. The only own data: conditioned 3-bit against F16, 36 needle items, 2 discordant (6%); too few and too easy.
  `--analyze` reports the discordant counts and the design effect; fix the final number of contexts from the pilot.

## 5. Time and memory (estimates, not measurements)

Measured base: 16 arms x 24 articles x 512 tokens of `ex5` between the first and last write of each result file, on the GPU:
388 / 249 / 194 / 149 tokens per second (Qwen3-1.7B / SmolLM3 / Phi-4-mini / Qwen3-4B), with quantization and clip search.
Added by calculation: attention work growing with length (+10 to 15% at 4K, +20 to 31% at 8K). Decode steps are **a guess**: bytes
touched per step (the harness unpacks all weights at every step) at an assumed 60 GB/s.

| Model | Prefill 4K | Decode step, 8 questions | Hours per arm, 120 contexts, 4K | same, 8K | Peak memory 4K / 8K |
|---|---|---|---|---|---|
| Qwen3-1.7B | 12 s | 1.0 s | 0.8 | 1.6 | 4 / 5 GB |
| SmolLM3-3B | 18 s | 1.3 s | 1.1 | 2.1 | 5 / 6 GB |
| Phi-4-mini | 23 s | 1.7 s | 1.4 | 2.8 | 7 / 8 GB |
| Qwen3-4B | 31 s | 2.2 s | 1.9 | 3.8 | 7 / 9 GB |

About 5.2 h per arm over the four models, so about 41 h for the 8 main arms. The 8K extension (four arms, 60 contexts) adds about 21 h.
The script stores `prefill_s` and `answer_s` for every context; replace this table after the first pilot minutes.
Comparison: the Rust engine needed 38 s per 4K item for Qwen3-1.7B (13,670 s for 360 jobs), with one question per prefill.
KIVI arms prefill in chunks of 64 tokens and will be several times slower.

## 6. Risks found on the way

- **Maps are fitted at positions 0-511.** Slow rotary pairs hardly turn there. With theta = 1e6 (Qwen3-1.7B), 29 of 64 pairs turn by
  more than 1 rad within 512 tokens, 39 within 4K, 42 within 8K. A diagonal scale fitted after the rotation may therefore not fit late
  positions. If `diag` fails on long input, this must be ruled out first. The code word `span` (`3,3:diag,diag:mid+clip:span`) fits the
  maps with the same articles shifted over 0..ctx; the shift leaves the model output unchanged (checked on a random model). Whether it
  helps is not known. Add one `span` arm to the pilot.
- **Phi-4-mini switches rotary factors at 4,096 tokens** (`transformers/modeling_rope_utils.py`, `longrope_frequency_update`). A chunked
  prefill across that point mixes two position codes. `long_tasks.py` fixes the long factors for all positions when `--ctx` is above
  4096 (checked on a small random Phi-3 model). I did not check what the Rust engine does; do so before any Rust run above 4K on Phi-4-mini.
- **dp tables come from 512-token articles** (`ex6`). A dp arm that loses on long input may show a bad table, not a useless allocation.
- **KIVI groups in `explore_v8.py` read future tokens** (DEVLOG). In `long_tasks.py` a group is quantized only when complete.
- The prompts are plain completion, not chat templates, and the text is artificial. RULER's authors warn that such tasks are
  checks of behaviour and should not be preferred over realistic settings.

## 7. State of the script

`--self-check` covers: 4 real tokenizers x 3 tasks x 4 levels x 3 builds with exact lengths; gold answers recomputed from the text by a
separate solver; same seed gives the same text; cached and uncached logits agree to about 1e-6 of the logit spread for 5 bit settings,
per-head bits included; batched and single answers agree; KIVI groups do not leak; the Phi-4-mini fix; a full `run` with 7 arms on a
random model, resumed once; the analysis and a simulated 5% false-alarm rate (0.046).
**Not tested:** real weights, the GPU, real speed, F16 accuracy on any level.

    P=.venv/bin/python; T=<folder>/long_tasks.py
    $P $T --model qwen3-1.7b --contexts 5 --seed0 9000 --arms 16,16:none,none 3,3:diag,diag:mid+clip 3,2:diag,diag:mid+clip \
       --tasks kv:0 kv:1 kv:2 kv:3 vt:0 vt:1 vt:2 vt:3 agg:0 agg:1 agg:2 agg:3 --out pilot_qwen3-1.7b.jsonl
    $P $T --analyze pilot_qwen3-1.7b.jsonl          # then replace each ? below by the level chosen from the pilot
    $P $T --model qwen3-1.7b --tasks kv:? vt:? agg:? --tables benchmarks/exploratory/ex6_qwen3-1.7b.json --out main_qwen3-1.7b.jsonl

The script finds `explore_v8.py` two folders up; set `KVX_HARNESS` and `KVX_REPO` if it is moved.

## 8. Datasets that need a download (owner must approve each)

| Dataset | Source | Size | Licence | Use |
|---|---|---|---|---|
| GSM8K test, 1,319 problems (first choice) | huggingface.co/datasets/openai/gsm8k, `main/test-00000-of-00001.parquet` | 419,088 bytes (train, for the 8 examples: 2,306,545) | MIT | long generated answers; the most common generation test above |
| LongBench | huggingface.co/datasets/zai-org/LongBench, `data.zip` | 113,932,529 bytes | repository MIT; none shown on the dataset page | realistic long input; most items are longer than 4K and would be cut |
| SCBench | huggingface.co/datasets/microsoft/SCBench | 942 MB | MIT | contexts far too long for this Mac; not recommended |
| PG-19 | huggingface.co/datasets/deepmind/pg19 | 11.74 GB in all; size of the 100 test books alone not found | Apache-2.0 | long-text perplexity; low value here |
| RULER essays and QA | Paul Graham essays, SQuAD, HotpotQA through github.com/NVIDIA/RULER | not checked | code Apache-2.0; licences of the texts not checked | only for the original RULER; not needed |

Sizes and licences were read through a page-reading tool (Hugging Face pages and file lists, GitHub), not from the files.
GSM8K is not supported by the script yet. A problem needs roughly 200 decode steps, so 400 problems in batches of 8 would take about
3 h per arm on Qwen3-1.7B with the guessed step time; the Rust engine may be the better place.
