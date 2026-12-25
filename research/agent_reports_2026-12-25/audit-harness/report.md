# Audit of explore_v8.py

All 539 lines read, plus the run scripts ex2-ex8, the diffs v2..v8, and how `research/run_stage7_conditioning.py` uses the module.
CPU only, tiny random models (Qwen3, SmolLM3, Phi-3 classes) and the stored ex2/ex5/ex6 JSON files. No real model was loaded.

Reproduce (from the repo root, `OMP_NUM_THREADS=2 .venv/bin/python <file>`):
`test_harness.py` (output in `test_harness.out`), `tables.py`, `tables2.py`, `split_half.py`, `rust_vs_harness.py`, all in this folder.

**Result: no coding error found that creates the reported effect.** One reproduced bug (KIVI arm looks ahead). Four design limits change what may be claimed.
Units below: 100 x nats. Model order: Qwen3-1.7B / SmolLM3-3B / Qwen3-4B / Phi-4-mini.

## Findings, by effect on a conclusion

### 1. The allocator minimizes KL, the arms are scored only by NLL, and on Phi-4-mini the two disagree (design gap)
`measure`/`allocate` (l. 401-447) use KL to the unquantized run; `nll` (l. 470) is the only final score. KL of a final arm is never computed.
Sum of the measured per-tensor KL (additive prediction, tune articles) for `diag`, best uniform split -> dp, with the NLL change on validation:

| mean bits | Qwen3-1.7B | SmolLM3 | Qwen3-4B | Phi-4-mini |
|---|---|---|---|---|
| 4 | 2.35 -> 2.16 (-0.12) | 1.49 -> 1.38 (-0.36) | 1.07 -> 1.06 (+0.17) | 2.33 -> 1.84 (-0.02) |
| 3.5 | 4.30 -> 3.70 (-0.39) | 2.69 -> 2.27 (-0.25) | 1.81 -> 1.73 (+0.31) | 4.71 -> 3.30 (+0.54) |
| 3 | 9.17 -> 7.66 (-2.94) | 5.68 -> 4.26 (-0.67) | 4.27 -> 3.63 (+0.38) | 10.61 -> 6.15 (+0.45) |

(Uniform prediction = the split with the smaller predicted KL; NLL = against the split with the smaller NLL, as in paired6.py.)
At 3 bits the tables predict 15-42% less KL after conditioning. On Phi-4-mini that is 4.5, and NLL shows +0.45 [-0.49, +1.39].
Either the additive table is wrong there or NLL does not see the difference; the stored data cannot tell. NLL excess equals KL only if the text is drawn from the model.
"The gain disappears" is supported in NLL, not in output fidelity.
Fix: also score every final arm by KL to the unquantized run on the validation articles (one extra reference pass per article).

### 2. The bit menu {2,3,4,8} hides most of the possible gain at 4 bits (design limit)
Without 5, 6, 7 bits, one 8-bit tensor must be paid by four tensors going from 4 to 3 bits, or two going to 2. With 5-7 bits filled in log-linearly between the measured 4 and 8 (an assumption; the measured 4/8 ratio in `diag` is 245-260, theory 256), the DP reaches at 4 bits, `diag`:
2.35 -> 1.84, 1.49 -> 1.12, 1.07 -> 0.91, 2.33 -> 1.51, i.e. 15-35% less KL instead of 1-21%.
In absolute terms at most 0.8, so the 1.0 margin is not threatened. The relative statement "allocation finds nothing after conditioning" is.

### 3. At 4 bits the equivalence test can hardly fail (design limit)
`diag` uniform 4 bits is only +0.54 / +0.66 / -0.33 / +1.27 above the unquantized run and the margin is 1.0. Unless allocation beats the unquantized model, there is almost nothing to gain.
Contrast C2 at 4 bits therefore shows "nothing left to gain", not "allocation stopped working". 3 bits is the informative budget, and there Qwen3-1.7B keeps -2.94 [-4.62, -1.26].

### 4. "Paper quantizer" at 3 and 2 bits is not a format of the paper (labelling, affects C1 and C2_removed)
Code `max` has 3, 7, 15, 255 levels; `mid` has 4, 8, 16, 256 (tested). Relative error on Gaussian vectors: 2 bits 0.588 against 0.116, 3 bits 0.075 against 0.035.
The committed engine has only Int8, K8V4, K4V8, Int4 and asymmetric 2-bit KIVI (`precision.rs` at HEAD). dp4 of the paper arm also uses 3- and 2-bit tensors.
Within one arm dp and uniform share the code, so no arm is favoured inside a contrast. Between arms, codes and map change together.
Control with equal codes, no map (`none,none:mid+clip`), dp minus best uniform:
4 bits -1264 / -1.8 / -104 / +0.1; 3 bits -835 / -163 / -78 / -28. `diag` with the same codes: -0.1 / -0.4 / +0.2 / -0.02 and -2.9 / -0.7 / +0.4 / +0.5.
So the map, not the extra level, removes the gain. This control should be reported next to the paper quantizer.
But it is not "a better quantizer without a map": codes i+1/2 cannot store values near 0. With one channel 20 times larger, the error on the other channels is 2.29 (`mid+clip`) against 0.94 (`max`) at 2 bits and 0.44 against 0.41 at 4 bits. On the real models uniform 4 bits is worse with `mid+clip` than with `max` on three of four (1358 against 755, 12.9 against 7.5, 15.7 against 14.1; Qwen3-4B 138 against 635).
Missing cell: `max` codes with `diag` and dp.

### 5. BUG, reproduced: the KIVI arm sees future tokens (l. 238-250)
Key ranges are taken over groups of 64 tokens including tokens after the scoring position. Changing tokens 60-62 changes the logits at positions 0-59 by up to 2.8 / 6.3 / 7.1 in the three tiny models; for `max` and `mid` the change is exactly 0. One pass also differs from token-by-token decoding (gap 4.8 / 7.6 / 10.0; `mid`: 4e-15).
Tiny random models: the size says nothing about real models. The docstring "stricter than KIVI" is wrong for this reason.
Affects ex7 and the `kivi` arms of stage 7 only; nothing in the brief's list of results.
Fix: ranges over completed groups only, newest incomplete group unquantized, as in KIVI and in `kivi.rs`. Its two extra numbers per group also cost bytes that `mean_bits` ignores.

### 6. Small points
- "FP16" is not rounded to FP16: 16 bits returns the FP32 tensor (l. 215, 256). Rust with real FP16 differs by -0.04 / -0.00 / -0.09 / -0.39 on 4 articles. Call it "unquantized".
- The best uniform split is chosen on the scoring articles. This favours uniform, but choosing on one half and scoring on the other moves no `diag` contrast by more than 0.1 and no `rot` contrast by more than 0.3 (`split_half.py`).
- At 5 bits the only uniform arm is 8,2, a poor split. "dp5 minus uniform" (`diag`: -1.9 / -2.8 / -0.2 / -5.9) is not evidence for allocation; dp5 minus 4,4 is -0.1 / -0.5 / +0.2 / -0.9.
- `measure` returns only the mean over 3 articles, so the noise of the allocation cannot be estimated. Store per-article values.
- KL uses positions 16, 20, ..., 508; NLL uses all 511. Not a bug, but the first 16 positions never enter the allocation.
- `mid` codes an all-zero vector as +s/2, not 0. Irrelevant for real vectors.
- The brief calls sqrt(q/k) "the scaling". The code multiplies channels by (q/k)^(1/4); sqrt(q/k) is P = M^T M (l. 330). `10b-conditioned-kv-quantization.md` has it right.
- The brief omits Phi-4-mini's spread: paper/mid/rot/diag 0.70 / 0.61 / 0.65 / 0.37, the weakest drop of the four.

## Checked and found correct
- Attention: equals an independent implementation written from "store Q(Mk), Q(Wv); read with M^-T q, W^-1" on random tensors with 6 Query and 2 KV heads (gap 7e-14; deliberately wrong versions differ by more than 30) and inside the three model classes with none/rot/diag/full, mixed layers and mixed heads.
- The current token's own Key and Value are quantized too. One pass equals token-by-token decoding for `mid`. Rust does the same (`valid_keys` in `quantized/attention.rs`).
- Order: rotary embedding, then map, then quantizer (transformers 5.27 calls the attention function after RoPE). KV heads are repeated after quantization and in the right order. SmolLM3 layers without RoPE work.
- Maps: |M M^-1 - I| at most 3.4e-8; `diag` is optimal among diagonal maps, `full` reaches the bound (tr (Sk Sq)^1/2)^2.
- One scale per token and head, as in Rust `codec.rs`; equal level counts at 4 and 8 bits; clip list identical to `encode_mid`.
- `measure`: restart from stored hidden states equals full runs (relative error below 3e-4 at 2-4 bits, below 6e-8 nats absolute at 8 bits). 8-bit values are not rounding noise.
- `allocate`: equals brute force on 400 random problems, half of them non-monotone, always exactly on budget. All stored ex6 allocations are reproduced and sit exactly at the mean. `allocate_heads`: equals brute force on 100 problems, bits reach the right layer, side and head.
- Codes, clip and maps are the same when measuring and scoring; the cache key contains them.
- Leakage: `calibration`+`tune` fit the maps, `tune[:3]` the allocation, `validation` is only scored. No shared article ids or titles; 1 of 24 validation articles shares one 16-token run with a fitting article.
- Repeatability: ex2, ex5 and ex6 give bit-identical NLLs for shared arms.
- Rust against harness on 24 articles, `diag`: 4 bits +0.30 / -0.12 / +0.42 / -0.16, 3 bits +0.62 / +0.21 / -0.49 / +0.75, every interval contains 0 (`cmp24.py`).
- The numbers in the brief were recomputed from ex6 and match.

## Not checked
- GGUF decoding against the HF weights: the safetensors files are not on this machine. Indirect evidence only: Rust FP16 agrees on all four models.
- The paper-quantizer arms against Rust, except on Qwen3-1.7B (4 articles).
- `export`; MPS arithmetic; the size of the KIVI leak on real models; ex8 (not finished).

## Disclosure
While looking for Rust outputs I printed the start of the existing file `d_qwen3-1.7b_neon.out`, which shows one FP16 NLL, and the job names of the three `d_*_neon.out` files. Their articles are not in the development file, so they may belong to the sealed split. I did not open the sealed file, did not check this, and used no loss from those files.
