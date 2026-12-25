# Shared brief, round 2 (read fully, then only the parts of BRIEF.md you need: its "Hard rules" and "Real tensors" sections still bind you)

Date 2026-12-25. Owner's goal: a top-venue paper on KV-cache quantization. Hardware: one Mac mini M4, 16 GB, no other GPU. Models up to about 4B now.
All numbers are exploratory: 12 development articles of 512 tokens, score = KL from the unquantized cache per token, times 1000.
"Bits saved" of a method = ln(KL uniform / KL method) / (2 ln 2) at equal mean bits.

## What we know now
1. Quantizers: `paper` (symmetric absmax, no map), `mid` (half-integer levels, clipped scale), `rot` (+ Hadamard), `diag` (+ channel scaling from Query and Key moments), `stack` (= `diag` with moments averaged over token positions + shaped rounding of Keys: single codes moved to lower e'We, W = mapped Query second moment + first token exact).
2. Gain of allocating bits over layers and K/V, mean of 2.5 / 3 / 3.5 / 4 bits, 95% t interval over articles. Qwen3-1.7B: paper 1.02 [0.97,1.06], mid 0.80, rot 0.73, diag 0.11 [0.08,0.14]. Phi-4-mini: 0.29, 0.21, 0.17, diag 0.10 [0.06,0.14]. SmolLM3-3B and Qwen3-4B are running.
3. **Gain per allocation axis with `diag`, in bits, Qwen3-1.7B / Phi-4-mini at 3 bits, then at 4 bits:** Key versus Value split 0.00 / 0.00, 0.00 / 0.00; layers 0.08 / 0.10, 0.15 / 0.09; KV heads 0.23 / 0.16, 0.25 / 0.21; tokens by age (first token 8 bits, newest 64-token block more bits, older blocks fewer; causal, no side information) 0.40 / 0.27, 0.59 / 0.46. With `rot` on Qwen3-1.7B the Key/Value split alone gives 1.51 at 3 bits.
   So conditioning removes the axes on which most allocation papers work, and leaves the token axis. Candidate headline: "What is left to allocate? With a well-conditioned quantizer, KV bits belong to tokens, not to layers."
4. `stack` against `diag` at equal bits (KL ratio at 2 / 3 / 4 bits): positions 0-511 0.62-0.66 / 0.48-0.64 / 0.49-0.60 on all four models; positions 3584-4095 0.13-0.41 / 0.22-0.37 / 0.22-0.35. Maps calibrated on short texts drift with the rotary angle, and shaped rounding makes that worse (up to 1.41x) unless the moments are averaged over positions.
5. A 16-state trellis code with Query-weighted search gives another factor of about 0.5 offline (GPU run queued). Learned maps add only about 0.1 bit. 1-bit Values fail. Predicting the gain without measuring is only good to a factor of 2.
6. Allocation of the token axis has so far been tested only on running text, not on retrieval, where old tokens matter. A GSM8K runner and synthetic long-context tasks exist (`eval-design/long_tasks.py`).

## Known prior art (never call new)
All of BRIEF.md's list, plus: position drift and position-averaged moments (FlagRot 2611.03992 App. A.4; PM-KVQ 2505.18610 Sec. 3.3; Dual-QK 2610.09827 Sec. 3.4), Query-aware codes (SQuat 2503.24358), trellis codes for KV (MiSTiQ 2611.21216), age ladders (TalkMosaic 2409.13941; PM-KVQ Sec. 3.1), attention-based token precision (MiKV, SKVQ 2405.06219, others), mean Key removal (CarrierKV 2611.26857, FlagRot), "a weak quantizer gains more from allocation" (RateQuant 2605.06675 Tables 3 and 16, KV-COBRA 2609.24298 Sec. 6), OSTQuant, FlatQuant, HQMQ 2605.27646, survey 2608.25188. HeadQ is withdrawn: do not cite.

## Files
- First-round reports: `/private/tmp/claude-501/s/395372284326/scratchpad/swarm/<agent>/report.md` (22 of them; read the ones your task names).
- Newest harness: `/private/tmp/claude-501/s/395372284326/scratchpad/stack2/` (`explore_kv_transforms.py`, `explore_allocation.py`, `explore_stack.py`, `explore_stack_alloc.py`, `explore_codes.py`, `trellis.py`, `gsm8k.py`). Read-only for you; copy what you need into your folder.
- Raw results: repo `benchmarks/exploratory/ex9_*, ex10_*, ex11_*, ex13_*`; readers in `benchmarks/exploratory/code/report*.py`.

## Rules repeated because they were broken once
Repo and other agents' folders are read-only. No MPS, no model above 1 GB, 1 thread, 700 MB RAM, `nice -n 15`, at most ONE process at a time and 10 minutes each (locked CPU studies are running). Stop processes only by an id you started, never with a pattern. No sealed data. No downloads except web pages of papers. No invented numbers or citations; say for each paper what you read yourself. Do not start other agents. Write `report.md` early and update it; at most 35 tool calls. Final message at most 400 words, most important finding first, with evidence and what you did not check.
