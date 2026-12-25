# Third round: a better KV-cache quantizer (read fully; about 3 minutes)
Read also the "Hard rules" and "Real tensors" parts of `BRIEF.md` in this folder. They hold, with these changes: at most ONE process, 1 thread (`OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`), 450 MB RAM, `nice -n 15`; no MPS; at most 45 tool calls; about 45 minutes of wall time (`date` first). Longer jobs in the background, in pieces that save their result.
Write only in your own folder `/private/tmp/claude-501/s/395372284326/scratchpad/swarm/<your-name>/`. `report.md` early, then improve it.

## Where we stand (Keys and Values of transformer KV caches, equal bytes)
Reader: score = (M^-T q) . Q(M k) after a fixed map M (`tdiag`: channel scaling + Hadamard, moments averaged over positions). First token kept exact.
Layer-output error x 1000, geometric mean over 28 layers of Qwen3-1.7B, 2 / 3 / 4 bits (+0.25 bit per value for the scale in all arms), scored on tune1, fitted on other texts:
tdiag + plain codes 193 / 42.5 / 10.5; + shaped rounding of Keys (`shape`, minimizes e'We, W = Query second moment in the mapped space) 120 / 27.7 / 7.2; + 16-state trellis (`tcq`) 91 / 18.7 / 4.6; **trellis searched in the metric W (`tcqw`) 57.1 / 12.5 / 3.1 = the bar to beat**; WUSH-KV map with its own codes 155 / 35.7 / 9.9, with `tcqw` 55.8 / 12.3 / 3.1.
So the map no longer matters; the ENCODER does. W is used by the encoder only: the decoder never needs it, so an encoder may use any information at zero stored bytes.
End to end so far only `shape` (KL 0.48-0.66 of plain codes on four models). `tcq`/`tcqw` are queued on the GPU.
Published already: trellis codes for KV caches without a Query weight (MiSTiQ 2611.21216), for weights (QTIP 2406.11235, with a bit-shift trellis), mean-Key removal (CarrierKV 2611.26857, FlagRot 2611.03992, PRO-KV 2612.19709), unbiased scale (RaBitQ, 2604.19528), transform coding with bits per channel (KVTC 2511.01815, AATC 2608.14191), output-aware rotation (2608.02691), recent window (KIVI), bias-matched decoding (2612, alphaXiv).

## Already tried and settled (do not repeat)
Lattices E8/Leech (below the trellis), dither, Wiener read-out, softmax bias correction, exact side scalars, learned maps (about 0.1 bit), sign-data hiding, score-dependent token widths and guards by attention or rarity (age rule is as good), coarse-to-fine reads, cross-layer prediction (dense map per layer), 1-bit Values. Reports with details: `algo-*/report.md`, `token-axis/report.md`, `blitz-limit/`.
Known survivors not yet combined with `tcqw`: mean Key removal before RoPE (KL x0.47 on top of `shape`), channel prediction `gtd` (+1.9 dB net at 3 bits, big static tables), previous-token prediction, unbiased scale, `evq` for Values (0.69 of plain at 2 bits; plain trellis on Values gives 0.53).

## One yardstick for all
Use `baseline-port/offline_real.py` and `published_arms.py` (copy them into your folder, never edit the originals) and `algo-codes/` for the trellis. Report every result as output error x 1000, geometric mean over the 28 layers, at 2 and 3 bits, for (a) Keys and Values quantized at the same bits, (b) Keys only, (c) Values only, plus the ratio to `tcqw` with the number of layers improved, on BOTH folds (score tune1, fit without it; then tune0). Always include `tcqw` measured by your own run as a control: it must reproduce the table above. If your method needs fewer layers for a first look, say which and why, then confirm on all 28. Anything tuned on the scored article is not a result.
State: extra bytes per token, static table size, encoder operations per token (multiplications), decoder change. A method that slows the decoder a lot must win a lot.
Negative results are welcome: say what kills the idea and the number.

## Final message
At most 300 words, plain language: (1) verdict in one sentence with the number against `tcqw` on both folds; (2) table; (3) what it costs; (4) what is new against the literature and what you could not check; (5) the exact command or function I should put on the GPU, if it deserves GPU time.
