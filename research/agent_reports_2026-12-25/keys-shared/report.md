# Keys with information shared by all layers (2026-12-25)
Offline test, dumped tensors, 512-token windows, no model run. Fit: windows 0..27 of fit_*, maps of the rest: 28..31, scored on test_* with the real Queries.
1. One complex PCA per rotary frequency: energy left 0.317 / 0.229 / 0.156 / 0.099 / 0.059 for 256 / 512 / 1,024 / 2,048 / 4,096 numbers. As a complete code it gains
   nothing at equal bytes (0.95 to 1.00 times). Dead.
2. Chunk frame: 87% of the Query-weighted energy is in frequencies 24..63, which turn slowly. Undo RoPE only up to the centre of a chunk of B positions, one real PCA over all
   layers, heads and frequencies in that frame; the reader turns and projects the Query once per chunk. What the frame misses goes to the rest, so the reader is exact.
   Energy left (B = 64; 256): 256 numbers 0.164; 0.181, 1,024: 0.087; 0.101, 2,048: -; 0.073. Free PCA: 0.136, 0.068.
3. All 28 layers, windows 1..4 (table.py): see final.log, final2.log. Sweeps on layers 2 8 14 20 26, windows 0 5: score.json, final3.log.
4. Blocks of layers (4 x 256, 7 x 128): not better per byte than 256 numbers for all layers.
5. Previous token: 0.78 of the energy left (one factor), 0.66 (matrix per head); after the shared part the correlation is 0.25..0.28, worth about 0.06 bits. Dropped.
6. Keys from the stored Value code: 0.287 / 0.244 / 0.213 left with 256 / 512 / 1,024 numbers. 128 own Key numbers (64 bytes) give 0.215. One code of 1,024 for both: Keys 0.116, Values 0.311 (alone 0.289).
Limits: per-frequency basis used all 32 fit windows and a diagonal weight; first PCA runs held 820 MB and one test peaked at 1.06 GB (limit 600 MB); only Wikipedia text; 4,096 numbers not run in the chunk frame.
End to end: key_arm.py (checked on CPU with four layers only).
