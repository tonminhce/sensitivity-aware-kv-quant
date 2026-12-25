p='/private/tmp/claude-501/s/395372284326/scratchpad/swarm/novelty/report.md'
s=open(p).read()
def r(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:60]); s=s.replace(a,b)
r("was not found anywhere.","was not found with my queries. Our 4-bit null result, taken alone, is already predicted by RateQuant Sec. 4.5 (see 1b).")
r("## 2. Close works\n","""## 1b. How much do RateQuant App. M.4 / Table 16 and Sec. 4.5 already cover?
Covered (we must credit it):
- Data pattern. Table 16 + Table 3 (Qwen3-8B, 4 bits): gain 55.0 on RTN, 0.7 / 0.9 / 3.6 on KIVI / QuaRot / TurboQuant (100 x ln ratio). App. M.4 itself calls RTN the weakest quantizer and ties the large gain to large error.
- Our 4-bit null. Sec. 4.5 condition 2: little gain unless uniform minus FP16 is at least about 0.2 PPL. Our conditioned uniform 4-bit loss is +0.5 / +0.7 / -0.3 / +1.3 (100 x NLL, brief), which I convert to about 0.08 / 0.07 / <0 / 0.13 PPL. All are below that threshold, so "no gain at 4 bits" follows from their checklist: nothing is left to recover.
- Partly the layer level. Table 7 (App. E): layer-level rules on KIVI at 2.5 bits 49.32 -> 38.41 (KVmix rule) / 35.73 (KVTuner rule); per-layer allocation on TurboQuant at 3.5 bits 10.00 -> 9.85. In 100 x ln: 25.0 / 32.2 against 1.5. The bit widths differ (2.5 and 3.5), so this is not a crossed test.
Not covered:
- Why the gain shrinks. RateQuant explains it by headroom. Theorem 3 sets the relative gain to AM/GM of gradient sensitivities, computed "without quantization" and reused across quantizers (Sec. 3.1-3.2); Sec. 3.1 calls head heterogeneity a general property of modern LLMs. In that theory a better quantizer lowers the error but not the spread. We measure the spread itself falling with the quantizer (2.74 -> 0.24, 3.40 -> 0.17 on the two Qwen3 models; only 0.54 -> 0.26 on SmolLM3). This is the part that goes beyond them and tests their assumption.
  Caveats: their weights are per head and gradient-based, ours are measured KL per layer tensor. Large KL values with the weak quantizer may not be additive.
- Same bits, same calibration, layers x K/V, exact DP, paired intervals, four models, query-aware diagonal.
Consequence: lead with the SPREAD result and with low-bit cells where headroom exists. Do not lead with the 4-bit null.

Our own low-bit cells (I recomputed these from ex6_*.json, 24 dev articles, conditioned, 100 x NLL, 95% paired t interval):
| | Qwen3-1.7B | SmolLM3 | Qwen3-4B | Phi-4-mini |
|---|---|---|---|---|
| dp4 - K4V4 | -0.12 [-0.86,+0.61] | -0.36 [-0.64,-0.07] | +0.17 [-0.21,+0.55] | -0.02 [-0.59,+0.54] |
| dp3 - K3V3 | -2.94 [-4.62,-1.26] | -0.67 [-1.37,+0.04] | -3.67 [-4.71,-2.63] | +0.45 [-0.49,+1.39] |
| K4V2 - K3V3 | +2.02 [+0.15,+3.89] | +0.56 [-0.25,+1.38] | -4.04 [-5.73,-2.36] | +3.99 [+3.07,+4.92] |
| K4V3 - K3V4 | -2.76 [-4.35,-1.17] | -0.86 [-1.78,+0.06] | -4.98 [-5.95,-4.01] | -1.46 [-2.26,-0.66] |
So the "and key/value-wise" part of the claim holds only at 4 bits. At 3 and 3.5 bits the K/V split still matters after conditioning, and the brief's "best layer-uniform split" baseline already contains that split. At 3 bits, layer allocation still helps Qwen3-1.7B.

## 2. Close works
""")
r("(100 x NLL) once Keys","(100 x NLL; small, but its interval excludes zero on SmolLM3) once Keys")
r("AIME25 at 4 bits. If","AIME25 at 4 bits; its FIXED layer sensitivity allocation gives 36.67, the same as uniform. If")
r("- A pre-stated equivalence margin","- Gain as a share of the loss to FP16 as well as the absolute gain, so the headroom explanation can be told apart from the spread explanation.\n- A pre-stated equivalence margin")
r("RateQuant (2605.06675): Table 16 against Table 3 already shows our pattern,","RateQuant (2605.06675): Table 16 against Table 3 already shows our pattern, Sec. 4.5 predicts our 4-bit null,")
r("(read: Tables 1, 3, 6, 7, 16, 23-25, Sec. 4.3-4.5, App. M.4)","(read: Tables 1, 3, 6, 7, 16, 17, 23-25, Sec. 3.1-3.4, 4.3-4.5, 5, App. E, M.4)")
open(p,'w').write(s)
