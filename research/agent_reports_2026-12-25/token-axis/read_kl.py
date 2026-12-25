"""Splits the measured GPU gain (ex11, diag maps, KL) into first token and age, all positions and positions >= 256."""
import json, numpy as np
S = "/private/tmp/claude-501/s/395372284326/scratchpad/ex11/tokens_"
for m in ("qwen3-1.7b", "phi4-mini", "smollm3-3b"):
    R = json.load(open(S + m + ".json"))["rows"]; k = lambda a, lo, hi: np.array([np.mean(r[a][2][lo:hi]) for r in R])
    for B in (2, 3, 4):
        for n, a, b in (("first/uniform", f"tk{B}-first+u", f"{B},{B}+u"), ("age/first", f"tk{B}-pos+u", f"tk{B}-first+u")):
            out = []
            for lo, hi in ((0, 8), (2, 4), (4, 8)):
                g = np.log(k(b, lo, hi) / k(a, lo, hi)) / 2 / np.log(2); out.append(f"{k(a,lo,hi).mean()/k(b,lo,hi).mean():.2f} {g.mean():+.2f}+-{2.2*g.std(ddof=1)/len(g)**.5:.2f}")
            print(f"{m:12} B={B} {n:14} ratio, bits: all {out[0]} | 128-255 {out[1]} | 256-511 {out[2]}")
