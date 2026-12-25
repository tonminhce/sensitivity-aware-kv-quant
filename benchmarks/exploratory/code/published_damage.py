"""Does allocation gain follow damage in PUBLISHED numbers? RateQuant (arXiv 2605.06675 v2) Table 3, WikiText-2 perplexity, no intervals.
Damage = excess NLL of the uniform cache, ln(PPL / PPL fp16); gain = ln(excess before / excess after) / (2 ln 2) bits.
Columns: uniform, Cal (bits over KV heads), Cal+Sep (the same with separate Key and Value budgets).
Cells checked against the HTML page on 2026-12-25."""
import numpy as np
FP = (9.53, 10.24, 13.19)  # Qwen3-8B, Llama3.1-8B, Qwen3-4B
T = """KIVI 2.5 49.32 73.12 14.86 58.24 85.31 18.42 72.86 106.2 22.15
KIVI 3.0 10.81 11.30 10.52 12.86 13.45 12.48 15.24 15.92 14.76
KIVI 3.5 10.24 10.34 10.07 11.42 11.52 11.18 14.28 14.42 13.95
KIVI 4.0 9.65 9.72 9.58 10.71 10.78 10.62 13.72 13.82 13.58
QuaRot 2.5 34.88 50.52 28.33 42.56 61.24 35.12 51.24 74.86 42.68
QuaRot 3.0 11.90 10.84 10.58 13.86 12.68 12.35 16.42 15.02 14.62
QuaRot 3.5 10.21 10.17 10.08 11.48 11.42 11.32 14.35 14.28 14.15
QuaRot 4.0 9.71 9.74 9.62 10.78 10.82 10.68 13.82 13.88 13.68
TurboQuant 2.5 11.79 10.67 10.57 13.18 11.92 11.72 15.42 14.32 14.21
TurboQuant 3.0 10.92 9.96 9.88 11.86 10.92 10.82 14.28 13.72 13.62
TurboQuant 3.5 10.00 9.78 9.72 10.92 10.64 10.56 13.89 13.52 13.45
TurboQuant 4.0 9.94 9.65 9.59 10.71 10.45 10.38 13.72 13.42 13.35"""
b = lambda fp, x, y: np.log(np.log(x / fp) / np.log(y / fp)) / (2 * np.log(2))  # noqa: E731
P = []
print("quantizer bits | damage, three models | heads | separate K/V on top | both")
for line in T.splitlines():
    q, m, *v = line.split(); v = np.array(v, float).reshape(3, 3)
    c = [(np.log(u / fp), b(fp, u, h), b(fp, h, s), b(fp, u, s)) for fp, (u, h, s) in zip(FP, v)]
    P += [(q, float(m), *x) for x in c]
    print(f"{q:10} {m} |", " ".join(f"{x[0]:.3f}" for x in c), "|", " | ".join(" ".join(f"{x[i]:+.2f}" for x in c) for i in (1, 2, 3)))
r = lambda x: np.argsort(np.argsort(x))
rho = lambda s, i: np.corrcoef(r([p[2] for p in s]), r([p[i] for p in s]))[0, 1]
print("rank correlation of damage with: heads %.2f, separate K/V %.2f, both %.2f (36 cells, not independent)" % tuple(rho(P, i) for i in (3, 4, 5)))
print("mean over cells with damage 0.03-0.5 nats (heads, K/V, both):")
for q in ("KIVI", "QuaRot", "TurboQuant"):
    s = np.array([p[2:] for p in P if p[0] == q and .03 <= p[2] <= .5]); print(f"  {q:10} n={len(s):2} damage {s[:,0].mean():.3f}  ", s[:, 1:].mean(0).round(2))
