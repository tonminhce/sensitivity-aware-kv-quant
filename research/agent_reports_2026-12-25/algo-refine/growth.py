"""|S| per KV head and decoded token against context length t; power law per head; extrapolation; the hard cap 2/tau."""
import json, numpy as np
s = json.load(open("run3_stat.json")); t = np.arange(68, 513, 4)
print("tau  | mean |S| at t=64-128,128-256,256-512 | pooled exponent, per-head q10/50/90 | bytes/token at 512, 4K, 32K: fit [per-head exponents], constant fraction, cap | 4-bit uniform 136")
for e, r in s.items():
    n = np.array([v for v in r["n"].values()]).astype(float)              # [layer*article, head, rows]
    tau = 2.0 ** -int(e); m = lambda a, b: n[..., (t > a) & (t <= b)].mean(-1)
    b1, b2, b3 = m(64, 128), m(128, 256), m(256, 512); al = np.log2(b3 / b1) / 2; alp = np.log2(b3.mean() / b1.mean()) / 2
    row = []
    for T in (512, 4096, 32768):
        f = lambda x: 36 + 512 / T + 100 * np.minimum(x, min(T, 2 / tau)) / T
        row.append("%.0f / %.0f / %.0f" % (f(b3 * (T / 384) ** np.clip(al, 0, 1)).mean(), f(b3 * T / 384).mean(), f(np.full(1, 1e9))[0]))
    h = b3.mean(-1)
    fr = (b3 / 384); q = np.quantile(fr, [.1, .5, .9])
    print(e, "| %.1f %.1f %.1f | %.2f, %.2f %.2f %.2f |" % (b1.mean(), b2.mean(), b3.mean(), alp, *np.quantile(al, [.1, .5, .9])), " ; ".join(row), "| head frac q10/50/90 %.3f %.3f %.3f" % tuple(q))
