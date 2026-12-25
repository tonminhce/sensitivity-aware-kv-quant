"""Combined study: KL x1000, ratio of every arm to `diag` of the same bits with a 95% bootstrap over articles."""
import json, sys, numpy as np
from pathlib import Path
for f in sorted(Path(sys.argv[1]).glob("*/*/arms.json"), key=lambda f: (f.parts[-2], f.parts[-3])):
    r = json.loads(f.read_text())["rows"]; n = len(r); at = np.random.default_rng(0).integers(0, n, (4000, n))
    print(f"{f.parts[-2]} {f.parts[-3]} {n} articles, F16 NLL {np.mean([x['f16'][1] for x in r]):.4f}")
    k = {a: 1000 * np.array([x[a][0] for x in r]) for a in r[0]}
    for q in ("diag", "diag_shape", "tdiag", "tdiag_shape", "wdiag", "wdiag_shape"):
        for s in ("", "_skip1"):
            if f"{q}_2,2{s}" not in k: continue
            c = []
            for b in (2, 3, 4):
                x, y = k[f"{q}_{b},{b}{s}"], k[f"diag_{b},{b}"]
                lo, hi = np.percentile(x[at].mean(1) / y[at].mean(1), [2.5, 97.5])
                c.append(f"{b}b {x.mean():7.1f} ({x.mean() / y.mean():.2f} [{lo:.2f},{hi:.2f}])")
            print(f"  {q + s:18}", *c)
