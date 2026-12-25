"""KL x1000 per map, bits and token position; ratio to the map in use with a 95% bootstrap over articles."""
import json, sys, numpy as np
from pathlib import Path
rng = np.random.default_rng(0)
for f in sorted(Path(sys.argv[1]).glob("*/*/arms.json")):
    r = json.loads(f.read_text())["rows"]; n = len(r); at = rng.integers(0, n, (4000, n))
    print(f.parts[-3], f.parts[-2], n, "articles, F16 NLL", round(np.mean([x["f16"][1] for x in r]), 5))
    k = {a: np.array([x[a][0] for x in r]) * 1000 for a in r[0]}
    for q in ("rot", "diag", "tdiag", "wdiag", "wdiag16"):
        out = []
        for b in (2, 3, 4):
            x, y = k[f"{q}_{b},{b}"], k[f"diag_{b},{b}"]
            lo, hi = np.percentile(x[at].mean(1) / y[at].mean(1), [2.5, 97.5])
            out.append(f"{b}b {x.mean():8.1f} ({x.mean() / y.mean():.2f} [{lo:.2f},{hi:.2f}])")
        print(f"  {q:8}", *out)
