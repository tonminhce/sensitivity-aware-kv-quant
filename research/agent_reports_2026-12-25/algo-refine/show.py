import json, sys, math, numpy as np
r = json.load(open(sys.argv[1])); pat = sys.argv[2] if len(sys.argv) > 2 else ""
print(f"{'arm':30} {'B/tok':>6} {'K B':>5} {'frac':>5} | rms rel.err: rms-over-layers  median  worst layer | tune0 tune1")
for k, v in r.items():
    if pat and pat not in k: continue
    e = np.array([x[2] for x in v]); a = np.array([x[1] for x in v]); by = np.mean([x[3] for x in v])
    f = np.mean([x[4] for x in v]) if v[0][4] is not None else float("nan"); kb = np.mean([x[5] for x in v]) if v[0][5] is not None else float("nan")
    print(f"{k:30} {by:6.1f} {kb:5.1f} {f:5.3f} | {math.sqrt(e.mean()):.4f} {math.sqrt(np.median(e)):.4f} {math.sqrt(e.max()):.4f} L{v[int(e.argmax())][0]:02d} | {math.sqrt(e[a=='tune0'].mean()):.4f} {math.sqrt(e[a=='tune1'].mean()):.4f}")
