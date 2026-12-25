"""Equal total bytes: error of the code without a shared part, interpolated (log error, linear in bits) to the same bits per element, over the error of the arm. Per layer, windows 1 2 3 4."""
import json, numpy as np
d = json.load(open("score.json")); w = "[1, 2, 3, 4]"; base = d["none"]["layers"]; ls = [k for k in base if k.endswith(w)]
for arm, r in d.items():
    if arm == "none" or not all(k in r["layers"] for k in ls): continue
    x = r["bits"] / 28672; row = []
    for i in (0, 1):
        for b in "123":
            o = []
            for k in ls:
                n = [np.log(base[k][c][i]) for c in "123"]; j = min(int(b), 2) - 1; o.append(n[int(b) - 1] + (n[j + 1] - n[j]) * x - np.log(r["layers"][k][b][i]))
            row.append(f"{np.exp(np.mean(o)):.2f} (worst layer {np.exp(min(o)):.2f})")
    print(f"{arm:14} bytes/token {r['bits'] / 8:.0f}, bits/element {x:.3f} | score error, 1/2/3 bits: {', '.join(row[:3])} | attention KL: {', '.join(row[3:])}")
