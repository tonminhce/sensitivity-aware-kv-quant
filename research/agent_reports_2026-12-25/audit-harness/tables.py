"""Predicted KL of the DP, of uniform, and of a finer bit menu, from the stored tables (no model)."""
import json, sys, math
import numpy as np
sys.path.insert(0, "/private/tmp/claude-501/s/395372284326/scratchpad")
import explore_v8 as ex
E = "/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/"
def interp(cell):  # log-linear between measured widths
    c = dict(cell); ks = sorted(cell)
    for b in (5, 6, 7):
        t = (b - 4) / 4; c[b] = math.exp((1 - t) * math.log(max(cell[4], 1e-12)) + t * math.log(max(cell[8], 1e-12)))
    return c
for m in ("qwen3-1.7b", "smollm3-3b", "qwen3-4b", "phi4-mini"):
    r = json.load(open(E + f"ex6_{m}.json"))
    for case, tab in r["measured"].items():
        tab = ex.number_keys(tab)
        neg = [(i, s, b, v) for i, row in enumerate(tab) for s in (0, 1) for b, v in row[s].items() if v <= 0]
        nonmono = [(i, s) for i, row in enumerate(tab) for s in (0, 1) if not row[s][2] > row[s][3] > row[s][4] > row[s][8]]
        cost = lambda al: sum(tab[i][s][b] for i, p in enumerate(al) for s, b in enumerate(p))
        fine = [[interp(c) for c in row] for row in tab]
        A = {k: np.array(v) for k, v in r["arms"].items()}
        line = []
        for X, us in ((2.5, ("3,2", "2,3")), (3, ("3,3", "4,2")), (3.5, ("4,3", "3,4")), (4, ("4,4",))):
            al = ex.allocate(tab, X)
            stored = [tuple(p) for p in r["allocations"][f"dp{X:g}:{case}"]]
            assert al == stored, "allocation not reproduced"
            assert abs(np.mean(al) - X) < 1e-9, (np.mean(al), X)
            f = ex.allocate(fine, X); fc = sum(fine[i][s][b] for i, p in enumerate(f) for s, b in enumerate(p))
            u = min(cost([tuple(map(int, q.split(",")))] * len(tab)) for q in us)
            ub = min(us, key=lambda q: A[f"{q}:{case}"].mean())
            real = 100 * (A[f"dp{X:g}:{case}"] - A[f"{ub}:{case}"]).mean()
            line.append(f"{X}: uni {100*u:.2f} dp {100*cost(al):.2f} fine {100*fc:.2f} | real {real:+.2f}")
        k8 = [row[s][8] for row in tab for s in (0, 1)]
        print(f"{m:11} {case:20} nonmono {len(nonmono)} neg {len(neg)} KL8 max {100*max(k8):.4f}\n   " + "\n   ".join(line))
