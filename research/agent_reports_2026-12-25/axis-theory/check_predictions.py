"""python check_predictions.py MODEL [DIR]: measures the quantities of predictions.json from ex9_* and ex11_* files in DIR (default: repo)."""
import json, sys, numpy as np
from axis import B, U, sp, nested
from ex6add import allocate
import axis
def measure(m, E):
    rows = json.load(open(E + f"ex9_allocation_{m}.json"))["rows"]; K = {k: np.array([r[k][0] for r in rows]) for k in rows[0]}; n9 = len(rows)
    ft, fv = (np.load(E + f"ex9_fisher_{s}_{m}.npz") for s in ("tune", "validation")); a = [str(x) for x in ft["quantizers"]].index("diag"); zt, zv = ft["z"][..., a, :], fv["z"][..., a, :]
    H = (np.concatenate([zt, zv])[..., 2] ** 2).mean((0, 1)) / 2; ns = nested(H); g = lambda x, y: float(.5 * np.log2(x / y).mean()); o = {}
    for q, b in (("diag", 3), ("diag", 4), ("rot", 4)):
        s = [K[f"{q}_{b},{b}"].mean(), K[f"{q}_{b+1},{b-1}"].mean()]; o[f"kv_{q}_{b}"] = float(.5 * np.log2(s[0] / min(s)))
    n, _, h, _ = zt.shape[2:]; t = {"dp": lambda z: ((z.sum(4) ** 2).mean((0, 1)) / 2).reshape(2 * n, -1), "head": lambda z: ((z ** 2).mean((0, 1)) / 2).reshape(2 * n * h, -1)}; me, pr = {}, {}
    for arm, f in t.items():
        T, V = f(zt), f(zv[:n9]); A, C = [], []
        for b, us in U.items():
            u = min(us, key=lambda x: K[f"diag_{x}"].mean()); A.append(g(K[f"diag_{u}"], K[f"diag_{arm}{b}"])); w = V.reshape(n, 2, -1, len(B)); base = sum(w[:, s, :, B.index(int(x))].sum() for s, x in enumerate(u.split(",")))
            C.append(.5 * np.log2(base / sum(V[i, x] for i, x in enumerate(allocate(T, B, b)))))
        me[arm], pr[arm] = np.mean(A), np.mean(C); o[f"additive_error_{arm}_diag"] = float(abs(me[arm] - pr[arm]))
        if arm == "head": head4 = A[-1]
    o["dp_diag"], o["head_over_dp_diag"] = float(me["dp"]), float(me["head"] - me["dp"]); o["spread_head_diag_4"], o["spread_side_diag_4"] = float(ns["head"]), float(ns["kv"])
    d = json.load(open(E + f"ex11_tokens_{m}.json"))["rows"]; k = lambda x: np.array([r[x][0] for r in d]); bl = lambda x: np.array([r[x][2] for r in d]).mean(0)
    for b in (3, 4):
        for r in ("first", "pos"): o[f"tk{b}_{r}"] = g(k(f"{b},{b}+u"), k(f"tk{b}-{r}+u"))
    y = .5 * np.log2(bl("4,4+u") / bl("tk4-pos+u")); o["tk4_growth"] = float(y[4:].mean() - y[:2].mean()); o["tokens_minus_heads_4"] = float(o["tk4_pos"] - head4)
    return o
if __name__ == "__main__":
    m = sys.argv[1]; P = json.load(open("predictions.json"))["predictions"]; o = measure(m, sys.argv[2] if len(sys.argv) > 2 else axis.E)
    for k, p in P.items(): q = p.get(m); print(f"{k:26} {o[k]:+.3f}", "" if q is None else f"predicted {q['value']:+.3f} [{q['low']:+.2f}, {q['high']:+.2f}] {'inside' if q['low'] - 5e-4 <= o[k] <= q['high'] + 5e-4 else 'MISS'}")
