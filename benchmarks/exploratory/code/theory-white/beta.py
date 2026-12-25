"colour exponent, ridge and rotation: predicted (fb, f2) against the measured weighted errors s4.json / s5.json of enc-search (tune0), ratio to base"
from theory import *
s4, s5 = (json.loads((ME.parent / f"enc-search/{n}.json").read_text()) for n in ("s4", "s5"))
V = [("s4", f"b{b}", dict(beta=b, ridge=.1)) for b in (0.0, .1, .18, .25)] + [("s4", "b0_rot", dict(beta=0., ridge=.1, rot=1)), ("s4", "b.1_rot", dict(beta=.1, ridge=.1, rot=1)), ("s4", "b0_r.03", dict(beta=0., ridge=.03)), ("s4", "b0_r.3", dict(beta=0., ridge=.3))]
V += [("s5", "b.05", dict(beta=.05, ridge=.1)), ("s5", "b.05_r.03", dict(beta=.05, ridge=.03)), ("s5", "b.1_r.03", dict(beta=.1, ridge=.03)), ("s5", "b.15_r.03", dict(beta=.15, ridge=.03)), ("s5", "b0_r.01", dict(beta=0., ridge=.01)), ("s5", "b.05_r.01", dict(beta=.05, ridge=.01)), ("s5", "b.1_r.01", dict(beta=.1, ridge=.01))]
L, acc = (0, 6, 12, 18), {}
for i in L:
    f = Fold(0, i); m = f.m.astype(np.float64); H_, C_ = m.transpose(0, 2, 1) @ f.W.astype(np.float64) @ m, f.ck.astype(np.float64)
    if len(sys.argv) > 1: u = f.k[:, 1:].astype(np.float64); C_ = u.transpose(0, 2, 1) @ u / u.shape[1]  # "own": moment of the scored text itself
    base = layer(C_, H_, dict(base=(m, .1)))
    for s, n, kw in V:
        M = bmap(f, kw["beta"], 1e-2)[0]
        if kw.get("rot"):
            inv = np.linalg.inv(M); W = inv.transpose(0, 2, 1) @ H_ @ inv; M = adv.equal_pivots(adv.ridged(W, kw["ridge"])).transpose(0, 2, 1) @ M
        r = layer(C_, H_, dict(x=(M, kw["ridge"])))
        for b in "23":
            d = (s4 if s == "s4" else s5); me = d[f"{n}|{b}"][str(i)][2] / d[f"base|{b}"][str(i)][2]
            acc.setdefault((n, b), []).append([me] + [r[f"x|{b}"][k] / base[f"base|{b}"][k] for k in ("fb", "f2", "hi")])
print("ratio to base, layers", L, ": measured | fb | f2 | hi")
for b in "23":
    for _, n, _ in V: print(b, f"{n:10}", *(f"{x:.3f}" for x in np.exp(np.mean(np.log(acc[n, b]), 0))))
    x = np.log(np.array([np.exp(np.mean(np.log(acc[n, b]), 0)) for _, n, _ in V])); print("   correlation of the logs with measured: fb %.2f f2 %.2f hi %.2f" % tuple(np.corrcoef(x[:, 0], x[:, j])[0, 1] for j in (1, 2, 3)))
