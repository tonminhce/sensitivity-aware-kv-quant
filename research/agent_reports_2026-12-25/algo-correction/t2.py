from methods import *
import sys
bits = [int(b) for b in sys.argv[1].split(",")]
for b in bits:
    rows = {}; fl = {}
    for L in range(28):
        l = Layer(L); W = B.shrink(l.Wk, 1e-2).float(); M, I = l.mk
        ev, U = torch.linalg.eigh(W); U = U.flip(-1)
        for a in (0, 1):
            l.art(a); add = lambda n, s, v: rows.setdefault(n, []).append(l.measure(s, v))
            x = l.k @ M.mT; y, s = quant_s(x, b); vh = coded(l.v, b, l.mv); back = lambda y: l.score(y @ I.mT)
            s0 = back(y); add("base", s0, vh); add("K only", s0, l.v); add("V only", l.s0, vh)
            f = y.clone(); f[:, 0] = x[:, 0]; vf = vh.clone(); vf[:, 0] = l.v[:, 0]
            add("first token K exact", back(f), vh); add("first token V exact", s0, vf); add("first token KV exact", back(f), vf)
            for t in (4, 8, 16, 32, 64, 256):
                z, n = shape(x, y, s, W, b, t); fl.setdefault(t, []).append(n / (8 * 512)); add(f"shaped K, {t} flips", back(z), vh)
            zz = z
            add("shaped K 256 + refit W", back(refit(x, z, W)), vh)
            add("refit W only", back(refit(x, y, W)), vh)
            z = zz.clone(); z[:, 0] = x[:, 0]; add("shaped 256 + first KV exact", back(z), vf); add("shaped 256, K only", back(zz), l.v)
            for r in (1, 2, 4, 8):
                u = U[..., :r]; add(f"side scalars r={r}", back(y + ((x - y) @ u) @ u.mT), vh)
            u = U[..., :1]; r1 = (x - u @ (u.mT @ x.mT)).mT if False else x - (x @ u) @ u.mT
            yr, _ = quant_s(r1, b); add("side scalar r=1, removed first", back(yr + (x @ u) @ u.mT), vh)
            km = l.kmean @ M.mT; yc, _ = quant_s(x - km, b); add("centered K", back(yc + km), vh)
            yv, ss = quant_s(x - km, b); zc, _ = shape(x - km, yv, ss, W, b, 64); add("centered + shaped 64", back(zc + km), vh)
    print(f"\n== {b} bits, 28 layers x 2 articles; mean flips per key", {t: round(float(np.mean(v)), 1) for t, v in fl.items()})
    report(rows, "base", f"t2_{b}.json")
