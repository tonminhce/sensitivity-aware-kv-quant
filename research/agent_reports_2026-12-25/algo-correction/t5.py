from methods import *
import sys
# Better encoders for the same bytes: sequential error feedback (the element-wise limit of SQuat's update), flips, both; clip chosen after shaping.
def feedback(x, s, W, bits):
    d = x.shape[-1]; n = 2 ** (bits - 1); R = torch.linalg.cholesky(W.double()).mT.float()  # W = R'R, R upper
    y = torch.zeros_like(x); e = torch.zeros_like(x)
    for i in range(d - 1, -1, -1):
        t = x[..., i] - (e[..., i + 1:] @ R[:, i, i + 1:, None])[..., 0] / R[:, i, i, None]
        y[..., i] = (torch.clamp(torch.floor(t / s[..., 0]), -n, n - 1) + 0.5) * s[..., 0]; e[..., i] = y[..., i] - x[..., i]
    return y
J = lambda e, W: ((e @ W) * e).sum(-1, keepdim=True)
b = int(sys.argv[1]); rows = {}
for L in range(28):
    l = Layer(L); M, I = l.mk; W = B.shrink(l.Wk, 1e-2).float(); Wv = B.shrink(l.Wv, 1e-2).float(); n = 2 ** (b - 1)
    for a in (0, 1):
        l.art(a); add = lambda t, y, v: rows.setdefault(t, []).append(l.measure(l.score(y @ I.mT), v))
        x = l.k @ M.mT; y, s = quant_s(x, b); vh = coded(l.v, b, l.mv)
        add("diag", y, vh); z, _ = shape(x, y, s, W, b, 64); add("flips", z, vh)
        f = feedback(x, s, W, b); add("error feedback", f, vh); add("error feedback + flips", shape(x, f, s, W, b, 64)[0], vh)
        best = z; err = J(z - x, W)
        for c in (0.9, 0.8, 0.7, 0.6, 0.5):
            t = x.abs().amax(-1, keepdim=True) * c / n; yy = (torch.clamp(torch.floor(x / t), -n, n - 1) + 0.5) * t
            zz, _ = shape(x, yy, t, W, b, 64); ee = J(zz - x, W); best = torch.where(ee < err, zz, best); err = torch.minimum(ee, err)
        add("flips, clip chosen after them", best, vh)
        xv = l.v @ l.mv[0].mT; yv, sv = quant_s(xv, b); add("flips on Keys and Values", z, shape(xv, yv, sv, Wv, b, 64)[0] @ l.mv[1].mT)
        x8 = z @ I.mT; k8 = coded(l.k, 8, l.mk); v8 = coded(l.v, 8, l.mv); x8[:, 0] = k8[:, 0]; v = vh.clone(); v[:, 0] = v8[:, 0]
        rows.setdefault("flips + first token at 8 bits", []).append(l.measure(l.score(x8), v))
        y1 = quant_s(x, b + 1)[0]; add(f"diag, Keys at {b + 1} bits", y1, vh)
print(f"\n== {b} bits"); report(rows, "diag", f"t5_{b}.json")
