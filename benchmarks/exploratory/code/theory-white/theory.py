"""Predicted weighted error of one Key, from C (Key moment) and H (Query moment) alone, for a code that is white after the map M.
S = M C M', W = M^-T H M^-1. No parameter is fitted to the measured errors.
rnd : plain rounding            kap * tr S * tr W / d
hi  : ideal search, high rate   2^-2R * tr S * (det W)^(1/d)     (constant dropped, only ratios are used)
f2  : ideal search, finite rate (random white Gaussian codebook, floor.f2)
fb  : sequential search as error feedback: n_j = quantizer noise g_b(input variance), e = U^-1 n, W + ridge = R'R, U = R / diag R"""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "enc-search"))
import types, numpy as np
_t = np.load(__import__("pathlib").Path(__file__).resolve().parent / "tab.npz")  # tables of the trellis; torch is replaced by a stub (memory limit)
_w = lambda a: types.SimpleNamespace(numpy=lambda: a)
sys.modules["torch"] = types.SimpleNamespace(set_num_threads=lambda n: None)
sys.modules["trellis"] = types.SimpleNamespace(levels=lambda m, b, dev: _w(_t[str(b)]), hadamard=lambda d: _w(_t["had"]))
from maps4 import *
import adv
class Fold:  # enc-search/lib.py Fold without the output error
    def __init__(self, fold, i):
        z = np.load(HERE / f"cache/F{fold}_L{i:02d}.npz")
        for k in "k m W mw ck cq".split(): setattr(self, k, z[k])
        self.u = self.k[:, 1:] @ self.m.transpose(0, 2, 1)
    def wmse(self, y):
        e = y - self.u
        return float(((e @ self.W) * e).sum() / ((self.u @ self.W) * self.u).sum())
ME = __import__("pathlib").Path(__file__).resolve().parent
VG = np.array([.5, .7, .85, 1, 1.15, 1.3, 1.5, 1.8, 2.2, 3, 4, 6, 10])
def gauss_curve():
    "g[b](v): error of the plain trellis at scale 1 on N(0, v); also kap[b]: plain rounding with the scale refitted"
    p = ME / "gauss.json"
    if p.exists(): return json.loads(p.read_text())
    rng, out, fac = np.random.default_rng(0), {}, factor(np.eye(D)[None].repeat(1, 0), 0.0)
    for b in (2, 3):
        wd = widths_of(b); acc = {b: [], b + 1: []}
        for v in VG:
            z = (rng.normal(size=(1, 400, D)) * v**.5).astype(np.float32); y = look(run(z, fac, wd, TAB4)[0], wd, TAB4)
            e = ((y - z) ** 2).mean((0, 1)); acc[b].append(float(e[8:100].mean())); acc[b + 1].append(float(e[110:].mean()))
        z = rng.normal(size=(1, 2000, D)).astype(np.float32); y = encode(z, np.eye(D)[None], b, ridge=0.0); out[f"kap{b}"] = float(((y - z) ** 2).mean())
        out[str(b)] = acc
    p.write_text(json.dumps({k: ({str(a): c for a, c in v.items()} if isinstance(v, dict) else v) for k, v in out.items()})); return gauss_curve()
G = gauss_curve()
def predict(S, W, b, ridge):
    "one head -> dict of predicted e'We; S, W in mapped coordinates"
    w, V = np.linalg.eigh((W + W.T) / 2); w = np.maximum(w, 1e-12 * w.max()); s2 = np.trace(S) / D; R = b + .25
    A = W + ridge * np.trace(W) / D * np.eye(D); L = np.linalg.cholesky(A[::-1, ::-1])[::-1, ::-1].T; N = np.linalg.inv(L / np.diagonal(L)[:, None])
    N2, wd, sig, dS = N**2, widths_of(b), np.zeros(D), np.diagonal(S) / s2
    for j in range(D): sig[j] = np.interp(min(dS[j] + N2[j, :j] @ sig[:j], 10), VG, G[str(b)][str(wd[j])])
    return dict(rnd=G[f"kap{b}"] * s2 * np.trace(W), hi=2 ** (-2 * R) * D * s2 * np.exp(np.log(w).mean()), f2=f2(w, np.maximum(np.einsum("ia,ij,ja->a", V, S, V), 1e-12), R),
                fb=s2 * np.einsum("ij,ij->", W @ N, N * sig[None]))
def maps(c, q, m=None, mw=None):
    "name -> (M, ridge of its search) for arrays [heads, d, d]; the recipes of enc-search/confirm.py"
    f = type("F", (), dict(ck=c, cq=q))
    out = dict(base=(bmap(f, .25, diag=True)[0] if m is None else m, .1), wush=(bmap(f, .25)[0] if mw is None else mw, .1), diag_white=(bmap(f, 0., diag=True)[0], .03), white=(bmap(f, .05, .003)[0], .01))
    return {k: (np.asarray(a, np.float64), r) for k, (a, r) in out.items()}
def layer(C_, H_, ms, bits=(2, 3)):
    "sum over heads of every prediction: [map][bits] -> dict"
    out = {}
    for n, (M, r) in ms.items():
        inv = np.linalg.inv(M)
        for b in bits:
            p = [predict(M[h] @ C_[h] @ M[h].T, inv[h].T @ H_[h] @ inv[h], b, r) for h in range(len(M))]
            out[f"{n}|{b}"] = {k: float(sum(x[k] for x in p)) for k in p[0]}
    return out
if __name__ == "__main__":
    # identities behind the statement, on a random pair (C, H)
    rng = np.random.default_rng(1); X, Y = (rng.normal(size=(2, D, D)) * np.exp(rng.normal(size=(2, 1, D)))); C0, H0 = X @ X.T / D + .01 * np.eye(D), Y @ Y.T / D + .01 * np.eye(D)
    f = type("F", (), dict(ck=C0[None], cq=H0[None])); lam = np.linalg.eigvals(C0 @ H0).real; gm = lambda x: np.exp(np.log(x).mean())
    for beta in (0., .1, .25, .5):
        M = bmap(f, beta, 0.)[0][0]; i = np.linalg.inv(M); S, W = M @ C0 @ M.T, i.T @ H0 @ i; a, z = lam ** (2 * beta), lam ** (1 - 2 * beta)
        assert np.isclose(np.trace(S) * np.trace(W) / D**2, a.mean() * z.mean()) and np.isclose(np.trace(S) / D * gm(np.linalg.eigvalsh(W)), gm(lam) * a.mean() / gm(a))
    P = bmap(f, .25, 0.)[0][0]; P = P.T @ P; t = P @ C0 @ P; assert np.allclose(t / np.trace(t), H0 / np.trace(H0), atol=1e-8)  # P C P ~ H: the geometric mean C^-1 # H
    # ideal search with a fixed random codebook in d = 5: ratios do not depend on H
    d, n = 5, 40000; c = np.exp(np.linspace(-1, 1, d)); x = rng.normal(size=(1500, d)) * c**.5
    want = lambda s: np.prod(s) ** (1 / d) * np.prod(1 - 2 * c / s / d) ** -.5
    for w in (np.ones(d), c**2, 1 / c**2):
        got = [np.mean([(((x[k:k + 10, None] - cb[None]) ** 2) @ w).min(1).mean() for k in range(0, 1500, 10)]) for cb in ((rng.normal(size=(n, d)) * s**.5).astype(np.float32) for s in (1.4 * c, 1.4 * c.mean() * np.ones(d)))]
        print("random codebook d=5: matched / isotropic code, distance %.3f, formula %.3f" % (got[0] / got[1], want(1.4 * c) / want(1.4 * c.mean() * np.ones(d))), "| absolute / det(w)^(1/d): %.4f" % (got[0] / np.prod(w) ** (1 / d)))
    print("plain trellis on white Gaussian, error:", {b: round(G[f"kap{b}"], 4) for b in (2, 3)}, "2^-2R:", [round(2 ** -(2 * r), 4) for r in (2.25, 3.25)])
