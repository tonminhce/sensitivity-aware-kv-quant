"""Floors of the weighted error e'We of Gaussian Keys, per head. python floor.py | check
F1: rate-distortion function (reverse water-filling on the eigenvalues of W^1/2 C W^1/2): any code, any decoder.
F2: best expected value of a codebook whose points are white Gaussian in the mapped space (random coding with a perfect search):
    what an unlimited search can expect from a code that spends the same bits in all directions, as this trellis does."""
from lib import *
def f1(l, R):  # l [.., d] eigenvalues, R bits per value -> total distortion
    lo, hi = -80.0, math.log(l.max())
    for _ in range(100):
        t = math.exp((lo + hi) / 2)
        if (0.5 * np.log2(np.maximum(l / t, 1))).sum() / len(l) > R: lo = math.log(t)
        else: hi = math.log(t)
    return np.minimum(l, t).sum()
def rate1(l, d):  # inverse of f1
    lo, hi = 0.0, l.max()
    for _ in range(100):
        t = (lo + hi) / 2
        lo, hi = (t, hi) if np.minimum(l, t).sum() < d else (lo, t)
    return (0.5 * np.log2(np.maximum(l / t, 1))).sum() / len(l)
def f2(w, c, R):  # w eigenvalues of W, c variances of the source along the eigenvectors
    best = np.inf
    for tau in np.exp(np.linspace(-1.5, 0.7, 45)) * c.mean():
        lo, hi = -30.0, 30.0
        for _ in range(70):
            a = math.exp((lo + hi) / 2) * w / w.mean(); x, r = 1 + 2 * a, c / tau
            if (0.5 * np.log(x) + a * r / x - a / x - a * r / x**2).sum() / math.log(2) / len(w) < R: lo = (lo + hi) / 2
            else: hi = (lo + hi) / 2
        best = min(best, (w * tau / x + w * c / x**2).sum())
    return best
db = lambda x: 10 * np.log10(x)
if __name__ == "__main__":
    assert abs(f1(np.ones(128), 2) - 8) < 1e-6 and abs(f2(np.ones(128), np.ones(128), 2) / 8 - 1) < 2e-3 and abs(rate1(np.ones(128), 8) - 2) < 1e-6
    rng = np.random.default_rng(0); w = np.exp(rng.normal(size=128)); assert f2(w, np.ones(128), 2.25) > f1(w, 2.25)  # iso codebook is never better
    if "check" in sys.argv: print("self-check passed"); sys.exit()
    out = {}
    for fold in (1, 0):
        for i in range(28):
            f, g = Fold(fold, i), Fold(1 - fold, i)
            both = np.concatenate([f.u, g.k[:, 1:] @ f.m.transpose(0, 2, 1)], 1).astype(np.float64)
            W, rows = f.W.astype(np.float64), []
            for h in range(8):
                C0 = both[h].T @ both[h] / both.shape[1]
                C0 *= np.trace(W[h] @ (f.u[h].T.astype(float) @ f.u[h])) / f.u.shape[1] / np.trace(W[h] @ C0)  # energy of the scored text
                w, V = np.linalg.eigh(W[h]); w = np.maximum(w, 1e-12)
                r = V * np.sqrt(w); l = np.maximum(np.linalg.eigvalsh(r.T @ C0 @ r), 1e-12)
                c = np.einsum("ia,ij,ja->a", V, C0, V)
                rows.append(dict(l=l.tolist(), f1=[f1(l, R) for R in (2.25, 3.25)], f2=[f2(w, c, R) for R in (2.25, 3.25)], f2i=[f2(w, c, R) for R in (2.1875, 3.1875)],
                                 euclid=[np.trace(C0) * 2 ** (-2 * R) * np.trace(W[h]) / D for R in (2.25, 3.25)], energy=float(np.trace(W[h] @ C0))))
            out[f"{fold}|{i}"] = rows
        (HERE / "floor.json").write_text(json.dumps(out))
    for fold in (1, 0):
        a = {k: np.array([np.sum([r[k] for r in out[f"{fold}|{i}"]], 0) for i in range(28)]) for k in ("f1", "f2", "f2i", "euclid")}
        print("fold", fold, "dB above F1, mean over layers [2.25, 3.25]:", {k: db(v / a["f1"]).mean(0).round(2).tolist() for k, v in a.items()}, flush=True)
