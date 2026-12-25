from lib import *
t0 = time.time(); torch.manual_seed(0)
z = torch.randn(2, 40, 128); r = torch.randn(2, 128, 128, dtype=torch.float64); root = rootof(r @ r.mT / 128, .1).float()
for b in (2, 3, 4):
    w = [b] * 108 + [b + 1] * 20; at = tr.best_path_weighted(z, w, 4, root)
    y = torch.cat([tr.levels(4, b, "cpu")[at[:, :108]], tr.levels(4, b + 1, "cpu")[at[:, 108:]]], 1).view_as(z); y2 = search(z, widths(b), root)
    c = lambda y: float(((z - y) @ root.mT).square().sum()); print(b, "same", float((y == y2).float().mean()), c(y), c(y2))
A = np.diag(np.logspace(0, -3, 128)) @ np.linalg.qr(np.random.default_rng(0).normal(size=(128, 128)))[0]; t = 2.0 ** widths(2.5)
R, P = gtd(A, t); assert np.allclose((P @ R.T @ R @ P.T), A.T @ A) and np.allclose(np.tril(R, -1), 0) and np.allclose(np.diag(R) / t, (np.diag(R) / t)[0]); print("gtd ok")
base = {}
import json as J; tab = J.loads((HERE / "../baseline-port/offline_real.json").read_text())
for l in (0, 9, 18, 27):
    t1 = time.time(); L = Layer(l, "tune1"); t2 = time.time()
    for b in (2, 3): k, v = L.K(b, {}), L.V(b, {"w": 0}); t3 = time.time(); print(l, b, "mine", round(1e3 * L.err(k, v), 3), "table", round(1e3 * tab[str(l)][f"tcqw@s1w0_{b}"], 3), f"load {t2-t1:.2f} s, K+V {t3-t2:.2f}")
