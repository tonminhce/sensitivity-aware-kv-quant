"""Why is my diagonal-map reference worse than theirs? Keys only, layers 0, 5, 9: ridge on the moments before the map, random signs, ridge of the search metric; and the weight a against a^2 |(v - o) Wo|^2."""
import sys, json, numpy as np, fold as f
f.use("v2"); np_h = f.H.copy(); rng = np.random.default_rng(0); D = 128
def scale_floor(L, g):  # 1 % of the mean diagonal added to both moments, as a guard against channels with almost no Query energy
    for a in ("K2", "Q"): x = getattr(L, a).copy(); x += g * np.trace(x, axis1=1, axis2=2)[:, None, None] / D * np.eye(D); setattr(L, a, x)
for i in (0, 5, 9):
    allw = f.data(i, "test"); win = allw[:5]; X = np.stack([w[1][:, 1:] for w in win]); pos = np.arange(1, 512); r = {}; L = f.Layer(i); L.steps = []; o = f.OPT
    go = lambda weighted, o, kind="diag", mean=0: round(1e3 * f.score(L, win, L.code("k", X, pos, kind, weighted, mean, o), np.stack([w[2][:, 1:] for w in win]), "k"), 2)
    q = np.array([np.diag(a) for a in L.Q]); k = np.array([np.diag(a) for a in L.K2]); r["smallest / mean Query energy of a channel"] = float((q.min(1) / q.mean(1)).min())
    r["as built: plain, weighted"] = go(0, o), go(1, o)
    f.H = np_h * rng.choice([-1, 1], D); r["+ random signs"] = go(0, o), go(1, o)
    save = L.K2, L.Q; scale_floor(L, 1e-2); r["+ 1% floor in the map"] = go(0, o), go(1, o); r["+ ridge 0.1 in the search"] = go(1, {**o, "eps": .1}); f.H = np_h
    L.K2, L.Q = save; r["white + mean, ridge .001 / .01"] = go(1, o, "white", 1), go(1, {**o, "eps": 1e-2}, "white", 1)
    print(i, json.dumps(r), flush=True)
