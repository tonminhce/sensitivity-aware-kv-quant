"""Where the last 11-13 % come from: map orientation, coder tables, definition of the weight per Key. Same split, layers 5, 9, 18, output error x 1000 of Keys only / Values only."""
import sys, json; sys.dont_write_bytecode = True; sys.path.insert(0, "../round4")
import numpy as np, torch, fold2 as f, offline_real, latent_arm; tr = latent_arm.pa.trellis; pa = latent_arm.pa; torch.set_num_threads(1); D = 128; f.use("v2"); pos = np.arange(1, 512)
base = f.Layer.maps
def eig(s, side, kind, spin, eps):  # Hadamard x s^beta x eigenbasis of C^1/2 W C^1/2 x C^-1/2, as `white` in published_arms.py
    if kind != "white": return base(s, side, kind, spin, eps)
    c, w = (s.Ks, s.Q) if side == "k" else (s.Vs, s.W); t, inv, m = pa.white(torch.tensor(c), torch.tensor(w), .05 if side == "k" else .1)
    return [(t[h].numpy(), inv[h].numpy(), f.upper(m[h].numpy(), .01 if side == "k" else .03)) for h in range(8)]
def coded_theirs(L, side, X, maps, unb):  # their trellis tables and scale on given maps
    y = np.zeros_like(X); n, _, T, _ = X.shape
    for h in range(8):
        m, mi, U = maps[h]; off = L.mv[h] if side == "v" else f.turn(np.broadcast_to(L.mk[h], (T, D)), pos); W = U.T @ U
        R = np.linalg.cholesky(W[::-1, ::-1])[::-1, ::-1].T.astype("f4").copy(); z = ((X[:, h] - off) @ m.T.astype("f4")).reshape(1, 1, -1, D)
        y[:, h] = tr.compact(torch.from_numpy(z), 2, 4, torch.from_numpy(R)[None], **(dict(gain=1.05, unbiased=True) if unb else {}))[0, 0].numpy().reshape(n, T, D) @ mi.T.astype("f4") + off
    return y
def readers(L, qkv, rho, square):  # square: pairs drawn with a^2 |(v - o) Wo|^2 instead of a
    if not square: return f.Readers(L, qkv, rho)
    keep = f.attn
    def attn(q, k, v):
        o, a = keep(q, k, v); w = np.empty_like(a)
        for g in range(16): G = L.G[g*D:g*D+D, g*D:g*D+D]; vv = v[g//2]; w[g] = a[g]**2 * np.maximum(((vv @ G) * vv).sum(-1)[None] - 2 * (o[g] @ G) @ vv.T + ((o[g] @ G) * o[g]).sum(-1)[:, None], 0)
        return o, w
    f.attn = attn; r = f.Readers(L, qkv, rho); f.attn = keep; return r
for i in (5, 9, 18):
    allw = f.data(i, "test"); win = allw[:5]; Xk, Xv = (np.stack([w[c][:, 1:] for w in win]) for c in (1, 2)); L = f.Layer(i); L.steps = []; o = f.OPT; r = {}
    K = lambda y: round(1e3 * f.score(L, win, y, Xv, "k"), 2); V = lambda y: round(1e3 * f.score(L, win, Xk, y, "v"), 2); go = lambda s, X, **k: L.code(s, X, pos, "white", 1, 1, o, **k)
    r["mine"] = K(go("k", Xk)), V(go("v", Xv)); mk, mv = base(L, "k", "white", "had", 1e-3), base(L, "v", "white", "had", 1e-3)
    r["my maps, their coder (K: least squares, unbiased)"] = K(coded_theirs(L, "k", Xk, mk, 0)), K(coded_theirs(L, "k", Xk, mk, 1)), V(coded_theirs(L, "v", Xv, mv, 0))
    f.Layer.maps = eig; r["their maps, my coder"] = K(go("k", Xk)), V(go("v", Xv)); r["their maps, their coder"] = K(coded_theirs(L, "k", Xk, eig(L, "k", "white", 0, 0), 1)), V(coded_theirs(L, "v", Xv, eig(L, "v", "white", 0, 0), 0)); f.Layer.maps = base
    r["weight per Key: a, a^2 |v - o|^2"] = K(go("k", Xk, H_of=readers(L, allw[5:], .1, 0))), K(go("k", Xk, H_of=readers(L, allw[5:], .1, 1)))
    print(i, json.dumps(r), flush=True)
