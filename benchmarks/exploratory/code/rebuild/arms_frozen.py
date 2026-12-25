"""Independent rebuild of the core algorithm. Usage: arms.py layer[,layer] windows(cal|test) [options as python kwargs]"""
import sys, json, time, numpy as np, torch
import tcq
torch.set_num_threads(1); np.random.seed(0)
B, R = "../bigdata/", "../realdata/"; D = 128; TH = 1e6 ** (-np.arange(64) / 64)
def turn(x, p, back=False):  # rotary embedding on [..., T, 128], pairs (c, c + 64)
    a = np.asarray(p)[:, None] * TH; c, s = np.cos(a).astype("f4"), np.sin(a).astype("f4") * (-1 if back else 1)
    u, v = x[..., :64], x[..., 64:]; return np.concatenate([u * c - v * s, u * s + v * c], -1)
def rot(p):  # matrices R_p [n, 128, 128]: R_p x = turn(x, p)
    return np.swapaxes(turn(np.broadcast_to(np.eye(D, dtype="f4")[:, None], (D, len(p), D)), p), 0, 1).swapaxes(1, 2)
def had(n=D):
    h = np.ones((1, 1))
    while len(h) < n: h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)
H = had()
def psd(a, f): w, u = np.linalg.eigh(a); return (u * f(np.maximum(w, w[-1] * 1e-9))) @ u.T
def gmd(b):  # orthogonal P with b P = O R, R upper triangular with a constant diagonal (Jiang, Hager, Li 2005)
    u, s, vt = np.linalg.svd(b); n = len(s); r = np.diag(s); p = vt.T.copy(); g = np.exp(np.log(s).mean())
    for k in range(n - 1):
        d = np.diag(r).copy(); big = r[k, k] >= g
        j = k + 1 + (np.argmin(d[k+1:]) if big else np.argmax(d[k+1:]))
        ix = np.arange(n); ix[[k+1, j]] = ix[[j, k+1]]; r = r[ix][:, ix]; p = p[:, ix]
        a, b2 = r[k, k], r[k+1, k+1]
        c = 1.0 if abs(a - b2) < 1e-12 * g else np.sqrt(max(0, min(1, (g*g - b2*b2) / (a*a - b2*b2)))); sn = np.sqrt(1 - c*c)
        G2 = np.array([[c, -sn], [sn, c]]); G1 = np.array([[c*a, -sn*b2], [sn*b2, c*a]]) / g
        r[:, [k, k+1]] = r[:, [k, k+1]] @ G2; p[:, [k, k+1]] = p[:, [k, k+1]] @ G2; r[[k, k+1]] = G1.T @ r[[k, k+1]]
    return p
def upper(w, eps):  # w = U'U, with a small ridge
    w = (w + np.swapaxes(w, -1, -2)) / 2; t = np.trace(w, axis1=-2, axis2=-1) / D
    return np.linalg.cholesky(w + (eps * t)[..., None, None] * np.eye(D)).swapaxes(-1, -2)
class Layer:
    def __init__(s, i):
        s.i = i; f = lambda n: np.load(f"{B}{n}_L{i:02d}.npy", mmap_mode="r")[:, :, 1:].astype("f4")
        s.pos = np.arange(1, 512); s.wo = np.load(f"{R}L{i:02d}_wo.npy").astype("f4"); s.G = s.wo.T @ s.wo
        q2 = np.load(f"{B}q2_L{i:02d}.npy"); kp = np.tile(s.pos, 32)[7::41]
        flat = lambda x: x.transpose(1, 0, 2, 3).reshape(8, -1, D); cov = lambda x: np.stack([(y.T @ y).astype("f8") / len(y) for y in x])
        x = f("fit_k"); s.mk = np.mean([turn(w, s.pos, True).mean(1) for w in x], 0); x = flat(x); s.K2 = cov(x); ks = x[:, 7::41].copy()
        for h in range(8): x[h] -= np.tile(turn(np.broadcast_to(s.mk[h], (511, D)), s.pos), (32, 1))
        s.Ks = cov(x); x = flat(f("fit_v")); s.V2 = cov(x); vs = x[:, 7::41].copy(); s.mv = x.mean(1); x -= s.mv[:, None]; s.Vs = cov(x); del x
        s.sub = {"k": ks, "v": vs, "kp": kp}  # ~400 fit vectors per head: step size only
        rp = rot(s.pos[::3]).astype("f8"); s.Q = np.stack([np.mean(rp @ (q2[2*h] + q2[2*h+1]) @ rp.swapaxes(1, 2), 0) for h in range(8)])
        gb = lambda a: s.G[a*D:(a+1)*D, a*D:(a+1)*D].astype("f8"); s.W = np.stack([gb(2*h) + gb(2*h+1) for h in range(8)])
    def maps(s, side, kind, spin, eps):
        out = []
        for h in range(8):
            w = (s.Q if side == "k" else s.W)[h]
            if kind == "diag":
                a, b = np.diag(w).copy(), np.diag((s.K2 if side == "k" else s.V2)[h]).copy()
                if side == "k": a, b = [np.tile(z[:64] + z[64:], 2) for z in (a, b)]
                m = (a / b) ** 0.25; mi = (H / m).T; m = H * m
            else:
                c = (s.Ks if side == "k" else s.Vs)[h]; c = c + 1e-3 * np.trace(c) / D * np.eye(D); m, mi = psd(c, lambda z: z ** -.5), psd(c, np.sqrt)
                g = np.eye(D) if spin == "none" else H if spin == "had" else gmd(upper(mi @ w @ mi, eps)).T; m, mi = g @ m, mi @ g.T
            out.append((m, mi, upper(mi.T @ w @ mi, eps)))
        return out
    def code(s, side, x, pos, kind, weighted, mean, o, H_of=None):
        """x [windows, 8, T, 128] -> what the decoder gives back. H_of(h, kappa, pos): per-Key weights in the frame of the Key before RoPE."""
        y = np.zeros_like(x); mp = s.maps(side, kind, o["spin"], o["eps"]); I = np.eye(D, dtype="f4"); n, _, T, _ = x.shape
        for h in range(8):
            m, mi, U = [z.astype("f4") for z in mp[h]]
            off = 0 if not mean else s.mv[h] if side == "v" else turn(np.broadcast_to(s.mk[h], (T, D)), pos)
            fo = 0 if not mean else s.mv[h] if side == "v" else turn(np.broadcast_to(s.mk[h], (len(s.sub["kp"]), D)), s.sub["kp"])
            f = (s.sub[side][h] - fo) @ m.T; Us = U if weighted else I; er = []
            for c in o["steps"]: e = f - tcq.encode(f, Us, c)[0]; er.append(((e @ U.T) ** 2).sum())
            c = o["steps"][int(np.argmin(er))]; s.steps.append(c)
            z = (x[:, h] - off) @ m.T
            if H_of is None or side == "v": r = tcq.encode(z.reshape(-1, D), Us, c, o["tries"])[0]
            else:
                r = np.zeros((n * T, D), "f4"); kap = turn(x[:, h] - off, pos, True).reshape(-1, D); pp = np.tile(pos, n); zz = z.reshape(-1, D)
                for a in range(0, n * T, 256):
                    j = slice(a, a + 256); g = rot(pp[j]).swapaxes(1, 2) @ mi  # code -> frame of the Key before RoPE
                    r[j] = tcq.encode(zz[j], np.ascontiguousarray(upper(g.swapaxes(1, 2) @ H_of(h, kap[j], pp[j]) @ g, o["eps"])), c, o["tries"])[0]
            y[:, h] = r.reshape(n, T, D) @ mi.T + off
        return y
def attn(q, k, v, kx=None, vx=None):  # one window; token 0 and the token itself are read exactly. Returns [16, T, 128], attention
    k2, v2, t = np.repeat(k, 2, 0), np.repeat(v, 2, 0), k.shape[1]; l = q @ k2.swapaxes(1, 2) / np.sqrt(D); d = np.arange(t)
    if kx is not None: l[:, d, d] = (q * np.repeat(kx, 2, 0)).sum(-1) / np.sqrt(D)
    l[:, np.triu_indices(t, 1)[0], np.triu_indices(t, 1)[1]] = -np.inf; l -= l.max(-1, keepdims=True); a = np.exp(l); a /= a.sum(-1, keepdims=True); o = a @ v2
    if vx is not None: o += a[:, d, d][..., None] * np.repeat(vx - v, 2, 0)
    return o, a
class Readers:
    """Which Queries read a Key: Gaussian with mean linear in the Key, fitted on (reader, Key) pairs drawn with probability = attention weight, reader later than the Key."""
    def __init__(s, L, qkv, rho, pairs=6000):
        rng = np.random.default_rng(1); s.m = []
        A = [attn(*w)[1] for w in qkv]
        for g in range(16):
            X, Y, mass = [], [], 0
            for (q, k, v), a in zip(qkv, A):
                p = a[g].copy(); p[:, 0] = 0; np.fill_diagonal(p, 0); mass += p.sum() / len(p) / len(qkv); cs = np.cumsum(p.ravel().astype("f8"))
                ij = np.searchsorted(cs, rng.random(pairs) * cs[-1]); i, j = np.minimum(ij // len(p), len(p) - 1), ij % len(p)
                X.append(turn(k[g // 2][j][:, None], [0])[:, 0] if 0 else unturn(k[g // 2][j], j) - L.mk[g // 2]); Y.append(unturn(q[g][i], j))
            X, Y = np.concatenate(X).astype("f8"), np.concatenate(Y).astype("f8"); ym = Y.mean(0); xm = X.mean(0); X -= xm; Y -= ym
            c = X.T @ X / len(X); b = np.linalg.solve(c + rho * np.trace(c) / D * np.eye(D), X.T @ Y / len(X)).T; e = Y - X @ b.T
            s.m.append((mass, b, ym - b @ xm, e.T @ e / len(X), 1 - (e**2).sum() / (Y**2).sum()))
    def __call__(s, h, kap, pos):
        out = 0
        for g in (2*h, 2*h+1): mass, b, c, S, _ = s.m[g]; r = kap @ b.T + c; out = out + mass * (S + r[:, :, None] * r[:, None, :])
        return out
def unturn(x, j):
    a = np.asarray(j)[:, None] * TH; c, s = np.cos(a), -np.sin(a); u, v = x[:, :64], x[:, 64:]; return np.concatenate([u*c - v*s, u*s + v*c], -1).astype("f4")
def data(i, name):
    if name == "cal": return [tuple(np.load(f"{R}calibration{w}_L{i:02d}_{c}.npy").astype("f4") for c in "qkv") for w in (0, 1)]
    a = [np.load(f"{B}test_{c}_L{i:02d}.npy", mmap_mode="r") for c in "qkv"]; return [tuple(z[w].astype("f4") for z in a) for w in range(10)]
def score(L, win, K, V, which="kv"):
    e = n = 0
    for w, (q, k, v) in enumerate(win):
        o, _ = attn(q, k, v); k1, v1 = k.copy(), v.copy()
        if "k" in which: k1[:, 1:] = K[w]
        if "v" in which: v1[:, 1:] = V[w]
        o2, _ = attn(q, k1, v1, k, v); f = lambda z: z[:, 1:].transpose(1, 0, 2).reshape(-1, 2048); d, o = f(o2 - o), f(o); e += ((d @ L.G) * d).sum(); n += ((o @ L.G) * o).sum()
    return float(e / n)
OPT = dict(spin="had", eps=1e-3, steps=[.25, .3, .35, .4, .45, .5, .55, .6, .7], tries=(1.0,), rho=0.1)
def run(i, name, o, arms="1234"):
    o = {**OPT, **o}; t = time.time(); L = Layer(i); win = data(i, name); T = win[0][0].shape[1]; pos = np.arange(1, T); L.steps = []
    X = {"k": np.stack([w[1][:, 1:] for w in win]), "v": np.stack([w[2][:, 1:] for w in win])}; res = {}
    cfg = {"1": ("diag", 0, 0), "2": ("diag", 1, 0), "3": ("white", 1, 1), "4": ("white", 1, 1), "5": ("white", 0, 1), "6": ("diag", 1, 1)}; vs = {}
    for a in arms:
        L.steps = []; c = cfg[a]
        if c not in vs: vs[c] = L.code("v", X["v"], pos, *c, o)
        V = vs[c]; sv = np.mean(L.steps or [0]); L.steps = []
        if a != "4": K = L.code("k", X["k"], pos, *c, o)
        elif name == "cal":  # predictor from test windows 0-4 while only calibration windows are scored
            K = L.code("k", X["k"], pos, *c, o, Readers(L, data(i, "test")[:5], o["rho"]))
        else:  # two folds: the predictor never sees the text it is used on
            K = np.zeros_like(X["k"])
            for te, tr in ((slice(0, 5), slice(5, 10)), (slice(5, 10), slice(0, 5))): r = Readers(L, win[tr], o["rho"]); K[te] = L.code("k", X["k"][te], pos, *c, o, r)
        res[a] = [round(score(L, win, K, V, w), 5) for w in ("kv", "k", "v")] + [round(float(np.mean(L.steps)), 2), round(float(sv), 2)]
    print(json.dumps(dict(layer=i, on=name, opt={k: o[k] for k in o if k != "steps"}, res=res, s=round(time.time() - t))), flush=True)
if __name__ == "__main__":
    b = np.random.default_rng(0).standard_normal((D, D)) * np.logspace(0, 2, D); p = gmd(b); r = np.linalg.qr(b @ p)[1]
    assert np.allclose(p @ p.T, np.eye(D)) and np.allclose(abs(np.diag(r)), abs(np.diag(r))[0])
    x = np.random.randn(3, D).astype("f4"); assert np.allclose(rot([5, 6, 7])[1] @ x[1], turn(x, [5, 6, 7])[1], atol=1e-5) and np.allclose(turn(turn(x, [5, 6, 7]), [5, 6, 7], True), x, atol=1e-5) and np.allclose(unturn(turn(x, [5, 6, 7]), [5, 6, 7]), x, atol=1e-5)
    o = eval("dict(" + ",".join(sys.argv[4:]) + ")"); [run(int(i), sys.argv[2], o, sys.argv[3] if len(sys.argv) > 3 else "1234") for i in sys.argv[1].split(",")]
