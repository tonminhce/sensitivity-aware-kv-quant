"""Stack of components on top of `tcqw`: one Key coder and one Value coder with switches, scored as offline_real.py does."""
import ctypes, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1); torch.set_grad_enabled(False)
import trellis as tr, explore_stack as es
ex = es.ex
HERE = Path(__file__).parent; DATA = HERE.parent / "realdata"
MOM = np.load(DATA / "moments.npz")
LIB = ctypes.CDLL(str(HERE / "enc.so"))
F = 1e6 ** (-torch.arange(64, dtype=torch.float64) / 64)
TAB = {b: tr.levels(4, b, "cpu").numpy().copy() for b in (2, 3, 4, 5)}
FP = ctypes.POINTER(ctypes.c_float)
PTR = (FP * 8)(*[TAB[b].ctypes.data_as(FP) if b in TAB else None for b in range(8)])
DIST = {0: 1.0, 2: .0801, 3: .0215, 4: .0056, 5: .00145}
U = ex.hadamard(128)
load = lambda n: torch.from_numpy(np.load(DATA / n).astype(np.float32))

def payload(bits, d=128):
    "SealKV format: 16-bit scale and 4 state bits outside, exactly `bits` per value inside."
    total = round(bits * d); b = total // d
    return np.array([b] * (d - total % d) + [b + 1] * (total % d), dtype=np.int32)

def int4(m):
    "Block means: INT4 codes, one 16-bit scale per vector; charged with 4.5 bits per channel (SealKV pads)."
    t = m.abs().amax(-1, keepdim=True) / 7; t = torch.where(t == 0, torch.ones_like(t), t); return (m / t).round() * t

def blockmean(u, n=16):
    "mean of tokens j // n, token 0 left out because it is stored exactly; [H,T,d] -> [H,T,d]"
    b = torch.arange(u.shape[1]) // n; c = torch.ones(u.shape[1]); c[0] = 0; k = int(b[-1]) + 1
    tot = torch.zeros(u.shape[0], k, u.shape[2]).index_add_(1, b, u * c[:, None]); return tot / torch.zeros(k).index_add_(0, b, c)[:, None], b

def widths(bits, d=128):
    """`bits` may be a multiple of 1/128; 12 bits of the 32-bit side field hold scale and state, 20 hold one more bit each."""
    total = round(bits * d) + 20; b = total // d
    return np.array([b] * (d - total % d) + [b + 1] * (total % d), dtype=np.int32)

def search(z, w, root):
    """z [H,N,d], root [H,d,d], w [d] or a list per head."""
    z = z.contiguous(); y = torch.empty_like(z); H, n, d = z.shape
    for h in range(H):
        wh = w[h] if isinstance(w, list) else w; r = root[h].contiguous()
        LIB.encode(z[h].numpy().ctypes.data_as(FP), n, d, r.numpy().ctypes.data_as(FP), wh.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), PTR, y[h].numpy().ctypes.data_as(FP))
    return y

def code(v, w, root, wide, stretch=0.0, log8=tr.log8):
    """scale, search, refit of the scale in the metric; stretch 1 makes v'W y = v'W v, 0 is least squares."""
    s = v.square().mean(-1, keepdim=True).sqrt(); s = log8(torch.where(s == 0, torch.ones_like(s), s))
    y = search(v / s, w, root); a, b = y @ wide.mT, v @ wide.mT
    vy, yy, vv = (a * b).sum(-1, keepdim=True), a.square().sum(-1, keepdim=True), b.square().sum(-1, keepdim=True)
    g = vy / yy
    if stretch: g = g ** (1 - stretch) * (vv / vy) ** stretch
    return y * log8(torch.where(vy > 0, g, torch.full_like(g, 1e-9)))

def rootof(w, lam):
    return torch.linalg.cholesky(ex.shrink(w, lam).flip(-1, -2)).flip(-1, -2).mT

def gtd(H, t):
    """H = Q R P' with R upper triangular and |diag R| = c * t (generalized triangular decomposition); returns R, P."""
    _, s, Vt = np.linalg.svd(H); d = len(s); s = np.maximum(s, s[0] * 1e-12); R, P = np.diag(s), Vt.T.copy()
    t = t * np.exp(np.log(s).mean() - np.log(t).mean())
    for k in range(d - 1):
        dd = np.diag(R)[k:]; up = np.where(dd >= t[k] * (1 - 1e-12))[0]; assert len(up), "targets not majorized"
        i = k + up[np.argmin(dd[up])]; rest = np.array([j for j in range(k, d) if j != i]); lo = rest[R[rest, rest] <= t[k] * (1 + 1e-12)]
        j = lo[np.argmax(R[lo, lo])] if len(lo) else rest[np.argmin(R[rest, rest])]
        order = np.arange(d); order[k:] = [i, j] + [x for x in range(k, d) if x not in (i, j)]
        R = R[order][:, order]; P = P[:, order]
        a, b, g = R[k, k], R[k + 1, k + 1], t[k]
        c = 1.0 if abs(a - b) < 1e-14 * g else math.sqrt(min(max((g * g - b * b) / (a * a - b * b), 0), 1)); q = math.sqrt(1 - c * c)
        G1, G2 = np.array([[c, -q], [q, c]]), np.array([[c * a, -q * b], [q * b, c * a]]) / g
        R[:, k:k + 2] = R[:, k:k + 2] @ G1; P[:, k:k + 2] = P[:, k:k + 2] @ G1; R[k:k + 2] = G2.T @ R[k:k + 2]; R[k + 1, k] = 0.0
    return R, P

def design(cov, wt, eps, w, floor):
    """Dense map M (and inverse) with a white output of covariance `cov` whose error weight has a Cholesky factor with diagonal ~ 2^w."""
    cov, wt = ex.shrink(cov, eps).numpy(), ex.shrink(wt, 1e-2).numpy(); Ms, Bs = [], []
    for h in range(cov.shape[0]):
        wh = w[h] if isinstance(w, list) else w
        e, u = np.linalg.eigh(wt[h]); r, ri = (u * e ** .5) @ u.T, (u * e ** -.5) @ u.T
        lam, v = np.linalg.eigh(r @ cov[h] @ r); lam = np.maximum(lam, lam[-1] * 1e-9); D = 0.0
        if floor:
            for _ in range(50): D = floor * math.exp(np.log(lam + D).mean())
        R, P = gtd(np.diag((lam + D) ** .5) @ v.T, 2.0 ** wh.astype(float))
        Ms.append(np.linalg.solve(R.T, P.T @ r)); Bs.append(ri @ P @ R.T)
    return torch.from_numpy(np.stack(Ms)), torch.from_numpy(np.stack(Bs))

def rope(x, pos, sign=1):
    a = pos[:, None].double() * F * sign; c, s = a.cos().to(x.dtype), a.sin().to(x.dtype); p, q = x[..., :64], x[..., 64:]
    return torch.cat([p * c - q * s, q * c + p * s], -1)

POS = torch.arange(512, dtype=torch.float64)[:, None] * F
def posavg(c, n=512, step=1):
    a = POS if n == 512 else torch.arange(0, n, step, dtype=torch.float64)[:, None] * F
    return es.average(c, a.cos(), a.sin())
second = lambda xs: sum(x.double().mT @ x.double() / x.shape[1] for x in xs) / len(xs)
R1 = lambda x: rope(x, torch.ones(1), -1)  # R_1^-1

class Side:
    """One tensor (k or v) of a layer: fitting windows, moments, coder. All statistics from `fit`, never from the scored text."""
    def __init__(s, l, side, fit, x, wt_raw):
        s.l, s.side, s.x, s.n = l, side, x, x.shape[1]; s.key = side == "k"; s.cache = {}
        s.pre = (lambda y, p: rope(y, p, -1)) if s.key else (lambda y, p: y)
        s.post = (lambda y, p: rope(y, p)) if s.key else (lambda y, p: y)
        s.tr = [s.pre(y, torch.arange(y.shape[1])) for y in fit]; s.wt = wt_raw
        s.mu = sum(y[:, 1:].mean(1, keepdim=True) for y in s.tr) / len(s.tr)
        s.mup = sum(s.post(y, torch.arange(y.shape[1]))[:, 1:].mean(1, keepdim=True) for y in s.tr) / len(s.tr)
    def meanat(s, kind, pos):
        if not kind: return torch.zeros(8, len(pos), 128)
        if not s.key: return s.mu.expand(8, len(pos), 128)
        if kind == "post": return s.mup.expand(8, len(pos), 128)
        if kind == "pre": return rope(s.mu.expand(8, len(pos), 128), pos)
        n = int(kind[3:])  # the n rotary pairs in which the turned mean explains most weighted energy beyond the static mean
        m = s.mu[:, 0]; g = posavg(torch.einsum("ha,hb->hab", m, m).double()).diagonal(dim1=1, dim2=2).float() - s.mup[:, 0] ** 2
        g = g * s.wt.diagonal(dim1=1, dim2=2).float(); g = g[:, :64] + g[:, 64:]
        top = torch.zeros(8, 64).scatter_(1, g.topk(n, 1)[1], 1.0).repeat(1, 2)[:, None]
        return rope(s.mu.expand(8, len(pos), 128), pos) * top + s.mup * (1 - top)
    def resid(s, mean, pred, blk=0):
        """fitting residuals in the frame of the token before the rotary embedding, [restart tokens, predicted tokens]"""
        a = [y - s.pre(s.meanat(mean, torch.arange(y.shape[1])), torch.arange(y.shape[1])) for y in s.tr]
        if blk:
            post = [s.post(y, torch.arange(y.shape[1])) for y in a]
            a = [s.pre(y - (lambda m, b: m[:, b])(*blockmean(y, blk)), torch.arange(y.shape[1])) for y in post]
        if not pred: return a, None, None
        turn = R1 if s.key and pred[0] == "s" else (lambda y: y)
        dims = (1, 2) if pred[0] == "s" else (1,)
        num = sum((y[:, 2:] * turn(y[:, 1:-1])).sum(dims, keepdim=True) for y in a); den = sum(y[:, 1:-1].square().sum(dims, keepdim=True) for y in a)
        rho = num / den
        return a, rho, [y[:, 2:] - rho * turn(y[:, 1:-1]) for y in a]
    def cov(s, res, mean, pred, src):
        """second moment of the residual as stored (after the rotary embedding)"""
        raw = second([y[:, 1:] for y in res] if mean or src != "win" else res) if not pred else second(res)
        c = (posavg(raw) if src != "long" else posavg(raw, 32768, 8)) if s.key else raw
        if src == "npz":
            m = torch.from_numpy(MOM[f"L{s.l:02d}_{s.side}"]).double()
            if mean and mean is not True and mean != 16:
                p = s.meanat(mean, torch.arange(512)).double(); m = m - p.mT @ p / 512
            e, u = torch.linalg.eigh((m + m.mT) / 2); m = (u * e.clamp(min=0)[:, None]) @ u.mT
            if pred or s.blk:  # channel correlations of the larger sample, variances of the residual measured here
                dg = (c.diagonal(dim1=1, dim2=2) / m.diagonal(dim1=1, dim2=2).clamp(min=1e-12)).sqrt(); m = m * dg[:, None] * dg[..., None]
            c = m * .75 + c * .25
        return c
    def maps(s, o, cov, bits):
        w = payload(bits) if o.get("fmt") == "seal" else widths(bits); W = s.wt
        if o.get("map", "tdiag") == "tdiag":
            m, inv = ex.transform("diag", cov, W, 1e-3)
        elif o["map"] == "rot":
            m = U.expand(8, 128, 128).double(); inv = m.mT
        elif o["map"] == "eig":
            C, G = ex.shrink(cov, 1e-2), ex.shrink(W, 1e-2); r, ri = ex.spd_power(G, .5), ex.spd_power(G, -.5)
            lam, u = torch.linalg.eigh(r @ C @ r); lam, u = lam.flip(-1).clamp(min=1e-12), u.flip(-1)
            inv = ri @ u * lam.sqrt()[:, None]; m = (u.mT @ r) / lam.sqrt()[..., None]; ws = []
            for h in range(8):
                b, left = np.zeros(128, dtype=np.int32), int(w.sum()); L = lam[h].numpy()
                gain = lambda j: (L[j] * (DIST[0] - DIST[2]) / 2, 2) if b[j] == 0 else (L[j] * (DIST[b[j]] - DIST[b[j] + 1]), 1) if b[j] < 5 else (0, 9)
                gs = [gain(j) for j in range(128)]
                while left > 0:
                    j = max((j for j in range(128) if gs[j][1] <= left), key=lambda j: gs[j][0], default=None)
                    if j is None or gs[j][0] <= 0: break
                    left -= gs[j][1]; b[j] += gs[j][1]; gs[j] = gain(j)
                ws.append(b)
            w = ws
        else:
            m, inv = design(cov, W, o.get("eps", 1e-2), w, DIST[max(2, min(5, int(bits)))] * o.get("floor", 1.0))
        q = inv.mT @ ex.shrink(W, 0) @ inv; q = q / q.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None]
        q1 = ex.shrink(q, 1e-2); root = rootof(q1, o.get("lam", .1))
        if o.get("w", 1) == 0: root = torch.eye(128, dtype=torch.float64).expand(8, 128, 128)
        return w, m.float(), inv.float(), root.float()
    def __call__(s, bits, o):
        """quantized tensor; token 0 exact"""
        mean, pred, src = o.get("mean"), o.get("pred"), o.get("src", "win"); n = s.n; key = json.dumps([bits, {k: v for k, v in o.items() if k != "a"}], sort_keys=True)
        s.blk = o.get("blk", 0)
        if key not in s.cache:
            s.cache.clear(); a, rho, r2 = s.resid(mean, pred, o.get("blk", 0))
            s.cache[key] = rho, s.maps(o, s.cov(a, mean or o.get("blk"), None, src), bits), s.maps(o, s.cov(r2, mean, pred, src), bits) if pred else None
        rho, m0, m1 = s.cache[key]
        if o.get("one"): m0 = m1  # one map for restart and predicted tokens
        mu = s.meanat(mean, torch.arange(n)); x = s.x - mu; al = o.get("a", 0.0)
        r8 = (lambda t: t) if o.get("fmt") == "seal" else tr.log8
        def put(y, mp):
            u, m = y @ mp[1].mT, 0.0
            if o.get("blk"): m, b = blockmean(u, o["blk"]); m = int4(m)[:, b]
            return (code(u - m, mp[0], mp[3], mp[3], al, r8) + m) @ mp[2].mT
        if not pred: y = put(x, m0)
        else:
            N = int(pred[1:]); y = torch.zeros_like(x); y[:, 0] = x[:, 0]; y[:, 1:2] = put(x[:, 1:2], m0)
            sh = 1 / (1 + DIST[min(5, int(bits))]) if not al else 1.0
            for q in range(N):
                at = torch.arange(q, n, N); at = at[at > 1]
                if q == 0: y[:, at] = put(x[:, at], m0); continue
                back = y[:, at - 1]
                if pred[0] == "s": p = rho * back
                else: p = s.post(rho * s.pre(back, at - 1), at)
                p = p * sh; y[:, at] = put(x[:, at] - p, m1) + p
        y = y + mu; y[:, 0] = s.x[:, 0]
        if o.get("tok0"):
            ex.S.code, ex.S.clip = "mid", True; m, inv = ex.transform("diag", s.cov(s.tr, None, None, "win"), s.wt, 1e-2)
            y[:, :1] = ex.quant(s.x[:, :1] @ m.float().mT, 8) @ inv.float().mT
        return y

class Layer:
    def __init__(s, l, test):
        docs = ["calibration0", "calibration1", *(d for d in ("tune0", "tune1") if d != test)]
        get = lambda c: [load(f"{d}_L{l:02d}_{c}.npy") for d in docs]
        s.q, k, v = (load(f"{test}_L{l:02d}_{c}.npy") for c in "qkv"); s.wo = load(f"L{l:02d}_wo.npy"); s.k0, s.v0 = k, v
        s.gram = s.wo.T @ s.wo
        o = s.wo.double().reshape(2048, 8, 2, 128); vw = torch.einsum("ohgc,ohge->hce", o, o)
        qs = [rope(y, torch.arange(y.shape[1]), -1).reshape(8, -1, 128) for y in get("q")]
        s.K, s.V = Side(l, "k", get("k"), k, posavg(second(qs))), Side(l, "v", get("v"), v, vw)
        s.mask = torch.full((512, 512), -math.inf).triu(1)[256:]
        s.ref = s.run(k, v); s.norm = s.energy(s.ref)
    def run(s, k, v):
        p = (s.q[:, 256:] @ k.repeat_interleave(2, 0).mT / 128 ** .5 + s.mask).softmax(-1)
        return (p @ v.repeat_interleave(2, 0)).transpose(0, 1).flatten(1)
    def energy(s, o): return float(((o @ s.gram) * o).sum())
    def windowed(s, k, v, n=16):
        "the newest, incomplete block of n tokens is read exactly"
        t, j = torch.arange(256, 512)[:, None], torch.arange(512); own = (t // n == j // n) & (t % n != n - 1)
        a, b = (s.q[:, 256:] @ y.repeat_interleave(2, 0).mT / 128 ** .5 + s.mask for y in (k, s.k0))
        p = torch.where(own, b, a).softmax(-1)
        return (p @ v.repeat_interleave(2, 0) + (p * own) @ (s.v0 - v).repeat_interleave(2, 0)).transpose(0, 1).flatten(1)
    def err(s, k=None, v=None):
        o = s.run(s.k0 if k is None else k, s.v0 if v is None else v); return s.energy(o - s.ref) / s.norm

DB = HERE / "db.json"
db = json.loads(DB.read_text()) if DB.exists() else {}
name = lambda o: json.dumps(o, sort_keys=True) if o is not None else "-"
def need(test, jobs, layers=range(28), win=False):
    """jobs: (Key options or None, Key bits, Value options or None, Value bits). Returns {job: errors over layers}."""
    keys = [f"{test}|{name(k)}|{kb if k is not None else 0}|{name(v)}|{vb if v is not None else 0}" for k, kb, v, vb in jobs]
    for l in layers:
        todo = [(j, q) for j, q in zip(jobs, keys) if str(l) not in db.get(q + "|win" * win, {})]
        if not todo: continue
        L, kh, vh = Layer(l, test), {}, {}
        for (k, kb, v, vb), q in sorted(todo, key=lambda t: t[1]):
            if k is not None and (name(k), kb) not in kh: kh[name(k), kb] = L.K(kb, k)
            if v is not None and (name(v), vb) not in vh: vh[name(v), vb] = L.V(vb, v)
            db.setdefault(q, {})[str(l)] = L.err(kh[name(k), kb] if k is not None else None, vh[name(v), vb] if v is not None else None)
            if win: db[q + "|win"] = db.get(q + "|win", {}); o = L.windowed(kh[name(k), kb], vh[name(v), vb]); db[q + "|win"][str(l)] = L.energy(o - L.ref) / L.norm
        t = DB.with_suffix(".tmp"); t.write_text(json.dumps(db)); t.replace(DB)
    return [np.array([db[q + "|win" * win][str(l)] for l in layers]) for q in keys]
gm = lambda x: 1e3 * math.exp(np.log(x).mean())
