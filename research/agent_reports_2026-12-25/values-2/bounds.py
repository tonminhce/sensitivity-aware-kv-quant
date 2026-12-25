"""Bounds before building: held-out, no quantization. Ratio of squared error at equal bits; below 1 is better."""
from lib2 import *
OUT = HERE / "bounds.json"; D = json.loads(OUT.read_text()) if OUT.exists() else {}
def norm(x): return x / x.pow(2).mean(-1, keepdim=True).sqrt()
def flat(x): return x.transpose(0, 1).reshape(x.shape[1], -1)
def ridge(X, Y, Xt, Yt):
    """best ridge on the test text (optimistic bound). Returns residual [T, out] of the best share, by summed error."""
    mx, my = X.mean(0), Y.mean(0); X, Xt, Y0 = X - mx, Xt - mx, Y - my
    lam, u = torch.linalg.eigh((X @ X.T).double()); a = (u.T @ Y0.double()); kt = (Xt @ X.T).double() @ u; best = None
    for r in (1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10):
        e = Yt - my - (kt @ (a / (lam[:, None] + r * lam.mean()))).float()
        if best is None or e.pow(2).sum() < best.pow(2).sum(): best = e
    return best
def lg(e, y0): return float(torch.log(e.pow(2).sum(0) / y0.pow(2).sum(0)).mean())     # mean over channels of the log variance ratio

def rep_metric(b):                                                                    # E[a a'] |v||v'| W'W', 16 x 16 heads -> joint metric of 1024 channels
    G = torch.zeros(1024, 1024, dtype=torch.float64)
    C = torch.zeros(16, 16, dtype=torch.float64)
    for q, k, v in b.fit[2:]:                                                        # the 512-token text
        a = attn(q, k)[:, 128:, 1:] * v.repeat_interleave(2, 0)[:, None, 1:].pow(2).mean(-1).sqrt()
        a = a.reshape(16, -1); C += (a @ a.T).double()
    c = C / C.diagonal().mean()
    W = b.o.permute(1, 2, 0, 3).reshape(16, 2048, 128).double()
    for g in range(16):
        for h in range(16):
            G[g // 2 * 128:g // 2 * 128 + 128, h // 2 * 128:h // 2 * 128 + 128] += c[g, h] * W[g].T @ W[h]
    return G
def seqcost(M):                                                                       # mean log pivot
    return float(torch.linalg.slogdet(M + 1e-2 * M.diagonal().mean() * torch.eye(len(M)))[1]) / len(M)

LAGS = 16
def temporal(b):
    """e = (I + sum theta_k B_k) n, n white with variance |v|^2; cost = |A e|^2. Fitted on the 512-token fit text, tested on the scored one."""
    gg = b.o.pow(2).sum((0, 3))                                                       # [8, 2]
    texts = [b.fit[2], (b.q, b.k, b.v)]; res = {k: [] for k in ("lag1", "lags", "row", "oracle")}; cost = []
    sys_ = []
    for q, k, v in texts:
        A = attn(q, k); T = A.shape[1]; per = []
        for h in range(8):
            a = A[2 * h:2 * h + 2]; w = gg[h].sqrt()
            R = torch.cat([a[0, 256:] * w[0], a[1, 256:] * w[1]])[:, 1:]               # [512, 511]
            dv = v[h, 1:].pow(2).mean(-1); s = torch.arange(1, T); lag = s[:, None] - s[None]
            now = (a * w[:, None, None] ** 2).sum(0)[1:, 1:] / w.pow(2).sum()          # current row, mean of the two heads: now[s, s']
            rel = (now / now.diagonal()[:, None].clamp(min=1e-3)).clamp(max=1) * (lag > 0)
            B = [(lag == j).float() for j in range(1, LAGS + 1)] + [rel * (lag == 1), rel * (lag == 2), rel * ((lag > 2) & (lag <= 16)), rel * (lag > 16), rel * rel * (lag > 0)]
            X = torch.stack([(R @ x) * dv.sqrt() for x in B]).flatten(1); y = (R * dv.sqrt()).flatten()
            Rs = (R.T @ R).double(); Rs = Rs + 1e-3 * Rs.diagonal().mean() * torch.eye(511)
            piv = torch.linalg.cholesky(Rs.flip(0, 1)).diagonal().pow(2).flip(0).float()
            per.append(((X @ X.T).double(), (X @ y).double(), float(y @ y), float((piv * dv).sum())))
        sys_.append(per)
    tot = sum(p[2] for p in sys_[1]); out = {}
    for name, use in (("lag1", [0]), ("lags", list(range(LAGS))), ("lags+row", list(range(LAGS + 5)))):
        for src, tag in ((0, ""), (1, " fitted on test")):
            c = 0.0
            for h in range(8):
                M, r, _, _ = sys_[src][h]; M, r = M[use][:, use], r[use]
                th = -torch.linalg.solve(M + 1e-3 * M.diagonal().mean() * torch.eye(len(use)), r)
                M, r, y, _ = sys_[1][h]; c += float(y + 2 * th @ r[use] + th @ M[use][:, use] @ th)
            out[name + tag] = c / tot
    out["oracle"] = sum(p[3] for p in sys_[1]) / tot
    return out

for fold in (0, 1):
    for i in ORDER:
        key = f"{fold}_{i}"
        if key in D: continue
        t0 = time.time(); b = Bench(i, fold); r = {}
        gd = b.o.pow(2).sum((0, 2)).sqrt()                                            # [8,128] metric diagonal
        V = lambda v: norm(v[:, 1:]) * gd[:, None]                                    # noqa: E731
        pos = lambda n: torch.arange(n)                                               # noqa: E731
        K = lambda k: norm(pa.turn(k[None], i, pos(k.shape[1]), back=True)[0][:, 1:]) # noqa: E731
        Vf, Kf, Vt, Kt = [torch.cat([V(t[2]) for t in b.fit], 1), torch.cat([K(t[1]) for t in b.fit], 1), V(b.v), K(b.k)]
        own = [Vt[h] - Vf[h].mean(0) for h in range(8)]
        r["mean"] = sum(lg(own[h], Vt[h]) for h in range(8)) / 8
        r["own key"] = sum(lg(ridge(Kf[h], Vf[h], Kt[h], Vt[h]), own[h]) for h in range(8)) / 8
        r["all keys"] = lg(ridge(flat(Kf), flat(Vf), flat(Kt), flat(Vt)), torch.cat(own, 1))
        r["other values before"] = sum(lg(ridge(flat(Vf[:h]), Vf[h], flat(Vt[:h]), Vt[h]), own[h]) for h in range(1, 8)) / 8
        r["other values before + all keys"] = sum(lg(ridge(torch.cat([flat(Vf[:h]), flat(Kf)], 1), Vf[h], torch.cat([flat(Vt[:h]), flat(Kt)], 1), Vt[h]), own[h]) for h in range(8)) / 8
        prevf = torch.cat([torch.cat([torch.zeros(8, 1, 128), V(t[2])[:, :-1]], 1) for t in b.fit], 1); prevt = torch.cat([torch.zeros(8, 1, 128), Vt[:, :-1]], 1)
        r["previous token, all heads"] = lg(ridge(flat(prevf), flat(Vf), flat(prevt), flat(Vt)), torch.cat(own, 1))
        # eigenbasis inside a head: moments of the fitting texts, variances of the scored one
        q1, q2, dg, ga = [], [], [], []
        for h in range(8):
            C = (Vf[h].T @ Vf[h]).double() / Vf.shape[1]; G = torch.einsum("ogc,oge->ce", b.o[:, h].double(), b.o[:, h].double()); s = gd[h].double()
            G = G / s[:, None] / s[None]; lo = torch.linalg.cholesky(G + 1e-2 * torch.eye(128)); lam, u = torch.linalg.eigh(lo.T @ (C + 1e-2 * C.diagonal().mean() * torch.eye(128)) @ lo)
            var = ((Vt[h].double() @ lo) @ u).pow(2).mean(0)
            q2.append(float(torch.exp(torch.log(lam).mean()) * (var / lam).mean()) / float(var.mean())); q1.append(float(lam.sqrt().mean() * (var / lam.sqrt()).mean() / var.mean()))
            ga.append(float(torch.exp(torch.linalg.slogdet(G + 1e-2 * torch.eye(128))[1] / 128)))
        r["eigenbasis, bits per channel"], r["eigenbasis, equal bits"], r["metric in head"] = (float(np.log(x).mean()) for x in (q2, q1, ga))
        J = rep_metric(b); s = J.diagonal().sqrt(); J = J / s[:, None] / s[None]
        blk = J * torch.block_diag(*[torch.ones(128, 128, dtype=torch.float64)] * 8)
        r["metric across heads"] = seqcost(J) - seqcost(blk)
        r = {k: math.exp(x) for k, x in r.items()}
        r.update({"time: " + k: x for k, x in temporal(b).items()})
        D[key] = r; save(OUT, D); print(key, f"{time.time()-t0:.0f}s", {k: round(x, 3) for k, x in r.items()}, flush=True)
