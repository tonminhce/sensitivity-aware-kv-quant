# steady state (no cap): how much of the oracle gain do causal scores reach? unit = token x layer (group l) or token x head (group h)
import torch, math, numpy as np
from gain_util import *
Z = torch.load("stats2.pt"); S = Z["save"]; docs, NL, T = ("tune0", "tune1"), 28, 512
st = lambda f: torch.stack([torch.stack([S[d, i][f] for i in range(NL)]) for d in docs]).double()
W, P1, P2, KN, VN = st("blocks").sum(2), st("p1"), st("p2"), st("k"), st("v")     # W [2,28,8,8,512] K+V damage
blk = torch.arange(T) // 64; EPS = 1e-12
def feats(X):   # mean per past query, blocks before n; [.., n, T] ; and last block
    c = X.cumsum(-2); return c
def run(group, bits, tagbits=3, B=(3, 5, 7)):
    G = (lambda x: x.sum(2, keepdim=True)) if group == "l" else (lambda x: x)
    w, p1, p2, kn, vn = G(W), G(P1), G(P2), G(KN), G(VN)       # [2,28,g,8,512] / norms [2,28,g,512]
    dmgv = p2 * vn[:, :, :, None]
    size = 2048 if group == "l" else 256
    side = tagbits / size
    out = {}
    def score(name, fn, extra=0.0):
        num = den = 0.0
        for d in (0, 1):
            for n in B:
                t = 64 * (n + 1); s = fn(d, n, t)     # [28,g,t]
                for i in range(NL):
                    for g in range(w.shape[2]):
                        y = w[d, i, g, n, :t]; b = alloc(s[i, g], bits - side - extra)
                        num += float((y * DB[b - 1]).sum()); den += float(y.sum())
        out[name] = num / den
    # position profile from the other article: first token, age classes
    def prof(d, n, t):
        o = 1 - d; a = n - blk[:t]; r = torch.zeros(t).double(); q = w[o].sum((0, 1))
        for c in range(n + 1):
            v = [q[m, blk == m - c][int(m == c):].mean() / q[m].mean() for m in range(c, 8)]
            r[a == c] = float(torch.stack(v).mean())
        r[0] = float((q[:, 0] / q.mean(-1)).mean()); return r
    score("one bit width for all", lambda d, n, t: torch.ones(NL, w.shape[2], t).double())
    first = lambda d, n, t: torch.cat([torch.full((NL, w.shape[2], 1), 1e3), torch.ones(NL, w.shape[2], t - 1)], -1).double()
    score("first token", first)
    score("key norm^2", lambda d, n, t: kn[d, :, :, :t]); score("value norm^2", lambda d, n, t: vn[d, :, :, :t])
    pos = lambda d, n, t: prof(d, n, t).expand(NL, w.shape[2], t)
    score("position: first + age profile", pos)
    score("position x value norm^2", lambda d, n, t: pos(d, n, t) * vn[d, :, :, :t])
    def hist(X, gamma, mode="mean"):
        def f(d, n, t):
            base = pos(d, n, t).clone(); h = X[d, :, :, :n, :64 * n]
            h = h.sum(2) / (n - blk[:64 * n]).double() if mode == "mean" else h[:, :, -1]
            a = n - blk[:64 * n]; h = h + 1e-9
            for c in range(1, n + 1):
                m = a == c; m[0] = False
                if m.any():
                    r = (h[..., m] / h[..., m].mean(-1, keepdim=True)).pow(gamma); base[..., :64 * n][..., m] = base[..., :64 * n][..., m] * r / r.mean(-1, keepdim=True)
            return base
        return f
    for nm, X in (("attention", p1), ("attention^2", p2), ("damage", w)):
        for gm in (0.5, 0.75, 1.0): score(f"position x mean past {nm}^{gm}", hist(X, gm), 8 / size)
    score("position x last-block attention^0.75", hist(p1, .75, "last"), 8 / size)
    score("oracle", lambda d, n, t: w[d, :, :, n, :t])
    print(f"-- group {group} (one width per token and {'layer' if group == 'l' else 'KV head'}), mean {bits} bits, tag and 8-bit counter counted")
    for k, v in out.items(): print(f"  {k:42} damage x{v / float(DIRECT[bits - 1]):.3f}  gain {equiv(v) - bits:+.2f}")
for g in "lh":
    for b in (3, 4): run(g, b)
