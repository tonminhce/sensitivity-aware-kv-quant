"Ceilings: co-attention of neighbours, and what error feedback can gain with it. First order, white base error with the size of the vector."
import json, time
from lib import *
fold = sys.argv[1]; L = 24; res = {}
def far(p, D):
    n = p.shape[-1]; return p * (torch.arange(n)[:, None] - torch.arange(n) >= D)
def coat(p, g, lo): # sum over rows >= lo and the two query heads
    x = p[:, :, lo:] * g[:, :, None, None].sqrt()
    return (x.transpose(-1, -2) @ x).sum(1)  # [8,T,T]
def coatK(p, vt, lo, p0):  # vt [8,2,T,128] in the output metric; centred with the full row
    P = p[:, :, lo:]; o = p0[:, :, lo:] @ vt; ov = o @ vt.transpose(-1, -2)
    a = P.transpose(-1, -2) @ P
    c = (P * ov).transpose(-1, -2) @ P
    n = P * o.square().sum(-1, keepdim=True)
    return (a * (vt @ vt.transpose(-1, -2)) - c - c.transpose(-1, -2) + n.transpose(-1, -2) @ P).sum(1)
def lags(A):  # average over tokens, first token left out; tokens whose future is short still count
    return torch.stack([A[:, 1:, 1:].diagonal(-l, -2, -1).sum(-1) for l in range(L + 1)], 1)
def lp(F):  # best feedback filter for a stationary co-attention
    F = F.double(); idx = (torch.arange(L)[:, None] - torch.arange(L)).abs()
    T = F[:, idx] + 1e-6 * F[:, :1, None] * torch.eye(L)
    return torch.cat([torch.ones(8, 1).double(), -torch.linalg.solve(T, F[:, 1:, None])[..., 0]], 1).float()
def cost(A, h, s2):
    n = A.shape[-1]; H = torch.zeros(8, n, n)
    for l in range(L + 1): H += torch.diag_embed(h[:, l:l + 1].expand(8, n - l), -l)
    H[:, :, 0] = 0
    return ((A @ H * H).sum(1) * s2).sum(1)
def schur(A, s2):  # order: token t may react to all earlier errors
    n = A.shape[-1]; J = A[:, 1:, 1:].double() + 1e-5 * A.diagonal(dim1=1, dim2=2).amax(1)[:, None, None] * torch.eye(n - 1)
    d = torch.linalg.cholesky(J.flip(-1, -2)).diagonal(dim1=1, dim2=2).square().flip(-1)
    return (d.float() * s2[:, 1:]).sum(1)
for i in range(28):
    m, o, F = maps(fold, i), wo(i), {}
    Wp = o.view(2048, 8, 2, 128).permute(1, 2, 0, 3)  # [8,2,2048,128]
    G = Wp.transpose(-1, -2) @ Wp; Gm = m.iv[:, None].transpose(-1, -2) @ G @ m.iv[:, None]
    g = Gm.diagonal(dim1=-2, dim2=-1).mean(-1)
    R = torch.linalg.cholesky(G + 1e-6 * G.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * torch.eye(128))
    r = {}
    for name in FOLDS[fold]:
        q, k, v = tensors(name, i); p = rows(q, k); n = k.shape[1]
        last = name == FOLDS[fold][-1]; lo = 256 if last else 0
        vt = v[:, None] @ R
        sv = (v @ m.mv.transpose(-1, -2)).square().mean(-1); sk = (k @ m.mk.transpose(-1, -2)).square().mean(-1)
        for D in (0, 1, 16, 128):
            pd = far(p, D)
            for s, X, s2 in (("V", coat(pd, g, lo), sv), ("K", coatK(pd, vt, lo, p), sk)):
                key = f"{s}{D}"
                if not last:
                    F[key] = F.get(key, 0) + lags(X) + 1e-12
                    continue
                e0 = (X.diagonal(dim1=1, dim2=2) * s2)[:, 1:].sum(1); lg = lags(X)
                r[key] = dict(share=float(e0.sum()), rho1=float(lg[:, 1].sum() / lg[:, 0].sum()), filt=float(cost(X, lp(F[key]), s2).sum() / e0.sum()),
                    own=float(cost(X, lp(lg), s2).sum() / e0.sum()), oracle=float(schur(X, s2).sum() / e0.sum()))
        if not last: continue
        for s in "VK":
            for D in (128, 16, 1, 0): r[f"{s}{D}"]["share"] /= r[f"{s}0"]["share"]
        # Values: metric inside a token, one head, and over all heads
        c = torch.einsum("aij,bij->ab", p.flatten(0, 1)[:, 256:], p.flatten(0, 1)[:, 256:])
        Wm = torch.einsum("hpoc,hcd->hpod", Wp, m.iv).flatten(0, 1)
        big = (torch.einsum("aoc,bod->acbd", Wm, Wm) * c[:, None, :, None]).view(8, 2, 128, 8, 2, 128).sum((1, 4))
        sc = sv[:, 1:].mean(1).sqrt(); big = big * sc[:, None, None, None] * sc[None, None, :, None]
        one = torch.stack([big[h, :, h] for h in range(8)]); full = big.reshape(1024, 1024)
        ld = lambda x: torch.linalg.cholesky(x.double() + 1e-6 * x.diagonal(dim1=-2, dim2=-1).mean() * torch.eye(x.shape[-1])).diagonal(dim1=-2, dim2=-1)
        tr = float(full.diagonal().mean())
        r["metric"] = dict(head_seq=float(ld(one).square().mean()) / tr, head_gm=float((ld(one).log().mul(2).mean(-1).exp()).mean()) / tr, all_seq=float(ld(full).square().mean()) / tr,
            all_gm=float(ld(full).log().mul(2).mean().exp()) / tr, heads_only_gm=float(torch.exp(ld(one).log().mul(2).mean())) / tr)
    res[i] = r
    if i % 4 == 0: print(i, json.dumps(r), flush=True)
json.dump(res, open(HERE / f"ceil_{fold}.json", "w"))
import numpy as np
for s in [f"{c}{D}" for c in "VK" for D in (0, 1, 16, 128)] + ["metric"]:
    print(s, "  ".join("%s %.3f (%.2f..%.2f)" % (a, x.mean(), x.min(), x.max()) for a in res[0][s] for x in [np.array([res[i][s][a] for i in range(28)])]))
