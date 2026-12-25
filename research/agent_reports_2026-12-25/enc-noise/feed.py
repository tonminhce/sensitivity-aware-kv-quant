"Causal error feedback over tokens. Reader 'all': as the yardstick; 'own': the newest token of each Query is exact. First token always exact."
import json, time
from lib import *
L = 24
def far(p): return p * (torch.arange(p.shape[-1])[:, None] > torch.arange(p.shape[-1]))
def shift_rows(a):  # a_(t-1),s and a_(t-1),(s-1)
    b = torch.zeros_like(a); b[:, 1:] = a[:, :-1]; c = torch.zeros_like(a); c[:, 1:, 1:] = a[:, :-1, :-1]
    return b, c
def lagmat(f, n):  # [8,L+1] -> strictly lower Toeplitz
    H = torch.zeros(8, n, n)
    for l in range(1, min(L + 1, n)): H += torch.diag_embed(f[:, l:l + 1].expand(8, n - l), -l)
    return H
class Lay:
    def __init__(s, fold, i):
        s.m, s.o = maps(fold, i), wo(i)
        W = s.o.view(2048, 8, 2, 128).permute(1, 2, 0, 3); G = W.transpose(-1, -2) @ W; iv = s.m.iv[:, None]
        s.Wv = W @ iv
        s.g = (iv.transpose(-1, -2) @ G @ iv).diagonal(dim1=-2, dim2=-1).mean(-1)
        s.root = torch.linalg.cholesky(G + 1e-6 * G.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * torch.eye(128))
class Text:
    def __init__(s, lay, name, i):
        s.q, s.k, s.v = tensors(name, i); s.p = rows(s.q, s.k); s.lay = lay; s.n = s.k.shape[1]
        s.uk, s.uv = s.k @ lay.m.mk.transpose(-1, -2), s.v @ lay.m.mv.transpose(-1, -2)
        s.vt = s.v[:, None] @ lay.root; s.ot = s.p @ s.vt; s.ref = out(s.p, s.v, lay.o)
    def base(s, p): # token features that do not depend on lag: list of [8,t,s], strictly lower
        a = (p * s.lay.g[..., None, None]).sum(1); a = a.tril(-1); b, c = shift_rows(a)
        n = s.n; rec = a.cumsum(1) / (torch.arange(n)[:, None] - torch.arange(n)).clamp(min=1)
        return [a, b.tril(-1), c.tril(-1), rec.tril(-1)]
    def kappa(s):  # <v_t - o_t, v_s - o_t> / |v_t - o_t|^2 in the output metric, both query heads together
        x = torch.zeros(8, s.n, s.n); y = torch.zeros(8, s.n)
        for h in range(2):
            v, o = s.vt[:, h], s.ot[:, h]; vo = v @ o.transpose(-1, -2)  # [s, t]
            x += v @ v.transpose(-1, -2) - vo.transpose(-1, -2) - (v * o).sum(-1)[..., None] + o.square().sum(-1)[..., None]
            y += (v - o).square().sum(-1)
        return x / y[..., None].clamp(min=1e-9), y
    def score(s, uk, uv):
        k = s.k if uk is None else uk @ s.lay.m.ik.transpose(-1, -2); v = s.v if uv is None else uv @ s.lay.m.iv.transpose(-1, -2)
        k, v = k.clone(), v.clone(); k[:, 0], v[:, 0] = s.k[:, 0], s.v[:, 0]; n, r = s.n, s.ref[256:]
        sc = s.q.unflatten(0, (8, 2)) @ k[:, None].transpose(-1, -2) / math.sqrt(128); res = {}
        for own in (0, 1):
            x = sc.clone()
            if own: x.diagonal(dim1=-2, dim2=-1).copy_((s.q.unflatten(0, (8, 2)) * s.k[:, None]).sum(-1) / math.sqrt(128))
            p = torch.softmax(x.masked_fill(MASK[:n, :n], -math.inf), -1); y = p @ v[:, None]
            if own: y = y + p.diagonal(dim1=-2, dim2=-1)[..., None] * (s.v - v)[:, None]
            y = y.flatten(0, 1).transpose(0, 1).flatten(1)[256:] @ s.lay.o.T
            res["own" if own else "all"] = float((y - r).square().sum() / r.square().sum())
        return res
def weights(p, k, q): return p if k is None else rows(q, k)
def fitV(lay, texts, kq):
    "beta [8, features] for the shift of Values, from calibration texts with plain codes; kq: read-out Keys per text or None"
    F = 0
    for t in texts:
        a = far(t.p) * lay.g[..., None, None].sqrt(); A = (a.transpose(-1, -2) @ a).sum(1)
        F = F + torch.stack([A[:, 1:, 1:].diagonal(-l, -2, -1).sum(-1) if l < t.n - 1 else torch.zeros(8) for l in range(L + 1)], 1)
    return F / F[:, :1].clamp(min=1e-12)
def solve(num, den):
    s = den.diagonal(dim1=1, dim2=2).clamp(min=1e-20).sqrt(); D = den / s[:, :, None] / s[:, None] + 0.01 * torch.eye(den.shape[-1])
    return torch.linalg.solve(D.double(), (num / s).double()[..., None])[..., 0].float() / s
def regress(lay, texts, prof, side, kappa=True):
    num = den = 0; tot = 0
    for t in texts:
        a = far(t.p)
        if side == "V":
            x = a * lay.g[..., None, None].sqrt(); A = (x.transpose(-1, -2) @ x).sum(1); s2 = t.uv.square().mean(-1); f = feats(t, prof, "V")
        else:
            P, o = a, t.ot; ov = o @ t.vt.transpose(-1, -2); q = P.transpose(-1, -2) @ P; c = (P * ov).transpose(-1, -2) @ P
            N = (P * o.square().sum(-1, keepdim=True)).transpose(-1, -2) @ P
            A = (q * (t.vt @ t.vt.transpose(-1, -2)) - c - c.transpose(-1, -2) + N).sum(1); s2 = t.uk.square().mean(-1); f = feats(t, prof, "K")
        d = A.diagonal(dim1=1, dim2=2); s2 = s2.clone(); s2[:, 0] = 0
        w = (f * s2[:, None, None]).flatten(2)
        num = num + torch.einsum("hkx,hx->hk", w, A.tril(-1).flatten(1)); den = den + torch.einsum("hkx,hjx->hkj", w * d[:, None, :, None].expand(f.shape).flatten(2), f.flatten(2))
        tot = tot + (d * s2).sum(1)
    b = solve(num, den); return b, (tot - (num * b).sum(1)).sum() / tot.sum()
def feats(t, prof, side, p=None):
    H = lagmat(prof, t.n)
    base = t.base(t.p if p is None else p)
    if side == "V": return torch.stack([H] + base, 1)
    kap, _ = t.kappa(); kap = kap.clamp(-4, 4)
    return torch.stack([H * kap] + [b * kap for b in base], 1)
def encode(x, bits, R, S):
    "x [8,T,d]; S [8,T,T] strictly lower: the target of token t is x_t - sum_s S_ts e_s."
    y = x.clone(); e = torch.zeros_like(x)
    for t in range(1, x.shape[1]):
        a = x[:, t] - torch.einsum("hs,hsd->hd", S[:, t, 1:t], e[:, 1:t]) if t > 1 else x[:, t]
        y[:, t] = code(a[:, None], bits, R)[:, 0]; e[:, t] = y[:, t] - x[:, t]
    return y
