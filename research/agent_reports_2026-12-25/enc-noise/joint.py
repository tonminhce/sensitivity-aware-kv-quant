"Values: token feedback (s), metric over all heads (j), reaction to Key errors (z), own Query (o)."
from feed import *
def headmetric(lay, texts, own):
    "Metric of the 8 x 128 Value errors of one token: network weights times the co-attention of head pairs, from calibration."
    c = 0; f0 = 0
    for t in texts:
        a = (t.p if own else far(t.p))[..., 1:]; a = a.flatten(0, 1); c = c + torch.einsum("aij,bij->ab", a, a) / t.n
        f0 = f0 + (far(t.p).square().sum(-2) * lay.g[..., None]).sum(1)[:, 1:].mean(1) / len(texts)
    W = lay.Wv.flatten(0, 1); G = torch.einsum("aoc,bod->abcd", W, W) * c[:, :, None, None]
    G = G.view(8, 2, 8, 2, 128, 128).sum((1, 3)); G = G.permute(0, 2, 1, 3).reshape(1024, 1024)
    return G, f0
def roots(G, lam=0.1):
    d = G.view(8, 128, 8, 128).diagonal(dim1=0, dim2=2).diagonal(dim1=0, dim2=1).mean(-1)  # mean per head
    M = G.double() + lam * torch.diag(d.repeat_interleave(128)).double()
    f = lambda x: torch.linalg.cholesky(x.flip(-1, -2)).flip(-1, -2).transpose(-1, -2)
    R = f(M); b = R.view(8, 128, 8, 128); Rh = torch.stack([b[h, :, h] for h in range(8)])
    Bk = [torch.linalg.solve_triangular(Rh[h], R[128 * h:128 * h + 128, :128 * h], upper=False).float() if h else None for h in range(8)]
    m = M.view(8, 128, 8, 128); alone = torch.stack([f(m[h, :, h]) for h in range(8)])
    n = lambda x: (x / x.square().sum((1, 2), keepdim=True).div(128).sqrt()).float().contiguous()
    return n(Rh), Bk, n(alone)
def future(t, ph, uvh, lay):
    "T_t and F_t: what the errors before t do to later Queries that also read t. ph: weights with quantized Keys."
    g = lay.g[..., None, None].sqrt(); a, x = far(ph) * g, t.p * g
    # rows i > t only: far() removed i = t from the left factor
    Ah, Ax = (a.transpose(-1, -2) @ (ph * g)).sum(1).tril(-1), (a.transpose(-1, -2) @ x).sum(1).tril(-1)
    return Ah @ uvh - Ax @ t.uv, (a * a).sum(1).sum(-2)
def zfeat(t, ph, uvh, lay, k=None):
    "own-row residual of the older tokens, and the vector itself times the relative error of its own weight"
    g = lay.g[..., None, None]; w = lambda p: p.tril(-1) * g
    z = (w(ph) @ uvh[:, None] - w(t.p) @ t.uv[:, None]).sum(1)
    dh, dx = ph.diagonal(dim1=-2, dim2=-1), t.p.diagonal(dim1=-2, dim2=-1)
    r = ((dh - dx) * dh * g[..., 0]).sum(1) / (dh * dh * g[..., 0]).sum(1).clamp(min=1e-9)
    return z, r[..., None] * t.uv
def fitz(lay, texts, kq, prof, bits, z=True):
    num = den = tot = 0
    for t, uk in zip(texts, kq):
        ph = t.p if uk is None else rows(t.q, uk @ lay.m.ik.transpose(-1, -2))
        uvh = t.uv.clone(); uvh[:, 1:] = code(t.uv[:, 1:], bits); e = uvh - t.uv
        psi = [f @ e for f in feats(t, prof, "V", ph).unbind(1)]
        if z: psi += list(zfeat(t, ph, uvh, lay))
        psi = torch.stack(psi, 1)[:, :, 1:]; T, F = future(t, ph, uvh, lay); T, F = T[:, 1:], F[:, 1:]
        num = num + torch.einsum("hktd,htd->hk", psi, T); den = den + torch.einsum("hktd,hjtd,ht->hkj", psi, psi, F); tot = tot + (T.square().sum(-1) / F.clamp(min=1e-9)).sum(1)
    return solve(num, den)
def encodeV(t, bits, ph=None, beta=None, prof=None, R=None, B=None, own=False, f0=None):
    lay, ph = t.lay, t.p if ph is None else ph; x, y = t.uv, t.uv.clone(); e = torch.zeros_like(x)
    S = torch.einsum("hk,hkts->hts", beta[:, :5], feats(t, prof, "V", ph)) if beta is not None else None
    z = beta is not None and beta.shape[1] > 5
    if z or own: g = lay.g[..., None]; dh, dx = ph.diagonal(dim1=-2, dim2=-1), t.p.diagonal(dim1=-2, dim2=-1); al = dh * dh * g; al1 = al.sum(1)
    if own: ref = torch.einsum("hpts,hsd->hptd", t.p, x)
    for n in range(1, t.n):
        c = torch.zeros(8, 128)
        if S is not None: c -= torch.einsum("hs,hsd->hd", S[:, n, :n], e[:, :n])
        if z:
            zz = ((ph[:, :, n, :n] * g) @ y[:, :n] - (t.p[:, :, n, :n] * g) @ x[:, :n]).sum(1)
            c -= beta[:, 5:6] * zz + beta[:, 6:7] * (((dh - dx) * dh * g)[:, :, n].sum(1) / al1[:, n].clamp(min=1e-9))[:, None] * x[:, n]
        if own: r = torch.einsum("hpod,hpd->o", lay.Wv, (ph[:, :, n, :n] @ y[:, :n] + dh[:, :, n, None] * x[:, None, n] - ref[:, :, n]))
        if B is None and not own:
            y[:, n] = code((x[:, n] + c)[:, None], bits, R)[:, 0]; e[:, n] = y[:, n] - x[:, n]; continue
        for h in range(8):
            u = c[h] - B[h] @ e[:h, n].flatten() if B is not None and h else c[h]
            if own:
                d = -torch.einsum("p,pod,o->d", dh[h, :, n], lay.Wv[h], r) / al1[h, n].clamp(min=1e-9)
                u = (f0[h] * u + al1[h, n] * d) / (f0[h] + al1[h, n])
            y[h, n] = code((x[h, n] + u)[None, None], bits, None if R is None else R[h:h + 1])[0, 0]; e[h, n] = y[h, n] - x[h, n]
            if own: r = r + torch.einsum("p,pod,d->o", dh[h, :, n], lay.Wv[h], e[h, n])
    return y
