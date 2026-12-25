from common import *
H8 = lambda d: ex.hadamard(d).float()
CB = {0: 1.0}
def cb(b):  # squared error of the mid+clip code on Gaussian vectors of length 128
    if b not in CB:
        x = torch.randn(4000, 128, generator=torch.Generator().manual_seed(1)); CB[b] = float((ex.quant(x, b) - x).pow(2).sum() / x.pow(2).sum())
    return CB[b]
def qgroup(y, bits, w=None):
    """y [..,d], bits [d] or [H,1,d] integer per channel, one scale per vector; w error weight per channel for the clip search"""
    n = torch.pow(2.0, bits - 1.0); top = y.abs().amax(-1, keepdim=True).clamp_min(1e-30); best = err = None
    for c in ex.CLIPS:
        s = top * c / n
        z = torch.where(bits > 0, (torch.minimum(torch.maximum(torch.floor(y / s), -n), n - 1) + 0.5) * s, torch.zeros(()))
        e = ((z - y).pow(2) * (1.0 if w is None else w)).sum(-1, keepdim=True)
        best, err = (z, e) if best is None else (torch.where(e < err, z, best), torch.minimum(e, err))
    return best
def aw(L, mode="out"):
    """weights a[g,i,j] of the squared score error of query i (query head g) at key j"""
    if mode == "kl": a = L.p * (1 - L.p)
    else:
        W = L.w.reshape(2048, 16, 128); G = torch.einsum("ogc,oge->gce", W, W)
        v = L.v.repeat_interleave(2, 0); o = L.p @ v; vG, oG = v @ G, o @ G
        a = L.p.pow(2) * ((vG * v).sum(-1)[:, None, :] + (oG * o).sum(-1)[:, :, None] - 2 * oG @ v.transpose(1, 2)).clamp_min(0)
        a = a / L.nrm.sum()
    a = a.clone(); a[:, :SKIP] = 0
    return a
def joint(Ls, As, mus=None, full=False, it=12, eps=1e-2, P0=None):
    """minimizes sum a_ij (k_j' P k_j)(q_i' P^-1 q_i); returns weighted key and query moments at the optimum (fixed point)"""
    p = torch.ones(8, 128) if P0 is None else P0; ks = [L.k if mus is None else L.k - mus for L in Ls]
    if full: P = torch.diag_embed(p.double())
    for _ in range(it):
        if full: Pi = torch.linalg.inv(P).float(); Pf = P.float()
        Kw = Qw = 0
        for L, a, k in zip(Ls, As, ks):
            u = ((k @ Pf) * k).sum(-1) if full else k.pow(2) @ p[:, :, None]; u = u.reshape(8, 1, -1, 1)
            Pr = (Pi if full else (1 / p)).repeat_interleave(2, 0)
            z = ((L.q @ Pr) * L.q).sum(-1) if full else (L.q.pow(2) @ Pr[:, :, None])[..., 0]
            wi = (a @ u.expand(8, 2, -1, 1).reshape(16, -1, 1))[..., 0]; wj = torch.einsum("gij,gi->gj", a, z).reshape(8, 2, -1).sum(1)
            if full:
                Kw = Kw + ((k * wj[..., None]).transpose(1, 2) @ k).double()
                Qw = Qw + ((L.q * wi[..., None]).transpose(1, 2) @ L.q).reshape(8, 2, 128, 128).sum(1).double()
            else:
                Kw = Kw + (k.pow(2) * wj[..., None]).sum(1); Qw = Qw + (L.q.pow(2) * wi[..., None]).sum(1).reshape(8, 2, 128).sum(1)
        if full:
            A, B = ex.shrink(Kw, eps), ex.shrink(Qw, eps); N = gm(A, B); P = gm(torch.linalg.inv(P), N)  # midpoint of P and N
        else: p = (p * ((Qw + eps * Qw.mean(-1, True)) / (Kw + eps * Kw.mean(-1, True))).sqrt()).sqrt()
    return (Kw, Qw, P) if full else (Kw, Qw, p)
def gm(a, w): r, i = ex.spd_power(a, .5), ex.spd_power(a, -.5); return i @ ex.spd_power(r @ w @ r, .5) @ i
def Mdiag(p, u=None):  # p = diag P [8,128]
    s = p.sqrt(); u = H8(128) if u is None else u
    return u * s[:, None, :], (u.T / s[:, :, None])
def Mfull(P): h = ex.spd_power(P, .5); m = ex.hadamard(128) @ h; return m.float(), torch.linalg.inv(m).float()
def lowrank(P, dg, r):
    """best rank-r update: P ~ D^1/2 (I + U L U') D^1/2 with D = dg"""
    s = dg.double().sqrt(); G = P / s[:, :, None] / s[:, None]; lam, U = torch.linalg.eigh(G); ll = lam.log()
    base = ll.mean(-1, True)
    for _ in range(3):
        keep = torch.zeros_like(ll).scatter(-1, (ll - base).abs().argsort(-1, descending=True)[:, :r], 1.); base = ((ll * (1 - keep)).sum(-1, True) / (128 - r))
    g = ((torch.where(keep > 0, ll, base) - base) / 2).exp()
    half = (U * g[:, None]) @ U.transpose(1, 2) * s[:, None]; m = ex.hadamard(128) @ half
    return m.float(), torch.linalg.inv(m).float()
def groups(kk, qq, b, G, lo=1, hi=8, eps=1e-2):
    """channels sorted by lambda = k2 q2 into G equal groups, integer bits with mean b; (M, Minv, bits, weight), M includes the permutation"""
    kk, qq = kk + eps * kk.mean(-1, True), qq + eps * qq.mean(-1, True)
    n = 128 // G; lam = kk * qq; perm = lam.argsort(-1, descending=True); H = H8(n); Ms, Mi, Bs, Ws = [], [], [], []
    for h in range(8):
        i = perm[h].reshape(G, n); r = lam[h][i].sqrt().sum(-1).pow(2) / n  # weighted noise per unit of relative error
        best = {0: (0.0, ())}
        for g in range(G):
            step = {}
            for u, (c, t) in best.items():
                for x in range(lo, hi + 1):
                    if u + x <= G * b and (u + x not in step or c + float(r[g]) * cb(x) < step[u + x][0]): step[u + x] = (c + float(r[g]) * cb(x), (*t, x))
            best = step
        bt = best[G * b][1]; M, I = torch.zeros(128, 128), torch.zeros(128, 128)
        for g in range(G):
            s = (qq[h][i[g]] / kk[h][i[g]]).pow(.25); s = s / ((kk[h][i[g]] * s * s).mean()).sqrt()  # unit rms after the map
            M[g * n:(g + 1) * n, i[g]] = H * s; I[i[g], g * n:(g + 1) * n] = H.T / s[:, None]
        Ms.append(M); Mi.append(I); Bs.append(torch.tensor(bt).repeat_interleave(n).float()); Ws.append((r / r.mean()).repeat_interleave(n))
    return torch.stack(Ms), torch.stack(Mi), torch.stack(Bs)[:, None], torch.stack(Ws)[:, None]
def agroup(x, g, mu=None):
    M, I, B, W = g; y = x if mu is None else x - mu
    y = qgroup(y @ M.transpose(1, 2), B, W) @ I.transpose(1, 2)
    return y if mu is None else y + mu
