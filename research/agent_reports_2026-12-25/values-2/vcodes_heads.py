"""Trellis codes for Values: eigenbasis with whole bits per channel, and prediction from the token's own decoded Key."""
from lib2 import *
tr, CPU = pa.trellis, torch.device("cpu")
def train1(b=1, n=60000, it=25):                                              # levels for 1 bit, as the published tables: generalized Lloyd on Gaussian vectors
    f = HERE / f"levels{b}.npy"
    if not f.exists():
        z = torch.randn(n // 64, 64, generator=torch.Generator().manual_seed(0))
        g = torch.tensor([-1.6, -.45, .45, 1.6]) if b == 1 else None          # 4 levels in the order of the subsets: coded bits (old state bit, new bit)
        st = torch.arange(16); t = torch.zeros(16, 2)
        for s in range(16):                                                   # Ungerboeck: subset index from the convolutional code; start from the 2-bit table's sign pattern
            two = tr.levels(4, 2, CPU).view(16, 4)[s]; pair = two.view(2, 2).mean(0); t[s] = pair
        t = t / t.pow(2).mean().sqrt()
        for _ in range(it):
            tr._levels[4, b, CPU] = t.flatten(); at = tr.best_path(z, [b] * 64, 4).flatten()
            s = torch.zeros(32).index_add_(0, at, z.flatten()); c = torch.bincount(at, minlength=32)
            t = torch.where(c > 0, s / c.clamp(min=1), t.flatten()).view(16, 2)
        np.save(f, t.flatten().numpy())
    tr._levels[4, b, CPU] = torch.from_numpy(np.load(f))
train1()
def mse(b):
    z = torch.randn(1500, 64, generator=torch.Generator().manual_seed(7)); at = tr.best_path(z, [b] * 64, 4); return float((tr.levels(4, b, CPU)[at] - z).pow(2).mean())
DB = [1.0] + [mse(b) for b in range(1, 6)]
def allot(var, total, top=5):                                                 # greedy; DB is convex
    b = [0] * len(var); gain = [float(v) * (DB[0] - DB[1]) for v in var]
    for _ in range(total):
        j = int(np.argmax(gain)); b[j] += 1; gain[j] = float(var[j]) * (DB[b[j]] - DB[b[j] + 1]) if b[j] < top else -1
    return b
def path(z, widths, w):
    "best_path with a weight per element"
    n, S = len(z), 16; cost, back = z.new_zeros(n, S), []
    for j, b in enumerate(widths):
        e = (z[:, j:j + 1] - tr.levels(4, b, CPU)).square().view(n, S, 1 << (b - 1), 2) * w[j]
        e, sym = e.min(2); cost, old = (cost[:, :, None] + e).view(n, 2, S).min(1); back.append((old, sym.view(n, -1)))
    s, out = cost.argmin(1, keepdim=True), []
    for b, (old, sym) in zip(widths[::-1], back[::-1]):
        full = (old.gather(1, s) << 4) + s; s = full >> 1; out.append(tr.levels(4, b, CPU)[(s << b) + 2 * sym.gather(1, full) + (full & 1)])
    return torch.cat(out[::-1], 1)
def code(z, widths, var, p=None):
    """z [T, d] in units of the residual's channel deviation, var = its squared weight, p = prediction in the same units for gain 1. One byte of gain."""
    on = [j for j, b in enumerate(widths) if b]; D = len(on); zz = z[:, on]
    p = torch.zeros_like(z) if p is None else p
    pp = p[:, on]; vv, vp = zz.pow(2).sum(1).clamp(min=1e-20), (zz * pp).sum(1)
    x = (vp + (vp * vp + 4 * D * vv).sqrt()) / (2 * vv)                       # most likely 1 / gain
    g = tr.log8(1 / x)[:, None]
    y = p.clone(); y[:, on] += path(zz / g - pp, [widths[j] for j in on], var[on])
    num, den = (z * y * var).sum(1), (y * y * var).sum(1)
    return y * tr.log8((num / den).clamp(min=1e-20))[:, None]
FLAT = lambda bits: [bits] * 108 + [bits + 1] * 20                            # noqa: E731
def rms(x): return x.pow(2).mean(-1, keepdim=True).sqrt()
def unrot(k, i, block):
    s = torch.arange(k.shape[1]); s = s if not block else s // block * block + block // 2
    y = pa.turn(k[None], i, s, back=True)[0]; return y / rms(y)
def ridge(X, Y, groups, rs=(1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0)):
    "Y = X B' + c. The ridge is chosen by leaving one group of tokens out. Returns B, c, residuals of the held-out groups."
    def solve(X, Y, r):
        mx, my = X.mean(0), Y.mean(0); C = (X - mx).T @ (X - mx)
        B = torch.linalg.solve(C + r * C.diagonal().mean() * torch.eye(len(C)), (X - mx).T @ (Y - my)); return B, my - mx @ B
    best = None
    for r in rs:
        e = torch.zeros_like(Y)
        for g in groups.unique():
            t = groups == g; B, c = solve(X[~t], Y[~t], r); e[t] = Y[t] - X[t] @ B - c
        if best is None or e.pow(2).sum() < best[0]: best = (e.pow(2).sum(), r, e)
    return (*solve(X, Y, best[1]), best[2], best[1])
def eig(C, G, eps=2e-2):
    "u = v @ E has error weight 1 and second moment lam; v = u @ Ei"
    C = pa.ex.shrink(C.double(), eps); lo = torch.linalg.cholesky(pa.ex.shrink(G.double(), 1e-2)); lam, U = torch.linalg.eigh(lo.T @ C @ lo)
    lam, U = lam.flip(0), U.flip(1); return (lo @ U).float(), torch.linalg.solve(lo.T, U).T.float(), lam.float()
MOM = np.load(DATA / "moments.npz")
def fitkeys(b, bits):                                                         # decoded Keys of the fitting texts
    f = HERE / "kcache" / f"fit{b.fold}_{b.i}_{bits}.npz"
    if not f.exists():
        np.savez(f, *[torch.cat([k[:, :1], pa.ours("tcqw", k[None, :, 1:], bits, 0, b.i)[0]], 1).numpy() for _, k, _ in b.fit])
    z = np.load(f); return [torch.from_numpy(z[a]) for a in z.files]
def orth(n, seed=0):
    return pa.ex.hadamard(n) if n & (n - 1) == 0 else torch.linalg.qr(torch.randn(n, n, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)))[0]
def grouped_eig(C, G, bits, eps, held=None, widths=None):
    """Eigenbasis; channels of equal width share a rotation after a scaling by lam^-1/4, so that heavy tails spread. z = v @ E has unit variance, v = z @ Ei."""
    E, Ei, lam = eig(C, G, eps)
    if held is not None: lam = (held.float() @ E).pow(2).mean(0)      # variances of held-out residuals in the basis of the large sample
    if widths == 'ask': return lam
    widths = np.array(widths or allot(lam.tolist(), 128 * bits + 20)); T, Ti, w = torch.eye(128), torch.eye(128), lam.clone()
    for b in set(widths.tolist()):
        at = torch.from_numpy(np.flatnonzero(widths == b)); l = lam[at]; m = l.sqrt().mean() if b else 1.0; H = orth(len(at)).float() if b else torch.eye(len(at))
        r = l.pow(.25) if b else torch.ones(len(at))
        T[at[:, None], at] = (H / r).T / m ** .5; Ti[at[:, None], at] = H * r * m ** .5; w[at] = m * m if b else l
    return E @ T, Ti @ Ei, widths.tolist(), w
def values(b, bits, kind, basis, block=64, keys="own", eps=2e-2, mix=1.0, heads=None, floor=0.0):
    """kind: '' or 'key' (prediction from the decoded Key); basis: 'flat' = scales + Hadamard with equal bits, 'eig' = eigenbasis with bits per channel."""
    out, G = torch.zeros_like(b.v), torch.einsum("ohgc,ohge->hce", b.o.double(), b.o.double()); had = pa.ex.hadamard(128)
    Y = [v[:, 1:] / rms(v[:, 1:]) for _, _, v in b.fit]; n = [y.shape[1] for y in Y]; Y = torch.cat(Y, 1).double()
    grp = torch.cat([torch.zeros(n[0] + n[1]), 1 + (torch.arange(n[2]) >= n[2] // 2).float()])
    if kind:
        X = torch.cat([unrot(k, b.i, block)[:, 1:] for k in fitkeys(b, bits)], 1).double(); Xt = unrot(b.keys(bits), b.i, block).double()
        if keys == "all": X, Xt = (x.transpose(0, 1).reshape(1, x.shape[1], -1).expand(8, -1, -1) for x in (X, Xt))
    share, ask = [None] * 8, []
    if heads:                                                                  # one budget for all heads of the token; 'imp' also weighs heads by the attention energy in the fitting texts
        gam = torch.ones(8)
        if heads == "imp":
            gam = sum((attn(q, k)[:, 64:, 1:].pow(2).sum(1) * v.repeat_interleave(2, 0)[:, 1:].pow(2).mean(-1)).sum(1).view(8, 2).mul(b.o.pow(2).sum((0, 3)) / b.o.pow(2).sum((0, 2, 3))[:, None]).sum(1) / (q.shape[1] - 64) for q, k, v in b.fit)
            gam = gam / gam.mean()
            if floor: gam = gam.clamp(min=floor)
    for h in [*range(8), *range(8)] if heads else range(8):
        M = torch.from_numpy(MOM[f"L{b.i:02d}_v"][h]).double(); M = M * 128 / M.diagonal().sum(); P = None
        if kind:
            B, c, e, _ = ridge(X[h], Y[h], grp); C = e.T @ e / len(e); P = Xt[h] @ B + c; f = X[h] @ B + c
        else:
            C = Y[h].T @ Y[h] / Y.shape[1]
            C = C if basis == "flat" else M if basis == "flatM" else mix * M + (1 - mix) * C
        if basis == "eig":
            a = (M if kind else C, G[h], bits, eps, e if kind else None)
            if heads and len(ask) < 8:
                ask.append(gam[h] * grouped_eig(*a, "ask"))
                if len(ask) == 8:
                    joint = allot(torch.cat(ask).tolist(), 8 * (128 * bits + 20)); share = [joint[128 * j:128 * j + 128] for j in range(8)]
                continue
            E, Ei, widths, w = grouped_eig(*a, share[h])
        else:
            s = (G[h].diagonal() / C.diagonal()).pow(.25); r = float((C.diagonal() * s * s).mean().sqrt())
            if heads:                                                          # whole widths b and b + 1 inside a head, budget by the attention energy of the head
                if not ask: ask = allot(torch.repeat_interleave(gam * torch.stack([(G[a] @ (Y[a].T @ Y[a] / Y.shape[1])).diagonal().sum() for a in range(8)]), 128).tolist(), 8 * (128 * bits + 20))
                share[h] = sum(ask[128 * h:128 * h + 128])
            E, Ei, w, widths = (s[:, None] * had.T / r).float(), (had / s * r).float(), torch.ones(128), FLAT(bits) if not heads else [share[h] // 128] * (128 - share[h] % 128) + [share[h] // 128 + 1] * (share[h] % 128)
        if b.i == 0 and h == 0: assert (E @ Ei - torch.eye(128)).abs().max() < 1e-2 and (heads or sum(widths) == 128 * bits + 20)
        out[h] = code(b.v[h] @ E, widths, w, None if P is None else P.float() @ E) @ Ei
    return out
