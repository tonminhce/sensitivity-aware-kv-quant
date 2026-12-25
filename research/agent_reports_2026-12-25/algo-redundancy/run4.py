"""Does the Key mean still pay on top of shaped rounding (algo-correction) and a protected first token? Values: plain diag, first token 8 bits."""
from run2 import *
def step_of(x, b):
    n = 2 ** (b - 1); top = x.abs().amax(-1, keepdim=True); best = None
    for c in ex.CLIPS:
        s = top * c / n; y = (torch.clamp(torch.floor(x / s), -n, n - 1) + .5) * s; e = (y - x).pow(2).sum(-1, keepdim=True)
        best = (y, e, s) if best is None else tuple(torch.where(e < best[1], p, q) for p, q in zip((y, e, s), best))
    return best[0], best[2]
def shaped(x, m, Wq, b, it=60):
    """same codes and scale as Qz, then the one-step moves that lower e' W e most (method of algo-correction)"""
    t = U * 1.0; X = had(x * m[:, None]); y, s = step_of(X, b); W = torch.stack([t @ (Wq[h] / m[h][:, None] / m[h][None]) @ t.T for h in range(8)])
    lim = (2 ** (b - 1) - .25) * s; g = (y - X) @ W; D = W.diagonal(dim1=-2, dim2=-1)[:, None]; H = torch.arange(8)[:, None]
    for _ in range(it):
        d = -torch.sign(g) * s; dj = 2 * d * g + s * s * D; dj = torch.where((y + d).abs() > lim, torch.full_like(dj, float('inf')), dj); best, c = dj.min(-1, keepdim=True)
        if not (best < 0).any(): break
        st = torch.where(best < 0, d.gather(-1, c), torch.zeros_like(best)); y.scatter_add_(-1, c, st); g += st * W[H, c[..., 0]]
    return had2(y) / m[:, None]
if __name__ == '__main__':
    out, t0 = [], time.time()
    for l in range(28):
        Wq = mom(l, 'q').float()
        for te, trs in (('tune1', ('calibration0', 'calibration1', 'tune0')), ('tune0', ('calibration0', 'calibration1', 'tune1'))):
            at = Attn(l, te); K, V = Side(l, 'k', te, trs), Side(l, 'v', te, trs); T = at.T; x1 = K.x[:, 1:]
            mub = K.rot(K.mu.expand(8, T - 1, 128)); m2 = K.rs(K.a); post = mc([K.rot(t) for t in K.tr]); mup = post.mean(1, keepdim=True); m1 = scale((post - mup).pow(2).mean(1), K.w)
            for b in (2, 3, 4):
                v = V.cat(Qz(V.x, V.m0, b)[:, 1:])
                for name, z in (('s1', Qz(x1, K.m0, b)), ('s1_shaped', shaped(x1, K.m0, Wq, b)), ('mean', Qz(x1 - mub, m2, b) + mub), ('mean_shaped', shaped(x1 - mub, m2, Wq, b) + mub), ('post_shaped', shaped(x1 - mup, m1, Wq, b) + mup)):
                    k = K.cat(z); e, kl = at.err(k, v); out.append(dict(L=l, te=te, codec=name, b=b, err=e, kl=kl, errk=at.err(k, at.v)[0]))
        json.dump(out, open(HERE + 'run4.json', 'w')); print(l, f'{time.time() - t0:.0f}s', flush=True)
