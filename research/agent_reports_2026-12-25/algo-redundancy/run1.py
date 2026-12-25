from codec import *; from explain_km import km
out = []; t0 = time.time()
def fitside(l, n, trs):
    """training data of a side: list of [8,T,128], pre-rotary for keys, position 0 dropped"""
    X = [get(d, l, n) for d in trs]
    return [rope(x, -1)[:, 1:] if n == 'k' else x[:, 1:] for x in X]
def back(x, n, first=0): return rope(x, 1, torch.arange(first, first + x.shape[1], dtype=torch.float64)) if n == 'k' else x
def codecs(l, n, te, trs, bits):
    x = get(te, l, n); w = weight(l, n); T = x.shape[1]; res = {}
    tr = fitside(l, n, trs); xp = rope(x, -1) if n == 'k' else x
    m0 = dscale(mom(l, n).diagonal(dim1=-2, dim2=-1).float(), w)
    post = torch.cat([back(t, n, 1) for t in tr], 1); mup = post.mean(1, keepdim=True); mu = torch.cat(tr, 1).mean(1, keepdim=True)
    a = [t - mu for t in tr]; m1 = clip_gain(post - mup, w); m2 = clip_gain(torch.cat([back(t, n, 1) for t in a], 1), w)
    A = torch.cat(a, 1); y = xp - mu; mub = back(mu.expand(8, T, 128), n)
    rho = sum((t[:, 1:] * t[:, :-1]).sum(1, keepdim=True) for t in a) / sum(t[:, :-1].pow(2).sum(1, keepdim=True) for t in a)
    def res_scale(f): return clip_gain(torch.cat([back(f(t), n, 1) for t in a], 1), w)
    cb = {}
    mk = dscale(A.pow(2).mean(1), (w[:, :64] + w[:, 64:]).div(2).repeat(1, 2) if n == 'k' else w)[:, None]
    for C in (4, 16):
        c = torch.stack([km(A[h] * mk[h], C) for h in range(8)]); near = lambda t, c=c: torch.stack([c[h][torch.cdist(t[h] * mk[h], c[h]).argmin(1)] for h in range(8)]) / mk
        cb[C] = (near, res_scale(lambda t: t - near(t)))
    ro = {N: sum((t * t[:, torch.arange(t.shape[1]) // N * N]).sum(1, keepdim=True) for t in a) / sum(t[:, torch.arange(t.shape[1]) // N * N].pow(2).sum(1, keepdim=True) for t in a) for N in (16, 64)}
    ids = [IDS[d][1:t.shape[1] + 1] for d, t in zip(trs, a)]; lo = [lastocc(i) for i in ids]
    rid = sum((t[:, o >= 0] * t[:, o[o >= 0]]).sum(1, keepdim=True) for t, o in zip(a, lo)) / sum(t[:, o[o >= 0]].pow(2).sum(1, keepdim=True) for t, o in zip(a, lo))
    mid = clip_gain(torch.cat([back(t, n, 1)[:, o >= 0] for t, o in [(t - rid * t[:, o.clamp(min=0)], o) for t, o in zip(a, lo)]], 1), w)
    lt = lastocc(IDS[te][:T])
    # two bands in the joint eigenbasis, from the moments file
    S0, W0 = ex.shrink(mom(l, n), 1e-2), ex.shrink(mom(l, 'q') if n == 'k' else wo2(l), 1e-2)
    half = ex.spd_power(W0, .5); ev = torch.linalg.eigh(half @ S0 @ half)[1].flip(-1).transpose(-1, -2); TT = ev @ half; Ti = torch.linalg.inv(TT).float(); TT = TT.float()
    full = tuple(t.float() for t in ex.transform('full', mom(l, n), W0 * 0 + (mom(l, 'q') if n == 'k' else wo2(l)), 1e-2))
    H = {r: ex.hadamard(r).float() if r & (r - 1) == 0 else torch.linalg.qr(torch.randn(r, r, generator=torch.Generator().manual_seed(r)))[0] for r in (16, 32, 64, 96, 112)}
    for b in bits:
        put = lambda name, z, side: res.__setitem__((name, b), (z, b + .125 + side))
        put('diag', Qz(x, m0, b), 0)
        put('full', ex.quant(x @ full[0].transpose(1, 2), b) @ full[1].transpose(1, 2), 0)
        put('mean_post', Qz(x - mup, m1, b) + mup, 0)
        put('mean_pre', Qz(x - mub, m2, b) + mub, 0)
        for C in cb: p = back(mu + cb[C][0](y), n); put(f'km{C}', Qz(x - p, cb[C][1], b) + p, np.log2(C) / 128)
        # closed loop, per-channel coefficient shrunk for the noise of the stored vector
        sh = 1 / (1 + NB[b]); r1 = rho * sh
        mz = res_scale(lambda t: torch.cat([t[:, :1], t[:, 1:] - rho * t[:, :-1]], 1)); z = torch.empty_like(x); zp = None
        for i in range(T):
            p = back((mu if zp is None else mu + r1 * zp), n, i); z[:, i:i + 1] = Qz(x[:, i:i + 1] - p, mz if i else m2, b) + p
            zp = (rope(z[:, i:i + 1], -1, torch.tensor([float(i)], dtype=torch.float64)) if n == 'k' else z[:, i:i + 1]) - mu
        put('prev', z, 0)
        for N in (16, 64):
            j = torch.arange(T) // N * N; an = torch.arange(T) == j
            for hi in (b, 8):
                r = ro[N] / (1 + NB[hi]); q = Qz(x - mub, m2, hi) + mub; qp = (rope(q, -1) if n == 'k' else q) - mu
                p = back(mu + r * qp[:, j], n); ma = res_scale(lambda t: (t - r * t[:, torch.arange(t.shape[1]) // N * N])[:, 1:] if False else t - r * t[:, torch.arange(t.shape[1]) // N * N])
                u = Qz(x - p, ma, b) + p; u[:, an] = q[:, an]; put(f'anc{N}_{"b" if hi == b else hi}', u, (hi - b) / N)
        # last occurrence of the token id
        z = torch.empty_like(x); pre = torch.empty_like(x); rr = rid * sh; pt = [torch.tensor([float(i)], dtype=torch.float64) for i in range(T)]
        for i in range(T):
            o = int(lt[i]); p = back(mu + (rr * pre[:, o:o + 1] if o >= 0 else 0), n, i); z[:, i:i + 1] = Qz(x[:, i:i + 1] - p, mid if o >= 0 else m2, b) + p
            pre[:, i:i + 1] = (rope(z[:, i:i + 1], -1, pt[i]) if n == 'k' else z[:, i:i + 1]) - mu
        put('id_last', z, 0)
        # low rank at more bits + rest at fewer: r*bh + (128-r)*bl = 128*b, one extra scale
        y0 = x @ TT.transpose(1, 2)
        for r, bh, bl in ((16, b + 7, b - 1), (32, b + 3, b - 1), (64, b + 1, b - 1)):
            if bl < 1: continue
            u = torch.cat([ex.quant(y0[..., :r] @ H[r].T, bh) @ H[r], ex.quant(y0[..., r:] @ H[128 - r].T, bl) @ H[128 - r]], -1); put(f'band{r}', u @ Ti.transpose(1, 2), .125)
    return res
if __name__ == '__main__':
    BB = (2, 3, 4)
    for l in range(int(sys.argv[1]), int(sys.argv[2])):
        for te, trs in (('tune1', ('calibration0', 'calibration1', 'tune0')), ('tune0', ('calibration0', 'calibration1', 'tune1'))):
            at = Attn(l, te); c = {n: codecs(l, n, te, trs, BB) for n in 'kv'}
            m0 = {n: dscale(mom(l, n).diagonal(dim1=-2, dim2=-1).float(), weight(l, n)) for n in 'kv'}
            for b in (5, 6, 7): 
                for n, x in (('k', at.k), ('v', at.v)): c[n][('diag', b)] = (Qz(x, m0[n], b), b + .125)
            for key in c['k']:
                (k, rk), (v, rv) = c['k'][key], c['v'][key]
                e, kl = at.err(k, v); ek, _ = at.err(k, at.v); ev, _ = at.err(at.k, v)
                out.append(dict(L=l, te=te, codec=key[0], b=key[1], rate=(rk + rv) / 2, err=e, kl=kl, errk=ek, errv=ev))
        json.dump(out, open(HERE + f'run1_{sys.argv[1]}.json', 'w')); print(l, f'{time.time() - t0:.0f}s', flush=True)
