"""As run1, but the first token is stored with plain diag at 8 bits in every codec, except in the reference curve `diag`."""
from codec import *; from explain_km import km
def scale(c, w): return dscale(c.clamp(min=1e-9), w)
def mc(tr): return torch.cat(tr, 1)
class Side:
    def __init__(s, l, n, te, trs):
        s.n, s.w, s.x = n, weight(l, n), get(te, l, n); s.T = s.x.shape[1]
        s.m0 = scale(mom(l, n).diagonal(dim1=-2, dim2=-1).float(), s.w)
        s.tr = [(rope(get(d, l, n), -1) if n == 'k' else get(d, l, n))[:, 1:] for d in trs]; s.mu = mc(s.tr).mean(1, keepdim=True); s.a = [t - s.mu for t in s.tr]
        s.xp = s.pre(s.x); s.y = s.xp[:, 1:] - s.mu
    def rot(s, x, first=1): return rope(x, 1, torch.arange(first, first + x.shape[1], dtype=torch.float64)) if s.n == 'k' else x
    def pre(s, x, first=0): return rope(x, -1, torch.arange(first, first + x.shape[1], dtype=torch.float64)) if s.n == 'k' else x
    def rs(s, res): return scale(mc([s.rot(t) for t in res]).pow(2).mean(1), s.w)
    def cat(s, z): return torch.cat([Qz(s.x[:, :1], s.m0, 8), z], 1)
    def codecs(s, l, te, trs, bits, prevtr, prevte):
        x, n, a, w, T, x1 = s.x, s.n, s.a, s.w, s.T, s.x[:, 1:]; res = {}
        post = mc([s.rot(t) for t in s.tr]); mup = post.mean(1, keepdim=True); m1, m2 = scale((post - mup).pow(2).mean(1), w), s.rs(a)
        mub = s.rot(s.mu.expand(8, T - 1, 128)); A = mc(a)
        rho = sum((t[:, 1:] * t[:, :-1]).sum(1, keepdim=True) for t in a) / sum(t[:, :-1].pow(2).sum(1, keepdim=True) for t in a); mz = s.rs([torch.cat([t[:, :1], t[:, 1:] - rho * t[:, :-1]], 1) for t in a])
        mk = scale(A.pow(2).mean(1), (w[:, :64] + w[:, 64:]).div(2).repeat(1, 2) if n == 'k' else w)[:, None]; cb = {}
        for C in (4, 16):
            c = torch.stack([km(A[h] * mk[h], C) for h in range(8)]); near = lambda t, c=c: torch.stack([c[h][torch.cdist(t[h] * mk[h], c[h]).argmin(1)] for h in range(8)]) / mk
            cb[C] = (near, s.rs([t - near(t) for t in a]))
        lo = [lastocc(IDS[d][1:t.shape[1] + 1]) for d, t in zip(trs, a)]; lt = lastocc(IDS[te][1:T])
        rid = sum((t[:, o >= 0] * t[:, o[o >= 0]]).sum(1, keepdim=True) for t, o in zip(a, lo)) / sum(t[:, o[o >= 0]].pow(2).sum(1, keepdim=True) for t, o in zip(a, lo))
        mid = scale(mc([s.rot(t - rid * t[:, o.clamp(min=0)])[:, o >= 0] for t, o in zip(a, lo)]).pow(2).mean(1), w)
        an = {}
        for N in (16, 64):
            jj = [torch.arange(t.shape[1]) // N * N for t in a]; r = sum((t * t[:, j]).sum(1, keepdim=True) for t, j in zip(a, jj)) / sum(t[:, j].pow(2).sum(1, keepdim=True) for t, j in zip(a, jj)); an[N] = r, s.rs([t - r * t[:, j] for t, j in zip(a, jj)])
        WW = mom(l, 'q') if n == 'k' else wo2(l); S0 = mom(l, n); R = s.rot; r0 = mc([R(t) for t in a]).double(); Sr = r0.transpose(1, 2) @ r0 / r0.shape[1]
        full, mfull = (tuple(t.float() for t in ex.transform('full', c, WW, 1e-2)) for c in (S0, Sr))
        def band(c):
            c, W0 = ex.shrink(c, 1e-2), ex.shrink(WW, 1e-2); h = ex.spd_power(W0, .5); t = torch.linalg.eigh(h @ c @ h)[1].flip(-1).transpose(-1, -2) @ h; return t.float(), torch.linalg.inv(t).float()
        b0, br = band(S0), band(Sr); H32, H96 = ex.hadamard(32).float(), torch.linalg.qr(torch.randn(96, 96, generator=torch.Generator().manual_seed(96)))[0]
        def Qb(x, t, b): y = x @ t[0].transpose(1, 2); return torch.cat([ex.quant(y[..., :32] @ H32.T, b + 3) @ H32, ex.quant(y[..., 32:] @ H96.T, b - 1) @ H96], -1) @ t[1].transpose(1, 2)
        if prevtr is not None:
            X = torch.cat(prevtr); mx, sx = X.mean(0), X.std(0) + 1e-6; X = (X - mx) / sx; G = X @ X.T; Y = mc(a).transpose(0, 1).flatten(1)
        for b in bits:
            put = lambda name, z, side=0.: res.__setitem__((name, b), (s.cat(z), b + .125 + side + (8 - b) / T))
            d = Qz(x, s.m0, b); res['diag', b] = d, b + .125; put('s1_diag', d[:, 1:])
            res['s1f16', b] = torch.cat([x[:, :1], d[:, 1:]], 1), b + .125 + (16 - b) / T
            res['s4_diag', b] = torch.cat([Qz(x[:, :4], s.m0, 8), d[:, 4:]], 1), b + .125 + 4 * (8 - b) / T
            put('full', ex.quant(x1 @ full[0].transpose(1, 2), b) @ full[1].transpose(1, 2)); put('mean_post', Qz(x1 - mup, m1, b) + mup); put('mean_pre', Qz(x1 - mub, m2, b) + mub)
            put('mean_full', ex.quant((x1 - mub) @ mfull[0].transpose(1, 2), b) @ mfull[1].transpose(1, 2) + mub)
            if b > 2 or True: put('band32', Qb(x1, b0, b), .125); put('meanband32', Qb(x1 - mub, br, b) + mub, .125)
            for C in cb: p = R(s.mu + cb[C][0](s.y)); put(f'km{C}', Qz(x1 - p, cb[C][1], b) + p, np.log2(C) / 128)
            sh = 1 / (1 + NB[b])
            for name in ('prev', 'id_last'):
                z = torch.empty_like(x1); u = torch.zeros_like(x1)
                for i in range(T - 1):
                    o = i - 1 if name == 'prev' else int(lt[i]); g = rho if name == 'prev' else rid; m = m2 if o < 0 else mz if name == 'prev' else mid
                    p = R(s.mu + (g * sh * u[:, o:o + 1] if o >= 0 else 0), i + 1); z[:, i:i + 1] = Qz(x1[:, i:i + 1] - p, m, b) + p; u[:, i:i + 1] = s.pre(z[:, i:i + 1], i + 1) - s.mu
                put(name, z)
            for N in an:
                j = torch.arange(T - 1) // N * N; at = torch.arange(T - 1) == j; q = Qz(x1 - mub, m2, 8) + mub; p = R(s.mu + an[N][0] / (1 + NB[8]) * (s.pre(q, 1) - s.mu)[:, j]); u = Qz(x1 - p, an[N][1], b) + p; u[:, at] = q[:, at]; put(f'anchor{N}', u, (8 - b) / N)
            if prevtr is not None:
                lam = (.1 + NB[b]) * G.diagonal().mean(); K = torch.linalg.inv(G + lam * torch.eye(len(G))); al = K @ Y; loo = (al / K.diagonal()[:, None]).reshape(-1, 8, 128).transpose(0, 1)
                sp = [t.shape[1] for t in a]; ml = s.rs(list(loo.split(sp, 1))); p = R(s.mu + (((prevte[b] - mx) / sx) @ X.T @ al).reshape(-1, 8, 128).transpose(0, 1)); put('xlayer', Qz(x1 - p, ml, b) + p)
            else: put('xlayer', Qz(x1 - mub, m2, b) + mub)
        return res
if __name__ == '__main__':
    out, t0, BB = [], time.time(), (2, 3, 4); state = {}; lo_, hi_ = int(sys.argv[1]), int(sys.argv[2])
    flat = lambda k, v: torch.cat([k, v], 0).transpose(0, 1).flatten(1)
    for l in range(max(lo_ - 1, 0), hi_):  # one extra layer first, so that the cross-layer codec has a quantized predecessor
        for te, trs in (('tune1', ('calibration0', 'calibration1', 'tune0')), ('tune0', ('calibration0', 'calibration1', 'tune1'))):
            at = Attn(l, te); S = {n: Side(l, n, te, trs) for n in 'kv'}; ptr, pte = state.get(te, (None, None))
            c = {n: S[n].codecs(l, te, trs, BB, ptr, pte) for n in 'kv'}
            for b in (5, 6, 7):
                for n in 'kv': c[n]['diag', b] = Qz(S[n].x, S[n].m0, b), b + .125
            state[te] = [flat(S['k'].tr[i], S['v'].tr[i]) for i in range(3)], {b: flat(S['k'].pre(c['k']['xlayer', b][0])[:, 1:], c['v']['xlayer', b][0][:, 1:]) for b in BB}
            if l < lo_: continue
            for b in BB: c['k']['mbK_diagV', b], c['v']['mbK_diagV', b] = c['k']['meanband32', b], c['v']['s1_diag', b]; c['k']['mfK_diagV', b], c['v']['mfK_diagV', b] = c['k']['mean_full', b], c['v']['s1_diag', b]
            for key in c['k']:
                (k, rk), (v, rv) = c['k'][key], c['v'][key]; e, kl = at.err(k, v); ek, _ = at.err(k, at.v); ev, _ = at.err(at.k, v)
                out.append(dict(L=l, te=te, codec=key[0], b=key[1], rate=(rk + rv) / 2, err=e, kl=kl, errk=ek, errv=ev))
        json.dump(out, open(HERE + f'run2_{lo_}.json', 'w')); print(l, f'{time.time() - t0:.0f}s', flush=True)
