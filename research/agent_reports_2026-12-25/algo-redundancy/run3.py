"""Cross-layer map fitted on quantized inputs, and the Key mean kept only in the strongest rotary pairs. First token: plain diag, 8 bits."""
from run2 import *
flat = lambda k, v: torch.cat([k, v], 0).transpose(0, 1).flatten(1)
out, t0, BB, state = [], time.time(), (2, 3, 4), {}; lo_, hi_ = int(sys.argv[1]), int(sys.argv[2])
for l in range(max(lo_ - 1, 0), hi_):
    for te, trs in (('tune1', ('calibration0', 'calibration1', 'tune0')), ('tune0', ('calibration0', 'calibration1', 'tune1'))):
        at = Attn(l, te); S = {n: Side(l, n, te, trs) for n in 'kv'}; T = at.T; c = {'k': {}, 'v': {}}; new = {}
        for b in BB + (5, 6, 7):
            for n in 'kv': c[n]['diag', b] = Qz(S[n].x, S[n].m0, b), b + .125
        for b in BB:
            side = (8 - b) / T; tr_q = {}
            for n in 'kv':
                s = S[n]; put = lambda name, z, e=0.: c[n].__setitem__((name, b), (s.cat(z), b + .125 + side + e)); x1 = s.x[:, 1:]
                m2 = s.rs(s.a); mub = s.rot(s.mu.expand(8, T - 1, 128)); put('mean_pre', Qz(x1 - mub, m2, b) + mub)
                tr_q[n] = [s.pre(Qz(s.rot(t), m2, b), 1) + s.mu for t in s.a]
                e = (s.mu[:, 0] ** 2 * (m2[:, :64] ** 2 + m2[:, 64:] ** 2).repeat(1, 2)); e = e[:, :64] + e[:, 64:]
                for p in (4, 8, 16):
                    keep = torch.zeros(8, 64).scatter_(1, e.topk(p, 1).indices, 1.).repeat(1, 2)[:, None]; mu = s.mu * (keep if n == 'k' else 1); M = s.rot(mu.expand(8, T - 1, 128))
                    put(f'top{p}', Qz(x1 - M, s.rs([t - mu for t in s.tr]), b) + M)
                if te in state:
                    X, Xt = state[te][b]; mx, sx = X.mean(0), X.std(0) + 1e-6; X, Xt = (X - mx) / sx, (Xt - mx) / sx; Y = mc(s.a).transpose(0, 1).flatten(1); G = X @ X.T
                    K = torch.linalg.inv(G + .1 * G.diagonal().mean() * torch.eye(len(G))); al = K @ Y; loo = (al / K.diagonal()[:, None]).reshape(-1, 8, 128).transpose(0, 1)
                    ml = s.rs(list(loo.split([t.shape[1] for t in s.a], 1))); p = s.rot(s.mu + (Xt @ X.T @ al).reshape(-1, 8, 128).transpose(0, 1)); put('xlayer', Qz(x1 - p, ml, b) + p)
                else: c[n]['xlayer', b] = c[n]['mean_pre', b]
            new[b] = torch.cat([flat(i, j) for i, j in zip(tr_q['k'], tr_q['v'])]), flat(S['k'].pre(c['k']['xlayer', b][0])[:, 1:], c['v']['xlayer', b][0][:, 1:])
        state[te] = new
        if l < lo_: continue
        for key in c['k']:
            (k, rk), (v, rv) = c['k'][key], c['v'][key]; e, kl = at.err(k, v); ek, _ = at.err(k, at.v); ev, _ = at.err(at.k, v)
            out.append(dict(L=l, te=te, codec=key[0], b=key[1], rate=(rk + rv) / 2, err=e, kl=kl, errk=ek, errv=ev))
    json.dump(out, open(HERE + f'run3_{lo_}.json', 'w')); print(l, f'{time.time() - t0:.0f}s', flush=True)
