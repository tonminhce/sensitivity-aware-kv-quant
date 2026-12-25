import sys; from common import *
def km(x, C, it=15):
    g = torch.Generator().manual_seed(0); c = x[torch.randperm(len(x), generator=g)[:C]].clone()
    for _ in range(it):
        a = torch.cdist(x, c).argmin(1); n = torch.zeros(C).index_add_(0, a, torch.ones(len(x)))
        s = torch.zeros_like(c).index_add_(0, a, x); c = torch.where(n[:, None] > 0, s / n.clamp(min=1)[:, None], c)
    return c
def ridge(X, Y, Xt, lams=(.01, .1, 1., 10., 100.)):
    """dual ridge, lambda chosen by 4 contiguous folds; X, Y centred by the caller; lam relative to mean diag of the Gram matrix"""
    G = X @ X.T; n = len(X); s = G.diagonal().mean(); f = torch.arange(n) * 4 // n; err = []
    for lam in lams:
        e = 0
        for i in range(4):
            tr, te = f != i, f == i
            A = G[tr][:, tr] + lam * s * torch.eye(int(tr.sum())); e += (G[te][:, tr] @ torch.linalg.solve(A, Y[tr]) - Y[te]).pow(2).sum()
        err.append(float(e))
    lam = lams[int(np.argmin(err))]
    return Xt @ X.T @ torch.linalg.solve(G + lam * s * torch.eye(n), Y), lam
rows = []
P = {}  # previous layer
for l in range(28):
    cur = {}
    for n in 'kv':
        D = {}
        for d in DOCS:
            x = get(d, l, n); D[d] = (x, rope(x, -1) if n == 'k' else x)
        cur[n] = {d: D[d][1][:, 1:] for d in DOCS}
        w = weight(l, n); c0 = mom(l, n).diagonal(dim1=-2, dim2=-1).float()
        for te, trs in (('tune1', ('calibration0', 'calibration1', 'tune0')), ('tune0', ('calibration0', 'calibration1', 'tune1'))):
            post = torch.cat([D[d][0][:, 1:] for d in trs], 1); pre = torch.cat([D[d][1][:, 1:] for d in trs], 1)
            xp, x = D[te][0][:, 1:], D[te][1][:, 1:]
            base = noise(xp, w, dscale(c0, w))
            wp = w if n == 'v' else (w[:, :64] + w[:, 64:]).div(2).repeat(1, 2)  # pre-rotary residuals are scored after rotation: pairs share a weight
            def gain(res_tr, res_te, ww=wp, mask=None):
                r = noise(res_te, ww, dscale(res_tr.pow(2).mean(1), ww)); b = base
                if mask is not None: b = b[:, mask]  # res_te is already masked
                return float((.5 * torch.log2(b.mean(1) / r.mean(1))).mean())
            out = dict(layer=l, side=n, test=te)
            out['diag768'] = gain(post, xp, w)
            m = post.mean(1, keepdim=True); out['mean_post'] = gain(post - m, xp - m, w)
            mu = pre.mean(1, keepdim=True); a, b = pre - mu, x - mu; out['mean_pre'] = gain(a, b)
            out['pairdiag'] = gain(pre, x)
            s = dscale(a.pow(2).mean(1), wp)[:, None]
            for C in (4, 16, 64):
                ra, rb = [], []
                for h in range(8):
                    c = km(a[h] * s[h], C); z = lambda y: y - c[torch.cdist(y * s[h], c).argmin(1)] / s[h]
                    ra.append(z(a[h])); rb.append(z(b[h]))
                out[f'km{C}'] = gain(torch.stack(ra), torch.stack(rb))
            # previous token: per-channel coefficient (documents are contiguous apart from 2 joins)
            rho = (a[:, 1:] * a[:, :-1]).sum(1, keepdim=True) / a[:, :-1].pow(2).sum(1, keepdim=True)
            pv = lambda y: torch.cat([y[:, :1], y[:, 1:] - rho * y[:, :-1]], 1); out['prev'] = gain(pv(a), pv(b)); out['rho'] = float(rho.mean())
            ra, rb = [], []
            for h in range(8):
                pa, _ = ridge((a[h] * s[h])[:-1], (a[h] * s[h])[1:], (a[h] * s[h])[:-1]); pb, _ = ridge((a[h] * s[h])[:-1], (a[h] * s[h])[1:], (b[h] * s[h])[:-1])
                rb.append(torch.cat([b[h][:1], b[h][1:] - pb / s[h]]))
            rb = torch.stack(rb); out['prev_dense'] = gain(rb, rb)  # scale fitted on the test residual: optimistic
            # anchors
            for N in (16, 64):
                i = torch.arange(b.shape[1]); j = i // N * N; ia = torch.arange(a.shape[1]); ja = ia // N * N; ok = ia != ja
                r = (a * a[:, ja])[:, ok].sum(1, keepdim=True) / a[:, ja][:, ok].pow(2).sum(1, keepdim=True)
                out[f'anchor{N}'] = gain((a - r * a[:, ja])[:, ok], (b - r * b[:, j])[:, i != j], mask=i != j)
            # token id: unbiased within-token variance (oracle), and online last occurrence
            t = IDS[te][1:x.shape[1] + 1]; u, inv, cnt = t.unique(return_inverse=True, return_counts=True)
            cm = torch.zeros(8, len(u), 128).index_add_(1, inv, b) / cnt[:, None]
            rep = cnt[inv] > 1; wi = (b - cm[:, inv]) * (cnt[inv].clamp(min=2) / (cnt[inv].clamp(min=2) - 1.)).sqrt()[:, None]
            out['id_oracle'] = gain(wi[:, rep], wi[:, rep], mask=rep); out['id_rep'] = float(rep.float().mean())
            def last(tt):
                seen, o = {}, []
                for i, z in enumerate(tt.tolist()): o.append(seen.get(z, -1)); seen[z] = i
                return torch.tensor(o)
            ta = torch.cat([IDS[d][1:D[d][0].shape[1]] for d in trs])
            la, lb = last(ta), last(t); ha, hb = la >= 0, lb >= 0
            r = (a[:, ha] * a[:, la[ha]]).sum(1, keepdim=True) / a[:, la[ha]].pow(2).sum(1, keepdim=True)
            pa, pb = a.clone(), b.clone(); pa[:, ha] -= r * a[:, la[ha]]; pb[:, hb] -= r * b[:, lb[hb]]
            out['id_last'] = gain(pa, pb); out['id_hit'] = float(hb.float().mean())
            out['id_last_hits'] = gain(pa[:, ha], pb[:, hb], mask=hb)
            # previous layer, all heads, K (pre-rotary) and V as inputs
            if P:
                flat = lambda q: torch.cat([q['k'], q['v']], 0).transpose(0, 1).flatten(1)
                X = torch.cat([flat({z: P[z][d] for z in 'kv'}) for d in trs]); Xt = flat({z: P[z][te] for z in 'kv'})
                mx, sx = X.mean(0), X.std(0) + 1e-6; X, Xt = (X - mx) / sx, (Xt - mx) / sx
                Y = (a * s).transpose(0, 1).flatten(1); un = lambda y: y.reshape(-1, 8, 128).transpose(0, 1) / s
                for frac in (3, 1):
                    k = torch.arange(len(X)) >= (len(X) - len(X) // frac)
                    p, lam = ridge(X[k], Y[k], Xt); rb = b - un(p); out['layer' if frac == 1 else 'layer_third'] = gain(rb, rb)
                out['lam'] = lam
            rows.append(out)
    P = cur
    print(l, {k: round(np.mean([r[k] for r in rows[-4:-2]]), 2) for k in rows[-1] if k not in ('layer', 'side', 'test')}, flush=True)
    print('  V', {k: round(np.mean([r[k] for r in rows[-2:]]), 2) for k in rows[-1] if k not in ('layer', 'side', 'test')}, flush=True)
    json.dump(rows, open(HERE + 'explain.json', 'w'))
