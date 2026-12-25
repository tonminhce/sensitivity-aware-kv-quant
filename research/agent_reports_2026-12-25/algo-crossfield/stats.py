from h import *
# cheap statistics that decide many ideas by calculation
rows = []
for l in range(28):
    w = wo(l); sq, sk, sv = cov(l); ww = vweight(w)
    r = {}
    for nm, c, W in (("K", sk, sq), ("V", sv, ww)):
        c, W = X.shrink(c, 1e-2), X.shrink(W, 1e-2)
        rt = X.spd_power(c, .5); lam = torch.linalg.eigvalsh(rt @ W @ rt).clamp(min=1e-30)
        d = torch.sqrt((c.diagonal(dim1=-2, dim2=-1) * W.diagonal(dim1=-2, dim2=-1)))
        am = lam.sqrt().mean(-1) ** 2; gm = lam.log().mean(-1).exp()
        dg = d.mean(-1) ** 2                       # diag: (mean sqrt(ck wk))^2
        r[nm + "full/diag"] = 10 * torch.log10(dg / am).mean()
        r[nm + "gtd/full"] = 10 * torch.log10(am / gm).mean()
        # reverse water-filling at R bits: D(R)
        for R in (2, 3, 4):
            tot = []
            for h in range(8):
                x = lam[h]; lo, hi = 1e-30, float(x.max())
                for _ in range(100):
                    t = (lo * hi) ** .5
                    rate = (0.5 * torch.log2((x / t).clamp(min=1))).mean()
                    lo, hi = (t, hi) if rate > R else (lo, t)
                tot.append(torch.minimum(x, torch.tensor(t)).mean() / (am[h] * 4.0 ** -R))
            r[f"{nm}wf{R}/full"] = -10 * torch.log10(torch.stack(tot)).mean()
    for doc in ("tune0",):
        q, k, v = load(doc, l); p, _ = attn(q, k, v)
        T = 512; p2 = p[:, 64:]
        r["rho_p"] = ((p2[..., 1:] * p2[..., :-1]).sum((-1)) / (p2 ** 2).sum(-1)).mean()
        a = p2[..., 1:]; bb = p2[..., :-1]
        r["rho_p_glob"] = (a * bb).sum() / (p2 ** 2).sum()
        r["effN"] = (1 / (p2 ** 2).sum(-1)).mean()
        r["p0"] = p2[..., 0].mean()
        for nm, x in (("k", k), ("v", v)):
            xs = x[:, 1:]; mu = xs.mean(1, keepdim=True)
            r[nm + "mean"] = (mu ** 2).sum() / (xs ** 2).sum((-1)).mean(1).sum()
            y = xs - mu
            r[nm + "tcorr"] = (y[:, 1:] * y[:, :-1]).sum() / (y ** 2).sum()
            # best earlier reference token (per head)
            g = torch.cdist(xs, xs) ** 2
            g = g + 1e9 * torch.ones(T - 1, T - 1).triu(0)
            n2 = (xs ** 2).sum(-1); best = g[:, 256:].min(-1)[0]
            r[nm + "ref_dB"] = (10 * torch.log10((y[:, 256:] ** 2).sum(-1).clamp(min=1e-9) / torch.minimum(best, (y[:,256:] ** 2).sum(-1)).clamp(min=1e-9))).mean()
            g = (torch.cdist(xs.transpose(0,1).reshape(T-1,-1), xs.transpose(0,1).reshape(T-1,-1)) ** 2) + 1e9*torch.ones(T-1,T-1).triu(0)
            best = g[256:].min(-1)[0]; e = (y ** 2).sum((0, 2))[256:]
            r[nm + "refall_dB"] = (10 * torch.log10(e / torch.minimum(best, e))).mean()
    rows.append({a: float(b) for a, b in r.items()})
ks = list(rows[0])
for k_ in ks:
    a = np.array([r[k_] for r in rows]); print(f"{k_:14} mean {a.mean():8.3f} median {np.median(a):8.3f} min {a.min():8.3f} max {a.max():8.3f}")
