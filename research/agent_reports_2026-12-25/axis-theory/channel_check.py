"""Is the channel code sound? Synthetic Gaussian vectors with the real channel moments (premise true) against real Keys, with and without token 0. Query-weighted error e' diag(w) e and attention output."""
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    src = open("channel.py").read().split("res = {}")[0]; exec(src)
ex.S.code, ex.S.clip = "mid", True; R = {}
for i in range(0, NL, 3):
    (mk, mki), _ = maps(i); kc, qc = (ex.shrink(f64(i, n), 1e-2).diagonal(dim1=1, dim2=2) for n in ("k", "q")); w = qc.sqrt().float(); q, k, v = layer(i, "tune0")
    nk = 1.0 / 5120; sig = (kc / kc.sum(-1, keepdim=True)).sqrt().float()[:, None]; gen = torch.Generator().manual_seed(i)
    fake = torch.randn(H, 512, D, generator=gen) * sig * k.pow(2).sum(-1).mean(-1).sqrt()[:, None, None]
    prof = (k ** 2) / (kc / kc.sum(-1, keepdim=True)).float()[:, None] / k.pow(2).sum(-1, keepdim=True)              # 1 on average if every token has the average channel profile
    R.setdefault("kurtosis-like: mean over channels of (x_c^2/var_c)^2, tokens 1.. (Gaussian 3)", []).append(float((prof[:, 1:] ** 2).mean()))
    R.setdefault("largest x_c^2/var_c of token 0 (median over heads)", []).append(float(prof[:, 0].amax(-1).median()))
    p = probs(q, k); oh = wo(i).reshape(2048, NQ, D); G = torch.einsum("onc,one->nce", oh, oh); Gh = torch.linalg.cholesky(G + 1e-6 * G.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(D)).transpose(1, 2); vg = v.repeat_interleave(2, 0) @ Gh.transpose(1, 2); og = p @ vg
    def out(e): r = p * (q @ e.repeat_interleave(2, 0).transpose(1, 2)); return float((r @ vg - r.sum(-1, keepdim=True) * og).pow(2).sum())
    for b in (3, 4):
        r = 2. ** (bits_for(kc * qc, b, 0) - 1).float()
        for tag, x in (("synthetic", fake), ("real", k)):
            ed = ex.quant(x @ mk.transpose(1, 2), b) @ mki.transpose(1, 2) - x; ec = chan_code(x * w[:, None], r) / w[:, None] - x; ww = (w ** 2)[:, None]
            f = lambda e, s: (e[:, s:] ** 2 * ww).sum((1, 2))
            for s in (0, 1): R.setdefault(f"b={b} {tag:9} weighted error, tokens {s}..: gain of channel bits", []).append(float((.5 * torch.log2(f(ed, s) / f(ec, s))).mean()))
            if tag == "real":
                z = lambda e: torch.cat([0 * e[:, :1], e[:, 1:]], 1); R.setdefault(f"b={b} real, attention output, token 0 exact: gain of channel bits", []).append(.5 * math.log2(out(z(ed)) / out(z(ec))))
for n, x in R.items(): print(f"{n}: mean {np.mean(x):+.2f}  range [{min(x):+.2f}, {max(x):+.2f}]")
