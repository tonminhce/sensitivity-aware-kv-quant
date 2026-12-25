"""Channel axis for Keys: static whole bits per channel (per head, from moments.npz; no side information per token) against diag+Hadamard at equal mean bits.
Score: squared error of the attention output in the W_O metric, summed coherently, relative to diag at the same bits. Same scale search as mid+clip."""
import sys, time, numpy as np, torch
sys.path.insert(0, "/private/tmp/claude-501/s/395372284326/scratchpad/swarm/algo-tokens")
from tok import *
from tokaxis import alloc
f64 = lambda i, n: torch.from_numpy(MOM[f"L{i:02d}_{n}"]).double()
def chan_code(y, r):                                   # y [H,T,d] in coordinates where all channels want the same step; r [H,d] = 2^(b-1)
    r = r[:, None]; live = r >= 1; top = (y.abs() / r.clamp(min=1) * live).amax(-1, keepdim=True); best = e0 = None
    for c in torch.linspace(.15, 1, 18):
        s = top * c; z = (torch.clamp(torch.floor(y / s), -r, r - 1) + .5) * s * live; e = (z - y).pow(2).sum(-1, keepdim=True)
        best, e0 = (z, e) if best is None else (torch.where(e < e0, z, best), torch.minimum(e, e0))
    return best  # noqa
def bits_for(s, mean, lo, hi=8):                       # greedy whole bits per channel for s*4^-b
    out = []
    for h in s.numpy():
        g = h[:, None] * 4. ** -np.arange(lo, hi)[None] * .75; o = np.argsort(-g.ravel(), kind="stable")[: int((mean - lo) * len(h))]; out.append(lo + np.bincount(o // (hi - lo), minlength=len(h)))
    return torch.tensor(np.array(out))
res = {}; ex.S.code, ex.S.clip = "mid", True; t0 = time.time()
for i in range(NL):
    (mk, mki), _ = maps(i); full = ex.transform("full", f64(i, "k"), f64(i, "q"), 1e-2); full = [x.float() for x in full]
    kc, qc = (ex.shrink(f64(i, n), 1e-2).diagonal(dim1=1, dim2=2) for n in ("k", "q")); w = qc.sqrt().float()
    oh = wo(i).reshape(2048, NQ, D); G = torch.einsum("onc,one->nce", oh, oh); Gh = torch.linalg.cholesky(G + 1e-6 * G.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(D)).transpose(1, 2)
    for doc in ("tune0", "tune1"):
        q, k, v = layer(i, doc); p = probs(q, k); vg = v.repeat_interleave(2, 0) @ Gh.transpose(1, 2); og = p @ vg
        def score(kq): kq = torch.cat([k[:, :1], kq[:, 1:]], 1); r = p * (q @ (kq - k).repeat_interleave(2, 0).transpose(1, 2) / math.sqrt(D)); return float((r @ vg - r.sum(-1, keepdim=True) * og).pow(2).sum())
        for b in (3, 4):
            c = {"diag": ex.quant(k @ mk.transpose(1, 2), b) @ mki.transpose(1, 2), "full": ex.quant(k @ full[0].transpose(1, 2), b) @ full[1].transpose(1, 2)}
            for lo in (0, 1): c[f"channel bits >= {lo}"] = chan_code(k * w[:, None], 2. ** (bits_for(kc * qc, b, lo) - 1).float()) / w[:, None]
            for n, y in c.items(): res.setdefault((b, n), []).append(score(y))
for (b, n), x in res.items():
    x = np.array(x).reshape(NL, 2).sum(1); d = np.array(res[b, "diag"]).reshape(NL, 2).sum(1); r = .5 * np.log2(d / x); print(f"b={b} {n:18} gain over diag, bits: mean over layers {r.mean():+.2f}, median {np.median(r):+.2f}, layers better {(r > 0).sum()}/28")
print(f"{time.time()-t0:.0f}s")
s = np.concatenate([(f64(i, 'k').diagonal(dim1=1, dim2=2) * f64(i, 'q').diagonal(dim1=1, dim2=2)).numpy() for i in range(NL)]); l = np.log2(s)
print("theory: 1/2 log2(AM/GM) %.2f, power mean 1/2 over GM %.2f, lognormal half of the first %.2f, variance formula %.2f" % (*(np.mean(.5 * (np.log2((s ** p).mean(-1)) / p - l.mean(-1))) for p in (1, .5)), np.mean(.25 * (np.log2(s.mean(-1)) - l.mean(-1))), np.mean(np.log(2) / 8 * l.var(-1))))
