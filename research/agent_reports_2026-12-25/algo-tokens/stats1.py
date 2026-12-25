from tok import *
import sys
def amgm(w, dim=None):
    w = w.clamp(min=1e-30)
    if dim is None: w = w.flatten(); dim = 0
    return 0.5 * (torch.log2(w.mean(dim)) - torch.log2(w).mean(dim))
# D(b) of mid+clip on Gaussian vectors, relative MSE
ex.S.code, ex.S.clip = "mid", True
z = torch.randn(20000, D, generator=torch.Generator().manual_seed(0)); Db = {b: float((ex.quant(z, b) - z).pow(2).sum(-1).div(z.pow(2).sum(-1)).mean()) for b in range(1, 9)}
print("D(b)", {b: round(v, 6) for b, v in Db.items()})
rows, save = [], {}
for doc in ("tune0", "tune1"):
    for i in range(NL):
        q, k, v = layer(i, doc); (mk, mki), (mv, mvi) = maps(i); T = k.shape[1]; o = wo(i)
        p = probs(q, k); out = p @ v.repeat_interleave(2, 0)              # [16,T,128]
        full = out.transpose(0, 1).reshape(T, 2048) @ o.T; N = full.pow(2).sum(-1)   # [T]
        oh = o.reshape(2048, NQ, D); G = torch.einsum("onc,one->nce", oh, oh)     # [16,128,128]
        vv = v.repeat_interleave(2, 0)
        vG = vv @ G; a = (vG * vv).sum(-1); c = ((out @ G) * out).sum(-1); x = out @ vG.transpose(1, 2)  # x[i,j]
        dist = (a[:, None, :] - 2 * x + c[:, :, None]).clamp(min=0)       # |Wo(v_j - o_i)|^2, [16,T,T]
        qn = (q @ mki.repeat_interleave(2, 0)).pow(2).sum(-1) / D          # |M^-T q|^2/d : q @ M^-1
        kn, vn = (k @ mk.transpose(1, 2)).pow(2).sum(-1), (v @ mv.transpose(1, 2)).pow(2).sum(-1)   # [8,T]
        gk = p.pow(2) * qn[:, :, None] * dist / D / N[None, :, None]       # per query i, token j
        GV = torch.stack([torch.trace(mvi[h // 2].T.T.transpose(0, 1) @ G[h] @ mvi[h // 2]) for h in range(NQ)]) / D
        gv = p.pow(2) * GV[:, None, None] / N[None, :, None]
        wk = gk.reshape(H, 2, T, T).sum(1) * kn[:, None, :]; wv = gv.reshape(H, 2, T, T).sum(1) * vn[:, None, :]
        w = torch.stack([wk, wv])                                         # [2,8,T(query),T(token)]
        save[doc, i] = dict(k=kn, v=vn, N=N, a1=p.sum(1), tot=w.sum(2), blocks=torch.stack([w[:, :, t:t + 64].sum(2) for t in range(0, T, 64)], 2).half() if False else torch.stack([w[:, :, t:t + 64].sum(2) for t in range(0, T, 64)], 2))
        rows.append((doc, i))
        print(doc, i, "relerr@4b K %.2e V %.2e" % tuple(float(w[s].sum((0, 2)).mean() * Db[4]) for s in (0, 1)), "first-token share K %.2f V %.2f" % tuple(float(w[s, :, 1:, 0].sum() / w[s, :, 1:].sum()) for s in (0, 1)), flush=True)
torch.save(dict(Db=Db, save=save), "stats1.pt")
