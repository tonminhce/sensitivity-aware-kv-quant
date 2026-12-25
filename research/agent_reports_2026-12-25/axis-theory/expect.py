"""As damage.py, but the EXPECTED damage over the direction of the error (isotropic in the mapped coordinates): no chi-square noise per token.
Key: p^2 |M^-T q_i|^2/d |e_j|^2 |W_O(v_j-o_i)|^2 / d_scale; Value: p^2 |e_j|^2/d tr(M^-T G M^-1). Divided by the layer output energy N (fixes the free output scale)."""
import sys, time, numpy as np, torch
sys.path.insert(0, "/private/tmp/claude-501/s/395372284326/scratchpad/swarm/algo-tokens")
from tok import *
QS = {"paper": ("none", False), "mid": ("none", True), "rot": ("rot", True), "diag": ("diag", True)}
def code(x, b, mid): ex.S.code, ex.S.clip = ("mid", True) if mid else ("max", False); return ex.quant(x, b)
T = 512; ed = np.zeros((4, 2, NL, 2, H, 8, T), np.float32); fac = np.zeros((2, NL, 2, H, 3)); t0 = time.time()
blk = lambda x: x.reshape(*x.shape[:-2], 8, 64, x.shape[-1]).sum(-2); kv = lambda x: x.reshape(H, 2, *x.shape[1:]).sum(1)
for i in range(NL):
    M = {k: maps(i, k) for k in ("rot", "diag")}; I = torch.eye(D).expand(H, D, D); M["none"] = [(I, I), (I, I)]
    o_ = wo(i); oh = o_.reshape(2048, NQ, D); G = torch.einsum("onc,one->nce", oh, oh); Gh = torch.linalg.cholesky(G + 1e-6 * G.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(D)).transpose(1, 2)
    for di, doc in enumerate(("tune0", "tune1")):
        q, k, v = layer(i, doc); p = probs(q, k); vv = v.repeat_interleave(2, 0); out = p @ vv
        N = float((out.transpose(0, 1).reshape(T, -1) @ o_.T).pow(2).sum(-1).mean())
        vg, og = vv @ Gh.transpose(1, 2), out @ Gh.transpose(1, 2)
        dist = ((vg ** 2).sum(-1)[:, None] - 2 * og @ vg.transpose(1, 2) + (og ** 2).sum(-1)[:, :, None]).clamp_(min=0); p.pow_(2); A = kv(p).sum((1, 2)); pd = p * dist / N
        for qi, (name, (kind, mid)) in enumerate(QS.items()):
            (mk, mki), (mv, mvi) = M[kind]; ku, vu = k @ mk.transpose(1, 2), v @ mv.transpose(1, 2)
            ek, ev = (code(ku, 4, mid) - ku).pow(2).sum(-1) / D, (code(vu, 4, mid) - vu).pow(2).sum(-1) / D     # [8,T] error energy per mapped channel
            qn = (q @ mki.repeat_interleave(2, 0)).pow(2).sum(-1) / D                                          # |M^-T q|^2 / d
            tv = torch.stack([(Gh[n] @ mvi[n // 2]).pow(2).sum() for n in range(NQ)])
            wk = blk(kv(pd * qn[:, :, None])) * ek[:, None]; wv = blk(kv(p * tv[:, None, None])) * ev[:, None] / N
            ed[qi, di, i, 0], ed[qi, di, i, 1] = wk.numpy(), wv.numpy()
            if name == "diag":                                       # factors whose product is the damage of the head
                Bk, Bd = kv(pd).sum((1, 2)), wk.sum((1, 2)); fac[di, i, 0] = torch.stack([A, Bk / A, Bd / Bk], -1).numpy()
                Bv = wv.sum((1, 2)); fac[di, i, 1] = torch.stack([A, Bv / A, torch.ones(H)], -1).numpy()
    del M, G, Gh
print(f"{time.time()-t0:.0f}s"); np.savez("expect.npz", ed=ed, fac=fac, names=list(QS))
import resource; print("peak MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
