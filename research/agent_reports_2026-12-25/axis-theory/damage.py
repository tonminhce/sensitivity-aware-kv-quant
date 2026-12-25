"""Real tensors of Qwen3-1.7B: first-order damage per (doc, layer, side, KV head, query block, token) from the ACTUAL error of each quantizer.
Key:   sum_i sum_rep p_ij^2 (q_i.e_j)^2 |W_O(v_j - o_i)|^2,  Value: sum_i sum_rep p_ij^2 |W_O e_j|^2.  W_O metric = gradient taken isotropic at the layer output."""
import sys, time, numpy as np, torch
sys.path.insert(0, "/private/tmp/claude-501/s/395372284326/scratchpad/swarm/algo-tokens")
from tok import *
QS = {"paper": ("none", False), "mid": ("none", True), "rot": ("rot", True), "diag": ("diag", True)}
def code(x, b, mid): ex.S.code, ex.S.clip = ("mid", True) if mid else ("max", False); return ex.quant(x, b)
T = 512; DOCS = ("tune0", "tune1"); names = list(QS); half = {}
dam = np.zeros((4, 2, NL, 2, H, 8, T), np.float32); tot = {b: np.zeros((4, 2, NL, 2, H)) for b in (3, 4, 8)}
coh = {}                                   # (quantizer, bits, corrected?) -> [doc, layer, side, group(first, old, recent), block, (coherent, incoherent)]
part = np.zeros((2, NL, NQ, 8, 3, 2)); fac = np.zeros((2, NL, H, 6)); t0 = time.time()
age = (torch.arange(T)[:, None] // 64) - (torch.arange(T)[None] // 64); low = torch.ones(T, T).tril().bool()
first = low & (torch.arange(T)[None] == 0); recent = low & (age == 0) & ~first; old = low & (age > 0) & ~first; masks = (first, old, recent)
blk = lambda x: x.reshape(*x.shape[:-2], 8, 64, x.shape[-1]).sum(-2)             # sum over the queries of a block
for i in range(NL):
    M = {k: maps(i, k) for k in ("rot", "diag")}; I = torch.eye(D).expand(H, D, D); M["none"] = [(I, I), (I, I)]
    oh = wo(i).reshape(2048, NQ, D); G = torch.einsum("onc,one->nce", oh, oh); Gh = torch.linalg.cholesky(G + 1e-6 * G.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(D)).transpose(1, 2)
    for di, doc in enumerate(DOCS):
        q, k, v = layer(i, doc); p = probs(q, k); vv = v.repeat_interleave(2, 0); out = p @ vv
        vg, og = vv @ Gh.transpose(1, 2), out @ Gh.transpose(1, 2)                # |x Gh^T|^2 = x G x
        dist = ((vg ** 2).sum(-1)[:, None] - 2 * og @ vg.transpose(1, 2) + (og ** 2).sum(-1)[:, :, None]).clamp(min=0); p2 = p ** 2
        for g, m in enumerate(masks):
            part[di, i, :, :, g, 0] = blk(p2 * m).sum(-1) / 64; part[di, i, :, :, g, 1] = blk(p * m).sum(-1) / 64
        # factors per KV head: participation, p2-weighted distance, per-token Key and Value energy spread after the diag map
        A = p2.sum((1, 2)).reshape(H, 2).sum(1); Bd = (p2 * dist).sum((1, 2)).reshape(H, 2).sum(1); fac[di, i, :, 0] = A; fac[di, i, :, 1] = Bd / A
        for qi, (name, (kind, mid)) in enumerate(QS.items()):
            (mk, mki), (mv, mvi) = M[kind]
            for b in (3, 4, 8):
                ek = code(k @ mk.transpose(1, 2), b, mid) @ mki.transpose(1, 2) - k; ev = code(v @ mv.transpose(1, 2), b, mid) @ mvi.transpose(1, 2) - v
                variants = [(False, ek)]
                if name == "diag" and b < 8:
                    y = k + ek; variants.append((True, y * ((k @ mk.transpose(1, 2)).pow(2).sum(-1, keepdim=True) / ((k @ mk.transpose(1, 2)) * (y @ mk.transpose(1, 2))).sum(-1, keepdim=True)) - k))
                for corr, e in variants:
                    qe = q @ e.repeat_interleave(2, 0).transpose(1, 2) / math.sqrt(D); w = p2 * qe ** 2 * dist
                    if not corr:
                        wv = p2 * ((ev.repeat_interleave(2, 0) @ Gh.transpose(1, 2)) ** 2).sum(-1)[:, None]
                        W = torch.stack([blk(x.reshape(H, 2, T, T).sum(1)) for x in (w, wv)])
                        tot[b][qi, di, i] = W.sum((2, 3)).numpy()
                        if b == 4: dam[qi, di, i] = W.numpy()
                    if name in ("rot", "diag") and b < 8:
                        c = coh.setdefault(f"{name}_{b}_{int(corr)}", np.zeros((2, NL, 2, 3, 8, 2)))
                        for g, m in enumerate(masks):
                            r = p * qe * m; do = r @ vg - r.sum(-1, keepdim=True) * og
                            c[di, i, 0, g, :, 0] = (do ** 2).sum(-1).sum(0).reshape(8, 64).sum(1); c[di, i, 0, g, :, 1] = (w * m).sum(-1).sum(0).reshape(8, 64).sum(1)
                            if not corr:
                                do = (p * m) @ (ev.repeat_interleave(2, 0) @ Gh.transpose(1, 2))
                                c[di, i, 1, g, :, 0] = (do ** 2).sum(-1).sum(0).reshape(8, 64).sum(1); c[di, i, 1, g, :, 1] = (wv * m).sum(-1).sum(0).reshape(8, 64).sum(1)
    print(i, f"{time.time()-t0:.0f}s", flush=True)
np.savez("damage.npz", dam=dam, names=names, part=part, fac=fac, **{f"tot{b}": t for b, t in tot.items()}, **{"coh_" + k: v for k, v in coh.items()})
