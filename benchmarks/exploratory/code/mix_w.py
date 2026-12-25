"""Offline: true score error e' W_test e of shaped Keys against plain rounding, when W is mixed with the identity. Qwen3-1.7B, test tune1."""
import sys, numpy as np, torch
S = "/private/tmp/claude-501/s/395372284326/scratchpad/"
sys.path.insert(0, S + "stack2")
import explore_stack as es
al, ex = es.al, es.ex
torch.set_num_threads(3)
R = S + "swarm/realdata/"
w, d, h = np.load(S + "swarm/algo-online/weight_cov.npz"), 128, 64
f = 1e6 ** (-torch.arange(h, dtype=torch.float64) / h)
ang = torch.arange(512, dtype=torch.float64)[:, None] * f
cos, sin = ang.cos(), ang.sin()
load = lambda a, l, x: torch.from_numpy(np.load(R + f"{a}_L{l:02d}_{x}.npy").astype(np.float64))
mom = lambda x: x.transpose(-1, -2) @ x / x.shape[-2]
unit = lambda c: c / c.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
ex.S.code, ex.S.clip = "mid", True
u, mixes = ex.hadamard(d), (0.01, 0.1, 0.3, 1.0)
out = {}
for l in range(1, 28, 3):
    k, q = load("tune1", l, "k"), load("tune1", l, "q").reshape(8, -1, d)
    test = mom(q)
    src = {}
    fit_q, fit_k = es.rotate(load("tune0", l, "q"), cos, -sin).reshape(8, -1, d), es.rotate(load("tune0", l, "k"), cos, -sin)
    src["text"] = es.average(mom(fit_q), cos, sin), es.average(mom(fit_k), cos, sin)
    g = [torch.from_numpy(w[f"L{l:02d}_{n}norm"].astype(np.float64)) for n in "qk"]
    src["weights"] = tuple(es.average(unit(torch.from_numpy(w[f"L{l:02d}_{n}"].astype(np.float64)) * a[:, None] * a), cos, sin) for n, a in zip("qk", g))
    for name, (cq, ck) in src.items():
        m, inv = ex.transform("diag", ck, cq, 1e-2)
        x = (k @ m.transpose(-1, -2)).float()[None]
        true = inv.transpose(-1, -2) @ test @ inv
        cost = lambda y: float(torch.einsum("htc,hce,hte->", (y - x)[0].double(), true, (y - x)[0].double()))
        base = {b: cost(ex.quant(x, b)) for b in (2, 3, 4)}
        W = unit(inv.transpose(-1, -2) @ cq @ inv)
        for a in mixes:
            ww = ((1 - a) * W + a * torch.eye(d)).float()
            for b in (2, 3, 4):
                out.setdefault((name, a, b), []).append(cost(al.shaped(x, b, ww, al.FLIPS)) / base[b])
for name in ("text", "weights"):
    for a in mixes:
        print(f"{name:8} identity share {a:4}", *(f"{b}b {np.exp(np.mean(np.log(out[name, a, b]))):.2f} (worst {max(out[name, a, b]):.2f})" for b in (2, 3, 4)))
