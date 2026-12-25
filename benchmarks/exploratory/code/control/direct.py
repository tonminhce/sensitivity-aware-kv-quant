"Weighted Key error of the control arms, synthetic and real tensors (bigdata, before RoPE, mean kept). CPU."
import json, sys, numpy as np, torch
import control_arm as c
pa, P, A, ex = c.pa, c.P, c.A, c.ex
torch.set_num_threads(2)
def run(C, H, x, Ht, label):
    d = C.shape[-1]; f = lambda z: tuple(a.float() for a in z)
    diag = lambda: (lambda s: (torch.diag_embed(s) , torch.diag_embed(1 / s)))((torch.diagonal(H, dim1=-2, dim2=-1) / torch.diagonal(C, dim1=-2, dim2=-1)) ** 0.25)
    had = ex.hadamard(d).double(); t, inv = diag(); t, inv = had @ t, inv @ had.T / (had @ had.T)[0, 0]
    wb = pa.wush(C, H); wt, wi, ww = pa.white(C, H, 0.05)
    P.maps.update(tdiag=({0: f((t, inv))}, {}), wush1=({0: f(wb)}, {}), white1=({0: f((wt, wi))}, {}), white_k=({0: f((wt, wi))}, {}), bits=({0: f(c.basis(C, H))}, {}))
    P.root.clear(); c.PLAN.clear()
    for k, i in (("tdiag", inv), ("wush1", wb[1])):
        w = ex.shrink(i.transpose(-1, -2) @ H @ i, 1e-2); A.weight.setdefault(k, {})[0] = (w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]).float()
    A.weight.setdefault("white_k", {})[0] = ww.float()
    out = {}
    for bits in (2, 3):
        e = {n: float(torch.einsum("...hni,hij,...hnj->", (z := (pa.ours(n, x, bits, 0, 0) - x).double()), Ht, z)) for n in ("tcqw", "r_tdiag", "r_wush", "r_white", "r_bits", "q_bits", "tcq", "p_wush", "p_white", "q_wush", "white_k")}
        out[bits] = {n: round(v / e["tcqw"], 3) for n, v in e.items()}
        print(label, bits, out[bits], flush=True)
    return out
if __name__ == "__main__":
    torch.manual_seed(0); d = 128; q = lambda: torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))[0]
    a, b = q(), q(); sp = torch.logspace(0, -2, d, dtype=torch.float64)
    C, H = ((m * sp) @ m.T for m in (a, b)); x = (torch.randn(1500, d, dtype=torch.float64) @ torch.linalg.cholesky(C).T).float()[None, None]
    run(C[None], H[None], x, H[None], "synthetic")
