"""Offline scoring of conditioning maps on real tensors (Qwen3-1.7B). One thread, one layer in memory."""
import math, sys, torch, numpy as np
from pathlib import Path
torch.set_num_threads(1); torch.set_grad_enabled(False)
SW = Path("/private/tmp/claude-501/s/395372284326/scratchpad"); R = SW / "swarm/realdata"
sys.path.insert(0, str(SW))
import explore_v8 as ex
ex.S.code, ex.S.clip = "mid", True
L, H, G, d = 28, 8, 2, 128
HAD = ex.hadamard(d).float()
THETA = 1e6 ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
ROWS = torch.arange(256, 512, 2)
MOM = np.load(R / "moments.npz")

def load(a, l, n): return torch.from_numpy(np.load(R / f"{a}_L{l:02d}_{n}.npy", mmap_mode="r").astype(np.float32))
def wo(l): return torch.from_numpy(np.load(R / f"L{l:02d}_wo.npy", mmap_mode="r").astype(np.float32))
def wo_diag(w): return w.reshape(-1, H, G, d).pow(2).sum((0, 2)).double()
def var(x):  # [heads, T, d] -> [KV heads, d] uncentred second moments
    return x.double().pow(2).mean(1).reshape(H, -1, d).mean(1)
def calib(l): return [torch.from_numpy(MOM[f"L{l:02d}_{n}"]).double().diagonal(dim1=-2, dim2=-1) for n in "qkv"]
def pair(v):  # equal scale for the two channels of a rotary pair
    a = (v[..., : d // 2] + v[..., d // 2 :]) / 2
    return torch.cat([a, a], -1)
def half(cov, weight, eps=1e-2):
    f = lambda x: x + eps * x.mean(-1, keepdim=True)
    return (f(weight) / f(cov)).pow(0.25).float()
def excess(cov, weight, h):  # expected squared score error of map h relative to the best diagonal map
    p = h.double().pow(2)
    return (cov * p).sum(-1) * (weight / p).sum(-1) / (cov * weight).sqrt().sum(-1).pow(2)
def coded(x, bits, h):  # x [H,T,d], h [H,d] or [H,T,d]
    s = h[:, None] if h.ndim == 2 else h
    return ex.quant((x * s) @ HAD.T, bits) @ HAD / s

class Ref:
    def __init__(s, a, l, w, rows=ROWS):
        s.q, s.k, s.v = (load(a, l, n) for n in "qkv"); s.w, s.rows = w, rows
        s.mask = torch.where(torch.arange(s.k.shape[1])[None] <= rows[:, None], 0.0, -math.inf)
        s.lp = s.logp(s.k); s.o = s.out(s.lp, s.v); s.n = s.o.pow(2).sum()
    def logp(s, k): return torch.log_softmax(s.q[:, s.rows] @ k.repeat_interleave(G, 0).transpose(1, 2) / math.sqrt(d) + s.mask, -1)
    def out(s, lp, v): return (lp.exp() @ v.repeat_interleave(G, 0)).transpose(0, 1).flatten(1) @ s.w.T
    def score(s, k, v):
        """KL of the attention weights, output NSR with only K, only V, both coded."""
        lp = s.logp(k)
        kl = (s.lp.exp() * (s.lp - lp).masked_fill(s.mask == -math.inf, 0)).sum(-1).mean()
        n = lambda o: float((o - s.o).pow(2).sum() / s.n)
        return [float(kl), n(s.out(lp, s.v)), n(s.out(s.lp, v)), n(s.out(lp, v))]

def rotate(x, pos):  # rotary embedding by `pos` (may be negative): [.., T, d]
    a = pos[:, None].double() * THETA; c, s = a.cos().to(x.dtype), a.sin().to(x.dtype); u, v = x[..., :d // 2], x[..., d // 2 :]
    return torch.cat([u * c - v * s, v * c + u * s], -1)
def pairs(x):  # second moments (a, b, c) of the rotary pairs, [KV heads, d/2]
    x = x.double(); u, v = x[..., : d // 2], x[..., d // 2 :]
    return [(m).mean(1).reshape(H, -1, d // 2).mean(1) for m in (u * u, v * v, u * v)]
def turned(m, pos):  # diagonal second moments after rotary embedding, averaged over positions
    a, b, c = m; g = pos[:, None].double() * THETA; C2 = (g.cos() ** 2).mean(0); S2 = 1 - C2; CS = (g.sin() * g.cos()).mean(0)
    return torch.cat([a * C2 + b * S2 - 2 * c * CS, a * S2 + b * C2 + 2 * c * CS], -1)
