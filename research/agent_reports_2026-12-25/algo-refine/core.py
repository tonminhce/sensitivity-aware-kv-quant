"""Offline test of coarse-to-fine reads of a diag-conditioned KV cache on real tensors (Qwen3-1.7B, development articles)."""
import sys, json, math, numpy as np, torch
from pathlib import Path
torch.set_num_threads(1); torch.set_grad_enabled(False)
HERE = Path(__file__).parent; R = HERE.parent / "realdata"
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent))
import explore_v8 as ex  # quantizer and maps of the harness

D, SC, ROWS = 128, 128 ** -0.5, slice(64, 512)
CLIPS = torch.tensor(ex.CLIPS)
MOM = np.load(R / "moments.npz")

def load(layer, art):
    f = lambda n: torch.from_numpy(np.load(R / f"{art}_L{layer:02d}_{n}.npy").astype(np.float32))
    return f("q"), f("k"), f("v")

def maps(layer, kind="diag", eps=1e-2):
    wo = torch.from_numpy(np.load(R / f"L{layer:02d}_wo.npy").astype(np.float32))
    o = wo.double().reshape(2048, 8, 2, D); gram = torch.einsum("ohgc,ohge->hce", o, o)
    m = lambda n: torch.from_numpy(MOM[f"L{layer:02d}_{n}"]).double()
    mk = ex.transform(kind, m("k"), m("q"), eps); mv = ex.transform(kind, m("v"), gram, eps)
    return wo, tuple(x.float() for x in mk), tuple(x.float() for x in mv)

def encode(x, b):
    """mid+clip of the harness: codes 0..2^b-1 and the step per vector."""
    n = 2 ** (b - 1); top = x.abs().amax(-1, keepdim=True).clamp(min=1e-12); best = None
    for c in ex.CLIPS:
        s = top * c / n; i = torch.clamp(torch.floor(x / s), -n, n - 1)
        e = ((i + .5) * s - x).pow(2).sum(-1, keepdim=True)
        if best is None: best = [i, s, e]
        else:
            w = e < best[2]; best = [torch.where(w, i, best[0]), torch.where(w, s, best[1]), torch.minimum(e, best[2])]
    return best[0] + n, best[1]

_T = {}
def table(b, c):
    """Mean and variance inside each coarse cell in units of the step, from Gaussian vectors (no real data)."""
    if (b, c) not in _T:
        x = torch.randn(20000, D, generator=torch.Generator().manual_seed(1)); i, s = encode(x, b)
        j = (i.long() >> (b - c)).flatten(); u = (x / s).flatten(); k = 2 ** c
        n = torch.zeros(k).index_add_(0, j, torch.ones_like(u)); m = torch.zeros(k).index_add_(0, j, u) / n
        m = (m - m.flip(0)) / 2
        _T[b, c] = m, float((u - m[j]).pow(2).mean())
    return _T[b, c]

def decode(i, s, b, c, centroid=True):
    if c == b and not centroid: return (i + .5 - 2 ** (b - 1)) * s
    if not centroid:
        g = 2 ** (b - c); return ((i.long() >> (b - c)) * g + g / 2 - 2 ** (b - 1)) * s
    return table(b, c)[0][i.long() >> (b - c)] * s

class Layer:
    def __init__(self, layer, art, kind="diag"):
        q, k, v = load(layer, art); self.wo, mk, mv = maps(layer, kind)
        self.q = q.reshape(8, 2, 512, D) @ mk[1][:, None]            # M^-T q
        self.k = k @ mk[0].transpose(-1, -2); self.v = v @ mv[0].transpose(-1, -2)
        self.winv = mv[1]; self.mask = torch.ones(512, 512, dtype=torch.bool).triu(1)
        self.s = self.scores(self.k); self.p = self.soft(self.s)
        self.ref = self.out(self.p @ self.v[:, None]); self.norm = self.ref[ROWS].pow(2).sum(-1)
        self.qn2 = self.q.pow(2).sum(-1, keepdim=True)               # [8,2,T,1]
    def scores(self, k): return (self.q @ k[:, None].transpose(-1, -2)) * SC
    def soft(self, s): return torch.softmax(s.masked_fill(self.mask, -torch.inf), -1)
    def out(self, o):                                                # o [8,2,T,D] in the mapped space
        return (o @ self.winv.transpose(-1, -2)[:, None]).permute(2, 0, 1, 3).reshape(512, 2048) @ self.wo.T
    def err(self, o):                                                # squared error and squared norm summed over the scored rows
        return float((self.out(o) - self.ref)[ROWS].pow(2).sum()), float(self.norm.sum())
    def kl(self, p):
        r = self.p; return float((r * (r.clamp(min=1e-20).log() - p.clamp(min=1e-20).log())).sum(-1)[:, :, ROWS].mean())
