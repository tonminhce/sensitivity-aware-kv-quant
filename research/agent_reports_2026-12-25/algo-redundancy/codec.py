"""Closed-loop test on the causal attention output of every layer. All codes are `mid+clip` of the harness, one FP16 scale per vector."""
import sys, importlib.util, time; from common import *
sp = importlib.util.spec_from_file_location('ex', R + 'explore_v8.py'); ex = importlib.util.module_from_spec(sp); sp.loader.exec_module(ex)
ex.S.code, ex.S.clip = 'mid', True
U = ex.hadamard(128).float()
def had(x): return x @ U.T
g = torch.Generator().manual_seed(1); z = torch.randn(4000, 128, generator=g)
NB = {b: float((ex.quant(z, b) - z).pow(2).sum() / z.pow(2).sum()) for b in (1, 2, 3, 4, 5, 6, 8)}

def Qz(x, m, b):
    """quantize in the conditioned space; m [8,128] channel factors"""
    return had2(ex.quant(had(x * m[:, None]), b)) / m[:, None]
def had2(x): return x @ U

class Attn:
    def __init__(s, l, doc):
        s.q = get(doc, l, 'q'); s.k = get(doc, l, 'k'); s.v = get(doc, l, 'v'); s.T = s.q.shape[1]
        s.mask = torch.full((s.T, s.T), -float('inf')).triu(1); s.o = wo(l); s.p, s.ref = s.run(s.k, s.v)
    def run(s, k, v):
        sc = s.q @ k.repeat_interleave(2, 0).transpose(1, 2) / 128 ** .5 + s.mask
        p = sc.softmax(-1); return p, (p @ v.repeat_interleave(2, 0)).transpose(0, 1).flatten(1) @ s.o.T
    def err(s, k, v):
        p, o = s.run(k, v); e = float((o - s.ref).pow(2).sum() / s.ref.pow(2).sum())
        return e, float((s.p * ((s.p + 1e-12).log() - (p + 1e-12).log())).sum(-1).mean())

def lastocc(ids):
    seen, o = {}, []
    for i, t in enumerate(ids.tolist()): o.append(seen.get(t, -1)); seen[t] = i
    return torch.tensor(o)
def clip_gain(r, w): return dscale(r.pow(2).mean(1), w)
