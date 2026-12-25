"""Offline test bench: attention output error of one layer when K, V or both are quantized."""
import sys, os, json, math, numpy as np, torch
sys.dont_write_bytecode = True
torch.set_num_threads(1); torch.set_grad_enabled(False)
ROOT = "/private/tmp/claude-501/s/395372284326/scratchpad/"
sys.path.insert(0, ROOT)
import explore_v8 as ex
ex.S.code, ex.S.clip = "mid", True
D = ROOT + "swarm/realdata/"
MOM = np.load(D + "moments.npz")
NL, SKIP = 28, 16
def ten(name): return torch.from_numpy(np.load(D + name, mmap_mode="r").astype(np.float32))
def wo_blocks(l):  # [2048 out, 8, 2, 128]
    return ten(f"L{l:02d}_wo.npy").reshape(2048, 8, 2, 128)
def moments(l):
    q, k, v = (torch.from_numpy(MOM[f"L{l:02d}_{s}"]).double() for s in "qkv")
    o = wo_blocks(l).double()
    return q, k, v, torch.einsum("ohgc,ohge->hce", o, o)
class Layer:
    def __init__(s, doc, l):
        s.q, s.k, s.v = (ten(f"{doc}_L{l:02d}_{n}.npy") for n in "qkv")
        s.w = ten(f"L{l:02d}_wo.npy"); T = s.k.shape[1]; s.T = T
        s.mask = torch.triu(torch.full((T, T), float("-inf")), 1)
        s.p = s.attn(s.k); s.out = s.mix(s.p, s.v); s.nrm = s.out[SKIP:].pow(2).sum(-1)
        s.logp = s.p.clamp_min(1e-30).log()
    def attn(s, k): return torch.softmax(s.q @ k.repeat_interleave(2, 0).transpose(1, 2) / math.sqrt(128) + s.mask, -1)
    def mix(s, p, v): return (p @ v.repeat_interleave(2, 0)).transpose(0, 1).reshape(s.T, -1) @ s.w.T
    def err(s, k=None, v=None):
        """(output squared error / output energy, mean KL of the attention weights)"""
        p = s.p if k is None else s.attn(k)
        o = s.mix(p, s.v if v is None else v)
        e = float((o - s.out)[SKIP:].pow(2).sum() / s.nrm.sum())
        kl = 0.0 if k is None else float((s.p * (s.logp - p.clamp_min(1e-30).log()))[:, SKIP:].sum(-1).mean())
        return e, kl
def apply(x, bits, m, inv, mu=None):  # x [H,T,d]; m [H,d,d]; mu [H,1,d]
    y = x if mu is None else x - mu
    y = ex.quant(y @ m.transpose(-1, -2), bits) @ inv.transpose(-1, -2)
    return y if mu is None else y + mu
def f32(p): return tuple(x.float() for x in p)
