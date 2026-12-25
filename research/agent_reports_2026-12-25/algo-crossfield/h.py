"""Offline score on real tensors: causal attention output error per layer, equal bytes, against diag + mid + clip."""
import math, os, sys, time
import numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/realdata")
import explore_v8 as X
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/realdata/"
MOM = np.load(D + "moments.npz")
CL = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4)

def load(doc, l):
    return [torch.from_numpy(np.load(f"{D}{doc}_L{l:02d}_{n}.npy", mmap_mode="r").astype(np.float32)) for n in "qkv"]

def wo(l):
    return torch.from_numpy(np.load(f"{D}L{l:02d}_wo.npy", mmap_mode="r").astype(np.float32))

def cov(l):
    return [torch.from_numpy(np.array(MOM[f"L{l:02d}_{n}"])).double() for n in "qkv"]

def vweight(w):
    o = w.double().reshape(2048, 8, 2, 128)
    return torch.einsum("ohgc,ohge->hce", o, o)

def attn(q, k, v):
    """q [16,T,d], k and v [8,T,d]; k may be a tuple (q', k') with its own query"""
    if isinstance(k, tuple): q, k = k
    s = q @ k.repeat_interleave(2, 0).transpose(1, 2) / math.sqrt(128)
    T = s.shape[-1]
    s.masked_fill_(torch.ones(T, T, dtype=torch.bool).triu(1), -math.inf)
    p = s.softmax(-1)
    return p, p @ v.repeat_interleave(2, 0)

def out(o, w):
    return o.transpose(0, 1).reshape(o.shape[1], 2048) @ w.T

def err(o, ref, w):
    return float(((out(o - ref, w)) ** 2).sum() / (out(ref, w) ** 2).sum())

def quant(x, b, code="mid", clip=True):
    X.S.code, X.S.clip = code, clip
    return X.quant(x, b)

def kl(p, r):
    return float((p * ((p + 1e-12).log() - (r + 1e-12).log())).sum(-1).mean())

def run(methods, docs=("tune0", "tune1"), layers=range(28), bits=(3,), sides=("K", "V", "KV"), show=True):
    """methods: name -> f(ctx, side, bits) returning K-hat (or (q',k')) or V-hat. First method is the reference."""
    res = {}
    for l in layers:
        w = wo(l); sq, sk, sv = cov(l); ww = vweight(w)
        for doc in docs:
            q, k, v = load(doc, l)
            p, ref = attn(q, k, v)
            c = dict(l=l, doc=doc, q=q, k=k, v=v, p=p, sq=sq, sk=sk, sv=sv, ww=ww, w=w)
            for b in bits:
                for n, f in methods.items():
                    kh = f(c, "K", b) if "K" in "".join(sides) else None
                    vh = f(c, "V", b) if "V" in "".join(sides) else None
                    for s in sides:
                        pp, o = attn(q, kh if "K" in s else k, vh if "V" in s else v)
                        res.setdefault((b, s, n), []).append(err(o, ref, w))
    if show: table(res, list(methods), bits, sides)
    return res

def table(res, names, bits, sides):
    for b in bits:
        for s in sides:
            r0 = np.array(res[b, s, names[0]])
            print(f"-- {b} bits, {s}: reference {names[0]} rel. error geo-mean {np.exp(np.log(r0).mean()):.5f}")
            for n in names[1:]:
                g = 10 * np.log10(r0 / np.array(res[b, s, n]))
                print(f"   {n:26} gain dB mean {g.mean():+6.2f}  median {np.median(g):+6.2f}  worst {g.min():+6.2f}  best {g.max():+6.2f}  better {int((g>0).sum())}/{len(g)}", flush=True)

def maps(c, side, kind):
    key = ("map", side, kind)
    if key not in c:
        cv, wt = (c["sk"], c["sq"]) if side == "K" else (c["sv"], c["ww"])
        c[key] = tuple(x.float() for x in X.transform(kind, cv, wt, 1e-2))
    return c[key]

def lin(kind, fq=quant):
    def f(c, side, b):
        m, inv = maps(c, side, kind)
        x = c["k"] if side == "K" else c["v"]
        return fq(x @ m.transpose(-1, -2), b) @ inv.transpose(-1, -2)
    return f
