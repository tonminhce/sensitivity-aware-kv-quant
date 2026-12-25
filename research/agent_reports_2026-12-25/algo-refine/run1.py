"""All layers, both tune articles: uniform caches and coarse-to-fine variants. Writes run1.json."""
from core import *
import time
SB = 4  # bytes of one FP32 scale
U = [(2,2),(3,3),(4,4),(5,5),(6,6),(8,8),(4,3),(3,4),(4,2),(2,4),(3,2),(2,3)]
TAUS = [2**-e for e in (5,6,7,8,9,10,11,12,13,14)]
res = {}
def add(name, L, o, by, p=None):
    e, n = L.err(o); r = res.setdefault(name, []); r.append([L.id, e, n, by, L.kl(p) if p is not None else None])
def progressive(L, C, b, bv, c, tau, tail, beta=1.0, zero=False):
    """coarse scores -> threshold on the estimated probability -> fine scores and Values for the union of the two Query heads"""
    kf, kc, vc = C["k",b,b], C["k",b,c], C["v",bv,bv]
    sc, sf = C["s",b,c], C["s",b,b]
    if beta: sc = sc + beta * C["g",b,c] / 2; sf = sf + beta * C["g",b,b] / 2 
    p0 = L.soft(sc); sel = (p0 > tau).any(1, keepdim=True).expand_as(p0) & ~L.mask
    if c < b: p = L.soft(torch.where(sel, sf, sc))
    else: p = p0
    n = sel[:,0,ROWS].sum(-1).float(); T = torch.arange(1,513)[ROWS].float()
    if tail == "renorm": p = p * sel; p = p / p.sum(-1, keepdim=True).clamp(min=1e-9); o = p @ vc[:,None]
    elif tail == "drop": o = (p * sel) @ vc[:,None]
    elif tail == "mean":  # running mean of the Values that were not read
        w = p * sel; cum = L.v.cumsum(1)[:,None]; u = sel.float()
        rest = (T.new_tensor(range(1,513))[None,None,:,None] - u.sum(-1, keepdim=True)).clamp(min=1)
        mean = (cum - u @ L.v[:,None]) / rest
        o = w @ vc[:,None] + (p * ~sel).sum(-1, keepdim=True) * mean
    # bytes per KV head and decoded token: coarse plane + scale for all, refinement + Value for the selected
    by = T * (D*c/8 + SB) + n * (D*(b-c)/8 + D*bv/8 + SB) + (512 if tail == "mean" else 0)
    return o, p, float((by / T).mean()), float((n/T).mean()), sel
def main():
    t0 = time.time()
    for l in range(28):
        for a in ("tune0","tune1"):
            L = Layer(l, a); L.id = [l, a]; C = {}
            for b in (2,3,4,5,6,8):
                for side, x in (("k",L.k),("v",L.v)):
                    i, s = encode(x, b)
                    for c in ((b,) if side=="v" or b in (2,3,5,8) else (1,2,3,b)):
                        C[side,b,c] = decode(i, s, b, c, True)
                        if side == "k":
                            C["s",b,c] = L.scores(C[side,b,c])
                            C["g",b,c] = SC**2 * L.qn2 * table(b,c)[1] * s[:,None].transpose(-1,-2)**2
                    if side=="k": C["mid",b] = L.scores(decode(i,s,b,b,False))
                    else: C["vmid",b] = decode(i,s,b,b,False)
            for kb, vb in U:
                by = D*(kb+vb)/8 + 2*SB
                p = L.soft(C["mid",kb]); add(f"u{kb},{vb}", L, p @ C["vmid",vb][:,None], by, p)
                if kb == vb:
                    p = L.soft(C["s",kb,kb]); add(f"cen{kb},{vb}", L, p @ C["v",vb,vb][:,None], by, p)
                    for beta in (-1,1):
                        p = L.soft(C["s",kb,kb] + beta*C["g",kb,kb]/2); add(f"cen{kb},{vb}b{beta:+d}", L, p @ C["v",vb,vb][:,None], by, p)
            for b, bv, c in ((4,4,4),(4,4,3),(4,4,2),(4,4,1),(6,6,2),(6,6,3)):
                for tau in TAUS:
                    for tail in (("mean","drop","renorm") if (b,c)==(4,2) else ("mean",)):
                        for beta in ((0.,1.,-1.) if (b,c)==(4,2) and tail=="mean" else (1.,)):
                            o,p,by,f,_ = progressive(L,C,b,bv,c,tau,tail,beta); add(f"r{b},{bv},{c} {tail} b{beta:+.0f} t{round(-math.log2(tau))}", L, o, by, p)
                            res[f"r{b},{bv},{c} {tail} b{beta:+.0f} t{round(-math.log2(tau))}"][-1].append(f)
        print(l, round(time.time()-t0), flush=True)
        (HERE/"run1.json").write_text(json.dumps(res))
if __name__ == "__main__": main()
