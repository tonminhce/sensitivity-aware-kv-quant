from tok import *
ex.S.code, ex.S.clip = "mid", True
def rel(y, x): return float(((y - x).pow(2).sum(-1) / x.pow(2).sum(-1)).mean())
def plane(x, c, bmax=8):
    """one scale top*c, mid-rise code of bmax bits; returns {b: codes with low bits dropped}, unit scale"""
    top = x.abs().amax(-1, keepdim=True) * c; n = 2 ** (bmax - 1)
    i = torch.clamp(torch.floor(x / top * n), -n, n - 1)
    return top, {b: torch.floor(i / 2 ** (bmax - b)) for b in range(1, bmax + 1)}
acc = {}
def add(k, v): acc.setdefault(k, []).append(v)
xs = []
for i in range(0, NL, 3):
    q, k, v = layer(i, "tune0"); (mk, _), (mv, _) = maps(i)
    xs += [(k @ mk.transpose(1, 2)).reshape(-1, D), (v @ mv.transpose(1, 2)).reshape(-1, D)]
X = torch.cat(xs)
# centroids per level for bit-plane decoding: fitted on half of the vectors, tested on the other half
A, Bt = X[::2], X[1::2]
for c in (1.0, 0.9, 0.8, 0.7, 0.6):
    top, codes = plane(A, c); topB, codesB = plane(Bt, c)
    for b in range(1, 9):
        n = 2 ** (b - 1); idx = (codes[b] + n).long()
        cen = torch.zeros(2 * n).index_add_(0, idx.flatten(), (A / top).flatten()) / torch.zeros(2 * n).index_add_(0, idx.flatten(), torch.ones(idx.numel())).clamp(min=1)
        cen = (cen - cen.flip(0)) / 2     # odd symmetry: 2^(b-1) constants
        y = cen[(codesB[b] + n).long()] * topB; mid = (codesB[b] + 0.5) / n * topB
        add(f"plane c={c} centroid", rel(y, Bt)); add(f"plane c={c} midpoint", rel(mid, Bt))
        if b in (2,) and c in (0.9, 0.8): print("2-bit constants c", c, cen[2:].tolist())
for b in range(1, 9): add("direct mid+clip", rel(ex.quant(Bt, b), Bt))
y = Bt
chain = {}
for b in range(8, 0, -1): y = ex.quant(y, b); chain[b] = rel(y, Bt)
for b in range(1, 9): add("requantize 8>7>..>1", chain[b])
for b in range(1, 9): add("requantize 8>b", rel(ex.quant(ex.quant(Bt, 8), b), Bt))
for b in range(1, 9): add("requantize 4>b", rel(ex.quant(ex.quant(Bt, 4), b), Bt))
print(f"{'relative MSE at bits':32}", *(f"{b:>9}" for b in range(1, 9)))
for k, v in acc.items(): print(f"{k:32}", *(f"{x:9.2e}" for x in v))
