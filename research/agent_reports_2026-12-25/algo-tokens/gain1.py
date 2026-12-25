import torch, math, numpy as np
torch.set_num_threads(1)
Z = torch.load("stats1.pt"); Db, S = Z["Db"], Z["save"]
B = torch.arange(1, 9); DB = torch.tensor([Db[int(b)] for b in B])
def equiv(d):   # uniform bits with mean relative MSE d
    x = np.log2(DB.numpy())[::-1]; return float(np.interp(np.log2(d), x, B.numpy()[::-1]))
def alloc(w, bits, lo=1, hi=8):
    """w [n] damage weights, n equal-size units; returns bits per unit, sum <= bits*n (greedy on marginal gains, optimal: D convex)"""
    n = w.numel(); b = torch.full((n,), lo); left = int(round(bits * n)) - lo * n
    g = (w[:, None] * (DB[lo - 1:hi - 1] - DB[lo:hi])).flatten()
    if left > 0: b += torch.zeros(n, dtype=torch.long).index_add_(0, g.topk(min(left, g.numel())).indices // (hi - lo), torch.ones(min(left, g.numel()), dtype=torch.long))
    return b
def dmg(w, b): return float((w * DB[b - 1]).sum() / w.sum())
def spread(w): w = w.clamp(min=1e-30).flatten(); return float(0.5 * (torch.log2(w.mean()) - torch.log2(w).mean()))
docs, NL = ("tune0", "tune1"), 28
T = 512
# 1. spread statistics
W = torch.stack([torch.stack([S[d, i]["blocks"] for i in range(NL)]) for d in docs]).double()   # [2 docs, 28, 2 sides, 8 heads, 8 blocks, 512 tokens]
tot = W.sum(4)
print("AM/GM spread in bits, static (whole life of the token):")
print("  layers x side      ", np.mean([spread(tot[d].sum((2, 3))) for d in (0, 1)]))
print("  heads in layer/side", np.mean([spread(tot[d, i, s].sum(-1)) for d in (0, 1) for i in range(NL) for s in (0, 1)]))
sp = torch.tensor([[[spread(tot[d, i, s].sum(0)) for s in (0, 1)] for i in range(NL)] for d in (0, 1)])
print("  tokens in layer/side (heads summed): K %.2f V %.2f; range over layers K %.2f-%.2f V %.2f-%.2f" % (*sp.mean((0, 1)), sp[..., 0].min(), sp[..., 0].max(), sp[..., 1].min(), sp[..., 1].max()))
sp = torch.tensor([[[np.mean([spread(tot[d, i, s, h]) for h in range(8)]) for s in (0, 1)] for i in range(NL)] for d in (0, 1)])
print("  tokens in layer/side/head: K %.2f V %.2f" % tuple(sp.mean((0, 1))))
sp = [np.mean([spread(W[d, i, s, h, n, :64 * n]) for d in (0, 1) for i in range(NL) for h in range(8)]) for s in (0, 1) for n in (1, 3, 7)]
print("  per query block, past tokens only (block 1,3,7): K %.2f %.2f %.2f  V %.2f %.2f %.2f" % tuple(sp))
# 2. usable gain with integer bits 1..8, per query block, tags counted
print("\nusable gain in bits per value (bits 1..8, 3-bit tag per 128-value vector = 0.023 counted when used)")
tag = 3 / 128
for bits in (2, 3, 4):
    res = {}
    def add(name, d, b_used): res.setdefault(name, []).append(d)
    for d in (0, 1):
        for n in (1, 3, 5, 7):
            t = 64 * (n + 1); w = W[d, :, :, :, n, :t]     # [28,2,8,t]
            u = w.sum((2, 3)).flatten(); add("layer x side (known table, no tag)", dmg(u, alloc(u, bits)), 0)
            u = w.sum(3).flatten(); add("layer x side x head", dmg(u, alloc(u, bits)), 0)
            x = w.clone(); u = x.sum((2, 3)); add_first = w[..., 0]
            # first token at 8 bits, rest uniform; equal bytes by lowering the rest by (8-bits)/(t-1) bit (fractional, interpolated)
            rest = bits - (8 - bits) / (t - 1); Dr = 2 ** np.interp(rest, B.numpy(), np.log2(DB.numpy()))
            add("first token at 8 bits, rest uniform", float((w[..., 0].sum() * DB[7] + w[..., 1:].sum() * Dr) / w.sum()), 0)
            for i in range(28):
                pass
            def per(ws, name, tg):
                num = den = 0.0
                for y in ws: num += dmg(y, alloc(y, bits - tg)) * float(y.sum()); den += float(y.sum())
                add(name, num / den, 0)
            per([w[i].sum((0, 1)) for i in range(28)], "oracle: token (one tag per token and layer)", 3 / 2048)
            per([w[i, s].sum(0) for i in range(28) for s in (0, 1)], "oracle: token, K and V separate budgets", 3 / 1024)
            per([w[i].sum(1).flatten() for i in range(28)], "oracle: token x side", 3 / 1024)
            per([w[i].flatten() for i in range(28)], "oracle: token x side x head", tag)
            per([w[..., 1:][i].sum((0, 1)) for i in range(28)], "oracle: token, first token excluded from the sum", 3 / 2048)
            per([w.flatten()], "oracle: all layers x token x side x head", tag)
            # history: allocate with weights of blocks before n (causal), evaluated on block n; tokens of the current block get the largest weight seen
            num = den = 0.0
            for i in range(28):
                h = W[d, i, :, :, :n, :t].sum(2).sum((0, 1)); age = (n - torch.arange(t) // 64).clamp(min=1).double(); h = h / age
                h[64 * n:] = h[max(0, 64 * n - 64):64 * n].mean()
                y = w[i].sum((0, 1)); b = alloc(h, bits - 3 / 2048); num += dmg(y, b) * float(y.sum()); den += float(y.sum())
            add("causal: token, mean past damage", num / den, 0)
    print(f"-- mean {bits} bits")
    for k, v in res.items(): print(f"  {k:52} damage x{np.mean(v) / float(DB[bits - 1]):.3f}  gain {equiv(np.mean(v)) - bits:+.2f} bits")
