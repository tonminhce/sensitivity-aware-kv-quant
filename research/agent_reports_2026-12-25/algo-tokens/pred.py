import torch, math, numpy as np
from gain_util import *
Z = torch.load("stats2.pt"); S = Z["save"]
docs, NL, T = ("tune0", "tune1"), 28, 512
W = torch.stack([torch.stack([S[d, i]["blocks"] for i in range(NL)]) for d in docs]).double()  # [2,28,2,8,8,512]
P1 = torch.stack([torch.stack([S[d, i]["p1"] for i in range(NL)]) for d in docs]).double()     # [2,28,8,8,512]
P2 = torch.stack([torch.stack([S[d, i]["p2"] for i in range(NL)]) for d in docs]).double()
KN = torch.stack([torch.stack([S[d, i]["k"] for i in range(NL)]) for d in docs]).double()      # [2,28,8,512]
VN = torch.stack([torch.stack([S[d, i]["v"] for i in range(NL)]) for d in docs]).double()
blk = torch.arange(T) // 64
# recency profile: share of the damage by age (blocks), first token apart
w = W.sum((2, 3))        # [2,28,8,512]
age = lambda n: n - blk
prof = torch.zeros(8); cnt = torch.zeros(8)
for n in range(8):
    for a in range(n + 1):
        m = (blk == n - a); m[0] = False
        prof[a] += float(w[:, :, n, m].sum()); cnt[a] += int(m.sum()) * 1.0
print("mean damage per token by age in blocks of 64 (age 0 = same block), relative to age 0:", (prof / cnt / (prof[0] / cnt[0])).numpy().round(3))
m0 = torch.stack([w[:, :, n, 0].sum() / w[:, :, n, :64 * (n + 1)].sum() for n in range(8)])
print("share of the first token per block:", m0.numpy().round(3))
def rank(x): return x.argsort(-1).argsort(-1).double()
def spear(a, b): a, b = rank(a), rank(b); a -= a.mean(-1, keepdim=True); b -= b.mean(-1, keepdim=True); return float(((a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))).mean())
n = 6; past = slice(1, 64 * n)
fut = w[:, :, n:, past].sum(2)
print("Spearman with the damage in later blocks (block 6-7, tokens of blocks 0-5 without the first):")
hist = lambda X: X[:, :, :n].sum(2)[..., past] / (n - blk[past]).double()
for name, x in dict(key_norm=KN.sum(2)[..., past], value_norm=VN.sum(2)[..., past], position=torch.arange(1, 64 * n).double().expand(2, 28, -1), past_attention=hist(P1.sum(2)), past_attention_sq=hist(P2.sum(2)), past_damage=hist(w)).items(): print(f"  {name:20} {spear(x, fut):+.2f}")
