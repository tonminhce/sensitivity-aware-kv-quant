# adds block sums of attention and attention^2 per KV head, and plain norms
from tok import *
Z = torch.load("stats1.pt")
for doc in ("tune0", "tune1"):
    for i in range(NL):
        q, k, v = layer(i, doc); p = probs(q, k).reshape(H, 2, 512, 512)
        s = Z["save"][doc, i]
        s["p1"] = torch.stack([p[:, :, t:t + 64].sum((1, 2)) for t in range(0, 512, 64)], 1)
        s["p2"] = torch.stack([p[:, :, t:t + 64].pow(2).sum((1, 2)) for t in range(0, 512, 64)], 1)
torch.save(Z, "stats2.pt")
