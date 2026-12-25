"""Q3: does the error caused by OLD tokens grow with their number? `stack` 3 bits everywhere, but only one group of tokens is quantized.
Real error of the layer output (not the sum of independent parts). To get longer caches, the tokens of other articles (without their
first token) are put before the article at negative positions: their Keys are turned by the rotary angle, so distances are right."""
from common import *
th = 1e6 ** (-torch.arange(0, D, 2).double() / D)
def turn(k, pos):       # k [1, H, T', d], moved by pos tokens
    c, s = torch.cos(pos * th).float(), torch.sin(pos * th).float(); u, v = k.split(D // 2, -1)
    return torch.cat([u * c - v * s, v * c + u * s], -1)
Q = [(64, 128), (128, 256), (256, 512)]; res, t0 = {}, time.time()
for i in range(NL):
    o = wo(i); mk, mv, W = maps(i, o); n = i % 2
    q, k, v = tensors(i, f"tune{n}"); extra, at = [], 0
    for doc in (f"tune{1 - n}", "calibration0", "calibration1"):
        _, a, b = tensors(i, doc); m = a.shape[2]; at += m - 1
        extra = [(turn(a, -(at + 1))[:, :, 1:], b[:, :, 1:])] + extra        # tokens 1.. of doc land on -at .. -at + m - 2
    K0, V0 = (torch.cat([e[j] for e in extra], 2) for j in (0, 1)); X = K0.shape[2]
    for add in (0, X):
        K, V = torch.cat([K0[:, :, X - add:], k], 2), torch.cat([V0[:, :, X - add:], v], 2)
        Kq = al.shaped(K @ mk[0].transpose(1, 2), 3, W, 32) @ mk[1].transpose(1, 2); Vq = ex.quant(V @ mv[0].transpose(1, 2), 3) @ mv[1].transpose(1, 2)
        for x, y in ((K, Kq), (V, Vq)): y[:, :, add] = x[:, :, add]            # the article's own first token is exact
        lag = torch.arange(T)[:, None] - (torch.arange(T + add) - add)[None]; mask = torch.where(lag < 0, -torch.inf, 0.0)
        many = lambda x: x[0].repeat_interleave(2, 0)
        s0, s1 = (q[0] @ many(x).transpose(1, 2) / math.sqrt(D) for x in (K, Kq))
        def out(sel):
            p = torch.softmax(torch.where(sel, s1, s0) + mask, -1)
            y = p @ many(V) + (p * sel) @ many(Vq - V)
            return y.transpose(0, 1).reshape(T, 2048) @ o.T, p
        ref, p = out(torch.zeros_like(lag, dtype=torch.bool)); N = ref.pow(2).sum(-1)
        own = torch.arange(T + add) == add
        for name, sel in (("new (age < 64)", lag < 64), ("old (age >= 64)", lag >= 64), ("all", lag >= 0)):
            r = (out(sel)[0] - ref).pow(2).sum(-1) / N
            res.setdefault((add, name), []).append([float(r[a:b].mean()) for a, b in Q])
        res.setdefault((add, "attention on old tokens"), []).append([float((p * ((lag >= 64) & ~own)).sum(-1)[:, a:b].mean()) for a, b in Q])
    print(i, f"{time.time()-t0:.0f}s", flush=True)
json.dump({f"{a}|{b}": v for (a, b), v in res.items()}, open("tail.json", "w"))
nold = lambda add: [np.mean([max(0, t - 64 + 1) + add for t in range(a, b)]) for a, b in Q]
print("query positions            " + "  ".join(f"{a}-{b-1}" for a, b in Q))
for add in (0, X): print(f"extra {add}: old tokens", np.round(nold(add)))
for (add, name), v in res.items(): print(f"extra {add:4} {name:26}", np.mean(v, 0).round(5), " median over layers", np.median(v, 0).round(5))
a, b = (np.array(res[x, "old (age >= 64)"]) for x in (0, X)); n0, n1 = nold(0), nold(X)
print("growth exponent, within the article 128-255 -> 256-511:", round(float(np.log(a[:, 2].mean() / a[:, 1].mean()) / np.log(n0[2] / n0[1])), 2))
print("growth exponent, unrelated text added, queries 256-511:", round(float(np.log(b[:, 2].mean() / a[:, 2].mean()) / np.log(n1[2] / n0[2])), 2), "per layer quartiles", np.percentile(np.log(b[:, 2] / a[:, 2]) / np.log(n1[2] / n0[2]), [25, 50, 75]).round(2))
