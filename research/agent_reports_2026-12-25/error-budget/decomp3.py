"""Two real tests. (1) codes rescaled by a factor per layer, side and bits that undoes the mean shrinkage, factor from the other text.
(2) old tokens with fewer bits: head bits from old reads of the other text at mean 2.5 / 2.75, window 64 exact. Usage: decomp3.py [swap]"""
import json
from decomp2 import *
@torch.no_grad()
def layer3(i):
    f = R.Layer(i); model = R.NS(model=f); stats = pa.statistics(model, [[0], [1], [2]], "cpu"); fit(f, stats, i); del stats
    q, k, v = (x[0] for x in f.text[3]); out = {}
    Y = {b: [torch.cat([x[None][:, :, :1], *[pa.quantized("tcqw", x[None][:, :, a:a + 32], b, side, i, None, None) for a in range(1, T, 32)]], 2)[0] for side, x in enumerate((k, v))] for b in (2, 3, 4)}
    ref = f(torch.tensor([[3]]))[256:]; E = float(ref.pow(2).sum())
    def err(kq, vq, win):
        o = []
        for h in range(8):
            s = q[[2*h, 2*h+1]] @ kq[h].T; near = AGE < win
            s = torch.where(near, q[[2*h, 2*h+1]] @ k[h].T, s) / math.sqrt(d); s.masked_fill_(MASK, -math.inf); p = torch.softmax(s, -1)
            o.append((p @ vq[h] + (p * near) @ (v[h] - vq[h]))[:, 256:])
        return float((torch.cat(o).transpose(0, 1).flatten(1) @ f.wo.T - ref).pow(2).sum()) / E
    r = np.load(HERE / f"R_{OTHER}_L{i:02d}.npz"); z = np.load(HERE / f"D_{OTHER}_L{i:02d}.npz")
    def up(x, c): return torch.cat([x[:, :1], x[:, 1:] * c], 1)
    for b in (2, 3):
        ck, cv = (1 / (1 + float(r[f"B_a1_{a}{b}"] / r[f"B_a1_{n}{b}"])) for a, n in (("sd", "ss"), ("ve", "vv")))
        out[f"base_{b}"] = err(*Y[b], 0)
        for name, kk, vv in (("K", ck, 1.), ("V", 1., cv), ("KV", ck, cv)): out[f"scale{name}_{b}"] = err(up(Y[b][0], kk), up(Y[b][1], vv), 0)
        out[f"Konly_{b}"], out[f"KonlyScaled_{b}"] = err(Y[b][0], v, 0), err(up(Y[b][0], ck), v, 0)
    c = np.stack([(z[n].astype(np.float64) * ((AGE.numpy() >= 64) & (np.arange(T) > 0))).sum((1, 2)) for n in ("DK", "DV")])
    for m in (2, 3, 4): out[f"u{m}"] = err(*Y[m], 64)
    for m in (2.5, 2.75):
        b = alloc(c, mean=m).reshape(2, 8); out[f"old{m}"] = err(*(torch.stack([Y[int(b[s, h])][s][h] for h in range(8)]) for s in (0, 1)), 64)
    return out
if __name__ == "__main__":
    P = HERE / f"T_{FOLD}.json"; data = json.loads(P.read_text()) if P.exists() else {}
    for i in [(9 * j) % 28 for j in range(28)]:
        if str(i) in data: continue
        data[str(i)] = layer3(i); P.write_text(json.dumps(data))
