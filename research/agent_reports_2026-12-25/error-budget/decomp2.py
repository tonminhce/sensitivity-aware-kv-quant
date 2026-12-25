"""Real errors with exact newest tokens, bits per head chosen from old or from all reads, and the metric bounds without the newest token's own read.
Usage: decomp2.py [swap] -> R_<fold>_L<ii>.npz"""
import sys, time, math, numpy as np, torch
from decomp import *
OTHER = "main" if SWAP else "swap"
AGE = torch.arange(T)[:, None] - torch.arange(T)

def alloc(w, bits=(2, 3, 4), mean=3):
    "integer bits per cell, greedy from the lowest, damage w 4^-b"
    b = np.full(w.size, bits[0]); w = w.ravel()
    for _ in range(int(mean * w.size) - b.sum()):
        g = np.where(b < bits[-1], w * (4.0 ** -b - 4.0 ** -(b + 1)), -1); b[g.argmax()] += 1
    return b

@torch.no_grad()
def layer2(i):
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
    for b in (2, 3, 4):
        for w in (0, 1, 8, 64): out[f"win{w}_{b}"] = err(*Y[b], w)
    o = np.load(HERE / f"D_{OTHER}_L{i:02d}.npz"); me = np.load(HERE / f"D_{FOLD}_L{i:02d}.npz"); age = AGE.numpy()
    def cells(z, lo): return np.stack([(z[n].astype(np.float64) * ((age >= lo) & (np.arange(T) > 0))).sum((1, 2)) for n in ("DK", "DV")])
    for w in (1, 64):
        for name, c in (("all", cells(o, 0)), ("old", cells(o, w)), ("hind", cells(me, w))):
            b = alloc(c).reshape(2, 8); out[f"bits_{name}_{w}"] = b
            kq, vq = (torch.stack([Y[int(b[s, h])][s][h] for h in range(8)]) for s in (0, 1)); out[f"alloc_{name}_{w}"] = err(kq, vq, w)
    # metric bounds, bias and cancellation without the read of age 0 (a1) and only old reads (a64)
    inv, m = (x[i] if False else x for x in (pa.P.maps["tdiag"][0][i][1], pa.P.maps["tdiag"][0][i][0])); base = one(pa.A.weight["tdiag"][i].double()); eye = torch.eye(d, dtype=torch.float64)
    B = {}; add = lambda n, x: B.__setitem__(n, B.get(n, 0.0) + float(x))  # noqa: E731
    for h in range(8):
        p, dist, o_, G, vG, oG, vv, oo = reads(q, k, v, f.wo, h); u = (q[[2*h, 2*h+1]].double() @ inv[h].double()).float(); size = (k[h] @ m[h].T).pow(2).sum(-1); s = q[[2*h, 2*h+1]] @ k[h].T / math.sqrt(d)
        for tag, lo in (("a1", 1), ("a64", 64)):
            w = p.pow(2) * (AGE >= lo); w[:, :, 0] = 0
            for b in (2, 3):
                ek, ev = Y[b][0][h] - k[h], Y[b][1][h] - v[h]; ds = q[[2*h, 2*h+1]] @ ek.T / math.sqrt(d); a = w * dist
                for n, x in (("ss", (a * s * s).sum()), ("sd", (a * s * ds).sum()), ("dd", (a * ds * ds).sum()), ("vv", (w * vv[:, None]).sum()), ("ve", (w * (ev * vG).sum(-1)[:, None]).sum()), ("ee", (w * ((ev @ G) * ev).sum(-1)[:, None]).sum()), ("kv", 2 * (w * ds * ((ev * vG).sum(-1)[:, None] - oG @ ev.T)).sum())): add(f"{tag}_{n}{b}", x)
                def shift(mask):
                    n = (w * mask).sum(1).clamp(min=1e-20); z = w * mask * ds
                    return (z.sum(1)[..., None] * v[h] - z.transpose(1, 2) @ o_) / n[..., None], n
                x, _ = shift(ODD); mu, ne = shift(1 - ODD); x1, n1 = shift(torch.ones(T, 1))
                add(f"{tag}_cAll{b}", (((x1 @ G) * x1).sum(-1) * n1).sum()); add(f"{tag}_cA{b}", (((x @ G) * mu).sum(-1) * ne).sum()); add(f"{tag}_cB{b}", (((x @ G) * x).sum(-1) * ne).sum()); add(f"{tag}_cE{b}", (a * ds * ds * (1 - ODD)).sum())
            g = w * dist * size; J = torch.arange(1, 257, 10); t = torch.arange(T)[:, None]; z = u.reshape(-1, d)
            def each(sel):
                c = (g[:, :, J] * sel).reshape(-1, len(J)); return torch.stack([(z * c[:, a:a + 1]).T @ z for a in range(len(J))])
            bs = base[h] + .1 * eye; We, Wo, Wn, Wl = each(1 - ODD), each(ODD), each((t < J + 64 + lo).float()), each((t >= J + 64 + lo).float())
            add(tag + ":even|none", We.diagonal(dim1=-2, dim2=-1).sum() / d); add(tag + ":even|base", bound(We, bs).sum()); add(tag + ":later|base", bound(Wl, bs).sum())
            for a in (.1, .3, 1.): add(f"{tag}:even|odd reads {a}", bound(We, base[h] + a * one(Wo) + .1 * eye).sum()); add(f"{tag}:later|next 64 reads {a}", bound(Wl, base[h] + a * one(Wn) + .1 * eye).sum())
            for a in (.3, 1., 3.):  # the token's own Query, known when it is written
                own = one(torch.einsum("qja,qjb->jab", u[:, J], u[:, J]).double()); add(f"{tag}:even|own Query {a}", bound(We, base[h] + a * own + .1 * eye).sum())
            add(tag + ":even|hindsight", bound(We, base[h] + one(We) + .1 * eye).sum())
    out |= {"B_" + n: x for n, x in B.items()}
    np.savez(HERE / f"R_{FOLD}_L{i:02d}.npz", **out); return out

if __name__ == "__main__":
    for i in [(9 * j) % 28 for j in range(28)]:
        if (HERE / f"R_{FOLD}_L{i:02d}.npz").exists(): continue
        t0 = time.time(); r = layer2(i)
        print(i, FOLD, " ".join(f"{k}={r[k]:.5f}" for k in ("win0_3", "win1_3", "win8_3", "win64_3", "alloc_all_64", "alloc_old_64", "alloc_hind_64")), f"{time.time()-t0:.0f}s", flush=True)
