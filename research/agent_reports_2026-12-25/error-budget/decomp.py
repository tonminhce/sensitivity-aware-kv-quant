"""tcqw at 2 and 3 bits on real tensors: first-order damage per (KV head, query position t, read token j, side).
Usage: decomp.py [swap]. Writes D_<fold>_L<ii>.npz per layer; skips finished ones. One KV head at a time to save memory."""
import sys, time, math, numpy as np, torch
SWAP = "swap" in sys.argv
import offline_real as R           # sets NAMES by argv
import published_arms as pa
from pathlib import Path
torch.set_num_threads(1)
HERE = Path(__file__).parent; FOLD = "swap" if SWAP else "main"
T, d = 512, 128
pa.ROWS = 64  # rows of the attention matrix at once
MASK = torch.ones(T, T, dtype=bool).triu(1); ODD = (torch.arange(T) % 2).float()[:, None]
one = lambda W: W / (W.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] + 1e-30)

def reads(q, k, v, wo, h):
    "p, |v_j - o_t|^2_G, o, G for the two query heads of KV head h"
    hs = (2*h, 2*h+1); n = q.shape[1]
    s = q[hs, :] @ k[h].T / math.sqrt(d); s.masked_fill_(torch.ones(n, n, dtype=bool).triu(1), -math.inf); p = torch.softmax(s, -1)
    G = torch.stack([wo[:, a*d:(a+1)*d].T @ wo[:, a*d:(a+1)*d] for a in hs]); o = p @ v[h]
    vG = v[h] @ G; vv = (vG * v[h]).sum(-1); oG = o @ G; oo = (oG * o).sum(-1)
    return p, (vv[:, None] + oo[:, :, None] - 2 * oG @ v[h].T).clamp(min=0), o, G, vG, oG, vv, oo

def bound(Wt, Wh):
    "expected error e'Wt e of an ideal encoder with metric Wh at a fixed code density; both [..., d, d]"
    c = torch.linalg.cholesky(Wh.double()); return torch.cholesky_solve(Wt.double(), c).diagonal(dim1=-2, dim2=-1).sum(-1) / d * (2 * c.diagonal(dim1=-2, dim2=-1).log().sum(-1) / d).exp()

def fit(f, stats, i):
    "The tdiag part of pa.fit_maps, without the dense maps (memory)."
    ex, es, A = pa.ex, pa.es, pa.A; ex.S.context = T; row = stats[i]; pa.P.root.clear(); A.weight.clear()
    wo = f.wo.pow(2).sum(0).double().view(8, 2, d).sum(1)
    pa.P.maps = {"tdiag": tuple({i: ex.fit_turned(None, None, i, row, "tdiag", wo, side, "cpu")} for side in (0, 1))}
    cos, sin = (x.double() for x in ex.S.rotary(i, torch.arange(T), "cpu")); inv = pa.P.maps["tdiag"][0][i][1].double()
    w = ex.shrink(inv.transpose(-1, -2) @ es.average(pa.P.raw[i]["q"], cos, sin) @ inv, 1e-2)
    A.weight["tdiag"] = {i: (w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]).float()}

@torch.no_grad()
def layer(i):
    f = R.Layer(i); model = R.NS(model=f)
    stats = pa.statistics(model, [[0], [1], [2]], "cpu"); fit(f, stats, i); del stats
    q, k, v = f.text[3]; out = {}
    ref = f(torch.tensor([[3]])); E = float(ref[1:].pow(2).sum()); E256 = float(ref[256:].pow(2).sum())
    Y = {}
    for b in (2, 3):
        y = [torch.cat([x[:, :, :1], *[pa.quantized("tcqw", x[:, :, a:a + 32], b, side, i, None, None) for a in range(1, T, 32)]], 2) for side, x in enumerate((k, v))]
        pa.P.arm = None
        for name, kk, vq in (("kv", y[0], y[1]), ("k", y[0], v), ("v", k, y[1])):
            f.text[3] = (q, kk, vq); err = f(torch.tensor([[3]])) - ref
            out[f"rel_{name}{b}"] = float(err[256:].pow(2).sum()) / E256; out[f"all_{name}{b}"] = float(err[1:].pow(2).sum()) / E
            out[f"row_{name}{b}"] = (err.pow(2).sum(1) / (E / (T - 1))).numpy()
        f.text[3] = (q, k, v); Y[b] = (y[0] - k)[0], (y[1] - v)[0]
    # damage-weighted query moments of the fitting texts, before the rotation, then averaged over positions
    cos, sin = (x.double() for x in pa.ex.S.rotary(i, torch.arange(T), "cpu")); raw = torch.zeros(8, d, d, dtype=torch.float64)
    for a in (0, 1, 2):
        qa, ka, va = (x[0] for x in f.text[a]); u = pa.turn(qa[None], i, torch.arange(qa.shape[1]), back=True)[0]
        for h in range(8):
            p, dist = reads(qa, ka, va, f.wo, h)[:2]; g = (p.pow(2) * dist)[:, :, 1:].sum(-1)
            z = u[[2*h, 2*h+1]] * g.sqrt()[..., None]; z = z.reshape(-1, d).double(); raw[h] += z.T @ z
    inv = pa.P.maps["tdiag"][0][i][1].double(); m = pa.P.maps["tdiag"][0][i][0]
    wdmg = one(inv.transpose(1, 2) @ pa.es.average(one(raw), cos, sin) @ inv)
    base = one(pa.A.weight["tdiag"][i].double()); eye = torch.eye(d, dtype=torch.float64)
    keep = {n: [] for n in ("pmax", "self", "vnorm", "headK2", "headV2", "tokK2", "tokV2", "qryK2", "qryV2", "DK", "DV")}
    tot = dict.fromkeys([f"{n}{b}" for n in ("sum_K", "sum_V", "cross_kv", "cAll", "cA", "cB", "cE") for b in (2, 3)], 0.0)
    B = {}  # metric name -> summed bound
    add = lambda n, x: B.__setitem__(n, B.get(n, 0.0) + float(x))  # noqa: E731
    for h in range(8):
        p, dist, o, G, vG, oG, vv, oo = reads(q[0], k[0], v[0], f.wo, h); w = p.pow(2)
        keep["pmax"].append(p.amax(0).half().numpy()); keep["self"].append(p.diagonal(dim1=1, dim2=2).amax(0).numpy()); keep["vnorm"].append(vv.sum(0).numpy())
        for b in (2, 3):
            ek, ev = Y[b][0][h], Y[b][1][h]; ds = q[0][[2*h, 2*h+1]] @ ek.T / math.sqrt(d)
            DK = w * ds.pow(2) * dist; evG = ev @ G; DV = w * (evG * ev).sum(-1)[:, None]
            tot[f"cross_kv{b}"] += float(2 * (w * ds * ((ev * vG).sum(-1)[:, None] - oG @ ev.T)).sum() / E)
            def shift(mask):
                n = (w * mask).sum(1).clamp(min=1e-20); a = w * mask * ds
                return (a.sum(1)[..., None] * v[0][h] - a.transpose(1, 2) @ o) / n[..., None], n
            x, n = shift(torch.ones(T, 1)); tot[f"cAll{b}"] += float((((x @ G) * x).sum(-1) * n).sum())
            x, _ = shift(ODD); mu, ne = shift(1 - ODD)
            tot[f"cA{b}"] += float((((x @ G) * mu).sum(-1) * ne).sum()); tot[f"cB{b}"] += float((((x @ G) * x).sum(-1) * ne).sum()); tot[f"cE{b}"] += float((DK * (1 - ODD)).sum())
            for nm, D in (("K", DK), ("V", DV)):
                D = D.sum(0) / E; tot[f"sum_{nm}{b}"] += float(D.sum())
                if b == 3: keep["D" + nm].append((D * 2**20).half().numpy() if float(D.max()) * 2**20 < 6e4 else (D * 2**20).clamp(max=6e4).half().numpy())
                else: keep[f"head{nm}2"].append(float(D.sum())); keep[f"tok{nm}2"].append(D.sum(0).numpy()); keep[f"qry{nm}2"].append(D.sum(1).numpy())
        # what a better metric for the Key encoder could give, high-resolution bound
        u = (q[0][[2*h, 2*h+1]].double() @ inv[h]).float(); size = (k[0][h] @ m[h].T).pow(2).sum(-1)
        g = w * dist * size; g[:, :, 0] = 0
        def mom(gt):
            z = (u * gt.sqrt()[..., None]).reshape(-1, d).double(); return z.T @ z
        gt = g.sum(-1); full = mom(gt); ev_, od = mom(gt * (1 - ODD[:, 0])), mom(gt * ODD[:, 0]); late, early = mom(gt * (torch.arange(T) >= 256)), mom(gt * (torch.arange(T) < 256))
        bs = base[h] + .1 * eye; plainown = one(u.reshape(-1, d).T.double() @ u.reshape(-1, d).double())
        for n, W in (("none", eye), ("base", bs), ("dmg", wdmg[h] + .1 * eye), ("base+dmg", .5 * base[h] + .5 * wdmg[h] + .1 * eye), ("own", plainown + .1 * eye), ("hind", one(full) + .1 * eye)): add("full:" + n, bound(full, W))
        for n, W in (("base", bs), ("odd", one(od) + .1 * eye), ("base+odd", .5 * base[h] + .5 * one(od) + .1 * eye)): add("even:" + n, bound(ev_, W))
        for n, W in (("base", bs), ("early", one(early) + .1 * eye), ("base+early", .5 * base[h] + .5 * one(early) + .1 * eye)): add("late:" + n, bound(late, W))
        J = torch.arange(1, 257, 10); t = torch.arange(T)[:, None]; z = u.reshape(-1, d)
        def each(sel):  # [J, d, d]
            c = (g[:, :, J] * sel).reshape(-1, len(J)); return torch.stack([(z * c[:, a:a + 1]).T @ z for a in range(len(J))])
        We, Wo, Wn, Wl = each(1 - ODD), each(ODD), each((t < J + 64).float()), each((t >= J + 64).float())
        add("tok:base", bound(We, bs).sum()); add("later:base", bound(Wl, bs).sum())
        for a in (.1, .3, 1.0): add(f"tok:odd{a}", bound(We, base[h] + a * one(Wo) + .1 * eye).sum()); add(f"later:first64_{a}", bound(Wl, base[h] + a * one(Wn) + .1 * eye).sum())
        add("tok:hind", bound(We, base[h] + one(We) + .1 * eye).sum())
        del We, Wo, Wn, Wl, g
    out |= {n: np.stack(x) for n, x in keep.items()} | tot | {"B_" + n: x for n, x in B.items()} | {"knorm": k[0].norm(dim=-1).numpy()}
    np.savez(HERE / f"D_{FOLD}_L{i:02d}.npz", **out)
    return out

if __name__ == "__main__":
    for i in [(9 * j) % 28 for j in range(28)]:
        if (HERE / f"D_{FOLD}_L{i:02d}.npz").exists(): continue
        t0 = time.time(); r = layer(i)
        print(i, FOLD, " ".join(f"{k}={r[k]:.4f}" for k in ("rel_kv2", "rel_kv3", "rel_k3", "rel_v3", "all_kv3", "sum_K3", "sum_V3")), f"{time.time()-t0:.0f}s", flush=True)
