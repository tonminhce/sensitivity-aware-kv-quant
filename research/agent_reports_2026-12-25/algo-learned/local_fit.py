"""Offline, layer by layer: learn the maps on the attention-output error of real Qwen3-1.7B tensors.

Fit on calibration0 + calibration1 + tune0 (768 tokens) and test on tune1 for even layers, the reverse for odd ones. The start
values and the closed forms come from moments.npz (13 other articles). Both sides at `bits`.
usage: local_fit.py <bits> <first layer> <last layer + 1> <out.jsonl> [steps] [lr] [variants]
"""
import json, math, sys, time
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import learn_maps as L

DATA = Path(__file__).resolve().parents[1] / "realdata"
H, G, D = 8, 2, 128
SCALE = D**-0.5


def load(doc, i):
    q, k, v = (torch.from_numpy(np.load(DATA / f"{doc}_L{i:02d}_{n}.npy")).float() for n in "qkv")
    return q.reshape(H, G, -1, D), k, v


def attend(q, k, v, at):
    """q [H, G, positions, d]; returns heads' outputs [positions, H*G*d] and probabilities."""
    s = torch.einsum("hgqd,htd->hgqt", q[:, :, at], k) * SCALE
    s = s.masked_fill(torch.arange(k.shape[1]) > at[:, None], -math.inf)
    p = torch.softmax(s, -1)
    return torch.einsum("hgqt,htd->qhgd", p, v).flatten(1), p


def closed(kind, mom, wo, i):
    w = torch.stack([x.T @ x for x in wo.reshape(-1, H, G, D).permute(1, 0, 2, 3).flatten(1, 2)]).double()
    c = {n: torch.from_numpy(mom[f"L{i:02d}_{n}"]).double() for n in "qkv"}
    return tuple(tuple(x.float() for x in L.ex.transform(kind, *pair, 1e-2)) for pair in ((c["k"], c["q"]), (c["v"], w)))


@torch.no_grad()
def error(doc, wo, store, ref):
    """Relative squared output error (exact W_O) and mean KL of the attention weights, positions 16.. ."""
    q, k, v = doc
    at = torch.arange(16, k.shape[1])
    y, p, norm = ref
    yy, pp = attend(q, store(k, 0), store(v, 1), at)
    kl = torch.special.xlogy(p, p / pp.clamp(min=1e-30)).sum(-1).mean()
    return float(((yy - y) @ wo.T).pow(2).sum()) / norm, float(kl)


@torch.no_grad()
def exact(doc, wo):
    y, p = attend(*doc, torch.arange(16, doc[1].shape[1]))
    return y, p, float((y @ wo.T).pow(2).sum())


def run(i, bits, steps, lr, variants, mom):
    wo = torch.from_numpy(np.load(DATA / f"L{i:02d}_wo.npy")).float()
    sketch = wo.T @ (torch.randn(wo.shape[0], 256, generator=torch.Generator().manual_seed(i)) / 16)
    docs = {n: load(n, i) for n in ("calibration0", "calibration1", "tune0", "tune1")}
    rows = []
    maps = {k: closed(k, mom, wo, i) for k in ("rot", "diag", "full")}

    def matrix(kind):
        return lambda x, side: L.harness_coded(x[None], bits, None if kind == "none" else maps[kind][side], side)[0]

    def learned(ps):
        return lambda x, side: L.through(x, bits, ps[side])

    true = {n: exact(d, wo) for n, d in docs.items()}
    # ponytail: one fold per layer (test article alternates) keeps a run within 10 minutes; use both folds if time allows
    for test, own in ((("tune1", "tune0"), ("tune0", "tune1"))[i % 2],):
        fit = ["calibration0", "calibration1", own]

        def put(name, store, sec=0.0):
            tr = [error(docs[n], wo, store, true[n]) for n in fit]
            te = error(docs[test], wo, store, true[test])
            rows.append({"layer": i, "bits": bits, "test": test, "arm": name, "fit": float(np.mean([e for e, _ in tr])), "fit_own": tr[2][0], "test_err": te[0], "test_kl": te[1], "sec": round(sec, 2)})

        for kind in ("none", "rot", "diag", "full"):
            put(kind, matrix(kind))
        base = {}
        ref = {}
        for n in fit:
            q, k, v = docs[n]
            at = torch.arange(16, k.shape[1])
            y = attend(q, k, v, at)[0] @ sketch
            ref[n] = (y, float(y.pow(2).sum() / len(at)))
        # balanced diagonal: g = gradient of random projections of the output, 4 draws per article
        t0, acc = time.time(), [0, 0]
        gen = torch.Generator().manual_seed(1)
        for n in fit:
            q, k, v = docs[n]
            z = [torch.zeros_like(x, requires_grad=True) for x in (k, v)]
            y = attend(q, k + z[0], v + z[1], torch.arange(16, k.shape[1]))[0] @ sketch
            for _ in range(4):
                sign = torch.randint(0, 2, y.shape, generator=gen).float() * 2 - 1
                for side, g in enumerate(torch.autograd.grad((y * sign).sum(), z, retain_graph=True)):
                    acc[side] = acc[side] + torch.einsum("htl,hti->hli", (k, v)[side] ** 2, g**2) / (ref[n][1] * len(y))
            if n == "calibration1":
                put("bal@256", learned([{"theta": L.balance(a)} for a in acc]))
        bal = [L.balance(a) for a in acc]
        put("bal", learned([{"theta": t} for t in bal]), time.time() - t0)
        diag = [(maps["diag"][s][0][:, 0].abs() * math.sqrt(D)).log() for s in (0, 1)]
        for name in variants:
            t0 = time.time()
            init = bal if name.startswith("b+") else diag
            what = name.split("+")[-1].split("@")[0]
            ps = []
            for s in (0, 1):
                p = {"theta": init[s].clone().requires_grad_("d" in what)}
                if "c" in what:
                    p["gamma"] = torch.zeros(H, requires_grad=True)
                if "r" in what:
                    p["phi"] = torch.zeros(H, 7, D // 2, requires_grad=True)
                ps.append(p)
            groups = [{"params": [p[n] for p in ps if n in p and p[n].requires_grad], "lr": lr * r} for n, r in (("theta", 1), ("gamma", 1), ("phi", 0.5))]
            opt = torch.optim.Adam([g for g in groups if g["params"]])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            gen = torch.Generator().manual_seed(2)
            for step in range(steps):
                n = fit[step % 2] if "@" in name else own if step % 2 == 0 else fit[step // 2 % 2]
                q, k, v = docs[n]
                y, norm = ref[n]
                pick = torch.randperm(len(y), generator=gen)[:112]
                store = learned(ps)
                out = attend(q, store(k, 0), store(v, 1), pick + 16)[0] @ sketch
                loss = (out - y[pick]).pow(2).sum() / (len(pick) * norm)
                opt.zero_grad(), loss.backward(), opt.step(), sched.step()
            put(name, learned(ps), time.time() - t0)
    return rows


if __name__ == "__main__":
    bits, a, b, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    steps = int(sys.argv[5]) if len(sys.argv) > 5 else 60
    lr = float(sys.argv[6]) if len(sys.argv) > 6 else 0.02
    variants = sys.argv[7].split(",") if len(sys.argv) > 7 else ["c", "d", "dc", "dcr"]
    mom = np.load(DATA / "moments.npz")
    with open(out, "a") as f:
        began = time.time()
        for i in range(a, b):
            t0 = time.time()
            if t0 - began > 560:
                print("time limit, layers left out:", list(range(i, b)))
                break
            for r in run(i, bits, steps, lr, variants, mom):
                f.write(json.dumps(r) + "\n")
            f.flush()
            print(i, f"{time.time() - t0:.1f}s", flush=True)
