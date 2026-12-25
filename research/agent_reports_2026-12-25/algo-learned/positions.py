"""Test error by query position for every third layer at 3 bits. d@256 is fitted on positions below 128 only. Stops after 150 s."""
import json, time, numpy as np, torch, local_fit as F
EDGES, seen = [16, 128, 256, 384, 512], []

@torch.no_grad()
def error(doc, wo, store, ref):
    q, k, v = doc
    y, p, _ = ref
    at = torch.arange(16, k.shape[1])
    yy, _ = F.attend(q, store(k, 0), store(v, 1), at)
    e, n = ((yy - y) @ wo.T).pow(2).sum(1), (y @ wo.T).pow(2).sum(1)
    seen.append([float(e[a - 16 : b - 16].sum() / n[a - 16 : b - 16].sum()) if b <= k.shape[1] else None for a, b in zip(EDGES, EDGES[1:])])
    return float(e.sum() / n.sum()), 0.0

F.error = error
mom, t0, out = np.load(F.DATA / "moments.npz"), time.time(), {}
for i in range(0, 28, 3):
    if time.time() - t0 > 150: break
    seen.clear()
    rows = F.run(i, 3, 40, 0.02, ["d", "dcr", "d@256"], mom)
    for r, bins in zip(rows, seen[3::4]): out.setdefault(r["arm"], {})[i] = bins  # three fit articles, then the test article
json.dump(out, open("positions.json", "w"))
base = np.log(np.array(list(out["diag"].values())))
print("layers", list(out["diag"]), "position bins", EDGES)
print("diag error", np.exp(base.mean(0)).round(4))
for a, c in out.items(): print(f"{a:8}", np.exp((np.log(np.array(list(c.values()))) - base).mean(0)).round(3))
