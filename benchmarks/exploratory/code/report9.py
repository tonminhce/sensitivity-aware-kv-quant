"""Reads ex9/<model>/{arms.json,fisher_*.npz}: share of the KL that allocation removes, against the best layer-uniform split.
The uniform split is picked on tune articles (Fisher) where possible, and shown for the hindsight choice as well."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, "/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/research")
D = Path(sys.argv[1]); U = {2.5: ["3,2"], 3: ["3,3", "4,2"], 3.5: ["4,3", "5,2"], 4: ["4,4", "5,3"]}
QS = ["paper", "mid", "kivi", "rot", "diag"]; ALL = ["paper", "kivi", "rot", "diag0.25", "diag0.5", "diag", "mid"]; B = [2, 3, 4, 5, 6, 8]
rng = np.random.default_rng(0)
def ratio(a, b):
    i = rng.integers(0, len(a), (10000, len(a))); r = 1 - a[i].mean(1) / b[i].mean(1)
    return 100 * (1 - a.mean() / b.mean()), *np.percentile(100 * r, [2.5, 97.5])
for m in sys.argv[2:] or [p.name for p in sorted(D.iterdir())]:
    f = D / m / "arms.json"
    if (D / m / "fisher_tune.npz").exists():
        z = np.load(D / m / "fisher_tune.npz")["z"]; L = (z.sum(4) ** 2).mean((0, 1)) / 2; H = (z**2).mean((0, 1)) / 2
        sp = lambda x: .5 * np.log2(x.mean() / np.exp(np.log(np.maximum(x, x.max() * 1e-9)).mean()))
        print(f"\n== {m}: spread in bits at 3 / 4 bits, layer x K/V | per head")
        for q in ALL[:z.shape[5]]: a = ALL.index(q); print(f"  {q:9}", *(f"{sp(L[:, :, a, B.index(b)]):.2f}" for b in (3, 4)), "|", *(f"{sp(H[..., a, B.index(b)]):.2f}" for b in (3, 4)), f"| K only {sp(L[:,0,a,1]):.2f} V only {sp(L[:,1,a,1]):.2f} | sum of tensors at 3,3: {L[:,:,a,1].sum():.4f}")
    if not f.exists(): continue
    rows = json.loads(f.read_text())["rows"]; K = {k: np.array([r[k][0] for r in rows]) for k in rows[0]}; N = {k: np.array([r[k][1] for r in rows]) for k in rows[0]}
    for q in [q for q in QS if f"{q}_3,3" in K]:
        for b in U:
            s = [K[f"{q}_shuffled{b}_{j}"] for j in range(3) if f"{q}_shuffled{b}_{j}" in K]
            if s: K[f"{q}_shuffled{b}"] = np.mean(s, 0)
    print(f"== {m}: {len(rows)} articles. KL x1000 of uniform; share of it removed, % [95% bootstrap over articles]")
    print("  KL x1000:", {k: round(1000 * float(v.mean()), 1) for k, v in K.items() if k in ("k8v4",) or "skip" in k or "layer0" in k})
    for q in [q for q in QS if f"{q}_3,3" in K]:
        a = ALL.index(q)
        for b, us in U.items():
            us = [u for u in us if f"{q}_{u}" in K]
            hind = min(us, key=lambda u: K[f"{q}_{u}"].mean())
            pick = min(us, key=lambda u: sum(L[:, s, a, B.index(int(x))].sum() for s, x in enumerate(u.split(",")))) if q not in ("paper", "mid") else hind
            base = K[f"{q}_{pick}"]; out = [f"{q:5} {b:3} uniform {pick} {1000*base.mean():8.2f} (hindsight {hind} {1000*K[f'{q}_{hind}'].mean():8.2f})"]
            for arm in ("kl", "dp", "shuffled", "best", "head", "headbest"):
                k = f"{q}_{arm}{b}"
                if k in K: out.append("{} {:+.0f} [{:+.0f},{:+.0f}]".format(arm, *ratio(K[k], base)))
            print("  " + " | ".join(out))

    # bits saved per article, ln(KL uniform / KL allocated) / (2 ln 2), mean over the four budgets; t interval
    T95 = {11: 2.201, 23: 2.069}
    print("  bits saved, mean over 2.5/3/3.5/4 bits [95% t interval over articles]; SD over articles")
    for q in [q for q in QS if f"{q}_3,3" in K]:
        out = []
        for arm in ("kl", "dp", "shuffled", "best", "head", "headbest"):
            if f"{q}_{arm}3" not in K: continue
            g = []
            for b, us in U.items():
                pick = min(us, key=lambda x: K[f"{q}_{x}"].mean())
                g.append(np.log(K[f"{q}_{pick}"] / K[f"{q}_{arm}{b}"]) / (2 * np.log(2)))
            g = np.mean(g, 0); h = T95.get(len(g) - 1, 2.3) * g.std(ddof=1) / len(g) ** .5
            out.append(f"{arm} {g.mean():+.2f} [{g.mean()-h:+.2f},{g.mean()+h:+.2f}] sd {g.std(ddof=1):.2f}")
        print(f"  {q:5} " + " | ".join(out))
