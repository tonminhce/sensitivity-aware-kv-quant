"""Measured gain per axis (ex9, ex11) next to the spread per axis from the Fisher projections. diag etc.; Qwen3-1.7B and Phi-4-mini only."""
import json, numpy as np
E = "/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/"
B = [2, 3, 4, 5, 6, 8]; T95 = {11: 2.201, 23: 2.069}
U = {2.5: ["3,2"], 3: ["3,3", "4,2"], 3.5: ["4,3", "5,2"], 4: ["4,4", "5,3"]}
sp = lambda x: .5 * np.log2(x.mean() / np.exp(np.log(x).mean()))
def ci(g): h = T95[len(g) - 1] * g.std(ddof=1) / len(g) ** .5; return f"{g.mean():+.3f} [{g.mean()-h:+.3f},{g.mean()+h:+.3f}]"
def pooled(a, b): return .5 * np.log2(a.mean() / b.mean())
def nested(H):  # H [layer, side, head]: exact chain rule side > layer > head
    side = H.mean((0, 2)); lay = H.mean(2)
    return dict(kv=sp(side), layer=np.mean([sp(lay[:, s]) for s in (0, 1)]), head=np.mean([[sp(H[l, s]) for s in (0, 1)] for l in range(len(H))]), total=sp(H.ravel()), layerkv=sp(lay.ravel()))
if __name__ == "__main__":
  for m in ("qwen3-1.7b", "phi4-mini"):
    print("=====", m)
    Q = [str(x) for x in np.load(E + f"ex9_fisher_tune_{m}.npz")["quantizers"]]
    zt, zv = (np.load(E + f"ex9_fisher_{s}_{m}.npz")["z"] for s in ("tune", "validation"))
    z = np.concatenate([zt, zv]); H = (z ** 2).mean((0, 1)) / 2; L = (z.sum(4) ** 2).mean((0, 1)) / 2
    print("quantizers", Q, "| spread per nested axis from Fisher (34 articles x 8 samples): kv, layer | kv, head | layer; coherence sum_h: L.sum/H.sum")
    for q in Q:
        for b in (3, 4, 8):
            h = H[..., Q.index(q), B.index(b)]; l = L[..., Q.index(q), B.index(b)]; n = nested(h)
            print(f"  {q:8} b={b}", " ".join(f"{k} {v:.3f}" for k, v in n.items()), f"| layers from L: {sp(l.ravel()):.3f} kv {sp(l.mean(0)):.3f}  sum {l.sum():.4f}  coh {l.sum()/h.sum():.2f}")
    rows = json.load(open(E + f"ex9_allocation_{m}.json"))["rows"]; K = {k: np.array([r[k][0] for r in rows]) for k in rows[0]}
    print("measured (per-article mean of log2 ratio /2 [95% t]; pooled ratio in brackets)")
    for q in ("paper", "mid", "rot", "diag"):
        for b, us in U.items():
            uni = [u for u in us if f"{q}_{u}" in K]; pick = min(uni, key=lambda u: K[f"{q}_{u}"].mean()); base = K[f"{q}_{pick}"]; out = [f"{q:5} b={b} KL {1000*base.mean():8.1f} best {pick}"]
            if b in (3, 4): out.append(f"kv {pooled(K[f'{q}_{us[0]}'], base):.2f}")
            for arm in ("kl", "dp", "head", "best", "headbest"):
                k = f"{q}_{arm}{b}"
                if k in K: out.append(f"{arm} {ci(.5*np.log2(base/K[k]))} ({pooled(base,K[k]):.2f})")
            if f"{q}_head{b}" in K: out.append(f"head over dp {ci(.5*np.log2(K[f'{q}_dp{b}']/K[f'{q}_head{b}']))}")
            print("  " + " | ".join(out))
    d = json.load(open(E + f"ex11_tokens_{m}.json")); K = {k: np.array([r[k][0] for r in d["rows"]]) for k in d["arms"]}; Bl = {k: np.array([r[k][2] for r in d["rows"]]) for k in d["arms"]}
    print("tokens, KL x1000:", {k: round(1e3 * float(v.mean()), 1) for k, v in K.items()})
    for b, u in ((2, "2,2"), (2.5, "3,2"), (3, "3,3"), (4, "4,4")):
        base = K[u] if K[u].mean() < K[u + "+u"].mean() else K[u + "+u"]
        for arm in (f"tk{b}-pos+u", f"tk{b}-first+u", f"tk{b}-one+u", f"tk{b}-att0.5+u", f"tc{b}-pos+u"):
            if arm in K:
                a = np.sqrt(1); g = .5 * np.log2(K[u + "+u"] / K[arm]); g0 = .5 * np.log2(K[u] / K[arm])
                bl = .5 * np.log2(Bl[u + "+u"].mean(0) / Bl[arm].mean(0))
                print(f"  b={b} {arm:14} vs {u}+u {ci(g)} vs {u} {ci(g0)} | by 64-token block " + " ".join(f"{x:+.2f}" for x in bl))
