import numpy as np
from axis import E, B, sp
z = np.load("expect.npz"); ed = z["ed"].astype(float); names = [str(x) for x in z["names"]]; fac = z["fac"].mean(0); l2 = np.log2
dkl = lambda x: .5 * (l2(x.mean(-1)) - l2(x).mean(-1)); cor = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]
f = [np.load(E + f"ex9_fisher_{s}_qwen3-1.7b.npz") for s in ("tune", "validation")]; FQ = [str(x) for x in f[0]["quantizers"]]; F = (np.concatenate([x["z"] for x in f]) ** 2).mean((0, 1)) / 2
tot = ed.mean(1).sum((-1, -2)); g = {q: F[..., FQ.index(q), 2] / tot[names.index(q)] for q in ("paper", "rot", "diag")}
print("1. network factor from expected damage, 4 bits, vs diag (log2 mean, sd):", {q: [(round(float(l2(g[q] / g["diag"])[:, s].mean()), 2), round(float(l2(g[q] / g["diag"])[:, s].std()), 2)) for s in (0, 1)] for q in ("paper", "rot")})
Gd = g["diag"][..., None]
print("2. chain rule, bits. token spread from the expected damage: static over the text; tokens 0..447; and main effect (one width per token for all layers, heads, sides)")
for qi, n in enumerate(names):
    s = ed[qi].mean(0).sum(-2) * Gd; hd = s.sum(-1); tk = np.mean([dkl(ed[qi, d].sum(-2)[..., :448]) for d in (0, 1)], 0).mean((0, 2)); tk1 = np.mean([dkl(ed[qi, d].sum(-2)[..., 1:448]) for d in (0, 1)], 0).mean((0, 2))
    lay = np.mean([sp(hd.mean(2)[:, c]) for c in (0, 1)]); mt = np.mean([dkl((ed[qi, d].sum(-2) * Gd).sum((0, 1, 2))[:448]) for d in (0, 1)])
    print(f"   {n:6} side {sp(hd.mean((0,2))):.3f} layer {lay:.3f} head {dkl(hd).mean():.3f} | token|head K {tk[0]:.3f} V {tk[1]:.3f} (without token 0: {tk1[0]:.3f} {tk1[1]:.3f}) | token main {mt:.3f}")
lt = l2(ed.sum(-2)[..., 1:448]); lt = lt - lt.mean(-1, keepdims=True)
for qi, n in enumerate(names[:3]): print("   token shares against diag:", n, *(f"{'KV'[c]}: r {cor(lt[qi, :, :, c], lt[3, :, :, c]):.4f} sd diff {(lt[qi,:,:,c]-lt[3,:,:,c]).std():.2f} of {lt[3,:,:,c].std():.2f}" for c in (0, 1)))
# isolate: attention x distance x query part (function) against the stored length |Mk_j|^2 (code)
print("4. covariance shares of log2 sensitivity of diag, output scale fixed by the layer energy")
nm = (("sum p^2", "value distance/N", "score energy"), ("sum p^2", "value energy/N", "-"))
for s in (0, 1):
    Y = l2(F[:, s, :, FQ.index("diag"), 2]); P = {k: l2(fac[:, s, :, j]) for j, k in enumerate(nm[s]) if k != "-"}; P["network weight g"] = Y - sum(P.values())
    for tag, w in (("between layers", lambda x: x.mean(1, keepdims=True) - x.mean()), ("heads in layer", lambda x: x - x.mean(1, keepdims=True))):
        y = w(Y); v = (y ** 2).mean(); print("  ", "KV"[s], f"{tag:15} sd {v**.5:.2f} log2 -> (ln2/4) var = {np.log(2)/4*v:.3f} bits |", "  ".join(f"{k}: share {(w(p)*y).mean()/v:+.2f} sd {w(p).std():.2f}" for k, p in P.items()), f"| corr(relative output error, KL) {cor(w(l2(tot[3][:, s])), y):+.2f}")
dm = l2(tot[3]); Y = l2(F[..., FQ.index("diag"), 2]); print("   K minus V, log2 of sums: KL %.2f, relative output error %.2f" % (l2(F[:, 0, :, 5, 2].sum() / F[:, 1, :, 5, 2].sum()), l2(tot[3][:, 0].sum() / tot[3][:, 1].sum())))
