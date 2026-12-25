"""From spread to measured gain on the layer and head axes (Fisher tables; tune -> validation), K/V threshold, scale invariance, length slope."""
import json, sys, numpy as np
from axis import E, B, U, sp, ci
from ex6add import allocate
l2 = np.log2; rng = np.random.default_rng(0)
print("A. additive prediction from the Fisher tables (allocated on tune, scored on validation articles 0-11) against the measured KL gain; bits, mean of the four budgets")
for m in ("qwen3-1.7b", "phi4-mini"):
    ft, fv = (np.load(E + f"ex9_fisher_{s}_{m}.npz") for s in ("tune", "validation")); FQ = [str(x) for x in ft["quantizers"]]; zt, zv = ft["z"], fv["z"][:12]
    rows = json.load(open(E + f"ex9_allocation_{m}.json"))["rows"]; K = {k: np.array([r[k][0] for r in rows]) for k in rows[0]}
    for q in ("rot", "diag"):
        a = FQ.index(q); Ht, Hv = ((z[..., a, :] ** 2).mean((0, 1)) / 2 for z in (zt, zv)); Lt, Lv = ((z[..., a, :].sum(4) ** 2).mean((0, 1)) / 2 for z in (zt, zv)); n, _, h, _ = Ht.shape; out = []
        for b, us in U.items():
            uni = min(us, key=lambda u: K[f"{q}_{u}"].mean()); ks = [B.index(int(x)) for x in uni.split(",")]; base = sum(Lv[:, s, ks[s]].sum() for s in (0, 1)); baseh = sum(Hv[:, s, :, ks[s]].sum() for s in (0, 1))
            cost = lambda t, al: sum(t[i, x] for i, x in enumerate(al))
            dp = .5 * l2(base / cost(Lv.reshape(2 * n, -1), allocate(Lt.reshape(2 * n, -1), B, b))); hd = .5 * l2(baseh / cost(Hv.reshape(2 * n * h, -1), allocate(Ht.reshape(2 * n * h, -1), B, b)))
            out.append((dp, hd, .5 * l2(K[f"{q}_{uni}"] / K[f"{q}_dp{b}"]).mean(), .5 * l2(K[f"{q}_{uni}"] / K[f"{q}_head{b}"]).mean()))
        o = np.array(out); r34 = l2(Lt[:, 0, 2].sum() / Lt[:, 1, 2].sum())
        S = np.concatenate([zt, fv["z"]])[..., a, 2]; LL = (S.sum(4) ** 2).mean((0, 1)) / 2; HH = (S ** 2).mean((0, 1)) / 2
        print(f"  {m:11} {q:4} spread layerxKV {sp(LL.ravel()):.2f}, + heads {sp(HH.ravel()):.2f} | predicted dp {o[:,0].mean():.2f} head {o[:,1].mean():.2f} | measured dp {o[:,2].mean():.2f} head {o[:,3].mean():.2f} | by budget pred/meas dp", (o[:, [0, 2]]).round(2).tolist())
print("B. K/V threshold: (b+1,b-1) beats (b,b) iff S_K/S_V > 4 under 4^-b. ratio r from Fisher @4 (tune+validation), predicted and measured KL(b+1,b-1)/KL(b,b)")
for m in ("qwen3-1.7b", "phi4-mini"):
    f = [np.load(E + f"ex9_fisher_{s}_{m}.npz") for s in ("tune", "validation")]; FQ = [str(x) for x in f[0]["quantizers"]]; z = np.concatenate([x["z"] for x in f]); rows = json.load(open(E + f"ex9_allocation_{m}.json"))["rows"]; K = {k: np.mean([r[k][0] for r in rows]) for k in rows[0]}
    for q in ("paper", "mid", "rot", "diag"):
        if q not in FQ: continue
        L = (z[..., FQ.index(q), :].sum(4) ** 2).mean((0, 1)) / 2
        for b in (3, 4):
            r = L[:, 0, B.index(b)].sum() / L[:, 1, B.index(b)].sum(); print(f"  {m:11} {q:5} b={b} r={r:8.2f} predicted {(r/4+4)/(r+1):.2f} measured {K[f'{q}_{b+1},{b-1}']/K[f'{q}_{b},{b}']:.2f}")
print("C. length: slope of log2(damage of older tokens per query) on log2(number of older tokens), blocks 1..7")
W = np.load("W.npy"); age = np.arange(8)[:, None] - np.arange(512)[None] // 64; x = l2(np.arange(1, 8))
z = np.load("expect.npz")["ed"][3].astype(float); f = [np.load(E + f"ex9_fisher_{s}_qwen3-1.7b.npz")["z"] for s in ("tune", "validation")]; F = (np.concatenate(f) ** 2).mean((0, 1))[..., 5, 2] / 2; g = F / z.mean(0).sum((-1, -2))
old = (z * (age > 0)[None, None, None, None])[..., 1:].sum(-1)[..., 1:]                      # [doc, layer, side, head, block 1..7]
bylay = (old * g[None, ..., None]).sum((2, 3)); s = [np.polyfit(x, l2(bylay[:, rng.integers(0, 28, 28)].sum((0, 1))), 1)[0] for _ in range(4000)]
print("  pooled %.2f, 95%% bootstrap over layers [%.2f, %.2f]; by document %s; Keys %.2f Values %.2f; dilution (evenly spread attention) would be -1" % (np.polyfit(x, l2(bylay.sum((0, 1))), 1)[0], *np.percentile(s, [2.5, 97.5]), [round(float(np.polyfit(x, l2(bylay[d].sum(0)), 1)[0]), 2) for d in (0, 1)], *(np.polyfit(x, l2((old * g[None, ..., None])[:, :, c].sum((0, 1, 2))), 1)[0] for c in (0, 1))))
p = np.load("damage.npz")["part"].mean(0); m1, p2 = p[:, :, 1:, 1, 1], p[:, :, 1:, 1, 0]; ne = m1 ** 2 / p2; print("  effective number of older tokens m^2/sum p^2 (median over layers, query heads), blocks 1..7:", np.median(ne, (0, 1)).round(1), "slope %.2f" % np.polyfit(x, l2(np.median(ne, (0, 1))), 1)[0], "| mass m slope %.2f" % np.polyfit(x, l2(m1.mean((0, 1))), 1)[0])
print("D. three-group formula, cap 8 bits: gain at length t from block-7 damage shares, B=4:")
for ph in ((.20, .69, .11), (.05, .75, .20), (.35, .55, .10)):
    out = []
    for t in (512, 1024, 2048, 4096, 16384):
        pi = np.array([1, 63, t - 64]) / t; best = 9
        for br in np.linspace(1, 8, 701):
            bo = (4 - pi[0] * 8 - pi[1] * br) / pi[2]
            if 1 <= bo <= 8: best = min(best, ph[0] * 4. ** -4 + ph[1] * 4. ** (4 - br) + ph[2] * 4. ** (4 - bo))
        out.append(round(-.5 * float(l2(best)), 2))
    print("  shares token0/recent/old", ph, "t=512..16384:", out, "ceiling", round(.5 * float(l2(1 / ph[2])), 2))
print("E. scale invariance on real tensors")
sys.path.insert(0, "/private/tmp/claude-501/s/395372284326/scratchpad/swarm/algo-tokens")
from tok import *
ex.S.code, ex.S.clip = "mid", True
for i in (0, 13, 27):
    q, k, v = layer(i, "calibration0"); (mk, mki), _ = maps(i); p0 = probs(q, k); r = []
    for c in (1., 8., .125, 7.3): kq = ex.quant(k @ (c * mk).transpose(1, 2), 3) @ (mki / c).transpose(1, 2); r.append(float((probs(q, kq) - p0).pow(2).sum()))
    print("  layer", i, "squared attention error with M times 1, 8, 1/8, 7.3:", [f"{x:.6g}" for x in r], "| rescaled Keys/Queries k*c, q/c without a map:", [f"{float((probs(q / c, ex.quant(k * c, 3)) - p0).pow(2).sum()):.6g}" for c in (1., 8., .125)])
