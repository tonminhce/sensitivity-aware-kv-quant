"""Token axis of Qwen3-1.7B, `diag`: one width per token for all layers, sides and heads. Weights = expected damage x network factor."""
import numpy as np
from axis import E, B, sp
z = np.load("expect.npz"); ed = z["ed"][3].astype(float); l2 = np.log2                 # [doc, layer, side, head, block, token]
f = [np.load(E + f"ex9_fisher_{s}_qwen3-1.7b.npz") for s in ("tune", "validation")]; F = (np.concatenate([x["z"] for x in f]) ** 2).mean((0, 1))[..., 5, 2] / 2
g = F / ed.mean(0).sum((-1, -2)); W = (ed * g[None, ..., None, None]).sum((1, 2, 3))      # [doc, block, token]: KL-weighted damage at 4 bits
np.save("W.npy", W)
ERR = np.array([3.71e-1, 1.33e-1, 3.63e-2, 9.52e-3, 2.60e-3, 8.08e-4, 3.32e-4, 2.00e-4])   # cuttable code, 1..8 bits (algo-tokens/gain_util.py)
DIR = np.array([3.61e-1, 1.16e-1, 3.51e-2, 1.00e-2, 2.65e-3, 6.63e-4, 1.66e-4, 4.14e-5])   # direct code of the uniform arms
AGE = np.array([1, .10, .04, .03]); T = 512
def alloc(w, total, cap, err):   # as token_bits in explore_v9.py
    n = len(w); gain = w[:, None] * (err[:-1] - err[1:]); gain = np.where(np.arange(2, 9)[None] <= cap[:, None], gain, 0).ravel()
    o = np.argsort(-gain, kind="stable")[: max(0, int(total + 1e-6) - n)]; o = o[gain[o] > 0]; return 1 + np.bincount(o // 7, minlength=n)
def real(w, mean):               # real-valued bits in [1, 8] with 4^-b: water-filling by bisection
    lo, hi = -80., 80.
    for _ in range(100):
        m = (lo + hi) / 2; b = np.clip(.5 * l2(w) + m, 1, 8); lo, hi = (m, hi) if b.mean() < mean else (lo, m)
    return b
def run(rule, mean, fixed=False, cutonly=True):
    num, bits = np.zeros((2, 8)), None
    for d in (0, 1):
        cap = np.full(T, 8)
        for n in range(8):
            t = 64 * (n + 1); w = W[d, n, :t]; age = n - np.arange(t) // 64; total = min(8 * t, mean * T) if fixed else mean * t
            if rule == "oracle": u = w
            elif rule == "oracle_future": u = W[d, n:, :t].sum(0) / (8 - n)
            elif rule in ("pos", "first", "one"):
                u = (AGE[np.minimum(age, 3)] if rule == "pos" else np.ones(t)) * (1 - 1e-6 * np.arange(t) / T)
                if rule != "one": u[0] = 1e3
            elif rule == "posfit":                                     # best position rule: mean weight per (block, age), token 0 apart
                u = np.array([W[:, n, 1:t][:, age[1:] == a].mean() for a in age]); u[0] = W[:, n, 0].mean()
            if rule == "real": num[d, n] = (w * 4. ** -real(w, mean)).sum() / (w * 4. ** -mean).sum(); continue
            b = alloc(u, total, cap[:t] if cutonly else np.full(t, 8), ERR); cap[:t] = b if cutonly else cap[:t]; num[d, n] = (w * ERR[b - 1]).sum() / (w * DIR[int(mean) - 1]).sum()
    wn = W[:, :, :].sum(-1); return -.5 * l2((num * wn).sum() / wn.sum()), -.5 * l2((num * wn).sum(0) / wn.sum(0))
if __name__ == "__main__":
    print("damage share by group and block (token 0, current block, older); per query:"); age = np.arange(8)[:, None] - np.arange(T)[None] // 64
    w = W.mean(0) / 64; A = np.stack([w[:, 0], (w * (age == 0))[:, 1:].sum(1), (w * (age > 0))[:, 1:].sum(1)], 1); print((A / A.sum(1, keepdims=True)).round(3).T, "\n  totals", (A.sum(1) / A.sum(1).mean()).round(2), "older, absolute", (A[:, 2] / A.sum(1).mean()).round(3))
    n = np.arange(1, 8); print("  log-log slope of the damage of older tokens against their number, blocks 1..7: %.2f; blocks 2..7: %.2f" % (np.polyfit(l2(n), l2(A[1:, 2]), 1)[0], np.polyfit(l2(n[1:]), l2(A[2:, 2]), 1)[0]))
    byage = np.array([[w[m, 1:][age[m, 1:] == a].mean() if a <= m else np.nan for a in range(8)] for m in range(8)]); print("  weight per token by age (rows: block 1,3,5,7), relative to age 0 of that block:"); print((byage / byage[:, :1])[[1, 3, 5, 7]].round(4))
    print("half relative entropy per block: all tokens %s | after the group (token 0/current/older) split %s" % ([round(float(np.mean([sp(W[d, m, :64 * (m + 1) - 1]) for d in (0, 1)])), 2) for m in range(8)], ""))
    for m in (3, 7):
        t = 64 * (m + 1); pi = np.array([1, 63, t - 64]) / t; ph = A[m] / A[m].sum(); print(f"  block {m}: groups pi {pi.round(3)} phi {ph.round(3)} -> 1/2 D = {.5*(pi*l2(pi/ph)).sum():.3f}; ceiling 1/2 log2(1/phi_old) = {.5*l2(1/ph[2]):.3f}")
    for mean in (3, 4):
        print(f"-- mean {mean} bits: gain of the sum over blocks, then by block")
        for name, a in (("real-valued 1..8, any change", ("real", mean)), ("integer oracle, free to add bits", ("oracle", mean, False, False)), ("integer oracle, cut only, looks at now", ("oracle", mean)), ("integer oracle, cut only, looks at future", ("oracle_future", mean)), ("best position rule, cut only", ("posfit", mean)), ("harness rule pos", ("pos", mean)), ("harness rule first", ("first", mean)), ("harness rule one", ("one", mean)), ("fixed size, pos", ("pos", mean, True))):
            t, b = run(*a); print(f"   {name:42} {t:+.2f} | " + " ".join(f"{x:+.2f}" for x in b))
    q = np.load("damage.npz"); print("coherence of the summed error of the older tokens, |sum|^2 / sum | |^2, by block 1..7, weighted by the network factor and per layer median")
    g2 = g.mean(-1)
    for k in ("coh_diag_3_0", "coh_diag_3_1", "coh_diag_4_0", "coh_diag_4_1", "coh_rot_3_0"):
        c = q[k].mean(0)
        for s in (0, 1):
            if s and k.endswith("_1"): continue
            x = (c[:, s, 1] * g2[:, s, None, None]).sum(0); print("  ", k, "KV"[s], "weighted", (x[1:, 0] / x[1:, 1]).round(2), "median", np.median(c[:, s, 1, 1:, 0] / c[:, s, 1, 1:, 1], 0).round(2))
    pt = q["part"].mean((0, 1, 2)); print("attention of older tokens by block 1..7: mass", pt[1:, 1, 1].round(3), "sum p^2", pt[1:, 1, 0].round(4), "slope of sum p^2 against number:", round(float(np.polyfit(l2(n), l2(pt[1:, 1, 0]), 1)[0]), 2), "| token 0 mass", pt[1:, 0, 1].round(2))
