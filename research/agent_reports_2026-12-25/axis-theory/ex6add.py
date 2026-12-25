"""How well does the additive single-tensor table (ex6, 3 tuning articles) + 4^-b + exact DP predict the measured KL gain (ex9, 12 articles)? Then the same for the two unseen models."""
import json, sys, numpy as np
from axis import E, U, sp
sys.path.insert(0, "/private/tmp/claude-501/s/395372284326/scratchpad/stack2")
B6 = (2, 3, 4, 8); B = (2, 3, 4, 5, 6, 8)
def allocate(cost, bits, mean_bits):  # copy of explore_allocation.allocate
    n = len(cost); budget = round(mean_bits * n); best, back = np.full(budget + 1, np.inf), []; best[0] = 0.
    for row in cost:
        o = np.full((len(bits), budget + 1), np.inf)
        for a, b in enumerate(bits): o[a, b:] = best[: budget + 1 - b] + row[a]
        back.append(o.argmin(0)); best = o.min(0)
    used, p = budget, []
    for c in reversed(back): a = c[used]; p.append(a); used -= bits[a]  # column index, not bits
    return p[::-1]
def tab(m, case):
    old = json.load(open(E + f"ex6_{m}.json"))["measured"][case]
    t = np.array([[[c[str(b)] for b in B6] for c in row] for row in old])                      # [layer, side, 4]
    five = np.sqrt(t[..., 2] * t[..., 2] / 16)[..., None] * .5 + .5 * (t[..., 2] / 4)[..., None]
    lo = np.log2(t); g = lambda b: 2 ** (lo[..., 2] + (lo[..., 3] - lo[..., 2]) * (b - 4) / 4)   # log-linear between 4 and 8
    return np.stack([t[..., 0], t[..., 1], t[..., 2], g(5), g(6), t[..., 3]], -1)
def gains(t, bits=B):
    out = {}; n = t.shape[0]; f = t.reshape(2 * n, -1)
    for b, us in U.items():
        u = {x: sum(t[:, s, bits.index(int(y))].sum() for s, y in enumerate(x.split(","))) for x in us}
        best = min(u.values()); a = allocate(f, bits, b); dp = sum(f[i, j] for i, j in enumerate(a))
        out[b] = dict(best=min(u, key=u.get), kv=.5 * np.log2(u[us[0]] / best), dp=.5 * np.log2(best / dp), uni=1e3 * best)
    return out
if __name__ == "__main__":
    cases = {"paper": "none,none", "mid": "none,none:mid+clip", "rot": "rot,rot:mid+clip", "diag": "diag,diag:mid+clip"}
    for m in ("qwen3-1.7b", "phi4-mini", "smollm3-3b", "qwen3-4b"):
        for q, c in cases.items():
            t = tab(m, c); g = gains(t); i4 = 2
            print(f"{m:11} {q:5} spread@4 layerxKV {sp(t[..., i4].ravel()):.2f} kv {sp(t[..., i4].mean(0)):.3f} layer|kv {np.mean([sp(t[:, s, i4]) for s in (0, 1)]):.3f} logK/V {np.log2(t[:,0,i4].sum()/t[:,1,i4].sum()):+.2f} | " + " | ".join(f"b={b} best {v['best']} kv {v['kv']:.2f} dp {v['dp']:.2f} KLsum {v['uni']:.1f}" for b, v in g.items()) + f" | mean dp {np.mean([v['dp'] for v in g.values()]):.2f}")
