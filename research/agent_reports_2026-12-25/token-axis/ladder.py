"""Q3: damage model for long texts. Weight per token by lag from profile.npz (queries 256-511, Keys + Values under `stack`); beyond lag 64 the
measured profile is flat, and its TOTAL grows like (number of old tokens)^g. First token exact on both sides."""
import numpy as np
z = np.load("profile.npz"); L = [0,1,2,4,8,16,32,64,96,128,192,256,384,512]
tot = z["age_shape"].mean(0) + z["age_value"].mean(0); pairs = z["pairs"]
old = tot[:, 7:].sum(1); nold = pairs[:, 7:].sum(1)
g_fit = np.log(old[2] / old[1]) / np.log(nold[2] / nold[1])
per = z["age_shape"][:, 1:, 7:].sum(-1) + z["age_value"][:, 1:, 7:].sum(-1); gs = np.log(per[:, 1] / per[:, 0]) / np.log(nold[2] / nold[1])
print(f"old tokens (lag >= 64): total damage {old[1]*1e3:.2f} at {nold[1]:.0f} tokens, {old[2]*1e3:.2f} at {nold[2]:.0f} tokens: growth exponent g = {g_fit:.2f}; over 56 layer-articles quartiles {np.percentile(gs,[25,50,75]).round(2)}, max {gs.max():.2f}")
print(f"share of old tokens in the damage without token 0: {old[1]/tot[1].sum():.3f} -> {old[2]/tot[2].sum():.3f}")
near = np.concatenate([np.full(b - a, t / (b - a)) for a, b, t in zip(L[:7], L[1:8], tot[2][:7])])   # lags 0..63
E = 4.0 ** -np.arange(0, 9) * 1.0
err = np.array([np.nan, .36, .117, .0355, .0101, .0027, .00067, .00017, .000042])
def weights(n, g, block):
    """mean weight of each block of `block` tokens by age, for a query in the middle of the newest block; n tokens"""
    w = np.empty(n); w[:64] = near[:n] if n < 64 else near; m = n - 64; w[64:] = old[2] * (m / nold[2]) ** g / m
    k = n // block; q = np.zeros(k)
    # queries sit at every place of the newest block: age 0 holds lags 0..r, age a holds a*block + r - (block-1) ..
    for r in range(block):
        c = np.concatenate([[0], np.cumsum(w), [w.sum()] * block]); edge = np.minimum(np.concatenate([[0], r + 1 + block * np.arange(k)]), n)
        q += np.diff(c[edge])
    return q / block      # sum over tokens of a block
def fill(q, block, B, floor=1, cap=8, lo=None, hi=None):
    k = len(q); bits = np.full(k, floor) if lo is None else lo.copy(); hi = np.full(k, cap) if hi is None else hi
    left = B * k - bits.sum(); steps = sorted(((-(q[i]) * (err[b] - err[b + 1]), b, i) for i in range(k) for b in range(bits[i], hi[i])))
    frac = bits.astype(float); d = q * err[bits]
    for gain, b, i in steps:
        t = min(1.0, left);
        if t <= 1e-9: break
        frac[i] += t; d[i] += gain * t; left -= t      # a part of a block may get the bit
    return frac, d.sum()
if __name__ == "__main__":
    print("\npredicted damage of the age ladder / uniform width of the same bytes (first token exact in both); model only, no KL")
    print(f"{'g':>5} {'T':>6} {'old share':>9} {'block':>5} {'B':>2} | {'ladder':>7} {'new':>6} {'old':>6} {'floor B at B+.125':>18} | bits of age 0,1,2,4 / oldest | bits gained")
    for g in (g_fit, 0.5, 1.0):
        for n in (512, 4096, 32768):
            for block in (64, 16):
                q = weights(n, g, block); u = q.sum(); k = len(q)
                for B in (2, 3, 4):
                    f, d = fill(q, block, B); ref = u * err[B]
                    flat = q.copy(); flat[1:] = q[1:].mean(); fn, _ = fill(flat, block, B)
                    e = lambda f: np.interp(f, np.arange(1, 9), err[1:])
                    dn = (q * e(fn)).sum(); lo = np.full(k, 1); hi = np.full(k, 8); lo[0] = hi[0] = B; fo, do = fill(q, block, B, lo=lo, hi=hi)
                    ff, df = fill(q, block, B + .125, floor=B); mix = u * (.875 * err[B] + .125 * err[B + 1])
                    if block == 64 or B == 3: print(f"{g:5.2f} {n:6} {q[64//block:].sum()/u:9.2f} {block:5} {B:2} | {d/ref:7.2f} {dn/ref:6.2f} {do/ref:6.2f} {df/mix:18.2f} | {' '.join(f'{f[min(i,k-1)]:.1f}' for i in (0,1,2,4))} / {f[-1]:.1f} | {np.log(ref/d)/2/np.log(2):.2f}")
