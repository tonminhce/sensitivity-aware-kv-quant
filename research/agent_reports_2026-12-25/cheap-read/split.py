"""Best split of a byte budget between shared numbers and codes per layer, on held-out energies. White map: error = eps(b) x energy left."""
from lib import *
sel = np.load(OUT + "sel.npz"); tot = sel["tot"].sum(); lam = np.load(OUT + "lam.npy"); lt = np.load(OUT + "lam_test.npy"); tcq = np.load("tcq.npy", allow_pickle=True).item(); f = np.array([tcq[k] for k in range(7)])
def D(b): return np.exp(np.interp(b, range(7), np.log(f)))  # codes per layer, b bits per Value on average
def alloc(var, water): return np.array([np.flatnonzero(v * (f[:-1] - f[1:]) >= water)[-1] + 1 if v * (f[0] - f[1]) >= water else 0 for v in var])
R = np.arange(0, 4097, 64); cum = np.concatenate([[0], np.cumsum(lt)])
print("energy per number against the average left per coordinate (test):"); 
for r in (256, 512, 1024, 2048, 3072, 4096): a = lt[max(0, r - 64):r].mean(); e = (tot - cum[r]) / N; print(f"  R={r}: number {a:.2e}  left {e:.2e}  ratio {a/e:.1f}  (4 bits pay above {8*np.log(2):.1f}, 2 bits above {4*np.log(2):.1f}, 1 bit above {2*np.log(2)/(1-f[1]):.1f})")
def total(shared_bits, noise_left, T): b = (T - shared_bits) / N; return D(b) * noise_left / tot if b >= 0 else 9
rule4 = next((r for r in R[1:] if lt[r - 64:r].mean() * (1 - f[4]) < 8 * np.log(2) * (tot - cum[r]) / N), 4096); print("rule, 4 bits for all: stop at R =", rule4)
print("bits per Value in all | 4 bits: best R, error | R=256, 1024, 4096 | by variance: shared bits, numbers, error")
for v in (.25, .5, .75, 1, 1.5, 2, 2.5, 3):
    T = v * N; one = [total(4 * r, tot - cum[r] + f[4] * cum[r], T) for r in R]; r = R[int(np.argmin(one))]
    fixed = [round(one[int(x / 64)], 4) for x in (0, 256, 1024, 4096)]; best = (9,)
    for w in np.geomspace(1e-5, 3e-1, 60):
        b = alloc(lam, w); best = min(best, (total(b.sum(), tot - ((1 - f[b]) * lt).sum(), T), int(b.sum()), int((b > 0).sum()), w))
    print(f"  {v:4}: R={r} {min(one):.4f} | none {fixed[0]}  256 {fixed[1]}  1024 {fixed[2]}  4096 {fixed[3]} | {best[1]} bits, {best[2]} numbers, {best[0]:.4f}")
e = (tot - cum[-1]) / N; b = alloc(lam, 2 * np.log(2) * (tot - cum[4096]) / N); print("rule by variance: bits", b.sum(), "numbers", (b > 0).sum(), np.bincount(b))
