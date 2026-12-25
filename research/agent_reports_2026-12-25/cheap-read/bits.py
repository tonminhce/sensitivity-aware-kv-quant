"""Bits per shared number and the split of a byte budget. All energies are held-out (test articles), weighted by the output projection.
Shared number j: variance lt[j] on test, axes and scales from fit. Codes per layer: noise eps(b) of a Gaussian code times the energy left per coordinate."""
from lib import *
R = 4096; sel = np.load(OUT + "sel.npz"); tot = sel["tot"].sum(); CT = np.load(OUT + "CT.npy"); lam = np.load(OUT + "lam.npy"); lt = np.diag(CT).copy()
gain = 2 * sel["PV"].sum((0, 1)) - lt  # V is orthonormal, so number j removes gain[j] = lt[j] up to sampling of the axes
print("orthonormal check", float(abs(gain - lt).max() / lt.max()), "energy left", {r: round(1 - gain[:r].sum() / tot, 4) for r in (256, 1024, 4096)})
print("fit/test variance ratio", {r: round(float(lam[r - 64:r].sum() / lt[r - 64:r].sum()), 3) for r in (64, 256, 1024, 2048, 4096)})
# noise of one number of variance 1 at b bits
uni = {0: 1, 1: .3634, 2: .1188, 3: .03744, 4: .01154, 5: .003495, 6: .001041, 7: .000304, 8: .0000877}  # best uniform quantizer of a Gaussian (Max 1960 / Jayant and Noll); checked below
g = np.random.default_rng(0).standard_normal(200000).astype(np.float32)
def noise(b, s): q = (np.clip(np.floor(g / s), -2 ** (b - 1), 2 ** (b - 1) - 1) + .5) * s; return float(np.square(g - q).mean())
chk = {b: min(noise(b, s) for s in np.geomspace(.01, 2.2, 160)) for b in range(1, 7)}; print("uniform, measured", {b: round(v, 5) for b, v in chk.items()}); uni.update(chk)
tcq = {0: 1.}; tcq.update({1: .2885, 2: .0781, 3: .0207, 4: .0055, 5: .00143})  # placeholder, replaced by trellis measurement if present
if os.path.exists("tcq.npy"): tcq = dict(np.load("tcq.npy", allow_pickle=True).item())
ideal = lambda b: 4. ** -b
def greedy(var, bits, eps, bmax=6):
    "Integer bits per number, by the largest fall of error per bit."
    b = np.zeros(len(var), int); f = np.array([eps[k] for k in range(bmax + 1)]); drop = np.concatenate([[(-np.diff(f))[k] * var for k in range(bmax)]]); order = np.argsort(-drop, axis=None)[:bits]
    np.add.at(b, order % len(var), 1); return b  # gains fall with the bit number, so the order inside a number is right
for name, eps in (("uniform", uni), ("trellis", tcq)):
    print("\n" + name, "| shared code alone: bits per token, numbers used, energy left (test)")
    for r in (256, 1024, 4096): print(f"  4 bits for all, R={r}: {4*r} bits  left {1 - (gain[:r] - eps[4]*lt[:r]).sum()/tot:.4f}")
    for B in (512, 1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384):
        b = greedy(lam, B, eps); e = np.array([eps[k] for k in b]); print(f"  by variance {B:6d} bits  numbers {(b>0).sum():5d}  left {1 - ((1-e)*lt).sum()/tot:.4f}   bits used {np.bincount(b).tolist()}")
