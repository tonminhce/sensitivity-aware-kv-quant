from lib import *
for n in ("band_2048_256_14_768_fit_rot", "band_2048_128_16_488_fit_rot"):
    lam = np.load(f"{OUT}{n}_lam.npy"); Z = encode(n, "test"); v = np.square(Z).mean(0); k = (Z ** 4).mean(0) / v ** 2
    q = np.clip(np.floor(Z / .3352), -8, 7); e = np.square((q + .5) * .3352 - Z).mean(0); print(n, "sum of number energies", (lam / L).sum().round(3), "test variance: first 16", v[np.argsort(-lam)[:16]].round(1), "kurtosis", k[np.argsort(-lam)[:16]].round(1))
    o = np.argsort(-lam); c = (lam * e / L)[o]; print("  4-bit noise by group of importance", {f"{a}-{b}": round(float(c[a:b].sum()), 4) for a, b in ((0, 8), (8, 32), (32, 128), (128, 512), (512, 2048))}, "Gaussian guess", round(float((lam / L).sum() * .0117), 4))
    for s in (1.25, 1.5, 2, 3, 4): q = np.clip(np.floor(Z / .3352 / s), -8, 7); e2 = np.square((q + .5) * .3352 * s - Z).mean(0); e = np.minimum(e, e2)
    print("  best step per number (chosen on test, only a diagnosis)", round(float((lam * e / L).sum()), 4), rss())
