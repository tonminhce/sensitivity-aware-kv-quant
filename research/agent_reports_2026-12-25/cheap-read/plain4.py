"""Plain PCA with 4 bits for all as in split_arm.py (step .3352 x fit rms), and with the best step per number from the other five articles."""
from lib import *
lam = np.load(OUT + "lam.npy"); s = np.sqrt(lam); Z = encode("V", "test"); fold = (np.arange(len(Z)) // 511) % 2; q = lambda z, st: (np.clip(np.floor(z / st), -8, 7) + .5) * st
A = q(Z, .3352 * s); B = np.empty_like(Z); G = np.float32([.8, 1, 1.25, 1.6, 2, 2.6, 3.5, 5])
for k in (0, 1):
    z = Z[fold != k]; sd = np.sqrt((z ** 2).mean(0)); n = np.stack([np.square(q(z, .3352 * sd * g) - z).mean(0) for g in G]); st = .3352 * sd * G[n.argmin(0)]; B[fold == k] = q(Z[fold == k], st)
sc = np.arange(4096)
for R in (256, 512, 1024, 2048, 4096): print(R, 4 * R, "bits: now", *(round(float(left("V", Z=(Y * (sc < R)).astype(np.float32)).sum()), 4) for Y in (A,)), "best step", round(float(left("V", Z=(B * (sc < R)).astype(np.float32)).sum()), 4), "exact", round(float(left("V", Z=(Z * (sc < R)).astype(np.float32)).sum()), 4), rss(), flush=True)
