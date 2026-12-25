"""Cheaper readers: every head reads only its best m of the R shared numbers; blocks of layers with their own numbers. Energy left, B = 64."""
import time; from common import *; t0 = time.time()
b = torch.load("basis_64_1024.pt"); lam = b["rms"].pow(2); total = 1.0  # every layer has weighted energy 1 per token on fit
C = torch.stack([(v.float().view(8, 128, -1).pow(2).sum(1) * lam) for v in b["V"]])  # [28, 8, R] energy of head h explained by number j (fit)
print("fit energy left, all heads read the first m:", {m: round(1 - float(C[:, :, :m].sum()) / L, 3) for m in (64, 128, 256, 512, 1024)})
for R in (256, 512, 1024):
    s = C[:, :, :R].sort(dim=2, descending=True)[0].cumsum(2); s4 = C[:, :, :R].view(L, 8, R // 16, 16).sum(3).sort(dim=2, descending=True)[0].cumsum(2)
    print(f"R={R}: a head reads its best m", {m: round(1 - float(s[:, :, m - 1].sum()) / L, 3) for m in (32, 64, 128, 256) if m <= R}, "in runs of 16", {m: round(1 - float(s4[:, :, m // 16 - 1].sum()) / L, 3) for m in (32, 64, 128, 256) if m <= R})
V = b["V"].float().view(L, 8, 128, -1); hf = [(V[:, :, [c for c in range(128) if c % 64 < f]].pow(2).sum((0, 1, 2)) * lam).sum() / (V.pow(2).sum((0, 1, 2)) * lam).sum() for f in (8, 16, 24, 32, 40)]
print("share of the explained energy (weighted coordinates) in frequencies below 8, 16, 24, 32, 40:", " ".join(f"{float(x):.4f}" for x in hf)); del V, C
import sys; sys.argv = ["cheap.py", "none"]; exec(open("cheap.py").read().split('if sys.argv[1] == "prev"')[0])
cut = lambda x: x[:, 1:].flatten(0, 1); K = [lambda l=l: cut(keys("fit", l)[:28])[::2] for l in range(L)]
for n, R in ((1, 256), (2, 128), (2, 256), (4, 64), (4, 256), (7, 256)):
    e = 0
    for a in range(n):
        ls = range(a * L // n, (a + 1) * L // n); V = pca([K[l] for l in ls], R); z = 0; s = 0
        for l, v in zip(ls, V): x = cut(keys("test", l)); z = z + x @ v; s += float(x.pow(2).sum())
        e += (s - float(z.pow(2).sum())) / 5110 / L
        tot = s
    print(f"{n} blocks of layers, {R} numbers each (stored {n * R}, read {R}): held-out energy left {e:.3f} (not divided by the test energy) {time.time() - t0:.0f}s", flush=True)
