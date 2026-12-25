"""Bases for n blocks of layers with R numbers each: basis file with V [28, 1024, R], rms [n, R]. python blocks.py B n R"""
import sys; from common import *
B, n, R = map(int, sys.argv[1:]); args = sys.argv; sys.argv = ["cheap.py", "none"]; exec(open("cheap.py").read().split('if sys.argv[1] == "prev"')[0].replace("offset(64)", f"offset({B})")); V, rms = [], []
K = [lambda l=l: keys("fit", l)[:28, 1:].flatten(0, 1) for l in range(L)]; e = 0
for a in range(n):
    ls = [l for l in range(L) if l * n // L == a]; v = pca([K[l] for l in ls], R); z = sum(K[l]() @ d for l, d in zip(ls, v)); rms.append(z.pow(2).mean(0).sqrt()); V += v
    z = sum(keys("test", l)[:, 1:].flatten(0, 1) @ d for l, d in zip(ls, v)); e += float(z.pow(2).sum()) / 5110 / L
print(args[1:], "held-out explained", round(e, 3), "peak MB", __import__("resource").getrusage(0).ru_maxrss >> 20, flush=True); torch.save({"V": torch.stack(V).half(), "rms": torch.stack(rms)}, f"blocks_{B}_{n}_{R}.pt")
