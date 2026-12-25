"""Integer path on real tensors of Qwen3-1.7B (development articles): added output error per layer.

Maps are fitted on `moments.npz`, which leaves out the test articles tune0 and tune1. Error = ||(out - ref) wo^T||,
all 28 layers, all rows. It is an offline proxy for quality, not a loss.
"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
D = HERE.parent / "realdata"
H = np.ones((1, 1))
while len(H) < 128: H = np.block([[H, H], [H, -H]])
H /= np.sqrt(128)
mom = np.load(D / "moments.npz")
def diag(x): return np.einsum("hii->hi", x)
def shrink(d): return 0.99 * d + 0.01 * d.mean(1, keepdims=True)
rows, tmp = [], Path(tempfile.mkdtemp(dir=HERE))
for kind, bits, art in (("diag", 4, "tune0"), ("diag", 4, "tune1"), ("diag", 3, "tune0"), ("none", 4, "tune0")):
    for L in range(28):
        q, k, v = (np.load(D / f"{art}_L{L:02d}_{x}.npy").astype(np.float32) for x in "qkv")
        wo, T = np.load(D / f"L{L:02d}_wo.npy").astype(np.float32), k.shape[1]
        dv = np.ones((8, 128))
        if kind == "diag":
            sq, sk, sv = (shrink(diag(mom[f"L{L:02d}_{x}"].astype(np.float64))) for x in "qkv")
            w2 = (wo.astype(np.float64) ** 2).sum(0).reshape(16, 128).reshape(8, 2, 128).sum(1)
            dk, dv = (sq / sk) ** 0.25, (shrink(w2) / sv) ** 0.25
            q = (q / np.repeat(dk, 2, 0)[:, None]) @ H; k = (k * dk[:, None]) @ H; v = (v * dv[:, None]) @ H
        np.concatenate([x.astype("<f4").ravel() for x in (q, k, v)]).tofile(tmp / "in")
        p = subprocess.run([HERE / "kvkern/target/release/realcheck", tmp / "in", str(T), str(bits), tmp / "out"],
                           check=True, capture_output=True, text=True)
        o = np.fromfile(tmp / "out", "<f4").reshape(6, 16, T, 128)
        if kind == "diag": o = (o @ H) / np.repeat(dv, 2, 0)[:, None]
        o = o.transpose(0, 2, 1, 3).reshape(6, T, 2048) @ wo.T
        n = lambda a: float(np.linalg.norm(a))
        z = [float(x) for x in p.stdout.split()]
        rows.append(dict(kind=kind, bits=bits, article=art, layer=L, codes=n(o[1] - o[0]) / n(o[0]),
                         **{f"q{a}w{b}": n(o[i] - o[1]) / n(o[0]) for i, (a, b) in enumerate(((8, 8), (15, 8), (8, 16), (15, 16)), 2)},
                         total8=n(o[2] - o[0]) / n(o[0]), zero8=z[0], zero16=z[1]))
    r = rows[-28:]
    f = lambda key: np.array([x[key] for x in r])
    print(kind, bits, "bits", art, "| relative output error of the codes: median %.4f max %.4f" % (np.median(f("codes")), f("codes").max()))
    for key in ("q8w8", "q15w8", "q8w16", "q15w16"):
        ratio = f(key) / f("codes")
        print(f"   added by {key:7s} median {np.median(f(key)):.2e} max {f(key).max():.2e} | added / codes: median {np.median(ratio):.4f} max {ratio.max():.4f} (layer {ratio.argmax()})")
    print("   total error with q8w8 / codes alone: median %.4f max %.4f" % (np.median(f("total8") / f("codes")), (f("total8") / f("codes")).max()),
          "| zero weights: 8 bits %.2f, 16 bits %.2f" % (f("zero8").mean(), f("zero16").mean()), flush=True)
json.dump(rows, open(HERE / "results/realcheck.json", "w"), indent=1)
for x in ("in", "out"): (tmp / x).unlink()
tmp.rmdir()
