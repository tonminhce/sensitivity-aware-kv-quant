"""Real codes for the shared numbers with scales measured on text the axes have not seen. Two folds of the ten test articles: scale per number and bit count from five, score on the other five.
args: name bits...; name = V or a banded code (its _rot files must exist, see quant.py)"""
import sys; from lib import *; import quant
R5 = S + "round5/"; import torch, trellis, fastpath; from concurrent.futures import ThreadPoolExecutor; torch.set_num_threads(1); fastpath.POOL = ThreadPoolExecutor(1)
one = torch.from_numpy(np.load(R5 + "one_bit.npy")); old = trellis.levels; trellis.levels = lambda m, b, dev: one if b == 1 else old(m, b, dev); cpu = torch.device("cpu")
G = np.array([.8, 1, 1.25, 1.6, 2, 2.6, 3.5], np.float32); BM = 5
def tcq(z, w, weight=None):
    at = fastpath.run(trellis, torch.from_numpy(np.ascontiguousarray(z)), list(w), 4, weight=weight).numpy(); return np.stack([trellis.levels(4, int(x), cpu).numpy()[at[:, c]] for c, x in enumerate(w)], 1)
def curves(z):  # noise per number at 0..5 bits with its best scale; z [T, R] of unit variance
    e = np.ones((BM + 1, z.shape[1]), np.float32); g = np.ones((BM + 1, z.shape[1]), np.float32); z = z[::2]
    for b in range(1, BM + 1):
        n = np.stack([np.concatenate([np.square(tcq(z[:, a:a + 128] / s, [b] * z[:, a:a + 128].shape[1]) * s - z[:, a:a + 128]).mean(0) for a in range(0, z.shape[1], 128)]) for s in G]); k = n.argmin(0); g[b], e[b] = G[k], np.minimum(n.min(0), e[b - 1] * .98)
    return e, g
if __name__ == "__main__":
    name = sys.argv[1]
    if name == "V": lam = np.load(OUT + "lam.npy"); s0 = np.sqrt(lam)
    else:
        if not os.path.exists(f"{OUT}{name}_rot_lam.npy"): quant.rotate(name, "fit")
        name += "_rot"; lam = np.load(f"{OUT}{name}_lam.npy"); s0 = np.float32(1)
    Z = encode(name, "test") / s0; print(name, "exact:", round(left(name, Z=Z * s0).sum(), 4), "sum of number energies", round(float(lam.sum() / L), 3), flush=True); fold = (np.arange(len(Z)) // 511) % 2; order = np.argsort(-lam); R = len(lam)
    f = lambda Y: round(float(left(name, Z=Y * s0).sum()), 4)
    cal = []; Y1, Y2 = np.empty_like(Z), np.empty_like(Z)
    for k in (0, 1):
        z = Z[fold != k]; sd = np.sqrt((z ** 2).mean(0)); e, g = curves(z / sd); cal.append((sd, e, g)); t = Z[fold == k]
        Y1[fold == k] = (np.clip(np.floor(t / sd / .3352), -8, 7) + .5) * np.float32(.3352) * sd
        n = np.stack([np.square((np.clip(np.floor(z / sd / .3352 / s), -8, 7) + .5) * .3352 * s - z / sd).mean(0) for s in G]); st = G[n.argmin(0)] * np.float32(.3352) * sd; Y2[fold == k] = (np.clip(np.floor(t / st), -8, 7) + .5) * st
    print(f"  4 bits for all, {4*R} bits: scale from unseen text {f(Y1)}, best step per number {f(Y2)}", rss(), flush=True); Y1 = Y2 = None
    lead = order[:16]; print("  noise of the 16 leading numbers at 3, 4, 5 bits", cal[0][1][3:, lead].mean(1).round(4), "of the others", cal[0][1][3:, order[16:]].mean(1).round(4), "scale of the last 256", cal[0][0][order[-256:]].mean().round(2))
    for B in map(int, sys.argv[2:]):
        Y = np.zeros_like(Z); used = []
        for k, (sd, e, g) in enumerate(cal):
            w0 = lam * sd ** 2; drop = np.concatenate([(e[b] - e[b + 1]) * w0 for b in range(BM)]); b = np.bincount(np.argsort(-drop)[:B] % R, minlength=R); i = order[b[order] > 0]; used.append(len(i)); ar = np.arange(R); sc = g[b, ar] * sd
            for a in range(0, len(i), 128):
                j = i[a:a + 128]; w = (w0[j] * g[b[j], j] ** 2); Y[np.ix_(np.flatnonzero(fold == k), j)] = tcq(Z[np.ix_(np.flatnonzero(fold == k), j)] / sc[j], b[j], torch.from_numpy((w / w.mean()).astype(np.float32))) * sc[j]
        print(f"  by variance, trellis, {B + 4 * -(-max(used) // 128)} bits, numbers {used}: left {f(Y)}", rss(), flush=True)
