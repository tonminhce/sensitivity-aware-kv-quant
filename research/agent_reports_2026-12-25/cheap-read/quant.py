"""Real codes for the shared numbers of the test tokens: 4 bits for all as in split_arm.py, or bits by variance with the 16-state trellis. args: name bits..."""
import sys; from lib import *
R5 = S + "round5/"; sys.path.insert(0, R5)
def rotate(name, split):
    "Principal axes inside every group of numbers with the same readers; the reading pattern does not change."
    E = np.load(f"{OUT}{name}_E.npy"); R = len(E); Z = encode(name, split); G = np.zeros((R, R), np.float32); K = np.zeros((R, R), np.float32); use = np.zeros((L, R), bool)
    for a in range(0, len(Z), C): z = Z[a:a + C].astype(np.float32); G += z.T @ z / len(Z)
    Z = z = None
    for l in range(L): b = np.load(Bf(name, l)); K += b.T @ b; use[l] = np.abs(b).max(0) > 0
    M = np.zeros((R, R), np.float32); Mi = M.copy(); lam = np.zeros(R); _, group = np.unique(use, axis=1, return_inverse=True)
    for g in np.unique(group):
        i = np.flatnonzero(group == g); k, W = np.linalg.eigh(K[np.ix_(i, i)].astype(np.float64)); k = k.clip(1e-9); r = W * k ** .5; e, U = np.linalg.eigh(r.T @ G[np.ix_(i, i)] @ r); e, U = e[::-1], U[:, ::-1]
        M[np.ix_(i, i)] = W / k ** .5 @ U * np.sqrt(e.clip(1e-9)); Mi[np.ix_(i, i)] = np.linalg.inv(M[np.ix_(i, i)].astype(np.float64)); lam[i] = e
    for l in range(L): np.save(Bf(name + "_rot", l), np.load(Bf(name, l)) @ M)
    np.save(f"{OUT}{name}_rot_E.npy", Mi @ E @ Mi.T); np.save(f"{OUT}{name}_rot_lam.npy", lam); np.save(f"{OUT}{name}_rot_use.npy", use)
if __name__ == "__main__":
    name = sys.argv[1]
    if name != "V":
        if not os.path.exists(f"{OUT}{name}_rot_lam.npy"): rotate(name, name.rsplit("_", 1)[1])
        name += "_rot"; lam = np.load(f"{OUT}{name}_lam.npy"); Z = encode(name, "test")
    else: lam = np.load(OUT + "lam.npy"); Z = encode(name, "test") / np.sqrt(lam)
    back = np.sqrt(lam).astype(np.float32) if name == "V" else np.float32(1)
    print(name, "R", len(lam), "exact numbers: left", round(left(name, Z=Z * back).sum(), 4), rss(), flush=True)
    q = np.clip(np.floor(Z / .3352), -8, 7); print(f"  4 bits for all {4*len(lam)} bits: left {left(name, Z=(q + .5) * np.float32(.3352) * back).sum():.4f}", flush=True); q = None
    import torch, trellis, fastpath; from concurrent.futures import ThreadPoolExecutor; torch.set_num_threads(1); fastpath.POOL = ThreadPoolExecutor(1)
    one = torch.from_numpy(np.load(R5 + "one_bit.npy")); old = trellis.levels; trellis.levels = lambda m, b, dev: one if b == 1 else old(m, b, dev)
    tcq = np.load("tcq.npy", allow_pickle=True).item(); f = np.array([tcq[k] for k in range(6)]); order = np.argsort(-lam)
    for B in map(int, sys.argv[2:]):
        drop = np.concatenate([(f[k] - f[k + 1]) * lam for k in range(5)]); b = np.bincount(np.argsort(-drop)[:B] % len(lam), minlength=len(lam)); i = order[b[order] > 0]; res = []
        for scaled in (0, 1):
            Y = np.zeros_like(Z)
            for a in range(0, len(i), 128):
                j = i[a:a + 128]; z = Z[:, j]; g = np.exp2(np.round(np.log2(np.sqrt((z ** 2).mean(1, keepdims=True))) * 4) / 4) if scaled else np.float32(1)  # a 4-bit scale per 128 numbers
                w = b[j].tolist(); at = fastpath.run(trellis, torch.from_numpy(z / g), w, 4, weight=torch.from_numpy((lam[j] / lam[j].mean()).astype(np.float32))).numpy()
                Y[:, j] = np.stack([trellis.levels(4, x, torch.device("cpu")).numpy()[at[:, c]] for c, x in enumerate(w)], 1) * g
            res.append(f"{B + (4 + 4 * scaled) * -(-len(i) // 128)} bits left {left(name, Z=Y * back).sum():.4f}")
        print(f"  by variance, trellis: numbers {len(i)}, no scale: {res[0]} | scale per 128 numbers: {res[1]}", rss(), flush=True)
