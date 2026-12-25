"""Upper bound of any fixed linear denoiser after the read: fitted on the odd rows of the SCORED text, best lambda in hindsight, scored on its even rows."""
import numpy as np, t2
for bits in (2, 3):
    R = {}
    for l in (0, 4, 9, 13, 18, 22, 27):
        c = np.load(t2.HERE / f"cache/main_{l:02d}.npz"); q, k, v = (t2.ld(f"tune1_L{l:02d}_{x}.npy") for x in "qkv"); wo = t2.ld(f"L{l:02d}_wo.npy")
        O = t2.attend(q, k, v); X = t2.attend(q, c[f"3_{bits}_k"].astype(np.float32), c[f"3_{bits}_v"].astype(np.float32)); a, b = np.arange(33, 512, 2), np.arange(256, 512, 2)
        e = lambda Y: (((Y - O[b]) @ wo.T) ** 2).sum(); e0 = e(X[b]); r = []  # noqa: E731
        for mode in ("scalar", "head", "full"):
            best = 9
            for lam in (.01, .03, .1, .3, 1, 3, 10, 30, 100):
                Y = X[b].copy()
                for s in ([slice(0, 2048)] if mode == "full" else [slice(h * 128, h * 128 + 128) for h in range(16)]):
                    A, D = X[a][:, s], (O - X)[a][:, s]
                    if mode == "scalar": Y[:, s] += X[b][:, s] * (A * D).sum() / (A * A).sum(); continue
                    G = A @ A.T; Y[:, s] += X[b][:, s] @ (A.T @ np.linalg.solve(G + lam * np.trace(G) / min(A.shape) * np.eye(len(G)), D))
                best = min(best, e(Y) / e0)
            r.append(best)
        R[l] = r
    x = np.log(np.array(list(R.values()))); print(bits, "bits: ratio scalar / head / full", np.exp(x.mean(0)).round(3), {l: np.round(r, 2).tolist() for l, r in R.items()})
