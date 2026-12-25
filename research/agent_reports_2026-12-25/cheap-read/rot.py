"""PCA axes from the fitted span, then held-out energy left when each layer (or head) reads its own s numbers of the 4,096."""
import sys; from lib import *
R = 4096; n = f"pca{R}_prep"
def eigh(M): e, U = np.linalg.eigh(M); return e[::-1].copy(), U[:, ::-1].copy()
if not os.path.exists(OUT + "V_E.npy"):
    Z = encode(n, "fit"); Cz = np.zeros((R, R), np.float32)
    for a in range(0, len(Z), C): z = Z[a:a + C].astype(np.float32); Cz += z.T @ z / len(Z)
    Z = z = None; K = np.zeros((R, R), np.float32)
    for l in range(L): b = np.load(Bf(n, l)); K += b.T @ b
    k, W = eigh(K); K = None; W *= np.sqrt(k); Cz = Cz @ W; Cz = W.T @ Cz; lam, U = eigh(Cz); Cz = None; W /= k; M = W @ U; W = U = None
    for l in range(L): np.save(Bf("V", l), np.load(Bf(n, l)) @ M)
    np.save(OUT + "V_E.npy", np.eye(R, dtype=np.float32)); np.save(OUT + "lam.npy", lam); print("axes", rss(), flush=True)
lam = np.load(OUT + "lam.npy")
Z = encode("V", "test"); CT = Z.T @ Z / len(Z); np.save(OUT + "CT.npy", CT); hl = np.diag(CT).copy(); np.save(OUT + "lam_test.npy", hl)
PV = np.zeros((L, H, R), np.float32); E2 = np.zeros((L, H, R), np.float32); tot = np.zeros((L, H))
for l in range(L):
    x = X("test", l); V = np.load(Bf("V", l)); P = x.T @ Z / len(Z); tot[l] = np.einsum("td,td->d", x, x).reshape(H, d).sum(1) / len(x)
    PV[l] = (P * V).reshape(H, d, R).sum(1); E2[l] = np.square(V).reshape(H, d, R).sum(1) * lam
np.savez(OUT + "sel.npz", PV=PV, E2=E2, tot=tot)
def err(mask):  # mask [28 or 224, R]
    e = np.zeros((L, H)); u = len(mask) // L
    for l in range(L):
        V = np.load(Bf("V", l)).reshape(H, d, R)
        for h in range(H):
            i = np.flatnonzero(mask[l * u + (h if u > 1 else 0)]); v = V[h][:, i]; e[l, h] = tot[l, h] - 2 * PV[l, h, i].sum() + np.vdot(v @ CT[np.ix_(i, i)], v)
    return e.sum() / tot.sum()
def top(E, s, block=1):
    F = E.reshape(len(E), -1, block).sum(-1); m = np.zeros(F.shape, bool); np.put_along_axis(m, np.argsort(-F, 1)[:, :s // block], True, 1); return np.repeat(m, block, 1)
print("plain", {r: round(err(np.arange(R)[None].repeat(L, 0) < r), 4) for r in (128, 256, 512, 1024, 2048, 4096)}, rss(), flush=True)
for s in (128, 256, 512, 1024, 1536):
    print(s, "layer", round(err(top(E2.sum(1), s)), 4), "head", round(err(top(E2.reshape(-1, R), s)), 4), "head, runs of 32", round(err(top(E2.reshape(-1, R), s, 32)), 4), rss(), flush=True)
