"""Free sources of Keys: (a) previous token, (b) the shared Value code that is stored anyway, (c) one code for Keys and Values. Chunk frame B = 64, held-out weighted energy left."""
import sys, time; from common import *
M = torch.load("moments.pt"); ang = offset(64)[:, None] * TH; t0 = time.time()
def keys(t, l): x = rot(undone(t, l) - M["mean"][l][:, None], ang); return (torch.einsum("whtc,hcd->wthd", x, M["S"][l]) * M["scale"][l]).flatten(2)  # [w, 512, 1024]
def values(t, l, c={}):
    x = torch.from_numpy(np.load(f"{D}{t}_v_L{l:02d}.npy", mmap_mode="r").astype(np.float32))
    if l not in c:
        wo = torch.from_numpy(np.load(f"{D}../realdata/L{l:02d}_wo.npy").astype(np.float32)); w = wo.pow(2).sum(0).view(8, 2, 128).sum(1).sqrt()
        m = x[:, :, 1:].mean((0, 2)); c[l] = m, w, float((x.shape[0] * 511 / ((x[:, :, 1:] - m[:, None]) * w[:, None]).pow(2).sum()) ** .5)
    m, w, s = c[l]; return ((x - m[:, None]) * w[:, None] * s).transpose(1, 2).flatten(2)
def pca(parts, R, it=2):  # parts: functions that give [n, d]
    n = len(parts[0]()); Q = torch.linalg.qr(torch.randn(n, R + R // 8, generator=torch.Generator().manual_seed(1)))[0]
    for _ in range(it): Q = torch.linalg.qr(sum(y @ (y.T @ Q) for y in (x() for x in parts)))[0]
    V = [x().T @ Q for x in parts]; e, U = torch.linalg.eigh(sum((v.T @ v).double() for v in V)); e, U = e.flip(0)[:R], U.flip(1)[:, :R]
    return [v @ (U / e.sqrt()).float() for v in V]
if sys.argv[1] == "prev":
    a = {k: 0 for k in ("scalar", "layer basis", "head matrix")}; tot = 0; hf = 0
    for l in range(0, L, 3):
        f, g = keys("fit", l).unflatten(-1, (8, 128)), keys("test", l).unflatten(-1, (8, 128)); y, x, Y, X = f[:, 2:], f[:, 1:-1], g[:, 2:], g[:, 1:-1]
        s = (x * y).sum((0, 1, 3)) / x.pow(2).sum((0, 1, 3)); e = float(Y.pow(2).sum()); tot += e
        a["scalar"] += float((Y - s[:, None] * X).pow(2).sum())
        for h in range(8):
            A, C = x[:, :, h].flatten(0, 1), y[:, :, h].flatten(0, 1); G = A.T @ A; G += .01 * G.diagonal().mean() * torch.eye(128); w = torch.linalg.solve(G, A.T @ C); a["head matrix"] += float((Y[:, :, h] - X[:, :, h] @ w).pow(2).sum())
    print("previous token, energy left:", {k: round(v / tot, 3) for k, v in a.items() if v}, f"{time.time() - t0:.0f}s")
if sys.argv[1] == "joint":
    R, tr = int(sys.argv[2]), 28; cut = lambda x: x[:, 1:].flatten(0, 1)
    K = [lambda l=l: cut(keys("fit", l)[:tr]) for l in range(L)]; V = [lambda l=l: cut(values("fit", l)[:tr]) for l in range(L)]
    def left(Dk, Dv, name, zs=None):
        zk = sum(cut(keys("test", l)) @ Dk[l] for l in range(L)) if Dk else 0; zv = sum(cut(values("test", l)) @ Dv[l] for l in range(L)) if Dv else 0; return zk + zv
    def energy(z, Dk, rs): 
        o = {}
        for r in rs: a = [((x := cut(keys("test", l))) - z[:, :r] @ Dk[l][:, :r].T).pow(2).sum() / x.pow(2).sum() for l in range(L)]; o[r] = round(float(sum(a)) / L, 3)
        return o
    def energyv(z, Dv, rs): return {r: round(sum(float(((x := cut(values("test", l))) - z[:, :r] @ Dv[l][:, :r].T).pow(2).sum() / x.pow(2).sum()) for l in range(L)) / L, 3) for r in rs}
    rs = [r for r in (256, 512, 1024, 2048) if r <= R]
    Dv = pca(V, R); zf = sum(x() @ d for x, d in zip(V, Dv)); zt = left(None, Dv, ""); print("Values alone: Value energy left", energyv(zt, Dv, rs), f"{time.time() - t0:.0f}s", flush=True)
    for lam in (.03, .3):  # Keys from the Value code: ridge regression on the whitened numbers
        o = {}
        for r in rs:
            z, w = zf[:, :r] / zf[:, :r].pow(2).mean(0).sqrt(), zt[:, :r] / zf[:, :r].pow(2).mean(0).sqrt(); G = torch.linalg.inv(z.T @ z / len(z) + lam * r / len(z) * torch.eye(r)); a = 0
            for l in range(L): x = cut(keys("test", l)); a += float((x - w @ (G @ (z.T @ K[l]() / len(z)))).pow(2).sum() / x.pow(2).sum()) / L
            o[r] = round(a, 3)
        print(f"Keys read from the stored Value code (ridge {lam}): Key energy left", o, f"{time.time() - t0:.0f}s", flush=True)
    del zf
    for al in (1.,):  # one code for both
        J = pca(K + [lambda x=x: x() * al for x in V], R); Dk, Dj = J[:L], J[L:]; z = left(Dk, [d * al for d in Dj], ""); print(f"one code, Value weight {al}: Keys", energy(z, Dk, rs), "Values", energyv(z, [d / al for d in Dj], rs), f"{time.time() - t0:.0f}s", flush=True)
