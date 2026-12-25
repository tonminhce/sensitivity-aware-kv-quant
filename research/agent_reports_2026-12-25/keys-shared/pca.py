"""Shared code of the Keys of all layers in the frame of a reader that turns the Query once per chunk of B tokens (B = 0: free PCA, B = 512: plain).
python pca.py B R iterations [every]. Saves basis_B.pt: decoder V [28, 8, 128, R] in weighted coordinates, rms per component on fit."""
import sys, time; from common import *
B, R, IT = map(int, sys.argv[1:4]); step = int(sys.argv[4]) if len(sys.argv) > 4 else 1; M = torch.load("moments.pt"); t0 = time.time(); ang = offset(B)[:, None] * TH
def data(t, l):  # [tokens, 1024], weighted; tokens of all windows, token 0 of a window left out
    x = rot(undone(t, l) - M["mean"][l][:, None], ang)[:, :, 1:]
    return (torch.einsum("whtc,hcd->wthd", x, M["S"][l]) * M["scale"][l]).flatten(0, 1).flatten(1)
if __name__ == "__main__":
    X = lambda: (data("fit", l)[: 28 * 511 : step] for l in range(L))  # windows 28..31 are kept for the maps of the rest
    n = len(next(X())); r = min(R + R // 8, n)
    Q = torch.linalg.qr(torch.randn(n, r, generator=torch.Generator().manual_seed(1)))[0]
    for _ in range(IT):
        Z = torch.zeros(n, r)
        for x in X(): Z += x @ (x.T @ Q)
        Q = torch.linalg.qr(Z)[0]
    del Z; V = [(x.T @ Q).half() for x in X()]; del Q
    e, U = torch.linalg.eigh(sum(v.float().T @ v.float() for v in V).double()); e, U = e.flip(0)[:R].clamp(min=1e-9), U.flip(1)[:, :R]; T = (U / e.sqrt()).float(); V = [(v.float() @ T).half() for v in V]
    Z = 0; tot = 0
    for l in range(L): x = data("test", l); Z = Z + x @ V[l].float(); tot += float(x.pow(2).sum())
    left = 1 - Z.pow(2).sum(0).cumsum(0) / tot; fit = 1 - e.cumsum(0) / n / L
    print(f"B={B:4} fit tokens {n}", " ".join(f"{k}:{float(left[k - 1]):.3f}" for k in (64, 128, 256, 512, 1024, 2048, 4096) if k <= R), "| on fit", " ".join(f"{k}:{float(fit[k - 1]):.3f}" for k in (256, 1024, 4096) if k <= R), f"{time.time() - t0:.0f}s", flush=True)
    torch.save({"V": torch.stack(V), "rms": (e / n).sqrt().float()}, f"basis_{B}_{R}.pt")
