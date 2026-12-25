"""Keys of Qwen3-1.7B, RoPE undone, mean removed, weighted by the Query moment. Frames: B = chunk length of the reader (0: RoPE fully undone)."""
import os; os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, torch
torch.set_num_threads(1); torch.set_grad_enabled(False)
D = "../bigdata/"; L, H = 28, 8; TH = 1e6 ** (-torch.arange(64) / 64).double()
def rot(x, ang):  # x [..., T, 128], ang [T, 64]: rotate every pair by ang
    c, s = ang.cos().float(), ang.sin().float(); a, b = x[..., :64], x[..., 64:]
    return torch.cat([a * c - b * s, a * s + b * c], -1)
P = torch.arange(512).double()
def key(t, l): return torch.from_numpy(np.load(f"{D}{t}_k_L{l:02d}.npy", mmap_mode="r").astype(np.float32))  # [w, 8, 512, 128], after RoPE
def undone(t, l): return rot(key(t, l), -P[:, None] * TH)
def offset(B): return torch.zeros(512).double() if B == 0 else (P % B) - (B - 1) / 2  # position the reader does not know about, chunk centre removed
def average(m, n=512):  # mean over positions of R(p) m R(p)', [.., 128, 128]
    a = torch.arange(n).double()[:, None] * TH; c, s = a.cos(), a.sin()
    cc, ss, cs = c.T @ c / n, s.T @ s / n, c.T @ s / n; A, Bq, C, E = m[..., :64, :64], m[..., :64, 64:], m[..., 64:, :64], m[..., 64:, 64:]
    # R = [[c, -s], [s, c]]
    return torch.cat([torch.cat([A * cc - Bq * cs - C * cs.T + E * ss, A * cs + Bq * cc - C * ss - E * cs.T], -1),
                      torch.cat([A * cs.T - Bq * ss + C * cc - E * cs, A * ss + Bq * cs.T + C * cs + E * cc], -1)], -2)
def metric(l):  # [8, 128, 128] double, sum over the two Query heads of a Key head, averaged over relative positions, /128 (logit units)
    q = torch.from_numpy(np.load(f"{D}q2_L{l:02d}.npy")).view(8, 2, 128, 128).mean(1) / 128
    return average(q)
def sqrtm(m):
    e, u = torch.linalg.eigh(m); e = e.clamp(min=e.amax(-1, keepdim=True) * 1e-6).sqrt(); return (u * e[..., None, :]) @ u.mT, (u / e[..., None, :]) @ u.mT
if __name__ == "__main__":  # check of average() and rot() against brute force, then the moments
    x = torch.randn(3, 128, 128).double(); x = x @ x.mT; I = torch.eye(128)
    R = torch.stack([rot(I, torch.full((128, 1), float(p)).double() * TH).mT for p in range(20)]).double()  # R v = rotated v
    v = torch.randn(128); assert torch.allclose(R[7].float() @ v, rot(v[None], 7. * TH[None])[0], atol=1e-5)
    assert torch.allclose(average(x, 20), torch.einsum("pij,hjk,plk->hil", R, x, R) / 20, atol=1e-4)
    out = {k: [] for k in ("mean", "W", "S", "Si", "scale")}; byf = 0
    for l in range(L):
        u = undone("fit", l)[:, :, 1:]; m = u.mean((0, 2)); W = metric(l); S, Si = sqrtm(W); x = u - m[:, None]
        w = torch.einsum("whtc,hcd->whtd", x, S.float()); scale = float((x.shape[0] * x.shape[2] / w.pow(2).sum()) ** .5)
        e = (x.pow(2).mean((0, 2)) * W.diagonal(dim1=-2, dim2=-1)).view(8, 2, 64).sum((0, 1)); byf = byf + e / e.sum() / L
        for k, y in zip(out, (m, W.float(), S.float(), Si.float(), scale)): out[k].append(y)
    print("score std of a layer (logits):", " ".join(f"{1 / s:.1f}" for s in out["scale"])); c = byf.cumsum(0)
    print("share of diagonal weighted energy in frequencies 0..c:", " ".join(f"{i}:{float(c[i]):.3f}" for i in (3, 7, 15, 23, 31, 39, 47, 55, 63)))
    torch.save({k: torch.stack(v) if k != "scale" else torch.tensor(v) for k, v in out.items()}, "moments.pt")
