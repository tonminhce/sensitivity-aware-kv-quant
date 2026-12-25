"""How much of the Keys and Values of a token is shared by all layers? Held-out energy left after R shared numbers, Qwen3-1.7B, real tensors.
Values: PCA over all layers. Keys before RoPE, mean removed: free PCA (cannot be read without rebuilding) against one complex PCA per rotary
frequency, whose decoder commutes with RoPE, so scores can be computed on the shared numbers."""
import numpy as np, torch
D = "../realdata/"; FIT, TEST = ("calibration0", "calibration1", "tune0"), "tune1"
torch.set_num_threads(3)
load = lambda t, i, c: torch.from_numpy(np.load(f"{D}{t}_L{i:02d}_{c}.npy").astype(np.float32))
W = 1e6 ** (-torch.arange(64) / 64)
def unrope(x):  # [H, T, 128] -> complex [H, T, 64]
    a = torch.arange(x.shape[1])[:, None] * W
    return torch.complex(x[..., :64], x[..., 64:]) * torch.polar(torch.ones_like(a), -a)
def get(side, t):
    out = []
    for i in range(28):
        x = load(t, i, side)
        out.append(unrope(x) if side == "k" else x)
    return torch.stack(out)[:, :, 1:]  # [L, H, T, d]; token 0 is stored exactly
def report(name, left, R): print(f"{name:34}", " ".join(f"{r}:{x:.3f}" for r, x in zip(R, left)))
# Values, each layer scaled to equal energy in the metric of W_O (per head)
wo = [torch.from_numpy(np.load(f"{D}L{i:02d}_wo.npy").astype(np.float32)).pow(2).sum(0).view(8, 2, 128).sum(1).mean(-1).sqrt() for i in range(28)]
f = torch.cat([get("v", t) for t in FIT], 2); g = get("v", TEST); m = f.mean(2, keepdim=True)
s = torch.stack(wo)[:, :, None, None] ; e = ((f - m) * s).pow(2).sum((1, 3), keepdim=True).mean(2, keepdim=True).sqrt()
f, g = ((x - m) * s / e for x in (f, g)); F, G = (x.permute(2, 0, 1, 3).flatten(1) for x in (f, g))
R = (64, 128, 256, 512, 700); tot = G.pow(2).sum()
U = torch.linalg.svd(F, full_matrices=False)[2]
report("Values, all layers", [float(1 - (G @ U[:r].T).pow(2).sum() / tot) for r in R], R)
report("Values, all layers, on fit texts", [float(1 - (F @ U[:r].T).pow(2).sum() / F.pow(2).sum()) for r in R], R)
one = [torch.linalg.svd(f[i].permute(1, 0, 2).flatten(1), full_matrices=False)[2] for i in range(28)]
per = lambda r: 1 - sum(float((g[i].permute(1, 0, 2).flatten(1) @ one[i][:r].T).pow(2).sum()) for i in range(28)) / float(tot)
report("Values, same total split over layers", [per(max(1, r // 28)) for r in R], R)
# Keys, channels weighted by the rms of the Queries (per rotary pair), layers to equal energy
f = torch.cat([get("k", t) for t in FIT], 2); g = get("k", TEST); m = f.mean(2, keepdim=True)
q = torch.stack([sum(unrope(load(t, i, "q")).abs().pow(2).mean(1).view(8, 2, 64).mean(1) for t in FIT).sqrt() for i in range(28)])[:, :, None]
f, g = (f - m) * q, (g - m) * q; e = f.abs().pow(2).sum((1, 3), keepdim=True).mean(2, keepdim=True).sqrt(); f, g = f / e, g / e; tot = g.abs().pow(2).sum()
real = lambda x: torch.view_as_real(x).permute(2, 0, 1, 3, 4).flatten(1)
U = torch.linalg.svd(real(f), full_matrices=False)[2]; G = real(g)
report("Keys, free PCA", [float(1 - (G @ U[:r].T).pow(2).sum() / tot) for r in R], R)
A, B = (x.permute(3, 2, 0, 1).flatten(2) for x in (f, g))  # [freq, T, L*H] complex
_, S_, V = torch.linalg.svd(A, full_matrices=False)
gain = (S_ ** 2).flatten(); order = gain.argsort(descending=True); held = torch.einsum("ftn,frn->ftr", B, V.conj()).abs().pow(2).sum(1).flatten()
RK = (128, 256, 512, 1024, 2048, 4096)
report("Keys, commutes with RoPE", [float(1 - held[order[: r // 2]].sum() / tot) for r in RK], RK)
