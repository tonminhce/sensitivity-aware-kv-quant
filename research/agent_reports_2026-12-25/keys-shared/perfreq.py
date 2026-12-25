"""One PCA per rotary frequency over all layers and heads: complex (commutes with RoPE, R multiplications per R numbers) and real (2R multiplications)."""
import time; from common import *
M = torch.load("moments.pt"); t0 = time.time(); w = (M["W"].diagonal(dim1=-2, dim2=-1).view(L, H, 2, 64).mean(2).sqrt() * M["scale"][:, None, None])  # [L, H, 64]
def pairs(t):  # freq-major memmap [64, tokens, 224, 2] float16
    n = 32 * 511 if t == "fit" else 5110; f = np.lib.format.open_memmap(f"pairs_{t}.npy", "w+", np.float16, (64, 224, n, 2))
    for l in range(L):
        x = undone(t, l)[:, :, 1:] - M["mean"][l][:, None]; x = x.view(*x.shape[:3], 2, 64).permute(4, 1, 0, 2, 3).flatten(2, 3)  # [64, 8, n, 2]
        f[:, 8 * l : 8 * l + 8] = (x * w[l].T[:, :, None, None]).half().numpy()
    f.flush()
import os
if not os.path.exists("pairs_test.npy"): [pairs(t) for t in ("fit", "test")]
F, G = (np.load(f"pairs_{t}.npy", mmap_mode="r") for t in ("fit", "test")); print(f"layout {time.time() - t0:.0f}s", flush=True)
res = {"complex": ([], []), "real": ([], [])}; tot = 0; bases = []
for c in range(64):
    f, g = (torch.from_numpy(np.array(x[c], dtype=np.float32)) for x in (F, G)); tot += float(g.pow(2).sum())
    a, b = torch.view_as_complex(f), torch.view_as_complex(g); C = (a @ a.mH).cfloat(); e, U = torch.linalg.eigh(C); e, U = e.flip(0), U.flip(1)
    res["complex"][0].append(e / a.shape[1]); res["complex"][1].append((U.mH @ b).abs().pow(2).sum(1)); bases.append(U)
    a, b = (x.permute(0, 2, 1).flatten(0, 1) for x in (f, g)); e, U = torch.linalg.eigh(a @ a.T)
    res["real"][0].append(e.flip(0) / a.shape[1]); res["real"][1].append((U.flip(1).T @ b).pow(2).sum(1))
for name, (gain, held) in res.items():
    gain, held = torch.cat(gain), torch.cat(held); o = gain.argsort(descending=True); k = 2 if name == "complex" else 1
    print(f"{name:8}", " ".join(f"{R}:{float(1 - held[o[: R // k]].sum() / tot):.3f}" for R in (256, 512, 1024, 2048, 4096)), f"{time.time() - t0:.0f}s", flush=True)
torch.save({"U": torch.stack(bases), "gain": torch.stack(res["complex"][0]), "w": w}, "perfreq.pt")
