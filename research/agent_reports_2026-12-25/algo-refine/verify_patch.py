"""The patched attention on the real tensors of all layers: error and share of bytes read, to compare with run3/run4."""
import sys; sys.path.insert(0, "patch/b/research")
from core import *
import explore_allocation as al
from types import SimpleNamespace as N
xs = al.ex; mask = torch.full((512, 512), torch.finfo(torch.float32).min).triu(1)[None, None]; R0 = slice(67, 512)
arms = {"4,4": (4, None, False, 2), "4,4 centred": (4, None, True, 2), "4,4 c read6": (4, 2**-6, True, 2), "4,4 c read7": (4, 2**-7, True, 2), "4,4 c read8": (4, 2**-8, True, 2), "4,4 read7": (4, 2**-7, False, 2), "4,4 c values7": (4, 2**-7, True, 0), "6,6 c read7": (6, 2**-7, True, 2), "6,6 c read8": (6, 2**-8, True, 2)}
E = {n: [] for n in arms}; RD = {n: [0., 0.] for n in arms}
for l in range(28):
    wo, mk, mv = maps(l); xs.S.mk[l], xs.S.mv[l] = mk, mv
    for a, o in (("tune0", "tune1"), ("tune1", "tune0")):
        q, k, v = (x[None] for x in load(l, a)); al.A.mean[l] = load(l, o)[1][None][:, :, 1:].mean(2, keepdim=True)
        f = lambda: al.attention(N(layer_idx=l), q, k, v, mask, SC)[0][0, R0].reshape(-1, 2048) @ wo.T
        xs.S.bits = None; ref = f()
        for n, (b, al.A.tau, al.A.centre, al.A.scan) in arms.items():
            xs.S.bits = {l: (b, b)}; xs.S.code, xs.S.clip = "mid", True; al.A.read = [0., 0.]; y = f()
            E[n].append(float((y - ref).pow(2).sum() / ref.pow(2).sum())); RD[n] = [x + z for x, z in zip(RD[n], al.A.read)]
        al.A.tau = None
for n in arms: print(f"{n:14} rel err {np.mean(E[n])**.5:.4f} worst layer {max(E[n])**.5:.4f}  bytes read / uniform cache {RD[n][0]/RD[n][1] if RD[n][1] else 1:.3f}")
