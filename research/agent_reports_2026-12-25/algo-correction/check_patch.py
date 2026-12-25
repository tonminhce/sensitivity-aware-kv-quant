"""Runs the patched harness code end to end (all_maps, use, attention) on real tensors of two layers, on the CPU without a model."""
import sys, types, math
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1); torch.set_grad_enabled(False)
sys.path.insert(0, str(Path(__file__).parent / "patch/b/research"))
import explore_allocation as ea; ex = ea.ex
R = Path(__file__).resolve().parents[1] / "realdata"; LAYERS = (5, 20)
def load(name, L, x): return torch.from_numpy(np.load(R / f"{name}_L{L:02d}_{x}.npy").astype(np.float32))[None]
def rows(L): return types.SimpleNamespace(rows=lambda s: torch.from_numpy(np.load(R / f"L{L:02d}_wo.npy").astype(np.float32)))
ns = types.SimpleNamespace
model = ns(model=ns(layers=[ns(self_attn=ns(o_proj=ns(packed=rows(L)))) for L in LAYERS]))
def run(name, i, T=512):
    q, k, v = (load(name, LAYERS[i], x) for x in "qkv"); T = k.shape[2]
    return ea.attention(ns(layer_idx=i), q, k, v, torch.full((T, T), -math.inf).triu(1)[None, None], 128**-0.5)
MOM = np.load(R / "moments.npz")
def fake_nll(*a):
    [run(f"calibration{c}", i) for c in (0, 1) for i in range(len(LAYERS))]
    if "small" not in sys.argv:  # second moments of the full calibration set, as the harness collects them
        for i, L in enumerate(LAYERS): ex.S.stats[i].update({x: torch.from_numpy(MOM[f"L{L:02d}_{x}"]).double() for x in "qkv"}, n=1)
ex.nll = fake_nll
maps = ea.all_maps(model, None, {"calibration": [], "tune": []}, "cpu")
for i, L in enumerate(LAYERS):
    ex.S.bits = None; o0, p0 = run("tune0", i)
    for b in (2, 3, 4):
        out = []
        for name in ("rot", "rot_shape", "diag", "diag_center", "diag_shape", "diag_center_shape"):
            ea.use(maps, name); ex.S.bits = [(b, b)] * len(LAYERS); o, p = run("tune0", i)
            assert torch.isfinite(o).all()
            kl = torch.where(p0 > 0, p0 * (p0.clamp(min=1e-30).log() - p.clamp(min=1e-30).log()), torch.zeros(())).sum(-1).mean()
            out.append(f"{name} {float(kl):.4f}")
        print(f"L{L} {b} bits, attention KL:", ", ".join(out))
