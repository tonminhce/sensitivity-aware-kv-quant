"Shared: per-fold maps (cached), tensors of one layer, attention rows."
import sys, math, os
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np, torch
torch.set_num_threads(1)
HERE = Path(__file__).parent
DATA = HERE.parent / "realdata"
FOLDS = {"tune1": ["calibration0", "calibration1", "tune0", "tune1"], "tune0": ["calibration0", "calibration1", "tune1", "tune0"]}
load = lambda n: torch.from_numpy(np.load(DATA / n).astype(np.float32))
def tensors(name, i): return tuple(load(f"{name}_L{i:02d}_{c}.npy") for c in "qkv")
def wo(i): return load(f"L{i:02d}_wo.npy")
def build(fold):
    import offline_real as r, published_arms as pa
    r.NAMES[:] = FOLDS[fold]
    for i in range(28):
        f = HERE / f"maps_{fold}_{i:02d}.npz"
        if f.exists(): continue
        fake = r.Layer(i); model = NS(model=fake)
        stats = pa.statistics(model, [[0], [1], [2]], "cpu")
        pa.fit_maps(model, None, stats, 512, "cpu")
        (mk, ik), (mv, iv) = pa.P.maps["tdiag"][0][i], pa.P.maps["tdiag"][1][i]
        np.savez(f, mk=mk, ik=ik, mv=mv, iv=iv, root=pa.root("tdiag", i), w=pa.A.weight["tdiag"][i])
def maps(fold, i):
    z = np.load(HERE / f"maps_{fold}_{i:02d}.npz")
    return NS(**{k: torch.from_numpy(z[k]) for k in z.files})
MASK = torch.ones(2048, 2048, dtype=torch.bool).triu(1)
def rows(q, k):  # [8,2,T,T]
    n = k.shape[1]
    s = q.unflatten(0, (8, 2)) @ k[:, None].transpose(-1, -2) / math.sqrt(128)
    return torch.softmax(s.masked_fill(MASK[:n, :n], -math.inf), -1)
def out(p, v, o): return (p @ v[:, None]).flatten(0, 1).transpose(0, 1).flatten(1) @ o.T  # [T,2048]
import ctypes
SO = ctypes.CDLL(str(HERE / "vit.so"))
_t = {}
def table(b):
    if b not in _t:
        import trellis
        _t[b] = trellis.levels(4, b, "cpu").numpy().astype(np.float32).copy()
    return _t[b]
fp = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
def code(x, bits, R=None):
    "x [heads, n, d] -> read-out values; R [heads, d, d] lower triangular."
    a = np.ascontiguousarray(x.numpy().astype(np.float32)); y = np.empty_like(a); h, n, d = a.shape
    r = None if R is None else np.ascontiguousarray(R.numpy())
    SO.code(h * n, d, bits, None if r is None else fp(r), n, fp(table(bits)), fp(table(bits + 1)), fp(a), fp(y))
    return torch.from_numpy(y)
