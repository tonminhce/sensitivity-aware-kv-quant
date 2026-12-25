"""Offline bench on the real tensors: attention output error and attention KL per layer, for damage-reducing corrections.
All arms: per-token scale, mid+clip codes, diag map + Hadamard fitted on moments.npz (articles other than tune0/1)."""
import sys, time, json, math
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1); torch.set_grad_enabled(False)
import base_v8 as B
R = Path(__file__).resolve().parents[1] / "realdata"
B.S.code, B.S.clip = "mid", True
MOM = np.load(R / "moments.npz")

def load(name, L, x): return torch.from_numpy(np.load(R / f"{name}_L{L:02d}_{x}.npy", mmap_mode="r").astype(np.float32))

class Layer:
    def __init__(s, L, kind="diag"):
        s.L = L; wo = torch.from_numpy(np.load(R / f"L{L:02d}_wo.npy").astype(np.float32))
        s.gram = wo.T @ wo
        o = wo.double().reshape(2048, 8, 2, 128); w = torch.einsum("ohgc,ohge->hce", o, o)
        s.Sq, s.Sk, s.Sv = (torch.from_numpy(MOM[f"L{L:02d}_{n}"]).double() for n in "qkv"); s.Sw = w
        s.mk = B.transform(kind, s.Sk, s.Sq, 1e-2); s.mv = B.transform(kind, s.Sv, w, 1e-2)
        f = lambda inv, S: (lambda W: W / W.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None])(inv.mT @ S @ inv)
        s.Wk, s.Wv = f(s.mk[1], s.Sq), f(s.mv[1], w)
        s.mk, s.mv = (tuple(t.float() for t in m) for m in (s.mk, s.mv))
        cal = [load(f"calibration{i}", L, "k") for i in (0, 1)]
        s.kmean = torch.cat([c[:, 1:] for c in cal], 1).mean(1, keepdim=True)
        s.qmean = torch.cat([load(f"calibration{i}", L, "q")[:, 1:] for i in (0, 1)], 1).mean(1, keepdim=True)
    def art(s, a):
        s.q, s.k, s.v = (load(f"tune{a}", s.L, x) for x in "qkv")
        s.at = torch.arange(3, 512, 4); s.q = s.q[:, s.at]
        s.mask = torch.where(torch.arange(512)[None] <= s.at[:, None], 0.0, -math.inf)
        s.s0 = s.score(s.k); s.lp0 = torch.log_softmax(s.s0, -1); s.p0 = s.lp0.exp()
        s.o0 = s.out(s.p0, s.v); s.n0 = s.sq(s.o0)
    def score(s, k): return s.q @ k.repeat_interleave(2, 0).mT / 128**0.5 + s.mask
    def out(s, p, v): return (p @ v.repeat_interleave(2, 0)).transpose(0, 1).flatten(1)
    def sq(s, e): return float(((e @ s.gram) * e).sum())
    def measure(s, score, v):
        lp = torch.log_softmax(score, -1); p = lp.exp()
        kl = torch.where(torch.isfinite(s.lp0), s.p0 * (s.lp0 - lp), torch.zeros(())).sum(-1).mean()
        return s.sq(s.out(p, v) - s.o0) / s.n0, float(kl)
def coded(x, bits, m): return B.quant(x @ m[0].mT, bits) @ m[1].mT
def gmean(x): return float(np.exp(np.mean(np.log(np.maximum(x, 1e-12)))))
def report(rows, base, out=None):
    """rows: {arm: [(err, kl) per layer x article]}"""
    b = np.array(rows[base])
    print(f"{'arm':34}{'out err gmean':>14}{'mean':>9}{'ratio':>7}{'wins':>7} |{'KL gmean':>10}{'mean':>9}{'ratio':>7}{'wins':>7}")
    for k, v in rows.items():
        v = np.array(v); line = f"{k:34}"
        for j in (0, 1):
            line += f"{gmean(v[:, j]):{14 if j == 0 else 10}.5f}{v[:, j].mean():9.4f}{gmean(v[:, j]) / gmean(b[:, j]):7.3f}{int((v[:, j] < b[:, j]).sum()):4d}/{len(v)}" + (" |" if j == 0 else "")
        print(line)
    if out: Path(out).write_text(json.dumps({k: np.array(v).tolist() for k, v in rows.items()}))
