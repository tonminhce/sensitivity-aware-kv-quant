"""Real tensors, CPU: attention-output error of the age ladder and of uniform 3 bits with shaped Keys, for three Key length corrections."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/s/395372284326/scratchpad/stack2")
import numpy as np, torch
import explore_axes as x
ex, al, A = x.ex, x.al, x.A
torch.set_num_threads(2)
D = "/private/tmp/claude-501/s/395372284326/scratchpad/swarm/realdata/"
mom = np.load(D + "moments.npz")
plain, W = x.stretch, {}
def none(a, y, i): return y
def metric(a, y, i):
    w = A.weight["tdiag"][0]
    aw = a @ w
    return y * ((aw * a).sum(-1, keepdim=True) / (aw * y).sum(-1, keepdim=True).clamp(min=1e-12))
class L: layer_idx = 0
for layer in map(int, sys.argv[1:]):
    q, k, v = (torch.tensor(np.load(D + f"tune0_L{layer:02d}_{s}.npy", mmap_mode="r")[None].astype("float32")) for s in "qkv")
    cq, ck, cv = (torch.tensor(mom[f"L{layer:02d}_{s}"]).double() for s in "qkv")
    pair = tuple(t.float() for t in ex.transform("diag", ck, cq, 1e-2))
    inv = pair[1].double(); w = ex.shrink(inv.transpose(-1, -2) @ cq @ inv, 1e-2)
    A.weight["tdiag"] = {0: (w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]).float()}
    pv = tuple(t.float() for t in ex.transform("rot", cv, cv, 1e-2))
    maps = {"tdiag": ({0: pair}, {0: pv}), "diag": ({0: pair}, {0: pv})}
    n = q.shape[2]; mask = torch.full((n, n), -torch.inf).triu(1)[None, None]
    run = lambda: ex.attention(L, q, k, v, mask, 128**-0.5)[0]
    al.use(maps, "diag"); A.first = A.plain = False; A.skip = 0; A.rule = None; ex.S.bits = [(16, 16)]; exact = run()
    for name in ("diag", "shape"):
        al.use(maps, name); ex.S.bits = [(3, 3)]
        u = k @ pair[0].transpose(-1, -2)
        y = al.shaped(u, 3, A.weight["tdiag"][0], al.FLIPS) if name == "shape" else ex.quant(u, 3)
        f = u.pow(2).sum(-1) / (u * y).sum(-1); aw = u @ A.weight["tdiag"][0]; g = (aw * u).sum(-1) / (aw * y).sum(-1)
        res = {}
        for tag, fn in (("none", none), ("euclid", plain), ("metric", metric)):
            x.stretch = fn
            for rule in ("one", "age", "ideal"):
                A.rule = rule, 3, False
                res[tag, rule] = float((run() - exact)[:, 1:].pow(2).sum() / exact[:, 1:].pow(2).sum())
        x.stretch = plain
        print(f"L{layer:02d} {name:5} factor euclid {f.min():.3f}..{f.max():.3f}  metric {g.min():.3f}..{g.max():.3f} | " + "  ".join(f"{t}/{r} {e:.4f}" for (t, r), e in res.items()), flush=True)
