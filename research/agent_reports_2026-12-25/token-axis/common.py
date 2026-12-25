"""Shared loading: stack2 harness (read-only, imported without writing byte code) and the real tensors of Qwen3-1.7B."""
import sys, math, json, time
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1); torch.set_grad_enabled(False)
SW = Path("/private/tmp/claude-501/s/395372284326/scratchpad/swarm")
sys.path.insert(0, str(SW.parent / "stack2"))
import explore_stack_alloc as sa
al, ex, A = sa.al, sa.ex, sa.A
ex.S.code, ex.S.clip = "mid", True
RD, NL, H, D, T = SW / "realdata", 28, 8, 128, 512
MOM = np.load(RD / "moments.npz")

def tensors(i, doc):
    return tuple(torch.from_numpy(np.load(RD / f"{doc}_L{i:02d}_{n}.npy")).float()[None] for n in "qkv")

def wo(i):
    return torch.from_numpy(np.load(RD / f"L{i:02d}_wo.npy", mmap_mode="r").astype(np.float32))

def maps(i, o):
    """Key map, Value map, and W = mapped Query moment. The moments cover positions 0..511, so they are averages over those positions."""
    o = o.double().reshape(2048, H, 2, D)
    g = torch.einsum("ohgc,ohge->hce", o, o)
    m = {n: torch.from_numpy(MOM[f"L{i:02d}_{n}"]).double() for n in "qkv"}
    mk, mv = (tuple(x.float() for x in ex.transform("diag", c, w, 1e-2)) for c, w in ((m["k"], m["q"]), (m["v"], g)))
    inv = mk[1].double()
    w = ex.shrink(inv.transpose(-1, -2) @ m["q"] @ inv, 1e-2)
    return mk, mv, (w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]).float()
