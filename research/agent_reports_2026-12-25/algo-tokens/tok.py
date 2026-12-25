"""Shared loading for the offline token-allocation tests (Qwen3-1.7B dump, CPU, 1 thread)."""
import sys, json, math, importlib.util, numpy as np, torch
from pathlib import Path
torch.set_num_threads(1); torch.set_grad_enabled(False)
RD = Path("/private/tmp/claude-501/s/395372284326/scratchpad/swarm/realdata")
REPO = Path("/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant")
spec = importlib.util.spec_from_file_location("ex", RD / "explore_v8.py"); ex = importlib.util.module_from_spec(spec); spec.loader.exec_module(ex)
MOM = np.load(RD / "moments.npz")
NL, H, NQ, D = 28, 8, 16, 128

def layer(i, doc):
    q, k, v = (torch.from_numpy(np.load(RD / f"{doc}_L{i:02d}_{n}.npy")).float() for n in "qkv")
    return q, k, v

def wo(i):
    o = torch.from_numpy(np.load(RD / f"L{i:02d}_wo.npy", mmap_mode="r").astype(np.float32))   # [2048 out, 2048 in]
    return o

def maps(i, kind="diag", eps=1e-2):
    o = wo(i).double().reshape(2048, H, 2, D)
    g = torch.einsum("ohgc,ohge->hce", o, o)
    m = {n: torch.from_numpy(MOM[f"L{i:02d}_{n}"]).double() for n in "qkv"}
    return [tuple(x.float() for x in ex.transform(kind, c, w, eps)) for c, w in ((m["k"], m["q"]), (m["v"], g))]

def probs(q, k):
    s = q @ k.repeat_interleave(2, 0).transpose(1, 2) / math.sqrt(D)
    T = s.shape[-1]
    return torch.softmax(s + torch.full((T, T), -torch.inf).triu(1), -1)
