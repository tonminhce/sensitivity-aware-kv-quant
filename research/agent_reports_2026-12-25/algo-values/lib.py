import sys, json, numpy as np, torch
sys.path.insert(0, "../realdata"); torch.set_num_threads(1); torch.set_grad_enabled(False)
import importlib.util
sp = importlib.util.spec_from_file_location("ex8", "../realdata/explore_v8.py"); ex = importlib.util.module_from_spec(sp); sp.loader.exec_module(ex)
R = "../realdata/"; MOM = np.load(R + "moments.npz"); H, d, NL = 8, 128, 28
T = lambda p: torch.from_numpy(np.load(R + p).astype(np.float32))
def wo(l):
    o = T(f"L{l:02d}_wo.npy"); return o, o.reshape(2048, H, 2, d)          # out, KV head, group, d
def gram(o): return torch.einsum("ohgc,ohge->hce", o.double(), o.double())
def maps(l, o, kind="diag", eps=1e-2):
    m = {k: torch.from_numpy(MOM[f"L{l:02d}_{k}"]).double() for k in "qkv"}
    f = lambda c, w, kd: tuple(x.float() for x in ex.transform(kd, c, w, eps))
    return f(m["k"], m["q"], "diag"), f(m["v"], gram(o), kind)
def doc(a, l): return tuple(T(f"{a}_L{l:02d}_{n}.npy") for n in "qkv")
def attn(q, k):
    t = q.shape[1]; s = q @ k.repeat_interleave(2, 0).transpose(1, 2) / d**.5
    return torch.softmax(s + torch.full((t, t), -1e9).triu(1), -1)             # [16,T,T]
def out(a, v, W): return (a @ v.repeat_interleave(2, 0)).transpose(0, 1).reshape(a.shape[1], -1) @ W.T
def quant(x, b, clips=None, code="mid"):
    ex.S.code, ex.S.clip = code, True
    if clips: old, ex.CLIPS = ex.CLIPS, clips
    y = ex.quant(x, b)
    if clips: ex.CLIPS = old
    return y
def app(x, m): return x @ m.transpose(-1, -2)
KL = {q: ex.number_keys(v) for q, v in json.load(open("../../ex6_qwen3-1.7b.json"))["measured"].items()}
