"""Per-channel statistics of Q, K, V for four models WITHOUT running a model.
Inputs: attention weight tensors read one at a time from the GGUF files, the exported diag maps
(target/conditioners/compact, D = (S_err/S_x)^(1/4) per channel, from unquantized passes) and the
layer scalars of an unquantized 128-token pass (benchmarks/baselines/j5,j8). Output: feat_<model>.npz"""
import json, re, struct, sys, numpy as np, torch
torch.set_num_threads(1)
R = "/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/"
src = open("/private/tmp/claude-501/s/395372284326/scratchpad/explore_v8.py").read()
a, b = src.index("def read_gguf"), src.index("NAMES = {")
body = src[a:b].replace("    for name, shape, kind, offset in infos:\n", "    for name, shape, kind, offset in infos:\n        if not KEEP.search(name): continue\n", 1)
assert "KEEP" in body
import math
from pathlib import Path
KEEP = re.compile(r"^blk\.\d+\.(attn_(q|k|qkv|output|q_norm|k_norm|norm))\.weight$")
exec(body)
M = {"qwen3-1.7b": ("models/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q4_0.gguf", "qwen3_1_7b", 16, 8),
     "smollm3-3b": ("models/SmolLM3-3B-GGUF/HuggingFaceTB_SmolLM3-3B-Q4_0.gguf", "smollm3_3b", 16, 4),
     "qwen3-4b": ("models/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_0.gguf", "qwen3_4b", 32, 8),
     "phi4-mini": ("models/Phi-4-mini-instruct-GGUF/microsoft_Phi-4-mini-instruct-Q4_0.gguf", "phi4_mini", 24, 8)}
def dense(x): return (x.rows(slice(None)) if isinstance(x, Packed) else x).numpy()
for m in sys.argv[1:] or M:
    path, tag, hq, hk = M[m]; g = hq // hk
    raw = open(R + f"target/conditioners/compact/{m}_diag_diag.mkvc", "rb").read()
    assert raw[:8] == b"MKVCONDH"; L, H, d = struct.unpack("<3I", raw[8:20]); assert H == hk
    D = np.frombuffer(raw[20:], "<f4").reshape(L, 2, H, d).astype(float)
    sgn = np.sign(D); r = np.abs(D) ** 4  # shrunk weight / shrunk covariance
    out = dict(rk=r[:, 0], rv=r[:, 1], khat=np.zeros((L, H, d)), qhat=np.zeros((L, H, d)), wo=np.zeros((L, H, d)), wo_tr=np.zeros((L,H)))
    norm, gk, gq, W = {}, {}, {}, {}
    for name, x in read_gguf(Path(R + path)):
        _, i, t, _ = name.split("."); i = int(i)
        if t == "attn_norm": norm[i] = dense(x)
        elif t == "attn_k_norm": gk[i] = dense(x)
        elif t == "attn_q_norm": gq[i] = dense(x)
        elif t == "attn_output":
            w = dense(x); w = w.reshape(w.shape[0], H, g, d); out["wo"][i] = (w ** 2).sum((0, 2))
        else: W[i, t] = dense(x)
        # weights-only channel energies, isotropic input to the attention norm
        if i in norm and ((i, "attn_qkv") in W or ((i, "attn_k") in W and (i, "attn_q") in W)):
            if (i, "attn_qkv") in W:
                w = W.pop((i, "attn_qkv")); wq, wk = w[: hq * d], w[hq * d : hq * d + H * d]
            else: wq, wk = W.pop((i, "attn_q")), W.pop((i, "attn_k"))
            n2 = norm[i] ** 2
            out["khat"][i] = ((wk ** 2) @ n2).reshape(H, d); out["qhat"][i] = ((wq ** 2) @ n2).reshape(H, g, d).sum(1)
    if gk:
        for i in range(L):
            for key, G in (("khat", gk[i]), ("qhat", gq[i])):
                e = out[key][i]; out[key][i] = e / e.mean(-1, keepdims=True) * G ** 2
    np.savez(f"feat_{m}.npz", qk_norm=bool(gk), g=g, **out)
    print(m, L, H, d, bool(gk), (out["wo"] == 0).any(), flush=True)
