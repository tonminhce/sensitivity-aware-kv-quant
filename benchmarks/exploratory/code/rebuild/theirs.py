"""Their code (imported from round4, unchanged) on the tensors and with the scorer of my version. Fit: test windows 5-9 (Queries exist there), score: windows 0-4.
Also: decoder check of their codes, per-stage counters. Usage: theirs.py out.npz-prefix arm [arm ...]"""
import sys, json, time; sys.dont_write_bytecode = True; sys.path.insert(0, "../round4")
import numpy as np, torch
from types import SimpleNamespace as NS
import latent_arm as la, offline_real as o, rel_arms
import arms as me
pa, L, tr = la.pa, la.L, la.pa.trellis; torch.set_num_threads(1); LAY = [0, 5, 9, 14, 18, 22, 27]
for n in [n for n in la.ARMS if "lat" in n]: la.ARMS.pop(n)
T = lambda i, w, c: torch.from_numpy(np.load(f"../bigdata/test_{c}_L{i:02d}.npy", mmap_mode="r")[w].astype("f4"))[None]
WO = {i: torch.from_numpy(np.load(f"../realdata/L{i:02d}_wo.npy").astype("f4")) for i in LAY}
got = {}; out_ = {}
class Fake:
    layers = {i: NS(self_attn=NS(o_proj=NS(packed=NS(rows=lambda at, i=i: WO[i][at])))) for i in LAY}
    def __call__(s, input_ids, use_cache=False):
        w = int(input_ids[0, 0])
        for i in LAY:
            y = pa.attention(NS(layer_idx=i), *(T(i, w, c) for c in "qkv"), None, 128 ** -.5)[0][0].flatten(1)
            if L.mode is None and pa.P.phase is None and w < 5: out_[i] = y[1:]
rec = pa.quantized
def quantized(name, x, bits, side, i, pos, query): y = rec(name, x, bits, side, i, pos, query); got[i, "kv"[side]] = y[0].numpy(); return y
pa.ex.attention = la.attention
fake = Fake(); model = NS(model=fake); G = {i: (WO[i].T @ WO[i]).numpy() for i in LAY}; t = time.time()
with torch.no_grad():
    stats = pa.statistics(model, [[w] for w in range(5, 10)], "cpu"); pa.fit_maps(model, None, stats, 512, "cpu"); print("fitted", round(time.time() - t), "s", flush=True)
    rec = pa.quantized; assert rec.__name__ == "new_quantized"; pa.quantized = quantized
    e = {}; same = []
    for a in sys.argv[2:]:
        t = time.time(); acc = {i: np.zeros(4) for i in LAY}
        for w in range(5):
            pa.P.arm = None; fake(torch.tensor([[w]])); ref = dict(out_); pa.P.arm = (a, "s1n1", 2); fake(torch.tensor([[w]])); pa.P.arm = None
            for i in LAY:
                win = [tuple(T(i, w, c)[0].numpy() for c in "qkv")]; q, k, v = win[0]; d = (out_[i] - ref[i]).numpy(); r = ref[i].numpy(); en = ((r @ G[i]) * r).sum(); lay = NS(G=G[i])
                acc[i] += [en * me.score(lay, win, got[i, "k"][None], got[i, "v"][None], x) for x in ("kv", "k", "v")] + [en]; same.append(((d @ G[i]) * d).sum() / en / me.score(lay, win, got[i, "k"][None], got[i, "v"][None]))
        e[a] = {i: [round(float(x), 5) for x in acc[i][:3] / acc[i][3]] for i in LAY}
        g = np.exp(np.mean(np.log([e[a][i] for i in LAY]), 0)) * 1e3; print(json.dumps({"arm": a, "gm": [round(float(x), 2) for x in g], "layers": e[a], "bits": round(pa.stored(a, "s1n1", 2, 512, 8)[1], 3), "s": round(time.time() - t)}), flush=True)
    print("my scorer / their attention: ratio min max", min(same), max(same))
