#!/usr/bin/env python3
"""Where do the bits go: into one code per token shared by all layers, or into the codes of single layers? Arms sRkAvB for published_arms.py.

R numbers of 4 bits per token for the Values of ALL layers, A bits per Key element, B bits per Value element (B = 0: shared code only).
Mean Key removed before RoPE, white maps on what is left, trellis codes. The basis comes from wiki.valid.raw, the maps from the usual
fitting windows, so the residuals are out of sample. The reader needs no Value: sum p v = sum p rest + B sum p z + m."""
import sys
import torch
import published_arms as pa
from pathlib import Path
import numpy as np
import trellis

GRID = {0: "22 11 12 21 33 32", 256: "22 11 21 20 32 31", 1024: "22 11 21 20 32 31 33", 4096: "22 11 21 20 10 32 31 30"}
ARMS = {f"s{r}k{ab[0]}v{ab[1]}": (r, int(ab[0]), int(ab[1])) for r, row in GRID.items() for ab in row.split()}
for name, (r, a, b) in ARMS.items(): pa.OURS[name], pa.ARMS[name] = (f"white_res{r}", "tcqw", "tcqw"), ("ours", 128)  # noqa: E701
FIT, STEP, TOP = 32768, .3352, max(GRID)
_table = torch.from_numpy(np.load(Path(__file__).with_name("one_bit.npy")))
_levels = trellis.levels
trellis.levels = lambda m, b, device: _table.to(device) if (m, b) == (4, 1) else _levels(m, b, device)
class L: mode = None; v = {}; k = {}; w = {}; mk = {}; mv = {}; B = {}; z = None; rank = 0; saved = {}; windows = []; at = 0  # noqa: E701,E702
old = {n: getattr(pa, n) for n in ("ours", "attention", "statistics", "fit_maps", "stored")}

def predicted(r, side, i, n):
    if side == 0: return pa.turn(L.mk[i].expand(-1, -1, n, -1), i, torch.arange(n))
    p = L.mv[i].expand(-1, n, -1).clone()
    if r:
        s = L.rms[:r] * STEP; z = (torch.clamp(torch.floor(L.z[:, :r] / s), -8, 7) + .5) * s
        p += (z @ L.B[i][:, :r].T).unflatten(-1, (p.shape[0], -1)).transpose(0, 1) / L.w[i]
    return p[None]
def ours(name, x, bits, side, i):
    if name not in ARMS: return old["ours"](name, x, bits, side, i)
    r, *rate = ARMS[name]; p = predicted(r, side, i, L.z.shape[0])[:, :, -x.shape[2]:]
    return p + old["ours"](name, x - p, rate[side], side, i) if rate[side] else p
def attention(module, query, key, value, mask, scaling, dropout=0.0, **kw):
    i, n = module.layer_idx, key.shape[2]; exact = lambda: old["attention"](module, query, key, value, mask, scaling)  # noqa: E731
    if L.mode == "collect":
        L.k[i] = L.k.get(i, 0) + pa.turn(key, i, torch.arange(n), back=True)[:, :, 1:].sum(2, keepdim=True); L.v.setdefault(i, []).append(value[0, :, 1:].transpose(0, 1).flatten(1).half().cpu())
    elif L.mode == "residual":
        if i == 0: L.z = L.windows[L.at]; L.at += 1
        rest = [x - predicted(L.rank, s, i, n) for s, x in enumerate((key, value))]
        for x in rest: x[:, :, 0] = 0
        old["attention"](module, query, *rest, mask, scaling); pa.P.phase = None; out = exact(); pa.P.phase = "stats"; return out
    elif pa.P.phase is None and pa.P.arm is None and L.B:
        z = ((value[0] - L.mv[i]) * L.w[i]).transpose(0, 1).flatten(1) @ L.B[i]; L.z = z if i == 0 else L.z + z
    return exact()
def basis(model, device):
    "Subspace iteration on the token side over all layers."
    n, d = sum(len(v) for v in L.v[0]), 128; r = min(TOP, n - 1); X, c = {}, {}
    for i in list(L.v):
        v = torch.cat(L.v.pop(i)).float(); m = v.mean(0); L.mk[i] = L.k[i] / n; h = v.shape[1] // d
        o = model.model.layers[i].self_attn.o_proj.packed.rows(slice(None)).cpu().float(); w = o.pow(2).sum(0).view(h, -1, d).sum(1).sqrt()
        x = (v - m) * w.flatten(); c = (n / x.pow(2).sum()).sqrt(); X[i] = (x * c).half(); L.mv[i], L.w[i] = m.view(h, 1, d).to(device), (w * c)[:, None].to(device)
    Q = torch.linalg.qr(torch.randn(n, r, generator=torch.Generator().manual_seed(1)))[0].to(device)
    for _ in range(5):
        Z = 0
        for x in X.values(): x = x.to(device).float(); Z = Z + x @ (x.T @ Q)  # noqa: E702
        Q = torch.linalg.qr(Z.cpu())[0].to(device)
    B = {i: X.pop(i).to(device).float().T @ Q for i in list(X)}; e, U = torch.linalg.eigh(sum(b.T @ b for b in B.values()).cpu().double())
    e, U = e.flip(0).clamp(min=1e-9), U.flip(1); L.rms, turn = (e / n).sqrt().float().to(device), (U / e.sqrt()).float().to(device)
    for i, b in B.items(): L.B[i] = b @ turn
def statistics(model, windows, device):
    go = lambda ids: model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)  # noqa: E731
    for s in (L.v, L.k, L.w, L.mk, L.mv, L.B, L.saved): s.clear()
    pa.P.arm = pa.P.phase = None; L.mode = "collect"
    for ids in L.text: go(ids)
    L.mode = None; basis(model, device); L.windows = []
    for ids in windows: go(ids); L.windows.append(L.z)  # noqa: E702
    for r in GRID:
        L.mode, L.rank, L.at = "residual", r, 0; stats = old["statistics"](model, windows, device); L.saved[r] = stats, dict(pa.P.raw)  # noqa: E702
        print("rank", r, "Value energy left", round(sum(float((s["v"] / s["n"]).diagonal(dim1=-2, dim2=-1).mul(L.w[i][:, 0].cpu().double() ** 2).sum()) for i, s in stats.items()) / len(stats), 3), flush=True)
    L.mode = None
    return old["statistics"](model, windows, device)
def fit_maps(model, cfg, stats, n, device):
    raw, keep = dict(pa.P.raw), {}
    for r, (s, own) in L.saved.items():
        pa.P.raw = own; old["fit_maps"](model, cfg, s, n, device); keep[f"white_res{r}"] = pa.P.maps["white"], pa.A.weight["white"], pa.P.vweight["white"]; pa.P.vweight = {}
    pa.P.raw = raw; old["fit_maps"](model, cfg, stats, n, device)
    for kind, (m, w, v) in keep.items(): pa.P.maps[kind], pa.A.weight[kind], pa.P.vweight[kind] = m, w, v
def stored(name, regime, bits, n, heads=1, d=128, kept=None):
    if name not in ARMS: return old["stored"](name, regime, bits, n, heads, d, kept)
    r, *rate = ARMS[name]; both = [old["stored"](name, regime, b if b else -32 / d, n, heads, d, kept) for b in rate]  # 0 bits: no scale either
    return [sum(x) / 2 + r * 4 / (len(L.B) * heads * 2 * d) for x in zip(*both)]
for f in (ours, attention, statistics, fit_maps, stored): setattr(pa, f.__name__, f)
pa.ex.attention = attention
def text(key):
    from transformers import AutoTokenizer
    raw = (pa.ex.ROOT / "benchmarks/corpora/wikitext-2-raw-v1/wikitext-2-raw/wiki.valid.raw").read_text(encoding="utf-8")
    ids = AutoTokenizer.from_pretrained(str(pa.ex.ROOT / pa.ex.MODELS[key][0]), local_files_only=True)(raw[: FIT * 7], add_special_tokens=False)["input_ids"]
    assert len(ids) >= FIT; return [ids[a : a + 512] for a in range(0, FIT, 512)]  # noqa: E702
if __name__ == "__main__":
    L.text = text(sys.argv[sys.argv.index("--model") + 1]); pa.main()
