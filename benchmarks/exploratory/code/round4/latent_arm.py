#!/usr/bin/env python3
"""Adds arms to published_arms.py: mean Key removal before RoPE (published: CarrierKV 2611.26857) and a latent for the Values.

    python latent_arm.py [the arguments of published_arms.py]      # new arm names: mean, lat64, lat256, lat512
    python latent_arm.py --selfcheck                                # CPU, real tensors of swarm/realdata, no model

latR: every cached token stores R numbers z for the WHOLE model (R = 64: 8 bits each, else 4). Head h of layer l predicts its Value by
m + B z and stores only trellis codes of the rest. The reader never rebuilds a Value: sum_j p_j v_j = sum_j p_j rest_j + B (sum_j p_j z_j) + m.
Encoder: z = B'(v - m) over all layers, so a token (or a prefill block) is coded when its forward pass is over.
Here z comes from the exact pass over the text, as in a prefill with exact states; the pass with errors reuses it."""
import re, sys
import torch
import published_arms as pa
import rel_arms

ARMS = {"mean": 0, "lat64": 64, "lat256": 256, "lat512": 512}
WHITE = {f"w{n}{s}": r for n, r in ARMS.items() if n != "lat512" for s in ("", "_r", "_n")}  # white maps; r: a weight per Key (tcqp), n: the same without the own Query (tcqn)
for name, r in ARMS.items(): pa.OURS[name], pa.ARMS[name] = (f"tdiag_res{r}", "tcqw", "tcq"), ("ours", 128)  # noqa: E701
for name, r in WHITE.items(): pa.OURS[name], pa.ARMS[name] = (f"white_res{r}", "tcqw", "tcqw"), ("ours", 128)  # noqa: E701
ARMS |= WHITE
for name in WHITE:
    if name[-2] == "_": rel_arms.NEW[name] = rel_arms.NEW["tcqp" if name[-1] == "r" else "tcqn"]  # noqa: E701
STEP, CAP = {8: .0625, 4: .3352}, 4096  # uniform steps in units of the rms; tokens used to fit the basis
class L: mode = None; v = {}; k = {}; w = {}; mk = {}; mv = {}; B = {}; z = None; rank = 0; saved = {}; windows = []; at = 0  # noqa: E701,E702
old = {n: getattr(pa, n) for n in ("ours", "attention", "statistics", "fit_maps", "stored")}

def stored_latent(z, r):
    s = L.rms[:r] * STEP[8 if r <= 64 else 4]; n = 128 if r <= 64 else 8
    return (torch.clamp(torch.floor(z[:, :r] / s), -n, n - 1) + .5) * s
def predicted(r, side, i, n):
    "[1, heads, n, d]"
    if side == 0: return pa.turn(L.mk[i].expand(-1, -1, n, -1), i, torch.arange(n))
    p = L.mv[i].expand(-1, n, -1).clone()
    if r: p += (stored_latent(L.z, r) @ L.B[i][:, :r].T).unflatten(-1, (p.shape[0], -1)).transpose(0, 1) / L.w[i]
    return p[None]
def ours(name, x, bits, side, i):
    if name not in ARMS: return old["ours"](name, x, bits, side, i)
    p = predicted(ARMS[name], side, i, L.z.shape[0])[:, :, -x.shape[2]:]
    return old["ours"](name, x - p, bits, side, i) + p
def attention(module, query, key, value, mask, scaling, dropout=0.0, **kw):
    i, n = module.layer_idx, key.shape[2]; exact = lambda: old["attention"](module, query, key, value, mask, scaling)  # noqa: E731
    if L.mode == "collect":
        L.k[i] = L.k.get(i, 0) + pa.turn(key, i, torch.arange(n), back=True)[:, :, 1:].sum(2, keepdim=True); L.v.setdefault(i, []).append(value[0, :, 1:].half().cpu())
    elif L.mode == "residual":  # moments of what is left to code; the text itself runs exactly
        if i == 0: L.z = L.windows[L.at]; L.at += 1
        rest = [x - predicted(L.rank, s, i, n) for s, x in enumerate((key, value))]
        for x in rest: x[:, :, 0] = 0
        old["attention"](module, query, *rest, mask, scaling); pa.P.phase = None; out = exact(); pa.P.phase = "stats"; return out
    elif pa.P.phase is None and pa.P.arm is None and L.B:
        z = ((value[0] - L.mv[i]) * L.w[i]).transpose(0, 1).flatten(1) @ L.B[i]; L.z = z if i == 0 else L.z + z
    return exact()
def statistics(model, windows, device):
    go = lambda ids: model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)  # noqa: E731
    for s in (L.v, L.k, L.w, L.mk, L.mv, L.B, L.saved): s.clear()
    pa.P.arm = pa.P.phase = None; L.mode = "collect"
    for ids in windows: go(ids)
    L.mode, G = None, 0; step = -(-sum(v.shape[1] for v in L.v[0]) // CAP)
    for i, v in L.v.items():
        v = torch.cat(v, 1); L.mk[i] = L.k[i] / v.shape[1]; v = v[:, ::step].float(); m = v.mean(1, keepdim=True)
        o = model.model.layers[i].self_attn.o_proj.packed.rows(slice(None)).cpu().float(); w = o.pow(2).sum(0).view(v.shape[0], -1, v.shape[-1]).sum(1).sqrt()[:, None]
        x = ((v - m) * w).transpose(0, 1).flatten(1); c = (len(x) / x.pow(2).sum()).sqrt(); x *= c; G = G + x @ x.T; L.v[i] = x.half(); L.mv[i], L.w[i] = m.to(device), (w * c).to(device)
    e, U = torch.linalg.eigh(G.double()); r = min(max(ARMS.values()), len(e) - 1); e, U = e.flip(0)[:r].clamp(min=1e-9), U.flip(1)[:, :r]
    L.rms = (e / len(U)).sqrt().float().to(device)
    for i in list(L.v): L.B[i] = (L.v.pop(i).float().T @ (U / e.sqrt()).float()).to(device)
    L.windows = []
    for ids in windows: go(ids); L.windows.append(L.z)
    for r in sorted(set(ARMS.values())):  # ponytail: in-sample residuals; cross-fit if the basis is fitted on fewer than ~10 x r tokens
        L.mode, L.rank, L.at = "residual", r, 0; stats = old["statistics"](model, windows, device); L.saved[r] = stats, dict(pa.P.raw)
    L.mode = None
    return old["statistics"](model, windows, device)
def fit_maps(model, cfg, stats, n, device):
    raw, keep = dict(pa.P.raw), {}
    for r, (s, own) in L.saved.items():
        pa.P.raw = own; old["fit_maps"](model, cfg, s, n, device); keep.update({f"{k}_res{r}": (pa.P.maps[k], pa.A.weight[k], pa.P.vweight.get(k)) for k in ("tdiag", "white")}); pa.P.vweight = {}
    pa.P.raw = raw; old["fit_maps"](model, cfg, stats, n, device)
    for kind, (m, w, v) in keep.items(): pa.P.maps[kind], pa.A.weight[kind], pa.P.vweight[kind] = m, w, v
def stored(name, regime, bits, n, heads=1, d=128, kept=None):
    r = ARMS.get(name, 0); more = r * (8 if r <= 64 else 4) / (len(L.B) * heads * 2 * d) if r else 0
    return [x + more for x in old["stored"](name, regime, bits, n, heads, d, kept)]
for f in (ours, attention, statistics, fit_maps, stored): setattr(pa, f.__name__, f)
pa.ex.attention = attention
def hook(name, x, bits, i, pos, query):
    p = predicted(ARMS[name], 0, i, L.z.shape[0])[:, :, -x.shape[2]:]
    return rel_arms.keys(name, x - p, bits, i, pos, query, f"white_res{ARMS[name]}", x) + p
rel_arms.R.hook, rel_arms.R.hooked, rel_arms.R.want = hook, {n for n in WHITE if n[-2] == "_"}, lambda: L.mode is None
fit_all = pa.statistics
pa.statistics = lambda model, *a: (rel_arms.install(model), fit_all(model, *a))[1]

def selfcheck(layers=(0, 9, 18, 27)):
    import types, offline_real as o
    NS = types.SimpleNamespace; pa.ex.attention = attention
    class Fake:  # all 28 layers get their exact inputs; only the outputs of `layers` are kept
        layers = {i: NS(self_attn=NS(o_proj=NS(packed=NS(rows=lambda at, i=i: o.load(f"L{i:02d}_wo.npy")[at])))) for i in range(28)}
        def __call__(self, input_ids, use_cache=False):
            t, out = o.NAMES[int(input_ids[0, 0])], {}
            for i in range(28):
                if pa.P.arm and i not in layers: continue
                y = pa.attention(NS(layer_idx=i), *(o.load(f"{t}_L{i:02d}_{c}.npy")[None] for c in "qkv"), None, 128 ** -.5)[0][0].flatten(1)
                if i in layers and pa.P.phase is None and L.mode is None: out[i] = y[256:] @ o.load(f"L{i:02d}_wo.npy").T
            return out
    fake = Fake(); model = NS(model=fake); text = torch.tensor([[3]])
    ARMS.pop("lat512")
    with torch.no_grad():
        stats = pa.statistics(model, [[0], [1], [2]], "cpu"); pa.fit_maps(model, None, stats, 512, "cpu"); ref = fake(text)
        for arm in ("tcqw", "white_v", "mean", "wmean", "wmean_r", "wmean_n", "lat256", "wlat256", "wlat256_r", "wlat256_n"):
            pa.P.arm = (arm, "s1n1", 2); y = fake(text); pa.P.arm = None
            print(arm, "bits", round(pa.stored(arm, "s1n1", 2, 512, 8)[1], 4), {i: round(1e3 * float((y[i] - ref[i]).pow(2).sum() / ref[i].pow(2).sum()), 2) for i in layers}, flush=True)
if __name__ == "__main__":
    selfcheck() if "--selfcheck" in sys.argv else pa.main()
