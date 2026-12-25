#!/usr/bin/env python3
"""EXPLORATORY: arm.py (errors of cached tokens made to cancel) as arms of published_arms.py. Qwen3-1.7B, regime s1n1. Same bytes, same decoder as tcqw.

    python noise_arm.py --model qwen3-1.7b --out DIR --regimes s1n1 --arms tcqw tcqp noisev noise relnoise --bits 2 3 --lengths 512 --texts 12

  noisev    Keys as tcqw, Values with error feedback
  noise     Keys with error feedback too (KVall of the agent)
  relnoise  Keys as tcqp of rel_arms.py (weight per Key), Values with error feedback
"""
import sys

import torch

import published_arms as pa
import rel_arms
import arm as A

P = pa.P
NEW, RAW, FIT, NOW, SET = ("noisev", "noise", "relnoise"), {}, {}, {}, {}
for name in NEW:
    pa.OURS[name], pa.ARMS[name] = ("tdiag", "tcqw", "tcq"), ("ours", 128)
rel_arms.NEW["relnoise"] = rel_arms.NEW["tcqp"]


def state(i, bits):
    if (i, bits) not in FIT:
        (mk, ik), (mv, iv) = (P.maps["tdiag"][s][i] for s in (0, 1))
        m = A.NS(**{n: x.cpu().float() for n, x in dict(mk=mk, ik=ik, mv=mv, iv=iv, root=pa.root("tdiag", i)).items()})
        FIT[i, bits] = A.fit(m, SET["o"](i), RAW[i], bits, False)
    return FIT[i, bits]


def install(model):
    SET["o"] = lambda i: model.model.layers[i].self_attn.o_proj.packed.rows(slice(None)).cpu().float()
    RAW.clear(), FIT.clear()
    if "on" in SET:
        return
    SET["on"], attention, quantized = True, pa.attention, pa.quantized

    def new_attention(module, query, key, value, *a, **kw):
        i = module.layer_idx
        if P.phase == "stats" and len(RAW.setdefault(i, [])) < 3:
            RAW[i].append(tuple(x[0, :, :512].float().cpu().clone() for x in (query, key, value)))
        elif P.arm and P.arm[0] in NEW:
            assert P.arm[1] == "s1n1" and P.phase is None
            NOW.update(x=(query, key, value))
        return attention(module, query, key, value, *a, **kw)

    def new_quantized(name, x, bits, side, i, pos, query):
        if name not in NEW:
            return quantized(name, x, bits, side, i, pos, query)
        s = state(i, bits)
        if side == 0:
            t = NOW["t"] = A.Raw(s.lay, *(z[0].float().cpu() for z in NOW["x"]))
            if name == "noise":
                kh = A.feed(t.uk, bits, *A.planK(t, s.bk, s.prof, False, s.fk), s.capk, s.lay.m.root) @ s.lay.m.ik.transpose(-1, -2)
                y = kh[None, :, 1:].to(x.device)
            else:
                y = quantized("tcqw" if name == "noisev" else name, x, bits, 0, i, pos, query)
            NOW["k"] = torch.cat([NOW["x"][1][:, :, :1], y], 2)[0].float().cpu()
            return y
        t = NOW["t"]
        v = A.feed(t.uv, bits, *A.planV(t, A.rows(t.q, NOW["k"]), s.bz, s.prof, False, s.f0), s.capv, s.R, s.B) @ s.lay.m.iv.transpose(-1, -2)
        return v[None, :, 1:].to(x.device)

    pa.attention = pa.ex.attention = new_attention
    pa.quantized = new_quantized


if __name__ == "__main__":
    if "--model" in sys.argv:
        fit = pa.statistics
        pa.statistics = lambda model, *a: (rel_arms.install(model), install(model), fit(model, *a))[-1]
        sys.exit(pa.main())
    import offline_real as o  # CPU check on saved tensors: noise must repeat run3 ("KVall@b_own"), relnoise must not be worse than tcqp

    for i in (5, 22):
        fake = o.Layer(i)
        model = A.NS(model=fake)
        rel_arms.install(model), install(model)
        pa.fit_maps(model, None, pa.statistics(model, [[0], [1], [2]], "cpu"), 512, "cpu")
        text = torch.tensor([[3]])
        with torch.no_grad():
            P.arm = None
            ref = fake(text)[256:]
            for name in ("tcqw", "tcqp", "noisev", "noise", "relnoise"):
                P.arm = (name, "s1n1", 2)
                print(i, name, round(1e3 * float((fake(text)[256:] - ref).pow(2).sum() / ref.pow(2).sum()), 2), flush=True)
        FIT.clear(), RAW.clear()
