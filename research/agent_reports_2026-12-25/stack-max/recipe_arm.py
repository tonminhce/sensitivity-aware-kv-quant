#!/usr/bin/env python3
"""EXPLORATORY: the stacked recipes and the SealKV-like codec (lib.Side) as arms of published_arms.py. Qwen3-1.7B, regime s1n1.

    python recipe_arm.py --model qwen3-1.7b --out DIR --regimes s1n1 --arms tcqw seal sealw tcqweq open lean leanv leank --bits 2 3 --lengths 512 --texts 12

  seal    Hadamard, means of 16 tokens (INT4), trellis with plain squared error: b + 0.406 bits per value, as SealKV stores them
  sealw   the same bytes and decoder, Keys searched in the metric of the Queries
  tcqweq  tcqw at the bytes of seal
  open    static mean + gtd map; no token needs another one
  lean    open + prediction from the previous token (restart 32) + 8 rotary pairs of the mean
  leanv   lean with one more bit for the Values, leank for the Keys (0.5 bit more per value on average)
The means of a block use all its 16 tokens, also in the newest block: this favours seal and sealw.
"""
import sys

import torch

import published_arms as pa
from lean import LEAN, OPEN
from lib import Side, posavg, rope, second
from p1 import E1, S0, SW

P = pa.P
RECIPES = {  # Keys, Values, extra bits of Keys and Values, stored bits beyond b + 0.25
    "seal": (S0, S0, 0, 0, E1), "sealw": (SW, S0, 0, 0, E1), "tcqweq": ({}, {"w": 0}, E1, E1, E1), "tcqwside": ({}, {"w": 0}, 0, 0, 0),
    "open": (*OPEN, 0, 0, 0), "lean": (*LEAN, 0, 0, 0), "leanv": (*LEAN, 0, 1, 0.5), "leank": (*LEAN, 1, 0, 0.5),
}  # fmt: skip
for name in RECIPES:
    pa.OURS[name], pa.ARMS[name] = ("tdiag", "tcqw", "tcq"), ("ours", 128)
RAW, SIDES, SET = {}, {}, {}


class Keep(dict):  # lib.Side empties its cache for every new recipe; here all recipes alternate
    def clear(self):
        pass


def side_of(i, side):
    if (i, side) not in SIDES:
        q, k, v = zip(*RAW[i])
        if side == 0:
            wt = posavg(second([rope(y, torch.arange(y.shape[1]), -1).reshape(8, -1, 128) for y in q]))
        else:
            o = SET["model"].model.layers[i].self_attn.o_proj.packed.rows(slice(None)).cpu().double().reshape(-1, 8, 2, 128)
            wt = torch.einsum("ohgc,ohge->hce", o, o)
        s = SIDES[i, side] = Side(i, "kv"[side], list((k, v)[side]), (k, v)[side][0], wt)
        s.cache = Keep()
    return SIDES[i, side]


def install(model):
    RAW.clear(), SIDES.clear()
    first, SET["model"] = "model" not in SET, model
    if not first:
        return
    attention, quantized, stored = pa.attention, pa.quantized, pa.stored

    def new_attention(module, query, key, value, *a, **kw):
        i = module.layer_idx
        if P.phase == "stats" and len(RAW.setdefault(i, [])) < 3:
            RAW[i].append(tuple(x[0, :, :512].float().cpu().clone() for x in (query, key, value)))
        elif P.arm and P.arm[0] in RECIPES:
            assert P.arm[1] in ("s1n1", "s1w0") and P.phase is None
            SET["x"] = key, value
        return attention(module, query, key, value, *a, **kw)

    def new_quantized(name, x, bits, side, i, pos, query):
        if name not in RECIPES:
            return quantized(name, x, bits, side, i, pos, query)
        s = side_of(i, side)
        s.x = SET["x"][side][0].float().cpu()
        s.n = s.x.shape[1]
        return s(bits + RECIPES[name][2 + side], RECIPES[name][side])[None, :, 1:].to(x.device)

    def new_stored(name, *a, **kw):
        return [x + (RECIPES[name][4] if name in RECIPES else 0) for x in stored(name, *a, **kw)]

    pa.attention = pa.ex.attention = new_attention
    pa.quantized, pa.stored = new_quantized, new_stored


if __name__ == "__main__":
    if "--model" in sys.argv:
        fit = pa.statistics
        pa.statistics = lambda model, *a: (install(model), fit(model, *a))[-1]
        sys.exit(pa.main())
    from types import SimpleNamespace as NS

    import lib
    import offline_real as o  # CPU check on saved tensors: regime s1w0 must repeat Layer.err

    for i in (5, 22):
        fake = o.Layer(i)
        model, L = NS(model=fake), lib.Layer(i, "tune1")
        install(model)
        pa.fit_maps(model, None, pa.statistics(model, [[0], [1], [2]], "cpu"), 512, "cpu")
        text = torch.tensor([[3]])
        with torch.no_grad():
            P.arm = None
            ref = fake(text)[256:]
            for name in ("tcqw", *RECIPES):
                P.arm = (name, "s1w0", 2)
                got = 1e3 * float((fake(text)[256:] - ref).pow(2).sum() / ref.pow(2).sum())
                k, v, a, b, _ = RECIPES.get(name, RECIPES["tcqwside"])
                want = 1e3 * L.err(L.K(2 + a, k), L.V(2 + b, v))
                P.arm = (name, "s1n1", 2)
                own = 1e3 * float((fake(text)[256:] - ref).pow(2).sum() / ref.pow(2).sum())
                print(i, f"{name:9} {got:7.2f} {want:7.2f}   newest exact {own:7.2f}", flush=True)
