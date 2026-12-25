#!/usr/bin/env python3
"""EXPLORATORY: what does bit allocation still gain on top of the combined quantizer?

`tdiag`: maps averaged over token positions. `stack`: the same maps, shaped rounding of the Keys, first token exact.
Sensitivities and schedules as in explore_allocation.py (one gradient sweep per article, exact dynamic program).

    python explore_stack_alloc.py --model qwen3-1.7b --out DIR --articles 12
    python explore_stack_alloc.py --check
"""
import argparse, json
from pathlib import Path

import torch

import explore_stack as es

al, ex, A = es.al, es.ex, es.A
es.KINDS = ("tdiag",)
al.QUANTIZERS = {"tdiag": ("tdiag", "mid+clip"), "stack": ("tdiag", "mid+clip+shape+first")}
CODED, USE = ex.coded, al.use
A.first = False


def coded(x, bits, pair, side):
    """ex.coded with shaped rounding for Keys (one width, or one per KV head) and an exact first token where asked for."""
    if bits == 16:
        return x
    if A.shape and side == 0:
        i = next(i for i, p in ex.S.mk.items() if p is pair)
        m, inv = pair
        u, y = x @ m.transpose(-1, -2), torch.empty_like(x)
        per = list(bits) if isinstance(bits, (list, tuple)) else [bits] * x.shape[1]
        for b in set(per):
            at = torch.tensor([h for h, w in enumerate(per) if w == b], device=x.device)
            y[:, at] = al.shaped(u[:, at], b, A.weight[A.kind][i][at], al.FLIPS) if b != 16 else u[:, at]
        y = y @ inv.transpose(-1, -2)
    else:
        y = CODED(x, bits, pair, side)
    return torch.cat([x[:, :, :1], y[:, :, 1:]], 2) if A.first else y


def use(maps, name):
    USE(maps, name)
    A.first = "first" in al.QUANTIZERS[name][1]


ex.coded, al.use = coded, use
al.keys = lambda x, bits, i, kind: coded(x, bits, ex.S.mk.get(i), 0)


def check():
    es.check()
    torch.manual_seed(0)
    d, heads = 16, 4
    x, root = torch.randn(1, heads, 30, d), torch.randn(heads, d, d, dtype=torch.float64) * torch.linspace(0.1, 2, d)
    w = ex.shrink(root @ root.transpose(-1, -2), 1e-2)
    pair = tuple(t.float() for t in ex.transform("diag", torch.eye(d, dtype=torch.float64).expand(heads, d, d), w, 1e-2))
    ex.S.mk, ex.S.mv, ex.S.code, ex.S.clip = {3: pair}, {3: pair}, "mid", True
    A.kind, A.shape, A.first, A.weight = "tdiag", True, True, {"tdiag": {3: w.float()}}
    y = coded(x, (2, 4, 2, 3), pair, 0)
    assert torch.equal(y[:, :, 0], x[:, :, 0]) and not torch.equal(y[:, :, 1], x[:, :, 1])
    for h, b in enumerate((2, 4, 2, 3)):
        assert torch.allclose(y[:, h], coded(x, b, pair, 0)[:, h], atol=1e-5)
    v = coded(x, (2, 4, 2, 3), pair, 1)
    assert torch.equal(v[:, :, 0], x[:, :, 0]) and torch.allclose(v[:, 1, 1:], CODED(x, 4, pair, 1)[:, 1, 1:], atol=1e-5)
    A.shape = A.first = False
    assert torch.equal(coded(x, 3, pair, 0), CODED(x, 3, pair, 0))
    print("stack self-check passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-1.7b")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--articles", type=int, default=12)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        return check()
    out = args.out / args.model
    out.mkdir(parents=True, exist_ok=True)
    dev = json.loads(ex.DEV.read_text(encoding="utf-8"))
    ids = {s: [a["by_model"][args.model]["token_ids"] for a in dev[s]] for s in ("calibration", "tune", "validation")}
    ids["validation"] = ids["validation"][: args.articles]
    model, cfg = ex.load(args.model, "mps")
    maps = es.all_maps(model, cfg, ids, "mps")
    al.fisher(model, cfg, ids, maps, "mps", out, 8)
    arms = {k: v for k, v in al.build_arms(args.model, out, list(al.QUANTIZERS), args.articles).items() if v[0] in al.QUANTIZERS}
    al.score(model, ids["validation"], arms, maps, "mps", out / "arms.json")


if __name__ == "__main__":
    main()
