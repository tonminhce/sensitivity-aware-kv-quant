#!/usr/bin/env python3
"""EXPLORATORY: trellis codes with a Query-weighted search on top of the position-averaged maps, uniform bits, at any token position.

All arms store the same bytes per vector at the same bits. `first`: the first token is exact.
    OFFSET=3584 python explore_codes.py --model qwen3-1.7b --out DIR/p3584 --articles 12
    python explore_codes.py --check
"""
import argparse, json, time
from pathlib import Path

import torch

import explore_stack as es
import trellis

al, ex, A = es.al, es.ex, es.A
es.KINDS = ("tdiag",)
ARMS = {  # name: (Key code, Value code)
    "mid": ("mid", "mid"), "shape": ("shape", "mid"), "lloyd": ("lloyd", "lloyd"),
    "tcq": ("tcq", "tcq"), "tcqw_mid": ("tcqw", "mid"), "tcqw": ("tcqw", "tcq"),
}  # fmt: skip
CODED, ROOT = ex.coded, {}
A.codes = ("mid", "mid")


def root(i):
    if i not in ROOT:  # lower triangular R with R'R = W + 0.1 I
        w = ex.shrink(A.weight["tdiag"][i].cpu().double(), 0.1).flip(-1, -2)
        ROOT[i] = torch.linalg.cholesky(w).flip(-1, -2).transpose(-1, -2).float().to(A.weight["tdiag"][i].device)
    return ROOT[i]


ROOTS = {"tcqw": lambda i, side: root(i)}


def coded(x, bits, pair, side):
    if bits == 16:
        return x
    code, (m, inv) = A.codes[side], pair
    if code == "mid":
        y = CODED(x, bits, pair, side)
    else:
        i = next(i for i, p in (ex.S.mk, ex.S.mv)[side].items() if p is pair)
        u = x @ m.transpose(-1, -2)
        y = (
            al.shaped(u, bits, A.weight["tdiag"][i], al.FLIPS) if code == "shape"
            else trellis.compact(u, bits, 0 if code == "lloyd" else 4, ROOTS[code](i, side) if code in ROOTS else None)
        ) @ inv.transpose(-1, -2)  # fmt: skip
    return torch.cat([x[:, :, :1], y[:, :, 1:]], 2)


def use(maps, name):
    ex.S.mk, ex.S.mv = maps["tdiag"]
    ex.S.code, ex.S.clip, A.codes = "mid", True, ARMS[name]


ex.coded, al.use, al.keys = coded, use, lambda x, bits, i, kind: coded(x, bits, ex.S.mk.get(i), 0)
A.kind = "tdiag"


def check():
    es.check()
    torch.manual_seed(0)
    d, h = 128, 2
    x, r = torch.randn(1, h, 60, d), torch.randn(h, d, d, dtype=torch.float64) * torch.exp(torch.randn(d, dtype=torch.float64))
    w = ex.shrink(r @ r.transpose(-1, -2), 1e-2)
    w = (w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]).float()
    eye = torch.eye(d).expand(h, d, d)
    A.weight["tdiag"], maps = {0: w}, {"tdiag": ({0: (eye, eye)}, {0: (eye, eye)})}
    assert torch.allclose(root(0).transpose(-1, -2) @ root(0), ex.shrink(w, 0.1), atol=1e-4)
    cost = {}
    for name in ARMS:
        use(maps, name)
        y = coded(x, 2, ex.S.mk[0], 0)
        assert torch.equal(y[:, :, 0], x[:, :, 0])
        e = (y - x)[0]
        cost[name] = float(((e @ w) * e).sum()), float((e * e).sum())
    print({k: (round(a), round(b)) for k, (a, b) in cost.items()})
    assert cost["tcqw"][0] < cost["shape"][0] < cost["mid"][0] and cost["tcq"][1] < cost["lloyd"][1] < cost["mid"][1]
    ROOT.clear()
    print("codes self-check passed")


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
    model, cfg = ex.load(args.model, "mps")
    maps, n = es.all_maps(model, cfg, ids, "mps"), cfg.num_hidden_layers
    al.QUANTIZERS = dict.fromkeys(ARMS)
    al.SHAPED = {}
    arms = {"f16": ("mid", [(16, 16)] * n, 0), **{f"{q}_{b},{b}": (q, [(b, b)] * n, 0) for b in (2, 3, 4) for q in ARMS}}
    al.score(model, ids["validation"][: args.articles], arms, maps, "mps", out / "arms.json")


if __name__ == "__main__":
    main()
