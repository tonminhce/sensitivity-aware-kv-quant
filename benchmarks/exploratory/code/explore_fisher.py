#!/usr/bin/env python3
"""EXPLORATORY: trellis search in the metric of the whole model instead of the Query moment of the layer.

The KL caused by a small error e of one stored vector is e' F e / 2 with F = E[g g'], g = gradient of the log-likelihood of sampled labels
with respect to that vector. F knows the attention weights, the distance of the readers and everything behind the layer; it exists for Values
too, where W_O'W_O is nearly flat. The decoder does not need it. F is measured on the tune articles, token 0 left out (it is stored exactly);
for Keys it is turned back to position 0 and averaged over the positions of the context, as the Query moment is.

    python explore_fisher.py --model qwen3-1.7b --out DIR --articles 12
    python explore_fisher.py --check
"""
import argparse, json, time
from pathlib import Path

import torch

import explore_codes as ec

es, al, ex, A = ec.es, ec.al, ec.ex, ec.A
ARMS = {"tcq": ("tcq", "tcq"), "tcqw": ("tcqw", "tcq"), "fk": ("fisher", "tcq"), "fkv": ("fisher", "fisher"), "wfv": ("tcqw", "fisher")}
RAW, ROOTF = {}, {}


def collect(i, side, s):
    """s: gradients [samples, head, T, d] of one layer, in the frame in which the vector is stored."""
    s = s[:, :, 1:].float()
    if side == 0:
        cos, sin = ex.S.rotary(i, torch.arange(1, s.shape[2] + 1) + ex.S.offset, s.device)
        s, h = es.rotate(s, cos, -sin), cos.shape[-1]
        s[..., : 2 * h] /= (cos * cos + sin * sin).mean()
    s = s.transpose(0, 1).flatten(1, 2)
    RAW[i, side] = RAW.get((i, side), 0.0) + (s.transpose(-1, -2) @ s).cpu().double()


def metric(i, side, inv):
    """F in the coordinates of the map, mean diagonal 1 per head, then R with R'R = F + 0.1 I."""
    c, inv = RAW[i, side], inv.cpu().double()
    if side == 0:
        at = torch.arange(0, ex.S.context, max(1, ex.S.context // 4096))
        c = es.average(c, *(x.double() for x in ex.S.rotary(i, at, "cpu")))
    w = ex.shrink(inv.transpose(-1, -2) @ c @ inv, 1e-2)
    w = w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
    return torch.linalg.cholesky(ex.shrink(w, 0.1).flip(-1, -2)).flip(-1, -2).transpose(-1, -2).float()


def root(i, side):
    if (i, side) not in ROOTF:
        inv = (ex.S.mk, ex.S.mv)[side][i][1]
        ROOTF[i, side] = metric(i, side, inv).to(inv.device)
    return ROOTF[i, side]


ec.ROOTS["fisher"] = root


def check():
    ec.check()
    torch.manual_seed(0)
    d, h, n = 8, 2, 4000
    angle = torch.arange(n + 1)[:, None] * torch.tensor([1.0, 0.3, 0.1])  # 3 rotated pairs, 2 channels without rotation
    old = ex.S.rotary
    ex.S.rotary = lambda i, at, device: (1.19 * angle[at].cos(), 1.19 * angle[at].sin())
    g0 = torch.randn(3, h, n, d) * torch.linspace(0.3, 2, d)
    g = es.rotate(g0, angle[1:].cos(), angle[1:].sin())  # the frame of the stored Key, unit rotation
    collect(0, 0, torch.cat([torch.full((3, h, 1, d), 1e3), g], 2))  # a wild token 0 must not matter
    ex.S.context = n
    got = es.average(RAW[0, 0], *(x.double() for x in ex.S.rotary(0, torch.arange(n), "cpu"))) / (3 * n)
    s = es.rotate(g0[..., None, :].squeeze(-2), angle[1:].cos(), angle[1:].sin()).transpose(0, 1).flatten(1, 2).double()
    want = s.transpose(-1, -2) @ s / (3 * n)
    # the average pairs every gradient with every position, `want` with one: equal up to sampling noise
    assert (got - want).abs().max() < 0.15 * want.abs().max(), (got - want).abs().max()
    collect(0, 1, g)
    eye = torch.eye(d).expand(h, d, d)
    r = metric(0, 1, eye).double()
    c = g[:, :, 1:].transpose(0, 1).flatten(1, 2).double()
    c = c.transpose(-1, -2) @ c
    c = ex.shrink(c, 1e-2)
    c = ex.shrink(c / c.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None], 0.1)
    assert torch.allclose(r.transpose(-1, -2) @ r, c, atol=1e-4)
    ex.S.rotary, ex.S.context = old, 512
    RAW.clear()
    print("fisher self-check passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-1.7b")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--articles", type=int, default=12)
    ap.add_argument("--bits", type=int, nargs="+", default=(2, 3))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        return check()
    out = args.out / args.model
    out.mkdir(parents=True, exist_ok=True)
    dev = json.loads(ex.DEV.read_text(encoding="utf-8"))
    ids = {s: [a["by_model"][args.model]["token_ids"] for a in dev[s]] for s in ("calibration", "tune", "validation")}
    model, cfg = ex.load(args.model, "mps")
    maps, n, path = es.all_maps(model, cfg, ids, "mps"), cfg.num_hidden_layers, out / "moments.pt"
    if path.exists():
        RAW.update(torch.load(path, weights_only=True))
    else:
        t0, al.QUANTIZERS = time.time(), {}
        A.rule, A.plain = None, False
        for j, doc in enumerate(ids["tune"]):
            al.sweep(model, doc, maps, "mps", 8, 1000 * j + 7, collect)
        torch.save(RAW, path)
        print(f"gradient moments on {len(ids['tune'])} tune articles, {time.time() - t0:.0f}s", flush=True)
    spread = [[float(torch.linalg.eigvalsh(r.transpose(-1, -2) @ r).clamp_min(1e-9).log().mean().neg()) for r in (root(i, s).cpu() for i in range(n))] for s in (0, 1)] if ex.S.mk else None
    if spread:  # ln AM/GM of the metric, mean over heads: what shaping can gain at most
        print("ln(AM/GM) of the metric, mean over layers: Keys %.2f Values %.2f" % tuple(sum(x) / n for x in spread))
    ec.ARMS.update(ARMS)
    al.QUANTIZERS, al.SHAPED = dict.fromkeys(ARMS), {}
    arms = {"f16": ("tcq", [(16, 16)] * n, 0), **{f"{q}_{b},{b}": (q, [(b, b)] * n, 0) for b in args.bits for q in ARMS}}
    al.score(model, ids["validation"][: args.articles], arms, maps, "mps", out / "arms.json")


if __name__ == "__main__":
    main()
