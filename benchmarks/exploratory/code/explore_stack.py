#!/usr/bin/env python3
"""EXPLORATORY: position-robust maps and shaped rounding of the Keys together, uniform bits, at any token position.

    OFFSET=3584 python explore_stack.py --model qwen3-1.7b --out DIR/p3584 --articles 12
    python explore_stack.py --check

Shaped rounding needs W = M^-T E[q q'] M^-1. E[q q'] comes from the calibration text as it is (diag), from the same text averaged over
the positions 0..OFFSET + 511 (tdiag), or from the weights alone, averaged in the same way (wdiag).
"""
import argparse, json, os
from pathlib import Path

import torch

import explore_allocation as al

ex, A, OFFSET = al.ex, al.A, int(os.environ.get("OFFSET", 0))
KINDS = ("diag", "tdiag", "wdiag")
al.SHAPED.update({**{k: (k, "mid+clip") for k in KINDS}, **{k + "_shape": (k, "mid+clip+shape") for k in KINDS}})
INNER, FULL = ex.attention, {}  # FULL: layer -> second moment of the Queries before the rotary embedding


def rotate(x, cos, sin):
    h = cos.shape[-1]
    u, v = x[..., :h], x[..., h : 2 * h]
    return torch.cat([u * cos - v * sin, v * cos + u * sin, x[..., 2 * h :]], -1)


def average(c, cos, sin):
    """Mean over positions of R c R' for the rotations R given by cos, sin [positions, pairs]; c is [heads, d, d]."""
    h, d = cos.shape[-1], c.shape[-1]
    one, zero = torch.ones(len(cos), d - 2 * h, dtype=c.dtype), torch.zeros(len(cos), d - 2 * h, dtype=c.dtype)
    # R x = a * x + b * x[swap], channel by channel
    a, b = torch.cat([cos, cos, one], 1), torch.cat([-sin, sin, zero], 1)
    swap = torch.cat([torch.arange(h, 2 * h), torch.arange(h), torch.arange(2 * h, d)])
    m = lambda x, y: x.T @ y / len(x)  # noqa: E731
    return m(a, a) * c + m(b, b) * c[:, swap][:, :, swap] + m(b, a) * c[:, swap] + m(a, b) * c[:, :, swap]


def attention(module, query, key, value, *args, **kw):
    if ex.S.stats is not None:
        i = module.layer_idx
        cos, sin = ex.S.rotary(i, torch.arange(query.shape[2]) + ex.S.offset, query.device)
        q, h = rotate(query[0], cos, -sin), cos.shape[-1]
        q[..., : 2 * h] /= (cos * cos + sin * sin).mean()  # Phi-4-mini scales the embedding; its unrotated channels are not scaled
        q = q.reshape(key.shape[1], -1, key.shape[-1])
        FULL[i] = FULL.get(i, 0.0) + (q.transpose(-1, -2) @ q / q.shape[1]).cpu().double()
    return INNER(module, query, key, value, *args, **kw)


ex.attention = attention


def from_weights(layer, cfg, d):
    """Second moment of the Queries before the rotary embedding for an isotropic input of the attention block, mean diagonal 1."""
    at, g = layer.self_attn, layer.input_layernorm.weight.cpu().double()
    rows = lambda m: m.packed.rows(slice(None)).cpu().double()  # noqa: E731
    heads, kv = cfg.num_attention_heads, cfg.num_key_value_heads
    w = rows(at.qkv_proj)[: heads * d] if hasattr(at, "qkv_proj") else rows(at.q_proj)
    w = (w * g).reshape(heads, d, len(g))
    c = w @ w.transpose(-1, -2)
    norm = getattr(at, "q_norm", None)
    if norm is not None:
        gain = norm.weight.cpu().double()
        c = c * gain[:, None] * gain / c.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
    c = c.unflatten(0, (kv, -1)).mean(1)
    return c / c.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]


def all_maps(model, cfg, ids, device):
    ex.S.stats = {}
    ex.nll(model, ids["calibration"] + ids["tune"], device)
    stats, ex.S.stats = ex.S.stats, None
    ex.S.offset, ex.S.context = OFFSET, OFFSET + 512
    maps = {}
    for kind in KINDS:
        ex.fit(model, cfg, stats, [kind, kind], 1e-2, device)
        maps[kind] = ex.S.mk, ex.S.mv
        for i, (_, inv) in ex.S.mk.items():
            inv, d = inv.cpu().double(), inv.shape[-1]
            if kind == "diag":
                c = stats[i]["q"] / stats[i]["n"]
            else:
                cos, sin = (x.double() for x in ex.S.rotary(i, torch.arange(0, ex.S.context, max(1, ex.S.context // 4096)), "cpu"))
                c = average(FULL[i] if kind == "tdiag" else from_weights(model.model.layers[i], cfg, d), cos, sin)
            w = ex.shrink(inv.transpose(-1, -2) @ c @ inv, 1e-2)
            A.weight.setdefault(kind, {})[i] = (w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]).float().to(device)
    return maps


def check():
    torch.manual_seed(0)
    x = torch.randn(2, 9, 10, dtype=torch.float64)
    c, angle = x.transpose(-1, -2) @ x, torch.rand(7, 4, dtype=torch.float64) * 6
    got, want = average(c, angle.cos(), angle.sin()), 0
    for t in angle:
        r = rotate(torch.eye(10, dtype=torch.float64), t.cos(), t.sin()).T  # rows are rotated unit vectors
        assert torch.allclose(rotate(x, t.cos(), t.sin()), x @ r.T)
        want = want + r @ c @ r.T / len(angle)
    assert torch.allclose(got, want)
    al.self_check()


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
    maps, n = all_maps(model, cfg, ids, "mps"), cfg.num_hidden_layers
    arms = {"f16": ("diag", [(16, 16)] * n, 0)}
    for b in (2, 3, 4):
        for q in (*KINDS, *(k + "_shape" for k in KINDS)):
            for skip in (0, 1) if q in ("diag", "tdiag_shape", "wdiag_shape") else (0,):
                arms[f"{q}_{b},{b}" + "_skip1" * skip] = (q, [(b, b)] * n, skip)
    al.score(model, ids["validation"][: args.articles], arms, maps, "mps", out / "arms.json")


if __name__ == "__main__":
    main()
