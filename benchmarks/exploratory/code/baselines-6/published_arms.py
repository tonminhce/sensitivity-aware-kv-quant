#!/usr/bin/env python3
"""EXPLORATORY: published KV quantizers against ours at equal bytes, KL from the unquantized cache per token, on joined articles.

    python published_arms.py --model qwen3-1.7b --out DIR      # resumable, writes DIR/MODEL.json after every arm
    python published_arms.py --report --out DIR
    python published_arms.py --check                           # CPU, needs no model file

Reads only `dev_splits_v1.json`: calibration and tune articles for fitting, validation articles for scoring.

Every arm of a regime protects the same tokens, so equal bits per quantized value are equal bytes:
  s1w0     the first token is exact, everything else is read from the codes, the newest token included
  s1n1     as s1w0, but the newest token reads its own Key and Value exact, as in an engine that still holds them
  s4w128   the first 4 tokens and the window of KIVI are exact: Keys leave it in blocks of 128 tokens, Values one by one
An arm written `name@regime_bits` stores bits + 0.25 per quantized value, scales, zero points and flags included. Only
kivi64 (+0.5), flagrot32 (+0.5), kivi32 (+1) and rotatekv20 (more exact tokens) differ: points on the curve.

  wush, wush_avg, wush_pos  WUSH-KV 2609.38121, eq. 1 and 5: moments as they are, mixed with shifted copies as FlagRot
                            App. A.4 does, averaged over the positions of the scored text as `tdiag` does
  flagrot (32)              FlagRot-auto 2611.03992, sections 3.1, 3.2: per Key and piece identity or Hadamard, or Hadamard of the
                            head, by query-weighted error; mean Key removal with mask and model switch. Pieces = scale groups
  turbo                     TurboQuant 2504.19874, algorithm 1
  rotatekv, rotatekv20      RotateKV 2501.16383 and its code, without and with the tokens that it keeps by itself
  kivi32, kivi64, kivi128   KIVI 2402.02750: groups of that many tokens (Keys) or channels (Values), FP16 scale and minimum
  squat                     SQuat 2503.24358, algorithm 1, on top of kivi128
  diag, tdiag, shape, tcqw  ours; tcq is tcqw without the Query weight
  wush_mid, wush_shape, wush_tcqw, wush_pos_mid, wush_pos_shape, wush_pos_tcqw   our codes on the maps of wush and wush_pos
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import explore_codes as ec
import published_quantizers as pq

es, al, ex, trellis, A = ec.es, ec.al, ec.ex, ec.trellis, ec.A
REGIMES = {"s1w0": (1, 0), "s1n1": (1, 1), "s4w128": (4, 128), "s128r256": (128, 256), "s4r128": (4, 128), "s4r64": (4, 64)}  # exact first tokens, exact newest tokens
SLIDE = {"s128r256", "s4r128", "s4r64"}  # settings of SealKV, KVBits, BellowsKV: Keys and Values of exactly the newest tokens, the reading one included (SealKV, algorithm 1)
ARMS = {  # name: (family, values per scale)
    "wush": ("wush", 128), "wush_avg": ("wush", 128), "wush_pos": ("wush", 128), "flagrot": ("flagrot", 64), "flagrot32": ("flagrot", 32),
    "turbo": ("turbo", 128), "rotatekv": ("rotatekv", 64), "rotatekv20": ("rotatekv", 64), "kivi128": ("kivi", 128), "kivi64": ("kivi", 64), "kivi32": ("kivi", 32),
    "squat": ("squat", 128), }  # fmt: skip
OURS = {  # name: (map, Key code, Value code)
    "diag": ("diag", "mid", "mid"), "tdiag": ("tdiag", "mid", "mid"), "shape": ("tdiag", "shape", "mid"), "tcq": ("tdiag", "tcq", "tcq"), "tcqw": ("tdiag", "tcqw", "tcq"),
    "white_k": ("white_k", "tcqw", "tcq"), "white_v": ("white", "tcqw", "tcqw"), "dwhite": ("dwhite", "tcqw", "tcq"),
    **{f"{m}_{k}": (m, k, v) for m in ("wush", "wush_pos") for k, v in (("mid", "mid"), ("shape", "mid"), ("tcqw", "tcq"))},
}  # fmt: skip
ARMS.update(dict.fromkeys(OURS, ("ours", 128)))
ONLY = {**dict.fromkeys(("kivi128", "kivi64", "kivi32", "squat", "flagrot32"), "s4w128"), "rotatekv20": "s1w0"}  # Key groups need a window; the others are extra points
PAD = 16  # channels with one more bit where the paper stores one FP16 scale per vector, so that these arms use all bytes too
GAMMA = 1e-2  # WUSH-KV, damping
SHIFTS = [j * 32768 // 8 for j in range(1, 8)]  # FlagRot, App. A.4
SINKS = 20  # RotateKV code: tokens that hold the 20 largest entries of a layer input
SQUAT = {"lam": 1e-3, "rank": 60, "block": 64}  # the two long-text commands of the SQuat README
FIT, BLOCK, ROWS, LOGITS = 2048, 512, 512, 256  # tokens per fitting window and score; queries and logits computed at once


class P:
    phase = None  # "stats", "masks" or None
    arm = None  # (name, regime, bits) that is being scored
    maps: dict = {}  # name -> (Key maps, Value maps), layer -> (M, M^-1)
    raw: dict = {}  # layer -> sums of the second moments of Queries and Keys before the rotary embedding
    mean: dict = {}  # layer -> mean Key [heads, 1, d]
    cq: dict = {}  # layer -> second moment of the Queries
    order: dict = {}  # layer -> channel order of RotateKV
    premean: dict = {}
    limit: dict = {}  # layer -> size of the SINKS-th largest entry of the layer input in the fitting windows
    kept: dict = {}  # layer -> tokens above it in the current text
    masks: dict = {}  # (bits, group) -> layer -> error of the plain codes [without, with mean removal]
    centre = True
    root: dict = {}  # (map, layer, side) -> see root
    vweight: dict = {}  # map -> layer -> error weight of the Values
    cache: dict = {}  # layer -> (Keys, Values) of the exact pass: what the cache and its window hold when only the reading token carries errors


# --------------------------------------------------------------------------- codes; x is [1, heads, tokens, d]
def grouped(code, x, g):
    return code(x.unflatten(-1, (-1, g))).flatten(-2)


@functools.lru_cache(maxsize=None)
def quest_step(bits):
    "Step / rms of the evenly spaced 2^bits levels with the smallest squared error on a Gaussian."
    x, n = np.linspace(0, 10, 200001), 2 ** (bits - 1)
    w = np.exp(-x * x / 2)
    lo, hi = 0.01, 2.0
    for _ in range(6):
        s = np.linspace(lo, hi, 41)
        at = np.argmin([(w * (x - (np.minimum(np.floor(x / t), n - 1) + 0.5) * t) ** 2).sum() for t in s])
        lo, hi = s[max(at - 1, 0)], s[min(at + 1, 40)]
    return float(s[at])


def quest(x, bits):
    rms = pq.fp16(x.pow(2).mean(-1, keepdim=True).sqrt())
    out = []
    for part, b in ((x[..., :PAD], bits + 1), (x[..., PAD:], bits)):
        step, n = rms * quest_step(b), 2 ** (b - 1)
        step = torch.where(step == 0, torch.ones_like(step), step)
        out.append((torch.clamp(torch.floor(part / step), -n, n - 1) + 0.5) * step)
    return torch.cat(out, -1) * (rms > 0)


def turbo(x, bits):
    rot = pq.turbo_tables(x.shape[-1], bits, x.device)[0]
    norm = pq.fp16(torch.linalg.vector_norm(x, dim=-1, keepdim=True))
    z, out = x @ rot.T / torch.where(norm == 0, torch.ones_like(norm), norm), []
    for part, b in ((z[..., :PAD], bits + 1), (z[..., PAD:], bits)):
        _, c, edges, _ = pq.turbo_tables(x.shape[-1], b, x.device)
        out.append(c[torch.bucketize(part.contiguous(), edges)])
    return torch.cat(out, -1) @ rot * norm


def asym8(x, bits, clip):
    "RotateKV: one byte for the scale, one for the zero point."
    lo, hi, top = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True), 2**bits - 1
    s = (hi - lo) * clip / top
    s = trellis.log8(torch.where(s == 0, torch.ones_like(s), s))
    zero = torch.round(-lo * clip / s).clamp(-128, 127)
    return (torch.clamp(torch.round(x / s) + zero, 0, top) - zero) * s


def turn(x, i, pos, back=False):
    cos, sin = ex.S.rotary(i, pos, x.device)
    size = cos * cos + sin * sin  # not 1 where the model scales the embedding
    return es.rotate(x, cos / size, -sin / size) if back else es.rotate(x, cos, sin)


def rotatekv(x, bits, side, i, pos, g):
    h, d = x.shape[1], x.shape[-1]
    code = lambda y: grouped(lambda z: asym8(z, bits, 0.8 if bits == 2 else 1.0), y, g)  # noqa: E731
    if side:
        w = pq.walsh(d, x.device)
        y = code(x @ w) @ w
    else:
        order = P.order[i]
        y = code(pq.head_groups(turn(x, i, pos, back=True))[..., order])[..., order.argsort()]
        y = pq.head_groups(y.unflatten(-1, (h, d)).transpose(1, 2)).unflatten(-1, (h, d)).transpose(1, 2)
        y = turn(y, i, pos)
    return torch.where(P.kept[i][pos][:, None], x, y) if i in P.kept else y


def piece_cost(e, i, g):
    "Query-weighted error of every piece of g channels."
    n = e.shape[-1] // g
    m = torch.stack([P.cq[i][:, j * g : (j + 1) * g, j * g : (j + 1) * g] for j in range(n)], 1)  # [heads, piece, g, g]
    e = e[0].unflatten(-1, (n, g)).transpose(1, 2)  # [heads, piece, tokens, g]
    return ((e @ m) * e).sum(-1).transpose(1, 2)[None]


def flagrot(x, bits, i, g):
    d = x.shape[-1]
    rtn = lambda y: grouped(lambda z: pq.asym(z, bits, 1.0), y, g)  # noqa: E731
    mean = 0.0
    if P.centre:
        off, on = P.masks[bits, g][i]
        mean = P.mean[i] * (on < off).repeat_interleave(g, -1)[:, None]
    u, small, large = x - mean, pq.walsh(g, x.device), pq.walsh(d, x.device)
    plain = rtn(u)
    pieces = grouped(lambda z: z @ small, rtn(grouped(lambda z: z @ small, u, g)), g)
    better = piece_cost(pieces - u, i, g) < piece_cost(plain - u, i, g)
    y = torch.where(better.repeat_interleave(g, -1), pieces, plain)
    whole = rtn(u @ large) @ large
    cost = lambda e: ((e[0] @ P.cq[i]) * e[0]).sum(-1)[None, ..., None]  # noqa: E731
    return torch.where(cost(whole - u) < cost(y - u), whole, y) + mean


def kivi(x, bits, side, g):
    if side:
        return grouped(lambda z: pq.asym(z, bits), x, g)
    n = x.shape[2] // g * g  # the last tokens, fewer than g, are never read from here
    y = pq.asym(x[:, :, :n].unflatten(2, (-1, g)).transpose(-1, -2), bits).transpose(-1, -2)
    return torch.cat([y.flatten(2, 3), x[:, :, n:]], 2)


def squat(x, bits, g, query):
    """Blocks of channels in turn: code one, move the others so that the error stays orthogonal to the main directions of
    the Queries. These come from the prompt, here all tokens before the last BLOCK, so only the last BLOCK positions count."""
    heads, d, block = x.shape[1], x.shape[-1], SQUAT["block"]
    assert query.shape[2] > BLOCK
    q = query[0, :, :-BLOCK].reshape(heads, -1, d)
    w, v = torch.linalg.eigh((q.transpose(-1, -2) @ q).cpu().double())
    w, v = w[:, -SQUAT["rank"] :], v[..., -SQUAT["rank"] :]
    p = torch.eye(d, dtype=torch.float64) + SQUAT["lam"] * (v * w[:, None]) @ v.transpose(-1, -2)
    y = x.clone()
    for a in range(0, d, block):
        b = a + block
        new = kivi(y[..., a:b], bits, 0, g)
        if b < d:
            gain = -torch.linalg.solve(p[:, b:, b:], p[:, b:, a:b])
            y[..., b:] += (new - y[..., a:b]) @ gain.transpose(-1, -2).float().to(x.device)
        y[..., a:b] = new
    return y


RIDGE = {("white", 0): 0.01, ("white_k", 0): 0.01, ("white", 1): 0.03, ("dwhite", 0): 0.03}  # everything else 0.1


def white(m, h, beta, gamma=3e-3, diagonal=False):
    """Map H L^beta U' C^-1/2 and the metric it leaves to the encoder, [heads, d, d]. C: second moment of what is stored, h: its
    error weight, U L U' = C^1/2 h C^1/2. beta = 1/4 splits the colour evenly (right for plain rounding); near 0 the stored
    vectors are white and the search carries the weight. diagonal: one scale per channel, no dense table."""
    m, h, had = ex.shrink(m, gamma), ex.shrink(h, gamma), ex.hadamard(m.shape[-1])
    if diagonal:
        c, q = (x.diagonal(dim1=-2, dim2=-1) for x in (m, h))
        t = had * (c.pow(-0.5) * (c * q).pow(beta))[:, None]
    else:
        lam, v = torch.linalg.eigh(m)
        power = lambda p: (v * lam.pow(p)[:, None]) @ v.transpose(-1, -2)  # noqa: E731
        s, u = torch.linalg.eigh(power(0.5) @ h @ power(0.5))
        t = had @ (s.pow(beta)[..., None] * u.transpose(-1, -2)) @ power(-0.5)
    t = t * (m.shape[-1] / torch.einsum("hij,hjk,hik->h", t, m, t)).sqrt()[:, None, None]
    inv = torch.linalg.inv(t)
    w = inv.transpose(-1, -2) @ h @ inv
    return t, inv, w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]


def root(kind, i, side=0):
    "As ec.root, for any map: lower triangular R with R'R = W + ridge I, W the error weight in the coordinates of the map."
    if (kind, i, side) not in P.root:
        w = (A.weight[kind] if side == 0 else P.vweight[kind])[i]
        low = torch.linalg.cholesky(ex.shrink(w.cpu().double(), RIDGE.get((kind.split("_res")[0], side), 0.1)).flip(-1, -2))
        P.root[kind, i, side] = low.flip(-1, -2).transpose(-1, -2).float().to(w.device)
    return P.root[kind, i, side]


def ours(name, x, bits, side, i):
    kind, code = OURS[name][0], OURS[name][1 + side]
    m, inv = P.maps[kind][side][i]
    u = x @ m.transpose(-1, -2)
    if code in ("tcq", "tcqw"):
        free = dict(gain=1.05, unbiased=True) if kind.split("_res")[0] in ("white", "white_k") and side == 0 else {}
        y = trellis.compact(u, bits, 4, root(kind, i, side) if code == "tcqw" else None, **free)
    elif code == "shape":
        y = al.shaped(u, bits, A.weight[kind][i], al.FLIPS)
    else:
        ex.S.code, ex.S.clip = "mid", True
        y = ex.quant(u, bits)
    return y @ inv.transpose(-1, -2)


def quantized(name, x, bits, side, i, pos, query):
    family, g = ARMS[name]
    if family == "wush":
        m, inv = P.maps[name][side][i]
        return quest(x @ m.transpose(-1, -2), bits) @ inv.transpose(-1, -2)
    if family == "flagrot":
        return grouped(lambda z: pq.asym(z, bits, 1.0), x, g) if side else flagrot(x, bits, i, g)
    if family == "rotatekv":
        return rotatekv(x, bits, side, i, pos, g)
    if family == "squat" and side == 0:
        return squat(x, bits, g, query)
    if family in ("kivi", "squat"):
        return kivi(x, bits, side, g)
    return turbo(x, bits) if family == "turbo" else ours(name, x, bits, side, i)


def stored(name, regime, bits, n, heads=1, d=128, kept=None):
    """Bits per cached value, all side information and exact tokens (16 bits) included, over the caches of 1..n tokens that
    the queries 0..n - 1 read: [last BLOCK queries, all queries]. `kept`: layer -> further exact tokens."""
    family, g = ARMS[name]
    first, window = REGIMES[regime]
    extra = {"wush": (16 + PAD) / d, "turbo": (16 + PAD) / d, "flagrot": 16 / g, "rotatekv": 16 / g, "ours": 32 / d}.get(family, 32 / g)
    t, sums = np.arange(n), np.zeros(n)
    exact = [np.minimum(t + 1, first)] * 2
    if window:  # tokens 0..t are cached at query t
        block = first + np.maximum(t - first, 0) // window * window
        exact = [np.where(t < first, t + 1, first + t + 1 - block), np.minimum(t + 1, first + np.minimum(window + (window > 1), t + 1))]
        if regime in SLIDE:
            exact = [np.minimum(t + 1, first + window)] * 2
    layers = [np.zeros(n)] if not kept else [np.asarray(k, float) for k in kept.values()]
    for more in layers:
        more = np.where(t < first, 0.0, more)
        seen = np.cumsum(more)
        for side in (0, 1):
            left = t + 1 - exact[side]  # quantized tokens, all among first..first + left - 1
            saved = np.where(left > 0, seen[np.clip(first + left - 1, 0, n - 1)], 0.0)
            sums += (exact[side] + saved) * 16 + (left - saved) * (bits + extra)
    sums /= 2 * len(layers)
    if name == "rotatekv20":
        sums += (t + 1) / (2 * heads * d)  # one bit per token and layer: exact or not
    return [float(sums[a:].sum() / (t[a:] + 1).sum()) for a in (max(n - BLOCK, 0), 0)]


# --------------------------------------------------------------------------- attention
def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **_):
    i, n, kv = module.layer_idx, key.shape[2], key.shape[1]
    if P.phase == "stats":
        pos, row = torch.arange(n), P.raw.setdefault(i, {"q": 0.0, "k": 0.0})
        for name, x in (("q", query), ("k", key)):
            u = turn(x, i, pos, back=True)[0]
            if name == "k":
                P.premean[i] = P.premean.get(i, 0.0) + u.mean(1, keepdim=True)[None].cpu()
            u = u.reshape(kv, -1, u.shape[-1])
            row[name] = row[name] + (u.transpose(-1, -2) @ u / u.shape[1]).cpu().double()
        return HARNESS(module, query, key, value, attention_mask, scaling)
    if P.phase == "masks":
        x = key[:, :, 4:]
        for (bits, g), table in P.masks.items():
            e = [grouped(lambda z: pq.asym(z, bits, 1.0), u, g) - u for u in (x, x - P.mean[i])]
            table[i] = table.get(i, 0.0) + torch.stack([piece_cost(u, i, g)[0].sum(1) for u in e])
    k, v, first, window, near, slide = key, value, 0, 0, (key, value), bool(P.arm) and P.arm[1] in SLIDE
    if P.arm:
        name, regime, bits = P.arm
        first, window = REGIMES[regime]
        pos = torch.arange(first, n, device=key.device)
        near = [x.float() for x in P.cache[i]] if P.cache else near
        k, v = (
            torch.cat([x[:, :, :first], quantized(name, x[:, :, first:], bits, side, i, pos, query)], 2) for side, x in enumerate(near)
        )
    q, out = query[0].unflatten(0, (kv, -1)), []
    for a in range(0, n, ROWS):
        b = min(n, a + ROWS)
        t, j, now = torch.arange(a, b, device=key.device)[:, None], torch.arange(b, device=key.device), q[:, :, a:b]
        s = now @ k[0, :, None, :b].transpose(-1, -2) * scaling
        if window:
            lo = max(a + 1 - window, first) if slide else first + max(a - first, 0) // window * window
            if lo < b:
                own = j[lo:] >= (t + 1 - window if slide else first + (t - first).clamp(min=0) // window * window)
                s[..., lo:] = torch.where(own, now @ near[0][0, :, None, lo:b].transpose(-1, -2) * scaling, s[..., lo:])
        r = torch.arange(b - a, device=key.device)
        if window and P.cache:  # the newest token reads itself, not the exact pass
            s[..., r, a + r] = (now * key[0, :, None, a:b]).sum(-1) * scaling
        s = s.masked_fill(j > t, -math.inf) if attention_mask is None else s + attention_mask[0, 0, a:b, :b]
        p = torch.softmax(s, -1)
        if not window:
            y = p @ v[0, :, None, :b]
        else:  # codes of tokens in the window get weight 0: a difference that cancels leaves 1e-6 of a token's own code in its output
            back = window - 1 if slide else window if window > 1 else 0
            lo = max(a - back, 0)
            y = (p * (j < t - back)) @ v[0, :, None, :b] + (p[..., lo:] * (j[lo:] >= t - back)) @ near[1][0, :, None, lo:b]
            if P.cache:
                y = y + p[..., r, a + r][..., None] * (value - near[1])[0, :, None, a:b]
        out.append(y)
    return torch.cat(out, 2).flatten(0, 1)[None].transpose(1, 2).contiguous(), None


HARNESS, ex.attention = ex.attention, attention


def watch(model):
    "RotateKV keeps the tokens of its largest layer inputs. Its code ranks the whole text; here a limit from the fitting windows decides."

    def note(layer, args, kw):
        i, x = layer.self_attn.layer_idx, (args[0] if args else kw["hidden_states"])[0].detach().abs()
        if P.phase == "stats":
            P.limit.setdefault(i, []).append(float(x.flatten().topk(SINKS).values[-1]))
        elif P.arm and P.arm[0] == "rotatekv20":
            P.kept[i] = (x >= np.mean(P.limit[i])).any(-1)

    for layer in model.model.layers:
        layer.register_forward_pre_hook(note, with_kwargs=True)


# --------------------------------------------------------------------------- maps
def wush(m, h, gamma=GAMMA):
    "Eq. 1 of WUSH-KV for the second moment m of the stored vectors and the Hessian h; both [heads, d, d]."
    low = torch.linalg.cholesky(ex.shrink(h, gamma))
    lam, u = torch.linalg.eigh(low.transpose(-1, -2) @ ex.shrink(m, gamma) @ low)
    trace = lambda x: x.diagonal(dim1=-2, dim2=-1).sum(-1)  # noqa: E731
    c = ((1 + gamma) * trace(m) / lam.sqrt().sum(-1)).sqrt()[:, None, None]
    had = ex.hadamard(m.shape[-1])
    t = c * (had * had[0].sign()) @ (lam.pow(-0.25)[..., None] * u.transpose(-1, -2)) @ low.transpose(-1, -2)
    return t, torch.linalg.inv(t)


def shifted(s, i):
    one = [x.double() for x in ex.S.rotary(i, torch.ones(1, dtype=torch.long), "cpu")]
    angle = torch.atan2(one[1], one[0]) * torch.tensor(SHIFTS, dtype=torch.float64)[:, None]
    return s / 2 + es.average(s, angle.cos(), angle.sin()) / 2


@torch.no_grad()
def statistics(model, windows, device):
    "One pass over the fitting windows."
    for store in (P.raw, P.premean, P.limit, P.kept, P.mean, P.cq, P.order, A.mean, A.count, es.FULL):
        store.clear()
    P.phase, P.arm, ex.S.stats, ex.S.offset = "stats", None, {}, 0
    for ids in windows:
        model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    stats, ex.S.stats, P.phase = ex.S.stats, None, None
    for i, row in stats.items():
        P.mean[i] = (A.mean[i] / A.count[i])[:, None].float().to(device)
        P.cq[i] = (row["q"] / row["n"]).float().to(device)
        P.order[i] = pq.head_groups(P.premean[i]).flatten().argsort().to(device)
        P.raw[i] = {k: v / row["n"] for k, v in P.raw[i].items()}
    return stats


def fit_maps(model, cfg, stats, n, device):
    "Maps for texts of n tokens."
    ex.S.context, P.maps = n, {k: ({}, {}) for k in ("wush", "wush_avg", "wush_pos", "white", "white_k", "dwhite")}
    for kind in ("diag", "tdiag"):
        ex.fit(model, cfg, stats, [kind, kind], 1e-2, device)
        P.maps[kind] = ex.S.mk, ex.S.mv
    A.weight.clear()
    P.root.clear()
    ec.ROOT.clear()
    for i, row in stats.items():
        cos, sin = (x.double() for x in ex.S.rotary(i, torch.arange(n), "cpu"))
        k, q, v = (row[c] / row["n"] for c in "kqv")
        q_mean, k_mean = (es.average(P.raw[i][c], cos, sin) for c in "qk")
        o = model.model.layers[i].self_attn.o_proj.packed.rows(slice(None)).cpu().double()
        o = o.reshape(o.shape[0], v.shape[0], -1, v.shape[-1])
        wo = torch.einsum("ohgc,ohge->hce", o, o)
        for name, m, h in (("wush", k, q), ("wush_avg", shifted(k, i), shifted(q, i)), ("wush_pos", k_mean, q_mean)):
            for side, pair in enumerate((wush(m, h), wush(v, wo))):
                P.maps[name][side][i] = tuple(x.float().to(device) for x in pair)
        for kind, diagonal in (("white", False), ("white_k", False), ("dwhite", True)):  # only `white` also has a map for the Values
            for side, (m, h, beta) in enumerate(((k_mean, q_mean, 0.0 if diagonal else 0.05), (v, wo, 0.1))):
                if side and kind != "white":
                    P.maps[kind][1][i] = P.maps["tdiag"][1][i]
                    continue
                t, inv, w = white(m, h, beta, diagonal=diagonal)
                P.maps[kind][side][i] = t.float().to(device), inv.float().to(device)
                (P.vweight if side else A.weight).setdefault(kind, {})[i] = w.float().to(device)
        for kind, c in (("tdiag", q_mean), ("wush", q), ("wush_pos", q_mean)):
            inv = P.maps[kind][0][i][1].cpu().double()
            w = ex.shrink(inv.transpose(-1, -2) @ c @ inv, 1e-2)
            A.weight.setdefault(kind, {})[i] = (w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]).float().to(device)


@torch.no_grad()
def fit_masks(model, windows, wanted, device):
    "FlagRot: groups of channels in which removing the mean Key lowers the error of the plain codes."
    P.masks, P.phase, P.arm = {w: {} for w in wanted}, "masks", None
    for ids in windows if wanted else ():
        model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    P.phase = None


# --------------------------------------------------------------------------- scoring
@torch.no_grad()
def states(model, ids, device, arm=None):
    P.arm = arm
    P.kept.clear()
    h = model.model(input_ids=torch.tensor([ids], device=device), use_cache=False).last_hidden_state[0]
    P.arm = None
    return h


@torch.no_grad()
def losses(model, ids, ref, h):
    "KL and NLL at every position, a few positions at a time; the NLL of the last one is missing."
    kl, nll, y = [], [], torch.tensor(ids[1:] + [0], device=h.device)
    for a in range(0, len(ids), LOGITS):
        p, q = (torch.log_softmax(model.lm_head.packed.linear(x[a : a + LOGITS]).float(), -1) for x in (ref, h))
        kl.append((p.exp() * (p - q)).sum(-1).cpu())
        nll.append(-q.gather(1, y[a : a + LOGITS, None])[:, 0].cpu())
    return torch.cat(kl).double(), torch.cat(nll).double()[:-1]


def blocks(x):
    return [float(v.mean()) for v in x.split(BLOCK)]


def write(path, data):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data), encoding="utf-8")
    part.replace(path)


def texts(articles, n, count):
    "Text m ends with article m; the articles before it (cyclically) fill the n tokens."
    size = len(articles[0])
    k = n // size
    assert n == k * size and all(len(a) == size for a in articles) and count <= len(articles)
    return [sum((articles[(m - k + 1 + j) % len(articles)] for j in range(k)), []) for m in range(count)]


def tables(cfg, heads, d):
    "Bytes of the tables that a model needs once, whatever the number of tokens (FP32). They are not part of `stored`."
    head = cfg.num_hidden_layers * heads * 4
    dense = {"wush": 2 * d * d, "wush_avg": 2 * d * d, "wush_pos": 2 * d * d}  # the map for Keys and the one for Queries; Values fold into weights
    encoder = {"flagrot": d * d + d, "flagrot32": d * d + d}  # with the weights of the search
    other = {k: (2 * d if "diag" in m else 2 * d * d) + d * d * (c in ("shape", "tcqw")) for k, (m, c, _) in OURS.items()} | {"rotatekv": d}
    return {**{k: v * head for k, v in {**dense, **encoder, **other}.items()}, "turbo": 4 * d * d}


def run(model, cfg, fit_ids, articles, arms, lengths, count, device, path, config):
    joined = sum(fit_ids, [])
    windows = [w for w in (joined[a : a + FIT] for a in range(0, len(joined), FIT)) if len(w) > BLOCK]
    config = {**config, "constants": [PAD, GAMMA, SHIFTS, SINKS, SQUAT, FIT, BLOCK], "windows": [len(w) for w in windows]}
    data = json.loads(path.read_text()) if path.exists() else {"config": config, "switch": {}, "rows": {}}
    assert data["config"] == json.loads(json.dumps(config)), f"{path} was written with other settings or another version of this file"
    t0 = time.time()
    watch(model)
    stats = statistics(model, windows, device)
    heads, d = stats[0]["k"].shape[0], stats[0]["k"].shape[-1]
    data["tables"] = tables(cfg, heads, d)
    fit_masks(model, windows, sorted({(b, ARMS[a][1]) for a, _, b in arms if ARMS[a][0] == "flagrot"}), device)
    for arm in arms:  # FlagRot-auto: centre only if this does not raise the KL of the fitting windows
        key = "{}@{}_{}".format(*arm)
        if ARMS[arm[0]][0] == "flagrot" and key not in data["switch"]:
            found = []
            for P.centre in (True, False):
                found.append(float(np.mean([float(losses(model, w, states(model, w, device), states(model, w, device, arm))[0].mean()) for w in windows])))
            data["switch"][key] = found
            write(path, data)
    print(f"fitted in {time.time() - t0:.0f}s", flush=True)
    for n in lengths:
        rows, maps = data["rows"].setdefault(str(n), []), None
        for m, ids in enumerate(texts(articles, n, count)):
            if m == len(rows):
                rows.append({})
            todo, t0, ref = [a for a in arms if "{}@{}_{}".format(*a) not in rows[m]], time.time(), None
            for arm in todo:
                if maps is None:
                    fit_maps(model, cfg, stats, n, device)
                    maps = True
                if ref is None:
                    ref = states(model, ids, device)
                    rows[m]["f16"] = {"nll": blocks(losses(model, ids, ref, ref)[1])}
                key, t1 = "{}@{}_{}".format(*arm), time.time()
                on, off = data["switch"].get(key, (0, 0))
                P.centre = on <= off
                kl, nll = losses(model, ids, ref, states(model, ids, device, arm))
                assert torch.isfinite(kl).all(), key
                kept = {i: k.cpu().numpy() for i, k in P.kept.items()} if arm[0] == "rotatekv20" else None
                row = {"kl": blocks(kl), "nll": blocks(nll), "bits": stored(arm[0], arm[1], arm[2], n, heads, d, kept), "s": round(time.time() - t1, 1)}
                if arm[0] == "squat":  # its subspace comes from the prompt, so only the last block is a fair score
                    row["kl"][:-1] = [None] * (len(row["kl"]) - 1)
                rows[m][key] = row
                write(path, data)
                if device == "mps":
                    torch.mps.empty_cache()
            if todo:
                print(f"{n} tokens, text {m}: {len(todo)} arms, {time.time() - t0:.0f}s", flush=True)
    return data


def report(folder):
    quantile = [0, 12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.20, 2.18, 2.16, 2.14, 2.13, 2.12, 2.11, 2.10, 2.09, 2.09, 2.08, 2.07, 2.07]
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text())
        for n, rows in data["rows"].items():
            names = [k for k in rows[0] if k != "f16"]
            full = [r for r in rows if all(k in r for k in names)]
            print(f"\n{path.stem}, {n} tokens, {len(full)} texts. KL x 1000 per token; ratio to tcqw of the same regime and bits, 95% t interval")
            for k in sorted(names, key=lambda k: (k.split("@")[1], full[0][k]["kl"][-1])) if full else ():
                arm, rest = k.split("@")
                last = np.array([r[k]["kl"][-1] for r in full])
                every = np.mean([np.nan if None in r[k]["kl"] else np.mean(r[k]["kl"]) for r in full])
                line = f"{k:22} bits last {np.mean([r[k]['bits'][0] for r in full]):.3f} all {np.mean([r[k]['bits'][1] for r in full]):.3f}  KL last {1e3 * last.mean():9.3f} all {1e3 * every:9.3f}"
                if f"tcqw@{rest}" in names:
                    x = np.log(last / np.array([r[f"tcqw@{rest}"]["kl"][-1] for r in full]))
                    half = quantile[min(len(x) - 1, 23)] * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else np.nan
                    line += f"  ratio {np.exp(x.mean()):7.2f} [{np.exp(x.mean() - half):.2f}, {np.exp(x.mean() + half):.2f}]"
                print(line)


# --------------------------------------------------------------------------- checks
def check():
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    H, n, d = 4, 40, 128
    had = lambda m: np.array([[(-1) ** bin(a & b).count("1") for b in range(m)] for a in range(m)]) / math.sqrt(m)  # noqa: E731
    x = rng.standard_normal((H, n, d)) * np.exp(rng.standard_normal((H, 1, d))) + 2 * rng.standard_normal((H, 1, d))
    x[1, 3] *= 30
    t = torch.tensor(x[None], dtype=torch.float32)
    root = rng.standard_normal((H, d, d)) * np.exp(0.7 * rng.standard_normal((H, 1, d)))
    cq = root.transpose(0, 2, 1) @ root / d
    P.cq, P.mean, P.kept = {0: torch.tensor(cq).float()}, {0: torch.tensor(x.mean(1, keepdims=True)).float()}, {}
    f16 = lambda v: float(np.float16(v))  # noqa: E731

    def same(name, got, want, tol=2e-3):
        """Largest difference over the rms of the vector. FP32 and FP64 may round a value on a cell edge differently, so 2 vectors in 1000 may differ."""
        e = np.abs(got.numpy()[0] - want).max(-1) / np.sqrt((x**2).mean(-1))
        off = float((e > tol).mean())
        print(f"  {name:28} vectors that differ {off:.4f}, largest difference elsewhere {e[e <= tol].max():.1e}")
        assert off <= 0.02, name

    def each(code):
        return np.array([[code(x[h, j], h) for j in range(n)] for h in range(H)])

    print("against loops written a second time in numpy:")
    # evenly spaced Gaussian quantizer: steps of Max (1960), Table II
    for b, want in ((2, 0.9957), (3, 0.5860), (4, 0.3352), (5, 0.1881)):
        assert abs(quest_step(b) - want) < 2e-4, (b, quest_step(b))
    # WUSH: balanced on both sides, the matrix geometric mean of the harness, norm kept
    cov = torch.tensor(x.transpose(0, 2, 1) @ x)
    m, inv = wush(cov, torch.tensor(cq))
    for z in (m @ ex.shrink(cov, GAMMA) @ m.transpose(-1, -2), inv.transpose(-1, -2) @ ex.shrink(torch.tensor(cq), GAMMA) @ inv):
        z = z.diagonal(dim1=-2, dim2=-1)
        assert torch.allclose(z, z.mean(-1, keepdim=True), rtol=1e-6)
    full = ex.transform("full", cov, torch.tensor(cq), GAMMA)[0]
    a, b = (z.transpose(-1, -2) @ z for z in (m, full))
    assert torch.allclose(a / a[:, :1, :1], b / b[:, :1, :1], rtol=1e-5, atol=1e-8)
    P.maps = {"wush": ({0: (m.float(), inv.float())},) * 2}

    def quest_loop(v, h, bits):
        z, out = m[h].numpy() @ v, np.zeros(d)
        rms = f16(math.sqrt(sum(z * z) / d))
        for c in range(d):
            b = bits + (c < PAD)
            s = rms * quest_step(b)
            grid = [(k + 0.5) * s for k in range(-(2 ** (b - 1)), 2 ** (b - 1))]
            out[c] = min(grid, key=lambda g: abs(g - z[c]))
        return inv[h].numpy() @ out

    def turbo_loop(v, h, bits):
        rot = pq.turbo_tables(d, bits, torch.device("cpu"))[0].double().numpy()
        size, out = f16(np.linalg.norm(v)), np.zeros(d)
        for c, z in enumerate(rot @ v / size):
            out[c] = min(pq.lloyd_max(d, bits + (c < PAD)), key=lambda g: abs(g - z))
        return size * rot.T @ out

    def rtn_loop(v, bits, g):
        out = np.zeros(len(v))
        for a in range(0, len(v), g):
            part = v[a : a + g]
            s = f16((part.max() - part.min()) / (2**bits - 1))
            z = np.round(-part.min() / s)
            out[a : a + g] = [(min(max(np.round(c / s) + z, 0), 2**bits - 1) - z) * s for c in part]
        return out

    def flagrot_loop(v, h, bits, g, mean):
        u, hg, hd = v - mean[h], had(g), had(d)
        plain, spun, y = rtn_loop(u, bits, g), np.zeros(d), np.zeros(d)
        for a in range(0, d, g):
            at = slice(a, a + g)
            spun[at] = hg @ rtn_loop(hg @ u[at], bits, g)
            y[at] = min((plain[at], spun[at]), key=lambda z: (z - u[at]) @ cq[h][at, at] @ (z - u[at]))
        whole = hd @ rtn_loop(hd @ u, bits, g)
        return min((y, whole), key=lambda z: (z - u) @ cq[h] @ (z - u)) + mean[h]

    def scale8(v):
        return 2 ** (np.round(np.log2(v) * 16) / 16)

    def rotate_loop(z, bits, g):  # [n, channels]
        out, clip, top = np.zeros_like(z), 0.8 if bits == 2 else 1.0, 2**bits - 1
        for row in range(len(z)):
            for a in range(0, z.shape[1], g):
                part = z[row, a : a + g]
                s = scale8((part.max() - part.min()) * clip / top)
                zero = min(max(np.round(-part.min() * clip / s), -128), 127)
                out[row, a : a + g] = (np.clip(np.round(part / s) + zero, 0, top) - zero) * s
        return out

    freq = 1e4 ** (-np.arange(d // 2) / (d // 2))
    ex.S.rotary = lambda i, pos, device: tuple(torch.tensor(f(np.outer(pos.cpu().numpy(), freq))).float() for f in (np.cos, np.sin))
    pos, spin = torch.arange(1, n + 1), np.exp(1j * np.outer(np.arange(1, n + 1), freq))
    pre = (x[..., : d // 2] + 1j * x[..., d // 2 :]) * spin.conj()
    pre = np.concatenate([pre.real, pre.imag], -1)
    P.order[0] = torch.tensor(np.argsort((np.kron(np.eye(H // 4), had(4 * d)) @ pre.mean(1).reshape(-1)), kind="stable"))
    mean = x.mean(1)
    for bits in (2, 3, 4):
        same(f"wush {bits}", quantized("wush", t, bits, 0, 0, pos, None), each(lambda v, h: quest_loop(v, h, bits)))
        same(f"turbo {bits}", quantized("turbo", t, bits, 0, 0, pos, None), each(lambda v, h: turbo_loop(v, h, bits)))
        for name in ("flagrot", "flagrot32"):
            g = ARMS[name][1]
            cost = np.zeros((2, H, d // g))
            for h in range(H):
                for j in range(4, n):
                    for s, u in enumerate((x[h, j], x[h, j] - mean[h])):
                        e = rtn_loop(u, bits, g) - u
                        cost[s, h] += [e[a : a + g] @ cq[h][a : a + g, a : a + g] @ e[a : a + g] for a in range(0, d, g)]
            P.masks = {(bits, g): {0: torch.tensor(cost)}}
            keep = mean * np.repeat(cost[1] < cost[0], g, -1)
            for P.centre in (True, False):
                want = each(lambda v, h: flagrot_loop(v, h, bits, g, keep if P.centre else 0 * keep))
                same(f"{name} {bits} centre {P.centre}", quantized(name, t, bits, 0, 0, pos, None), want)
            same(f"{name} {bits} Values", quantized(name, t, bits, 1, 0, pos, None), each(lambda v, h: rtn_loop(v, bits, g)))
        spun = np.kron(np.eye(H // 4), had(4 * d))
        flat, order = pre.transpose(1, 0, 2).reshape(n, -1) @ spun, P.order[0].numpy()
        y = np.zeros_like(flat)
        y[:, order] = rotate_loop(flat[:, order], bits, 64)
        y = (y @ spun).reshape(n, H, d).transpose(1, 0, 2)
        z = (y[..., : d // 2] + 1j * y[..., d // 2 :]) * spin
        same(f"rotatekv {bits} Keys", quantized("rotatekv", t, bits, 0, 0, pos, None), np.concatenate([z.real, z.imag], -1))
        same(f"rotatekv {bits} Values", quantized("rotatekv", t, bits, 1, 0, pos, None), np.stack([rotate_loop(x[h] @ had(d), bits, 64) @ had(d) for h in range(H)]))
    noise = torch.randn(1, 4, 2048, d, generator=torch.Generator().manual_seed(0))
    for b, want in ((2, 0.1175), (3, 0.03455), (4, 0.009501)):  # exact values of TurboQuant's codebooks; 16 of 128 channels have one bit more
        e = (quantized("turbo", noise, b, 0, 0, pos, None) - noise).pow(2).sum(-1) / noise.pow(2).sum(-1)
        mix = (112 * want + 16 * {2: 0.03455, 3: 0.009501, 4: 0.002505}[b]) / 128
        print(f"  turbo {b} bits, relative error {float(e.mean()):.5f}, expected {mix:.5f}")
        assert abs(float(e.mean()) / mix - 1) < 0.04
    del noise

    # KIVI and SQuat against a cache written token by token
    class Module:
        layer_idx = 0

    global BLOCK, ROWS
    n, rep, BLOCK = 420, 2, 128
    q, k, v = (torch.tensor(rng.standard_normal((1, c, n, d)) + shift, dtype=torch.float32) for c, shift in ((H * rep, 0), (H, 0.7), (H, 0)))
    k[:, :, 0] *= 20
    q[..., :5] *= 6

    def pack(z, bits):  # min-max codes of a vector
        s, lo = f16((z.max() - z.min()) / (2**bits - 1)), f16(z.min())
        return np.clip(np.round((z - lo) / s), 0, 2**bits - 1) * s + lo

    def stream(name, bits):
        g, S, R = ARMS[name][1], *REGIMES["s4w128"]
        out = np.zeros((H * rep, n, d))
        for h in range(H):
            K, V = k[0, h].double().numpy(), v[0, h].double().numpy()
            if name == "squat":
                queries = q[0, h * rep : (h + 1) * rep, :-BLOCK].double().numpy().reshape(-1, d)
                _, s, vt = np.linalg.svd(queries, full_matrices=False)
                sub = np.diag(s[: SQUAT["rank"]]) @ vt[: SQUAT["rank"]]
                pinv = np.linalg.inv(np.eye(d) + SQUAT["lam"] * sub.T @ sub)
            fullk, fullv, donek, donev = [], [], [], []
            for t in range(n):
                fullk.append(K[t]), fullv.append(V[t])
                keys, vals = np.array(donek + fullk), np.array(donev + fullv)
                for r in range(rep):
                    s = keys @ q[0, h * rep + r, t].double().numpy() / math.sqrt(d)
                    p = np.exp(s - s.max())
                    out[h * rep + r, t] = p @ vals / p.sum()
                if t == S - 1:  # the first tokens stay as they are
                    donek, donev, fullk, fullv = donek + fullk, donev + fullv, [], []
                if t >= S and len(fullk) == R:
                    for a in range(0, R, g):
                        z = np.array(fullk[a : a + g])
                        if name == "squat":  # propositions 1 and 2 in blocks: A_t, B_t from the inverse
                            new = np.array([pack(z[:, c], bits) for c in range(64)]).T
                            z[:, 64:] += (new - z[:, :64]) @ (pinv[64:, :64] @ np.linalg.inv(pinv[:64, :64])).T
                            z = np.concatenate([new, np.array([pack(z[:, c], bits) for c in range(64, d)]).T], 1)
                        else:
                            z = np.array([pack(z[:, c], bits) for c in range(d)]).T
                        donek += list(z)
                    fullk = []
                if t >= S and len(fullv) > R:
                    old = fullv.pop(0)
                    donev.append(np.concatenate([pack(old[a : a + g], bits) for a in range(0, d, g)]))
        return out

    print("attention outputs against a cache written token by token:")
    for name, bits in (("kivi32", 2), ("kivi64", 3), ("kivi128", 2), ("squat", 2), ("squat", 4)):
        P.arm = (name, "s4w128", bits)
        got = attention(Module, q, k, v, None, d**-0.5)[0].transpose(1, 2)[0].numpy()
        gap = float(np.abs(got - stream(name, bits)).max())
        print(f"  {name} {bits}: largest difference {gap:.1e}")
        assert gap < 2e-3
    plain = attention(Module, q, k, v, None, d**-0.5)[0]
    ROWS = 37
    assert torch.allclose(plain, attention(Module, q, k, v, None, d**-0.5)[0], atol=1e-5)
    ROWS, P.arm = 512, None

    # bytes, counted token by token
    for name in ARMS:
        for regime, (S, R) in REGIMES.items():
            total, count, last, flags = 0.0, 0, [0.0, 0], np.random.default_rng(1).random(300) < 0.05
            for t in range(300):
                size = 0.0
                for side in (0, 1):
                    for j in range(t + 1):
                        exact = j < S or (R and (j >= S + max(t - S, 0) // R * R if side == 0 else j >= t - R * (R > 1)))
                        if name == "rotatekv20":
                            exact = exact or flags[j]
                        per = {"wush": 128 * 3 + 16 + 16, "turbo": 128 * 3 + 16 + 16, "ours": 128 * 3 + 32}.get(ARMS[name][0])  # bits per vector at 3 bits
                        per = per or 128 * 3 + 128 // ARMS[name][1] * (16 if ARMS[name][0] in ("flagrot", "rotatekv") else 32)
                        size += 2048 if exact else per
                size += (t + 1) / 4 if name == "rotatekv20" else 0  # 4 heads share the flag of a token
                total, count = total + size, count + 256 * (t + 1)
                if t >= 300 - BLOCK:
                    last = [last[0] + size, last[1] + 256 * (t + 1)]
            got = stored(name, regime, 3, 300, 4, d, {0: flags} if name == "rotatekv20" else None)
            assert np.allclose(got, (last[0] / last[1], total / count), rtol=1e-9), (name, regime, got, last[0] / last[1], total / count)
    BLOCK = 512
    print("stored bits per value, last 512 queries / all, at 2048 and 4096 tokens:")
    for regime in REGIMES:
        for name in ("tcqw", "flagrot", "kivi128", "kivi64", "kivi32"):
            if ONLY.get(name, regime) == regime:
                print(f"  {name:8} {regime:7}", " | ".join(" ".join("{:.3f}/{:.3f}".format(*stored(name, regime, b, T)) for b in (2, 3, 4)) for T in (2048, 4096)))
    tiny()


class Dense:  # weights of a tiny model with the two methods of ex.Packed that are used here
    def __init__(self, w):
        self.w = w

    def rows(self, at):
        return self.w[at]

    def linear(self, x):
        return x @ self.w.T


def turn_matrix(c, cos, sin):
    "R c R' for one position, with R written out as a matrix."
    h, m = len(cos), torch.eye(c.shape[-1], dtype=torch.float64)
    for j in range(h):
        m[j, j] = m[h + j, h + j] = cos[j]
        m[j, h + j], m[h + j, j] = -sin[j], sin[j]
    return m @ c @ m.T


def tiny():
    import tempfile

    from transformers import AttentionInterface, AutoConfig, AutoModelForCausalLM
    from transformers.masking_utils import AttentionMaskInterface, eager_mask

    AttentionInterface.register("kvx", attention)
    AttentionMaskInterface.register("kvx", eager_mask)
    base = dict(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4, head_dim=128, max_position_embeddings=8192, pad_token_id=0, tie_word_embeddings=False)  # fmt: skip
    scale = {"rope_type": "longrope", "short_factor": [1.0] * 48, "long_factor": [2.0] * 48, "type": "longrope"}
    kinds = {
        "qwen3": base, "smollm3": {**base, "no_rope_layers": [1, 0]},
        "phi3": {**base, "hidden_size": 1024, "partial_rotary_factor": 0.75, "original_max_position_embeddings": 4096, "max_position_embeddings": 131072, "rope_scaling": scale},
    }  # fmt: skip
    for kind, args in kinds.items():
        torch.manual_seed(0)
        cfg = AutoConfig.for_model(kind, **args)
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="kvx").eval().requires_grad_(False)
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear):
                mod.packed = Dense(mod.weight)
        model.lm_head.weight.mul_(30)
        model.model.rotary_emb.register_forward_pre_hook(ex.shift_positions, with_kwargs=True)
        ex.S.rotary = ex.rotary_table(model)
        gen = torch.Generator().manual_seed(1)
        articles = torch.randint(1, 300, (4, 512), generator=gen).tolist()
        fit_ids = torch.randint(1, 300, (5, 512), generator=gen).tolist()
        bits = (2, 3, 4) if kind == "qwen3" else (3,)
        arms = select(list(ARMS), list(REGIMES), bits)
        with tempfile.TemporaryDirectory() as folder:
            path, t0 = Path(folder) / "tiny.json", time.time()
            if kind == "qwen3":  # stop after some arms, go on, compare with a run in one piece
                few = arms[:7]
                part = run(model, cfg, fit_ids, articles, few, [1024], 1, "cpu", path, {})
                first = json.dumps(part["rows"]["1024"][0])
            data = run(model, cfg, fit_ids, articles, arms, [1024], 1, "cpu", path, {})
            row = data["rows"]["1024"][0]
            assert len(row) == len(arms) + 1 and json.loads(path.read_text()) == data
            if kind == "qwen3":
                assert all(row[k] == v for k, v in json.loads(first).items() if k != "f16")
                again = run(model, cfg, fit_ids, articles, few, [1024], 1, "cpu", Path(folder) / "again.json", {})["rows"]["1024"][0]
                assert all(np.allclose(again[k]["kl"], row[k]["kl"], rtol=1e-3) for k in again if k != "f16")
                report(Path(folder))
        spread = {}
        for (name, regime, b) in arms:
            spread.setdefault((regime, b), {})[name] = row[f"{name}@{regime}_{b}"]["bits"][0]
        for key, table in spread.items():
            same = [v for k, v in table.items() if k not in ("kivi64", "kivi32", "flagrot32", "rotatekv20")]
            assert max(same) == min(same), (key, table)
        assert min(v["kl"][-1] for k, v in row.items() if k != "f16") > 1e-5, "the output does not depend on the codes, so this model checks nothing"
        print(f"{kind}: {len(arms)} arms in {time.time() - t0:.0f}s, KL {min(v['kl'][-1] for k, v in row.items() if k != 'f16'):.2e} to {max(v['kl'][-1] for k, v in row.items() if k != 'f16'):.2e}")

        # chunked losses against the plain formula, and the harness's own ours-arms
        ids = texts(articles, 1024, 1)[0]
        ref, h = states(model, ids, "cpu"), states(model, ids, "cpu", ("tdiag", "s1w0", 2))
        kl = losses(model, ids, ref, h)[0]
        p, z = (torch.log_softmax(model.lm_head(s).double(), -1) for s in (ref, h))
        assert torch.allclose(kl, (p.exp() * (p - z)).sum(-1), atol=1e-5)
        x = torch.randn(1, 4, 50, 128, generator=gen)
        for name, code in (("tdiag", "mid"), ("shape", "shape"), ("tcq", "tcq"), ("tcqw", "tcqw")):
            for side in (0, 1):
                ec.use({"tdiag": P.maps["tdiag"]}, code)
                want = ec.coded(x, 3, P.maps["tdiag"][side][0], side)
                assert torch.equal(torch.cat([x[:, :, :1], ours(name, x, 3, side, 0)[:, :, 1:]], 2), want), name
        # the weight of the search is the Query moment in the coordinates of the map: undoing both dampings gives it back
        cos, sin = (v.double() for v in ex.S.rotary(0, torch.arange(1024), "cpu"))
        turned = sum(turn_matrix(P.raw[0]["q"], c, t) for c, t in zip(cos[::8], sin[::8])) / 128
        for m, c, tol in (("tdiag", turned, 3e-2), ("wush_pos", turned, 3e-2), ("wush", P.cq[0].double(), 1e-3)):
            fwd, inv = (v.double() for v in P.maps[m][0][0])
            size = torch.einsum("hji,hjk,hki->h", inv, c, inv)[:, None, None] / 128
            back = fwd.mT @ (A.weight[m][0].double() * 1.01 * size - 0.01 * size * torch.eye(128)) @ fwd
            assert float((back - c).norm() / c.norm()) < tol, (m, float((back - c).norm() / c.norm()))
            mid, new = "tdiag" if m == "tdiag" else f"{m}_mid", "shape" if m == "tdiag" else f"{m}_shape"
            cost = [float((((e := ours(n, x, 3, 0, 0) - x)[0] @ c.float()) * e[0]).sum()) for n in (mid, new, new.replace("shape", "tcqw"))]
            print(f"{kind}: Query-weighted Key error on {m}: mid 1, shape {cost[1] / cost[0]:.3f}, tcqw {cost[2] / cost[0]:.3f}")
            assert cost[2] < cost[1] < cost[0]
        # causality: other tokens from 900 on, at 3 bits
        fit_masks(model, [sum(fit_ids, [])[:FIT]], sorted({(b, ARMS[n][1]) for n, _, b in arms if ARMS[n][0] == "flagrot"}), "cpu")  # the short run above kept only its own
        other = ids[:900] + torch.randint(1, 300, (124,), generator=gen).tolist()
        worst = 0.0
        for arm in (a for a in arms if a[2] == 3):
            a, b = (states(model, s, "cpu", arm)[:900] for s in (ids, other))
            worst = max(worst, float((a - b).abs().max() / a.abs().max()))
        print(f"{kind}: changing tokens 900.. changes earlier states by at most {worst:.1e} (relative)")
        assert worst < 1e-4
        # the test can fail: with other tokens from 300 on, SQuat's prompt (all but the last 512 tokens) changes, and with it earlier states
        other = ids[:300] + other[300:900][::-1] + other[900:]
        a, b = (states(model, s, "cpu", ("squat", "s4w128", 3))[:300] for s in (ids, other))
        print(f"{kind}: positive control, squat inside its prompt: {float((a - b).abs().max() / a.abs().max()):.1e}")
        assert float((a - b).abs().max() / a.abs().max()) > 1e-4
        # second moment of the Queries before the rotary embedding, ours against the harness
        count = len(data["config"]["windows"])
        got, want = es.FULL[0] / count, P.raw[0]["q"]
        gap = float((got - want).abs().max() / want.abs().max())
        print(f"{kind}: explore_stack.FULL / un-rotated Query moment: channels 0..95 {float(torch.median(got[:, range(96), range(96)] / want[:, range(96), range(96)])):.3f}, 96..127 {float(torch.median(got[:, range(96, 128), range(96, 128)] / want[:, range(96, 128), range(96, 128)])):.3f}, largest difference {gap:.1e}")
        assert gap < 1e-5
    print("all checks passed")


def select(names, regimes, bits):
    return [(a, r, b) for b in bits for r in regimes for a in names if ONLY.get(a, r) == r]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=ex.MODELS, default="qwen3-1.7b")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096])
    ap.add_argument("--texts", type=int, default=12)
    ap.add_argument("--bits", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--regimes", nargs="+", choices=REGIMES, default=list(REGIMES))
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        return check()
    if args.report:
        return report(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    dev = json.loads(ex.DEV.read_text(encoding="utf-8"))
    ids = {s: [a["by_model"][args.model]["token_ids"] for a in dev[s]] for s in ("calibration", "tune", "validation")}
    here = Path(__file__).parent
    names = ("published_arms", "published_quantizers", "explore_codes", "explore_stack", "explore_allocation", "explore_kv_transforms", "trellis")
    config = {"model": args.model, "device": args.device, "code": {n: hashlib.sha1((here / f"{n}.py").read_bytes()).hexdigest() for n in names}}
    model, cfg = ex.load(args.model, args.device)
    arms = select(args.arms, args.regimes, args.bits)
    run(model, cfg, ids["calibration"] + ids["tune"], ids["validation"], arms, args.lengths, args.texts, args.device, args.out / f"{args.model}.json", config)


if __name__ == "__main__":
    main()
