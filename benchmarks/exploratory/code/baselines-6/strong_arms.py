#!/usr/bin/env python3
"""EXPLORATORY: AQUA-KV, KVTC and OSCAR as arms of published_arms.py, scored with two consistent cache fillings (see score).

    python strong_arms.py out.json TEXTS REGIME[,REGIME] ARM:BITS [ARM:BITS ...]     # GPU; ARM may also be any arm of published_arms.py
    python strong_check.py                                                           # CPU, tiny random model

higgs   HIGGS as in AQUA-KV: all heads of a layer and token are one group (1,024 numbers), random signs, Hadamard, FP16 scale, 2-D grid
aqua    AQUA-KV (ICML 2025), algorithms 1 to 4: linear map from the CODED layer before (Keys) and from it plus the coded Keys of this layer
        (Values), before RoPE; HIGGS codes what is left; first layer HIGGS at 4 bits, no predictor. aqua2: first layer at BITS
aquat   the same predictors with our codes: white maps fitted on what is left, 16-state trellis, first layer at BITS with its mean removed
tmean   aquat without predictors, only means: the control. aquat minus tmean is the effect of the predictor at equal bytes
oscar   OSCAR (NeurIPS 2026): R = U H, U from the Query moment (Keys) or the score-weighted Value moment, one R per layer, clip, min-max codes
kvtc    KVTC (ICLR 2026): one PCA over all layers and heads (Keys and Values apart, RoPE undone), blocks and types by dynamic programming
kvtcx   kvtc plus what its rank cut-off drops (PCA per layer and head), in the same dynamic program: nearer to the full joint transform
kvtct   kvtcx where the program may also use our trellis (1 to 4 bits, blocks of 128): joint transform and our code, the bound
BITS + 0.25 per value is the budget of KVTC, so kvtc:2 costs what tcqw:2 costs. Its codes of layer 0 need all layers, hence rounds in `own`.

What was read, and what was chosen where the text leaves it open
AQUA-KV  PMLR 267:55451 (method, appendix A, tables 1 and 9); summary of train_predictors.py of the authors.
  - regression with intercept, damping 1e-3 of the mean diagonal: `percdamp` of the code, whose exact use was not seen
  - calibration text 32,768 tokens of wiki.valid (paper: 256 x 8,192 of RedPajama), token 0 left out; our maps from held-out articles
  - HIGGS grids: the 2-D grids shipped with transformers; one random sign vector for all layers; scale = rms in FP16
  - first layer at 4 bits as in the paper (its code: a 2-D grid of 256). The predictors, 162 MiB in FP16, are not in the bits
  - paper: first 4 and last 128 tokens exact, about s4w128. There Keys leave in blocks of 128 here, one by one in Values
KVTC  ICLR 2026 proceedings (sections 3, 4, appendices B.1, B.8, B.17). No code of the authors was found.
  - rank cut-off 8,192 (paper: 8K for Qwen, 10K else) from 32,768 tokens (paper: 160K to 200K), 4 subspace iterations (paper: 8)
  - types none, int2, int4, fp8 (E4M3) as in B.17. int: shift = minimum, size = range; fp8: shift = middle, largest number at 448
  - block starts on a grid of 16 components (paper: any); 16 blocks of one number are bought together
  - errors of the dynamic program from held-out tokens (paper: calibration tokens); same budget for Keys and Values, as in the paper
  - DEFLATE: zlib level 6 over one text, token by token and component by component; not in `bits`
  - kvtcx and kvtct are NOT in the paper. The cut-off alone keeps 2 bits from being used, so kvtc is no bound; these two come closer
OSCAR  NeurIPS 2026 slides (published) and arXiv 2605.17757v1 (the NeurIPS text itself was not found); summary of compute_kv_rotation.py.
  - one R per layer, heads averaged (code; the text says "each layer and attention head"); eigenvectors in ascending order, Sylvester Hadamard
  - bit reversal left out: with groups of 128 = head size it only reorders numbers inside one group and changes nothing
  - moments after RoPE, as the cache holds Keys; the text does not say. Value weight k C k' as in the code, its mean 1 per head
  - clip ratios 0.96 and 0.92, "typical values"; how they are fitted per layer is not said. Scale and zero in FP16 (paper: BF16, same bytes)
  - paper: 64 first and 256 last tokens exact; here the regime decides
One change to published_arms.attention: P.cache, and codes of tokens in the window get weight 0 instead of cancelling up to 1e-6."""

import functools, json, math, os, sys, tempfile, time, zlib
from pathlib import Path

import numpy as np
import torch

import published_arms as pa

ex, es, pq, trellis, P, A = pa.ex, pa.es, pa.pq, pa.trellis, pa.P, pa.A
AQUA = {"higgs": ("higgs", False, 0), "aqua": ("higgs", True, 4), "aqua2": ("higgs", True, 0), "aquat": ("trellis", True, 0), "tmean": ("trellis", False, 0)}  # code, predictors, bits of layer 0
JOINT = {"kvtc": (False, False), "kvtcx": (True, False), "kvtct": (True, True)}  # completed, trellis types
RANK, TOKENS, ROUNDS = int(os.environ.get("RANK", 8192)), int(os.environ.get("TOKENS", 32768)), 5
CLIP, DAMP, CELL = (0.96, 0.92), 1e-3, 16  # OSCAR's defaults; percdamp of the AQUA-KV code; grid of the dynamic program
for name in [*AQUA, *JOINT, "oscar"]:
    pa.ARMS[name] = ("ours", 128)
ONE, _levels = torch.from_numpy(np.load(Path(__file__).with_name("one_bit.npy"))), trellis.levels
trellis.levels = lambda m, b, device: ONE.to(device) if (m, b) == (4, 1) else _levels(m, b, device)


class F:
    chain: dict = {}  # (name, bits) -> layer -> [(W, b) for Keys, for Values]
    osc: dict = {}  # layer -> (R for Keys, R for Values)
    pca: dict = {}  # side -> joint transform
    plan: dict = {}  # (name, bits, side) -> list of (start cell, cells, type)
    prev = cur = None  # coded Keys and Values of the layer before and of this layer, [tokens, heads * d], before RoPE
    left: dict = {}  # (layer, side) -> what the codes of this layer hold, for the checks
    coded: dict = {}  # layer -> (Keys, Values) that KVTC gives back
    keep = None  # layer -> (Keys, Values) of the current pass
    seen: list = []
    squeezed: dict = {}  # (name, bits) -> bits per value after DEFLATE


flat = lambda x: x[0].transpose(0, 1).flatten(1)  # noqa: E731
wide = lambda x, h: x.unflatten(-1, (h, -1)).transpose(0, 1)[None]  # noqa: E731


# --------------------------------------------------------------------------- codes
@functools.lru_cache(maxsize=None)
def rht(n, device):
    sign = torch.randint(0, 2, (n,), generator=torch.Generator().manual_seed(0)).float() * 2 - 1
    return (sign[:, None] * pq.walsh(n, "cpu")).to(device)


@functools.lru_cache(maxsize=None)
def grid(bits, device):
    from transformers.integrations.higgs import get_higgs_grid

    return get_higgs_grid(2, 4**bits).to(device)


def higgs_encode(x, bits):
    r = rht(x.shape[-1], x.device)
    s = pq.fp16(x.pow(2).mean(-1, keepdim=True).sqrt())
    s = torch.where(s == 0, torch.ones_like(s), s)
    z = x @ r / s
    if bits > 4:  # only for the check at high bits: a fine even grid
        return torch.round(z * 2 ** (bits - 4)), s
    g = grid(bits, x.device)
    return torch.cat([(z2 @ g.T * 2 - g.pow(2).sum(-1)).argmax(-1) for z2 in z.reshape(-1, 2).split(8192)]).view(len(x), -1), s


def higgs_decode(codes, s, bits):
    z = codes / 2 ** (bits - 4) if bits > 4 else grid(bits, s.device)[codes].flatten(1)
    return z * s @ rht(z.shape[-1], s.device).T


def oscar_encode(x, r, bits, clip):
    z = x @ r
    if bits <= 4:  # no clipping in the check at high bits
        t = z.abs().sort(-1).values
        at = clip * (z.shape[-1] - 1)
        lo = int(at)
        t = t[..., lo : lo + 1] + (at - lo) * (t[..., lo + 1 : lo + 2] - t[..., lo : lo + 1])  # quantile with linear interpolation
        z = torch.minimum(torch.maximum(z, -t), t)
    lo, top = z.amin(-1, keepdim=True), 2**bits - 1
    s = pq.fp16((z.amax(-1, keepdim=True) - lo) / top).clamp(min=1e-7)
    zero = pq.fp16(-lo / s)
    return torch.clamp(torch.round(z / s + zero), 0, top), s, zero


def oscar_decode(codes, s, zero, r):
    return (codes - zero) * s @ r.T


# --------------------------------------------------------------------------- AQUA-KV
def aqua(name, x, bits, side, i, pos, prev, cur):
    "Coded x: as the cache holds it and as the next prediction reads it. Reads only prev and cur, which are coded."
    code, _, first = AQUA[name]
    h, (w, b) = x.shape[1], F.chain[name, bits][i][side]
    guess = b.expand(x.shape[2], -1) if w is None else (prev[0] if side == 0 else torch.cat([prev[1], cur[0]], 1)) @ w + b
    if code == "higgs":
        own = first if i == 0 and first and bits <= 4 else bits
        rest = higgs_decode(*higgs_encode(flat(x if side else pa.turn(x, i, pos, back=True)) - guess, own), own)
        y = wide(guess + rest, h)
        out = y if side else pa.turn(y, i, pos)
    else:
        guess = wide(guess, h) if side else pa.turn(wide(guess, h), i, pos)
        rest = pa.ours(f"white_res_{name}{bits}", x - guess, bits, side, i)
        out = guess + rest
        y = out if side else pa.turn(out, i, pos, back=True)
    F.left[i, side] = rest
    return out, flat(y)


def ridge(pairs):
    "Linear regression with intercept, damped as in the AQUA-KV code."
    n = mx = my = xx = xy = 0
    zero = None
    for x, y in pairs:
        x, y = x.float(), y.float()
        zero = (x.mean(0), y.mean(0)) if zero is None else zero
        x, y = x - zero[0], y - zero[1]
        if n == 0:
            xx, xy = x.new_zeros(x.shape[1], x.shape[1]), x.new_zeros(x.shape[1], y.shape[1])
        n, mx, my = n + len(x), mx + x.sum(0), my + y.sum(0)
        xx.addmm_(x.T, x)
        xy.addmm_(x.T, y)
    mx, my, xx, xy = (t.cpu().double().div_(n) for t in (mx, my, xx, xy))
    xx.addr_(mx, mx, alpha=-1)
    xy.addr_(mx, my, alpha=-1)
    xx.diagonal().add_(DAMP * xx.diagonal().mean())
    w = torch.linalg.solve(xx, xy)
    b = zero[1].cpu().double() + my - (zero[0].cpu().double() + mx) @ w
    return w.float().to(zero[0].device), b.float().to(zero[0].device)


def white_maps(kind, side, i, moment, wo, n, device):
    "As pa.fit_maps does for `white`."
    if side == 0:
        cos, sin = (x.double() for x in ex.S.rotary(i, torch.arange(n), "cpu"))
        m, h, beta = es.average(moment, cos, sin), es.average(P.raw[i]["q"], cos, sin), 0.05
    else:
        m, h, beta = moment, wo, 0.1
    t, inv, w = pa.white(m, h, beta)
    pa.OURS[kind] = (kind, "tcqw", "tcqw")
    P.maps.setdefault(kind, ({}, {}))[side][i] = t.float().to(device), inv.float().to(device)
    (P.vweight if side else A.weight).setdefault(kind, {})[i] = w.float().to(device)
    P.root.pop((kind, i, side), None)


def fit_chain(name, bits, i, keys, values, back, nfit, state, wo, n):
    "Algorithm 1 for one layer: inputs of the regression are coded, targets are exact. Windows from nfit on are held out for the maps."
    code, learned, _ = AQUA[name]
    maps, new = F.chain.setdefault((name, bits), {}).setdefault(i, [None, None]), [[None, None] for _ in keys]
    device = keys[0].device
    for side, exact in enumerate((back, values)):
        target = lambda m: flat(exact[m].float())  # noqa: E731,B023  one window at a time
        size = target(0).shape[-1]
        source = lambda m: state[m][0].float() if side == 0 else torch.cat([state[m][1], new[m][0]], 1).float()  # noqa: E731,B023
        if code == "higgs" and (i == 0 or not learned):
            maps[side] = None, torch.zeros(size, device=device)
        elif i == 0 or not learned:
            maps[side] = None, sum(target(m)[1:].sum(0) for m in range(nfit)) / sum(exact[m].shape[2] - 1 for m in range(nfit))
        else:
            maps[side] = ridge((source(m)[1:], target(m)[1:]) for m in range(nfit))
        w, b = maps[side]
        if code == "trellis":
            total = count = 0
            for m in range(nfit, len(keys)):
                r = wide((target(m) - b - (0 if w is None else source(m) @ w))[1:], keys[0].shape[1])[0]
                total, count = total + (r.mT @ r).cpu().double(), count + r.shape[1]
            white_maps(f"white_res_{name}{bits}", side, i, total / count, wo, n, device)
        if learned:
            for m, x in enumerate((keys, values)[side]):
                x = x.float()
                prev = [s.float() for s in state[m]] if i else None
                new[m][side] = aqua(name, x, bits, side, i, torch.arange(x.shape[2], device=device), prev, [None if new[m][0] is None else new[m][0].float()])[1].half()
                if side:
                    state[m] = None  # not read again
    state[:] = new


# --------------------------------------------------------------------------- KVTC
def e4m3(a):
    "Codes of FP8 E4M3 for numbers of at most 448: sign, 4 bits of exponent, 3 of mantissa."
    e = torch.floor(torch.log2(a.abs().clamp(min=2.0**-6)))
    m = torch.round(a.abs() / torch.exp2(e - 3))  # 8..16, or 0..8 below 2^-6
    e, m = torch.where(m == 16, e + 1, e), torch.where(m == 16, torch.full_like(m, 8), m)
    return (a < 0) * 128 + torch.where(m >= 8, (e + 7) * 8 + m - 8, m)


def e4m3_value(c):
    s, c = torch.where(c >= 128, -1.0, 1.0), c % 128
    e, m = torch.floor(c / 8), c % 8
    return s * torch.where(e > 0, torch.exp2(e - 7) * (1 + m / 8), m * 2.0**-9)


COST = {"int2": 2, "int4": 4, "fp8": 8}


def encode(x, kind):
    "x [..., width]: one block of components of a token per row -> codes, shift, scale (both FP16)."
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    shift = pq.fp16((lo + hi) / 2 if kind == "fp8" else lo)
    size = pq.fp16((x - shift).abs().amax(-1, keepdim=True))
    size = torch.where(size == 0, torch.ones_like(size), size)
    if kind == "fp8":
        return e4m3(((x - shift) / size * 448).clamp(-448, 448)), shift, size
    top = 2 ** COST[kind] - 1
    return torch.clamp(torch.round((x - shift) / size * top), 0, top), shift, size


def decode(codes, shift, size, kind):
    return shift + size * (e4m3_value(codes) / 448 if kind == "fp8" else codes / (2 ** COST[kind] - 1))


def blockwise(x, kind):
    if kind == "one":  # sixteen blocks of one number: the shift is the number
        return pq.fp16(x)
    if kind.startswith("tcq"):
        return trellis.compact(x.reshape(-1, x.shape[-1]).contiguous(), int(kind[3:]), 4).view_as(x)
    return decode(*encode(x, kind), kind)


def price(cells, kind):
    "Bits per token: payload, 16-bit shift and 16-bit scale. Always a multiple of 32."
    if kind == "one":
        return 34 * CELL
    return cells * CELL * (int(kind[3:]) if kind.startswith("tcq") else COST[kind]) + 32


def subspace(parts, r, device):
    "PCA of the joined layers by subspace iteration on the token side; parts: layer -> [tokens, features], FP16 on the CPU."
    n = len(parts[0])
    mean = [p.float().mean(0) for p in parts]
    c = math.sqrt(n / sum(float((p.float() - m).pow(2).sum()) for p, m in zip(parts, mean)))
    piece = lambda j: ((parts[j].float() - mean[j]) * c).to(device)  # noqa: E731
    r = min(r, n - 1, sum(p.shape[1] for p in parts))
    q = torch.linalg.qr(torch.randn(n, r, generator=torch.Generator().manual_seed(1)))[0].to(device)
    for _ in range(4):
        z = 0
        for j in range(len(parts)):
            x = piece(j)
            z = z + x @ (x.T @ q)
        q = torch.linalg.qr(z.cpu())[0].to(device)
    basis = [piece(j).T @ q for j in range(len(parts))]
    e, u = torch.linalg.eigh(sum((b.T @ b).cpu() for b in basis).double())
    turn = (u.flip(1) / e.flip(0).clamp(min=1e-12).sqrt()).float().to(device)
    return [m.to(device) for m in mean], [(b @ turn).half() for b in basis]


def split(xs, t):
    "Coefficients of the joint basis and, layer by layer, what it leaves."
    c = sum((x.float() - m) @ v.float() for x, m, v in zip(xs, t["mean"], t["v"]))
    return c, (x.float() - m - c @ v.float().T for x, m, v in zip(xs, t["mean"], t["v"]))


def fit_joint(parts, held, h, device):
    t = dict(zip(("mean", "v"), subspace(parts, RANK, device)))
    held = [x.to(device) for x in held]
    c, rest = split(held, t)
    t["local"], own = [], []
    for e in rest:  # PCA per layer and head of what the cut-off drops
        e = wide(e, h)[0]
        u = torch.linalg.eigh((e.mT @ e).cpu().double())[1].float().to(device)
        t["local"].append(u)
        own.append((e @ u).transpose(0, 1).flatten(1))
    t["all"] = torch.cat([c, *own], 1)
    t["order"] = t["all"].pow(2).mean(0).argsort(descending=True)
    t["left"] = float(torch.cat(own, 1).pow(2).sum() / t["all"].pow(2).sum())
    return t


def plan(d, budget, extra):
    "Dynamic program of KVTC, appendix B.17, over cells of 16 components: blocks of 1, 16, 64, 256 or 1,024 components and their types."
    cells, units = d.shape[1] // CELL, int(budget) // 32
    zero = d[:, : cells * CELL].pow(2).view(len(d), cells, CELL).sum((0, 2)).cpu().double().numpy()
    choices = []
    for size in (1, 4, 16, 64):
        if size > cells:
            continue
        for kind in ("int2", "int4", "fp8", *(["one"] if size == 1 else [])):
            choices.append((size, kind, 1))
    if extra:
        choices += [(128 // CELL, f"tcq{b}", 128 // CELL) for b in (1, 2, 3, 4)]
    options = []
    for size, kind, step in choices:
        err = np.full(cells + 1, np.inf)  # by end cell
        starts = torch.arange(0, cells - size + 1, step, device=d.device)
        for at in starts.split(max(1, 128 // size)):
            x = d[:, (at[:, None] * CELL + torch.arange(size * CELL, device=d.device)).flatten()].view(len(d), len(at), -1)
            err[at.cpu().numpy() + size] = (blockwise(x, kind) - x).pow(2).sum((0, 2)).cpu().double().numpy()
        options.append((size, kind, price(size, kind) // 32, err))
    best, back = np.zeros((cells + 1, units + 1)), np.full((cells + 1, units + 1), -1, np.int8)
    for i in range(1, cells + 1):
        best[i] = best[i - 1] + zero[i - 1]
        for o, (size, _, cost, err) in enumerate(options):
            if i >= size and cost <= units and np.isfinite(err[i]):
                new = best[i - size, : units + 1 - cost] + err[i]
                better = new < best[i, cost:]
                best[i, cost:][better], back[i, cost:][better] = new[better], o
    i, b, out = cells, units, []
    b = int(np.argmin(best[cells]))  # the cheapest of the best
    while i:
        o = back[i, b]
        if o < 0:
            i -= 1
            continue
        size, kind, cost, _ = options[o]
        out.append((i - size, size, kind))
        i, b = i - size, b - cost
    return out[::-1], float(best[cells].min() / zero.sum())


def joint_codes(name, bits, xs, side, positions, pack=False):
    "xs: layer -> [1, heads, tokens, d] as in the cache -> the same after coding and decoding, and the packed bytes."
    t, blocks, h, full = F.pca[side], F.plan[name, bits, side], xs[0].shape[1], JOINT[name][0]
    c, rest = split([flat(x.float() if side else pa.turn(x.float(), i, positions, back=True)) for i, x in enumerate(xs)], t)
    r = c.shape[1]
    if full:
        c = torch.cat([c, *((wide(e, h)[0] @ u).transpose(0, 1).flatten(1) for e, u in zip(rest, t["local"]))], 1)[:, t["order"]]
    y, raw = torch.zeros_like(c), []
    for a, size, kind in blocks:
        at = slice(a * CELL, (a + size) * CELL)
        y[:, at] = blockwise(c[:, at], kind)
        if pack:
            raw.append(to_bytes(c[:, at], kind))
    if full:
        y = torch.zeros_like(y).index_copy_(1, t["order"], y)
    out = []
    for i in range(len(xs)):
        x = t["mean"][i] + y[:, :r] @ t["v"][i].float().T
        if full:
            size = x.shape[1]
            x = x + flat((wide(y[:, r + i * size : r + (i + 1) * size], h)[0] @ t["local"][i].mT)[None])
        out.append(wide(x, h) if side else pa.turn(wide(x, h), i, positions))
    return out, np.concatenate(raw, 1) if raw else None


def to_bytes(x, kind):
    "[tokens, bytes]: shift, scale, codes of one block."
    half = lambda t: np.ascontiguousarray(t.cpu().numpy().astype("<f2")).view(np.uint8).reshape(len(t), -1)  # noqa: E731
    if kind == "one":
        return np.concatenate([half(x), np.zeros((len(x), 4 + 32), np.uint8)], 1)  # scale and code of blocks of one number carry nothing
    codes, shift, size = encode(x, kind)
    codes = codes.cpu().numpy().astype(np.uint8)
    if kind != "fp8":
        b = COST[kind]
        codes = sum(codes[:, j :: 8 // b] << (b * j) for j in range(8 // b)).astype(np.uint8)
    return np.concatenate([half(shift), half(size), codes], 1)


def from_bytes(raw, size, kind):
    half = lambda t: torch.from_numpy(np.ascontiguousarray(t).view("<f2").astype(np.float32))  # noqa: E731
    if kind == "one":
        return half(raw[:, : 2 * CELL])
    shift, scale, codes = half(raw[:, :2]), half(raw[:, 2:4]), raw[:, 4:]
    if kind != "fp8":
        b = COST[kind]
        codes = np.stack([(codes >> (b * j)) & (2**b - 1) for j in range(8 // b)], 2).reshape(len(raw), -1)
    return decode(torch.from_numpy(codes.astype(np.float32)), shift, scale, kind)


def fill(name, bits, cache, n, pack=False):
    "Codes the whole cache of a pass. Token 0 is exact in every regime and takes no part."
    pos, raw = torch.arange(1, n, device=cache[0][0].device), []
    sides = []
    for side in (0, 1):
        y, b = joint_codes(name, bits, [cache[i][side][:, :, 1:] for i in range(len(cache))], side, pos, pack)
        sides.append([torch.cat([cache[i][side][:, :, :1].float(), x], 2).half() for i, x in enumerate(y)])
        raw.append(b)
    F.coded = {i: pair for i, pair in enumerate(zip(*sides))}
    if pack:
        values = 2 * (n - 1) * cache[0][0].shape[1] * cache[0][0].shape[-1] * len(cache)
        F.squeezed[name, bits] = [8 * sum(len(zlib.compress(o(b).tobytes(), 6)) for b in raw) / values for o in (lambda b: b, lambda b: np.ascontiguousarray(b.T))]
    return raw


# --------------------------------------------------------------------------- the harness
coded, sized, inner = pa.quantized, pa.stored, pa.attention


def quantized(name, x, bits, side, i, pos, query):
    if name in AQUA:
        if side == 0:
            F.prev, F.cur = (None if i == 0 else F.cur), [None, None]
        out, F.cur[side] = aqua(name, x, bits, side, i, pos, F.prev, F.cur)
        return out
    if name in JOINT:
        return F.coded[i][side][:, :, -x.shape[2] :].float()
    if name == "oscar":
        r = F.osc[i][side]
        return oscar_decode(*oscar_encode(x, r, bits, CLIP[side]), r)
    return coded(name, x, bits, side, i, pos, query)


def rate(name, bits, layers, heads, d):
    "Bits per coded value with scales."
    if name in JOINT:
        return sum(price(size, kind) for side in (0, 1) for _, size, kind in F.plan[name, bits, side]) / (2 * layers * heads * d)
    if name in AQUA:
        code, _, first = AQUA[name]
        return ((first or bits) + (layers - 1) * bits) / layers + (16 / (heads * d) if code == "higgs" else 32 / d)
    return bits + 32 / d


def stored(name, regime, bits, n, heads=1, d=128, kept=None, layers=None):
    if name not in AQUA and name not in JOINT:
        return sized(name, regime, bits, n, heads, d, kept)
    return sized(name, regime, rate(name, bits, layers, heads, d) - 32 / d, n, heads, d, kept)


def attention(module, query, key, value, mask, scaling, dropout=0.0, **kw):
    if P.phase == "layer":
        F.seen.append((query, key, value))
        return pa.HARNESS(module, query, key, value, mask, scaling)
    if F.keep is not None:
        F.keep[module.layer_idx] = key.half(), value.half()
    return inner(module, query, key, value, mask, scaling)


pa.quantized, pa.stored, pa.attention, ex.attention = quantized, stored, attention, attention


class Stop(Exception):
    pass


@torch.no_grad()
def calibrate(model, windows, nfit, n, device, arms):
    """Layer by layer over all windows, with exact inputs (algorithm 1 of AQUA-KV). windows[:nfit] fit predictors and joint basis;
    the others are held out for the moments of what is left and for the errors in the dynamic program. arms: (name, bits)."""
    layers, states = model.model.layers, []

    def stop(_, args, kw):
        kw = dict(kw)
        states.append([(args[0] if args else kw.pop("hidden_states")).half(), kw])
        raise Stop

    hook = layers[0].register_forward_pre_hook(stop, with_kwargs=True)
    for ids in windows:
        try:
            model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
        except Stop:
            pass
    hook.remove()
    chains = {a: [None] * len(windows) for a in arms if a[0] in AQUA}
    joint, folder = any(a[0] in JOINT for a in arms), tempfile.TemporaryDirectory(dir=Path(__file__).parent)
    total = sum(len(w) - 1 for w in windows[:nfit])
    pick = torch.randperm(total, generator=torch.Generator().manual_seed(2))[:TOKENS].sort().values
    parts, held = ([], []), ([], [])
    for i, layer in enumerate(layers):
        F.seen, P.phase = [], "layer"
        got, cq = [], 0
        for s in states:
            out = layer(s[0].float(), **s[1])
            s[0] = (out[0] if isinstance(out, tuple) else out).half()
            q, k, v = F.seen.pop()
            u = q[0].reshape(k.shape[1], -1, q.shape[-1])
            cq, got = cq + u.mT @ u, [*got, (k.half(), v.half())]
        P.phase = None
        h, d = got[0][0].shape[1], got[0][0].shape[-1]
        keys, values = zip(*got)
        o = layer.self_attn.o_proj.packed.rows(slice(None)).cpu().double()
        o = o.reshape(o.shape[0], h, -1, d)
        wo = torch.einsum("ohgc,ohge->hce", o, o)
        back = [pa.turn(k.float(), i, torch.arange(k.shape[2], device=k.device), back=True).half() for k in keys]
        for (name, bits), state in chains.items():
            fit_chain(name, bits, i, keys, values, back, nfit, state, wo, n)
        # OSCAR: Queries and Keys as the attention sees them, after RoPE; heads averaged
        cs = mass = 0
        for k, v in got:
            k, v = k[0].float(), v[0].float()
            weight = ((k @ cq) * k).sum(-1, keepdim=True)
            cs, mass = cs + v.mT @ (v * weight), mass + weight.sum(1, keepdim=True)
        F.osc[i] = tuple(torch.linalg.eigh(c.sum(0).cpu().double())[1].float().to(device) @ pq.walsh(d, device) for c in (cq, cs / mass))
        if joint:
            for side, xs in enumerate((back, values)):
                x = torch.cat([flat(x)[1:] for x in xs[:nfit]]).cpu()[pick]
                file = np.memmap(Path(folder.name) / f"{side}_{i}", np.float16, "w+", shape=tuple(x.shape))
                file[:] = x.numpy()
                file.flush()
                parts[side].append(torch.from_numpy(file))
                x = torch.cat([flat(x)[1:] for x in xs[nfit:]])
                held[side].append(x[:: max(1, len(x) // 2048)][:2048].cpu())
        print(f"layer {i}", end=" ", flush=True)
    del states
    if joint:
        for side in (0, 1):
            t = F.pca[side] = fit_joint(parts[side], held[side], h, device)
            print(f"\n{'KV'[side]}: joint basis of {t['v'][0].shape[1]}, held-out energy left {t['left']:.4f}", flush=True)
            for name, bits in (a for a in arms if a[0] in JOINT):
                full, extra = JOINT[name]
                r = t["v"][0].shape[1]
                x = t["all"][:, t["order"]] if full else t["all"][:, :r]
                F.plan[name, bits, side], left = plan(x, (bits + 0.25) * len(layers) * h * d, extra)
                kinds = {}
                for _, size, kind in F.plan[name, bits, side]:
                    kinds[kind] = kinds.get(kind, 0) + size * CELL
                spent = sum(price(size, kind) for _, size, kind in F.plan[name, bits, side]) / (len(layers) * h * d)
                print(f"  {name}:{bits} {'KV'[side]} {spent:.3f} bits, error on held-out tokens {left if full else left * (1 - t['left']) + t['left']:.4f}, components {kinds}", flush=True)
            del t["all"]
            parts[side].clear()
    folder.cleanup()


@torch.no_grad()
def score(model, ids, regimes, arms, device, done=None, save=None):
    """KL x 1000 of every arm. prefill: all of the cache, the window included, from the exact pass, only the reading token carries errors.
    own: everything from the pass with codes; for KVTC in rounds, until the codes agree with the pass that reads them."""
    row, n = {} if done is None else done, len(ids)
    F.keep = {}
    ref, exact = pa.states(model, ids, device), None
    exact, F.keep = F.keep, None
    heads, d = exact[0][0].shape[1], exact[0][0].shape[-1]

    def kl(arm):
        global LAST
        LAST = pa.states(model, ids, device, arm)
        return round(1e3 * float(pa.losses(model, ids, ref, LAST)[0].mean()), 3)

    for regime in regimes:
        for name, bits in arms:
            key, t0 = f"{name}@{regime}_{bits}", time.time()
            if key in row:
                continue
            arm, r = (name, regime, bits), {"bits": stored(name, regime, bits, n, heads, d, **({"layers": len(exact)} if name in AQUA or name in JOINT else {}))[1]}
            if name in JOINT:
                fill(name, bits, exact, n, pack=not JOINT[name][1])
                r["rate"], r["deflate"] = rate(name, bits, len(exact), heads, d), F.squeezed.get((name, bits))
            P.cache = exact
            r["prefill"] = kl(arm)
            P.cache, r["own"] = {}, []
            for _ in range(ROUNDS if name in JOINT else 1):
                F.keep = {} if name in JOINT else None
                r["own"].append(kl(arm))
                if name in JOINT:
                    old = F.coded
                    fill(name, bits, F.keep, n)
                    r["gap"] = round(float(sum((F.coded[i][0] - old[i][0]).float().norm() for i in old) / sum(old[i][0].float().norm() for i in old)), 5)
            F.keep, F.coded = None, {}
            row[key] = {**r, "s": round(time.time() - t0, 1)}
            print(key, row[key], flush=True)
            if save:
                save()
    return row


def main():
    out, count, regimes, arms = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(","), []
    for a in sys.argv[4:]:
        name, bits = a.split(":")
        arms.append((name, float(bits) if "." in bits else int(bits)))
    key, n, device = "qwen3-1.7b", 2048, "mps"
    from transformers import AutoTokenizer

    raw = (ex.ROOT / "benchmarks/corpora/wikitext-2-raw-v1/wikitext-2-raw/wiki.valid.raw").read_text(encoding="utf-8")[: TOKENS * 7]
    wiki = AutoTokenizer.from_pretrained(str(ex.ROOT / ex.MODELS[key][0]), local_files_only=True)(raw, add_special_tokens=False)["input_ids"][:TOKENS]
    dev = json.loads(ex.DEV.read_text())
    ids = {k: [a["by_model"][key]["token_ids"] for a in dev[k]] for k in ("calibration", "tune", "validation")}
    model, cfg = ex.load(key, device)
    pa.watch(model)
    joined = sum(ids["calibration"] + ids["tune"], [])
    cut = lambda t: [w for w in (t[a : a + n] for a in range(0, len(t), n)) if len(w) > pa.BLOCK]  # noqa: E731
    t0, held, fit = time.time(), cut(joined), cut(wiki)
    with torch.no_grad():
        pa.fit_maps(model, cfg, pa.statistics(model, held, device), n, device)
        calibrate(model, fit + held, len(fit), n, device, [a for a in arms if a[0] in AQUA or a[0] in JOINT])
        print(f"\nfitted in {time.time() - t0:.0f}s", flush=True)
        rows = json.loads(out.read_text()) if out.exists() else {}
        out.parent.mkdir(parents=True, exist_ok=True)
        for m, text in enumerate(pa.texts(ids["validation"], n, count)):
            score(model, text, regimes, arms, device, rows.setdefault(str(m), {}), lambda: pa.write(out, rows))


if __name__ == "__main__":
    main()
