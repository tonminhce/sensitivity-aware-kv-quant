"""Published KV quantizers for `explore_allocation.py`, each as its paper or code describes it.

  kivi_paper  KIVI        arXiv 2402.02750  G = 32, newest tokens unquantized (R = 128), FP16 scale and offset
  turbo       TurboQuant  arXiv 2504.19874  algorithm 1: random rotation, Lloyd-Max centroids, one FP16 norm
  turboprod   TurboQuant  algorithm 2: b - 1 bits plus a 1-bit sketch of the residual
  turbosplit  TurboQuant  section 4.3: 32 channels get one more bit
  quarot      QuaRot      arXiv 2404.00456  asymmetric, clipping ratio 0.95; needs the map `rot`
  rotatekv    RotateKV    arXiv 2501.16383  Keys before the rotary embedding, 4 heads rotated together, 20 tokens unquantized

Tables are built in FP64 on the CPU and used in FP32, so everything runs on MPS.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import torch

import explore_kv_transforms as ex

CODES = ("kivi_paper", "turbosplit", "turboprod", "turbo", "quarot", "rotatekv", "mid", "kivi")  # longer names first
QUANTIZERS = {  # as in explore_allocation; `paper` and `diag` are there for comparison within the run
    "paper": ("none", ""), "diag": ("diag", "mid+clip"), "kivi_paper": ("none", "kivi_paper"), "turbo": ("none", "turbo"),
    "turboprod": ("none", "turboprod"), "turbosplit": ("hot", "turbosplit"), "quarot": ("rot", "quarot"), "rotatekv": ("none", "rotatekv"),
}  # fmt: skip
GROUP, RESIDUAL = 32, 128  # KIVI, section 4.1
BLOCK = 64  # tokens per Key group of our own `kivi` arm
HOT = 32  # TurboQuant, section 4.3
SINKS = 20  # RotateKV code


class P:
    rope = None  # rotary module of the model
    module = None  # attention module whose tensors are being quantized
    sinks: dict = {}  # layer -> tokens that RotateKV keeps
    mean: dict = {}  # layer -> summed mean of the Keys before the rotary embedding


# --------------------------------------------------------------------------- codes
def fp16(x):
    return x.half().float()


def asym(x, bits, clip=None):
    """Min-max codes over the last dimension, FP16 scale. Without `clip` the offset is an FP16 minimum (KIVI);
    with it the range is multiplied by `clip` and the zero-point is an integer (QuaRot, RotateKV)."""
    lo, hi, top = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True), 2**bits - 1
    s = fp16((hi - lo) * (clip or 1.0) / top)
    s = torch.where(s == 0, torch.ones_like(s), s)
    if clip is None:
        lo = fp16(lo)
        return torch.clamp(torch.round((x - lo) / s), 0, top) * s + lo
    zero = torch.round(-lo * clip / s)
    return (torch.clamp(torch.round(x / s) + zero, 0, top) - zero) * s


def kivi_paper(x, bits, side):
    """quant/new_pack.py: Keys per channel over 32 tokens, Values per token over 32 channels. See `window`."""
    if side:
        return asym(x.unflatten(-1, (-1, GROUP)), bits).flatten(-2)
    return torch.cat([asym(p.transpose(2, 3), bits).transpose(2, 3) for p in x.split(GROUP, 2)], 2)


@functools.lru_cache(maxsize=None)
def lloyd_max(d, bits):
    """Centroids with the smallest squared error for one coordinate of a random unit vector in R^d (TurboQuant, eq. 4)."""
    x = np.linspace(-1, 1, 400001)
    w = (1 - x * x) ** ((d - 3) / 2)
    m0, m1 = (np.concatenate([[0.0], np.cumsum(y)]) for y in (w, w * x))
    start = np.cumsum(np.cbrt(w))
    c = np.interp((np.arange(2**bits) + 0.5) / 2**bits, start / start[-1], x)
    for _ in range(3000):
        at = np.concatenate([[0], np.searchsorted(x, (c[1:] + c[:-1]) / 2), [len(x)]])
        new = np.diff(m1[at]) / np.maximum(np.diff(m0[at]), 1e-300)
        done, c = np.abs(new - c).max() < 1e-9, new
        if done:
            break
    return (c - c[::-1]) / 2


@functools.lru_cache(maxsize=None)
def turbo_tables(d, bits, device):
    """Rotation, centroids, cell edges and the matrix of the sketch."""
    rng = torch.Generator().manual_seed(0)
    rot = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64, generator=rng))[0]
    c = torch.from_numpy(lloyd_max(d, bits).copy())
    return tuple(t.float().to(device) for t in (rot, c, (c[1:] + c[:-1]) / 2, torch.randn(d, d, dtype=torch.float64, generator=rng)))


def turbo(x, bits, prod=False):
    d = x.shape[-1]
    rot, c, edges, sketch = turbo_tables(d, bits - prod, x.device)
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    norm = torch.where(norm == 0, torch.ones_like(norm), norm)
    out = c[torch.bucketize(x @ rot.T / norm, edges)] @ rot * fp16(norm)
    if prod:
        r = x - out
        sign = (r @ sketch.T >= 0).float() * 2 - 1
        out = out + fp16(torch.linalg.vector_norm(r, dim=-1, keepdim=True)) * math.sqrt(math.pi / 2) / d * (sign @ sketch)
    return out


def hot(cov):
    """Channels by second moment. The paper does not say how it finds its outlier channels; this rule is ours."""
    order = cov.diagonal(dim1=-2, dim2=-1).argsort(-1, descending=True)
    return order, order.argsort(-1)


def turbo_split(x, bits, pair):
    """Two instances: `bits` + 1 on the HOT first channels of the order, `bits` on the others."""
    order, back = (p[None, :, None].long().expand(x.shape) for p in pair)
    x = x.gather(-1, order)
    return torch.cat([turbo(x[..., :HOT], bits + 1), turbo(x[..., HOT:], bits)], -1).gather(-1, back)


# --------------------------------------------------------------------------- RotateKV
def rope(k, module, inverse=False):
    """Applies or removes the rotary embedding of positions 0, 1, ... (also partial or scaled ones)."""
    if not getattr(module, "use_rope", True):
        return k
    cos, sin = (t[:, None] for t in P.rope(k, torch.arange(k.shape[2], device=k.device)[None]))
    n = cos.shape[-1]
    a, rest = k[..., :n], k[..., n:]
    turned = torch.cat([-a[..., n // 2 :], a[..., : n // 2]], -1) * sin
    return torch.cat([(a * cos - turned) / (cos**2 + sin**2) if inverse else a * cos + turned, rest], -1)


@functools.lru_cache(maxsize=None)
def walsh(d, device):
    h = ex.hadamard(d)
    return (h * h[0].sign()).float().to(device)  # symmetric, so it is its own inverse


def head_groups(k):
    """Rotates 4 KV heads together: [1, heads, T, d] -> [1, T, heads * d]."""
    _, h, n, d = k.shape
    assert h % 4 == 0
    return (k.transpose(1, 2).reshape(1, n, -1, 4 * d) @ walsh(4 * d, k.device)).flatten(-2)


def rotatekv(x, bits, side):
    """The 3-bit scale follows the paper (2^b - 1); its code divides by b^2 - 1, which is 8 there."""
    _, h, n, d = x.shape
    layer, clip = P.module.layer_idx, 0.8 if bits == 2 else 1.0
    if side:
        w = walsh(d, x.device)
        y = asym(x @ w, bits, clip) @ w
    else:
        order = head_groups(P.mean[layer]).flatten().argsort().to(x.device)
        y = head_groups(rope(x, P.module, inverse=True))[..., order].unflatten(-1, (h, d))
        y = asym(y, bits, clip).flatten(-2)[..., order.argsort()].unflatten(-1, (h, d)).transpose(1, 2)
        y = rope(head_groups(y).unflatten(-1, (h, d)).transpose(1, 2), P.module)
    kept = torch.zeros(n, dtype=torch.bool, device=x.device)
    kept[P.sinks[layer]] = True
    return torch.where(kept[:, None], x, y)


def note_keys(module, key):
    """Statistics pass: channel means before the rotary embedding."""
    P.mean[module.layer_idx] = P.mean.get(module.layer_idx, 0) + rope(key, module, inverse=True).mean(2, keepdim=True).cpu()


def watch(model):
    """Records the tokens with the largest entries of every layer input (RotateKV's attention sinks)."""
    P.rope, P.mean, P.sinks = model.model.rotary_emb, {}, {}

    def note(layer, args):
        x = args[0][0].detach()
        P.sinks[layer.self_attn.layer_idx] = x.abs().flatten().topk(min(SINKS, x.shape[0])).indices // x.shape[-1]

    for layer in model.model.layers:
        layer.register_forward_pre_hook(note)


# --------------------------------------------------------------------------- hooks of explore_allocation
def coded(x, bits, pair, side):
    code = ex.S.code
    if isinstance(bits, (list, tuple)) or bits == 16 or code not in CODES[:6]:
        return CODED(x, bits, pair, side)
    if code == "turbosplit":
        return turbo_split(x, bits, pair)
    if code == "quarot":
        return asym(x @ pair[0].transpose(-1, -2), bits, 0.95) @ pair[1].transpose(-1, -2)
    if code == "rotatekv":
        return rotatekv(x, bits, side)
    return kivi_paper(x, bits, side) if code == "kivi_paper" else turbo(x, bits, code == "turboprod")


CODED, ex.coded = ex.coded, coded


def window(code, n, device):
    """Masks [query, token] of the Keys and Values that are still unquantized when the query at t reads them, or None.
    KIVI's cache moves Keys in blocks of R and Values one at a time, the oldest once more than R are waiting."""
    t = torch.arange(n, device=device)
    if code == "kivi":
        own = t // BLOCK == (t // BLOCK)[:, None]
        return own, own
    if code == "kivi_paper":
        return t >= (t // RESIDUAL * RESIDUAL)[:, None], t >= (t - RESIDUAL)[:, None]
    return None


def stored_bits(code, bits, n, d):
    """Mean bits per cached value with scales, zero-points and unquantized tokens, over the caches of 1, ..., n tokens
    (the ones that the loss sees). Tokens past the diagonal of a window mask are not cached yet."""
    t = np.arange(n)
    share = {
        "kivi": [np.sum(t // BLOCK * BLOCK) / np.sum(t + 1)] * 2,
        "kivi_paper": [np.sum(q) / np.sum(t + 1) for q in (t // RESIDUAL * RESIDUAL, np.maximum(t - RESIDUAL, 0))],
        "rotatekv": [1 - min(SINKS, n) / n] * 2,
    }.get(code, [1.0, 1.0])
    extra = {
        "kivi": (32 / BLOCK, 32 / d),
        "kivi_paper": (32 / GROUP, 32 / GROUP),
        "turbo": (16 / d, 16 / d),
        "turboprod": (32 / d, 32 / d),
        "turbosplit": (HOT / d + 32 / d,) * 2,  # HOT channels with one more bit, two norms
        "quarot": (24 / d, 24 / d),  # FP16 scale, INT8 zero-point
        "rotatekv": (24 / d, 24 / d),
    }.get(code, (32 / d, 32 / d))  # one FP32 scale, as in the Rust engine
    cells = [16.0 if b == 16 else q * (b + e) + (1 - q) * 16 for pair in bits for one, q, e in zip(pair, share, extra) for b in np.atleast_1d(one)]
    return float(np.mean(cells))
