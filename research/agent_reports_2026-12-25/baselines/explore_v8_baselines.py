#!/usr/bin/env python3
"""EXPLORATORY: does a static linear transform before the 4-bit quantizer remove the need for 8-bit Keys?

Not a confirmatory result. Reads only `dev_splits_v1.json`: the transforms are fitted on the
`calibration` and `tune` articles and scored on `validation`. The sealed test file is never opened.

For a Key k and Query q of one KV head, store Q(M k) and score with (M^-T q) . Q(M k). M is fixed
after calibration, so the cache keeps its size and the integer kernels stay as they are; only the
new Key and the Query are multiplied by a d x d matrix. With a per-token max-abs scale and a flat
crest factor, the expected squared score error is proportional to tr(P Sk) tr(P^-1 Sq), P = M^T M.
It is smallest for P = Sk^-1 # Sq (matrix geometric mean). Values use W_O^T W_O in place of Sq.
This optimum is not new: WUSH-KV (arXiv 2609.38121) uses the same P, written with a Cholesky factor.
The question here is what is left for mixed precision once the quantizer is conditioned.

    python research/explore_kv_transforms.py --model qwen3-1.7b --articles 8
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "benchmarks" / "j7_revision" / "dev_splits_v1.json"
MODELS = {
    "qwen3-1.7b": ("models/Qwen3-1.7B", "models/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q4_0.gguf"),
    "qwen3-4b": ("models/Qwen3-4B-Instruct-2507", "models/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_0.gguf"),
    "phi4-mini": ("models/Phi-4-mini-instruct", "models/Phi-4-mini-instruct-GGUF/microsoft_Phi-4-mini-instruct-Q4_0.gguf"),
    "smollm3-3b": ("models/SmolLM3-3B", "models/SmolLM3-3B-GGUF/HuggingFaceTB_SmolLM3-3B-Q4_0.gguf"),
}


# --------------------------------------------------------------------------- GGUF weights
def read_gguf(path: Path):
    """Yields (name, float32 array) with the weights of the Rust evaluator."""
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    pos = 0

    def take(fmt):
        nonlocal pos
        out = struct.unpack_from("<" + fmt, buf, pos)
        pos += struct.calcsize("<" + fmt)
        return out[0]

    def string():
        nonlocal pos
        n = take("Q")
        pos += n
        return bytes(buf[pos - n : pos]).decode("utf-8", "replace")

    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def value(kind):
        nonlocal pos
        if kind == 8:
            return string()
        if kind == 9:
            sub, n = take("I"), take("Q")
            if sub == 8:
                for _ in range(n):
                    string()
            else:
                pos += n * struct.calcsize("<" + scalar[sub])
            return None
        return take(scalar[kind])

    assert take("I") == 0x46554747 and take("I") == 3
    n_tensors, n_meta = take("Q"), take("Q")
    meta = {}
    for _ in range(n_meta):
        key = string()
        meta[key] = value(take("I"))
    infos = []
    for _ in range(n_tensors):
        name = string()
        dims = [take("Q") for _ in range(take("I"))]
        infos.append((name, dims[::-1], take("I"), take("Q")))
    align = meta.get("general.alignment") or 32
    base = (pos + align - 1) // align * align
    for name, shape, kind, offset in infos:
        n = math.prod(shape)
        size = {0: 4 * n, 1: 2 * n, 2: n // 32 * 18, 3: n // 32 * 20, 8: n // 32 * 34, 14: n // 256 * 210}[kind]
        raw = np.asarray(buf[base + offset : base + offset + size])
        if kind in (0, 1):
            x = raw.view(np.float32 if kind == 0 else np.float16).astype(np.float32).reshape(shape)
            yield name, torch.from_numpy(x)
            continue
        off = None
        if kind in (2, 3):  # Q4_0, Q4_1
            b = raw.reshape(-1, 18 if kind == 2 else 20)
            h = 2 * (kind - 1)
            q = np.concatenate([b[:, h:] & 15, b[:, h:] >> 4], 1).astype(np.int8) - (8 if kind == 2 else 0)
            head = b[:, :h].copy().view(np.float16).astype(np.float32)
            d, off = head[:, :1], head[:, 1:] if kind == 3 else None
        elif kind == 8:  # Q8_0
            b = raw.reshape(-1, 34)
            q, d = b[:, 2:].view(np.int8), b[:, :2].copy().view(np.float16).astype(np.float32)
        else:  # Q6_K
            b = raw.reshape(-1, 210)
            lo, hi = b[:, :128].reshape(-1, 2, 2, 32), b[:, 128:192].reshape(-1, 2, 1, 32)
            low = np.concatenate([lo & 15, lo >> 4], 2)  # 4 groups of 32
            high = np.concatenate([(hi >> s) & 3 for s in (0, 2, 4, 6)], 2)
            q = (low | high << 4).astype(np.int8) - 32
            d = b[:, 192:208].view(np.int8).astype(np.float32) * b[:, 208:].copy().view(np.float16).astype(np.float32)
        rows = shape[0]
        yield name, Packed(*(None if t is None else torch.from_numpy(np.array(t)).reshape(rows, -1) for t in (q, d, off)))


class Packed:
    """Weights as int8 codes with a scale per block; decoded to FP32 a few rows at a time."""

    def __init__(self, q, d, off):
        self.q, self.d, self.off = q, d, off

    def to(self, device):
        return Packed(*(None if t is None else t.to(device) for t in (self.q, self.d, self.off)))

    def rows(self, at):
        q, d = self.q[at].float(), self.d[at]
        x = q.unflatten(-1, (d.shape[-1], -1)) * d[..., None]
        return (x if self.off is None else x + self.off[at][..., None]).flatten(-2)

    def linear(self, x):
        n = self.q.shape[0]
        return torch.cat([x @ self.rows(slice(i, i + 16384)).T for i in range(0, n, 16384)], -1)


NAMES = {
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm", "attn_qkv": "self_attn.qkv_proj",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
    "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
}  # fmt: skip


def load(model_key: str, device: str):
    from transformers import AttentionInterface, AutoConfig, AutoModelForCausalLM
    from transformers.masking_utils import AttentionMaskInterface, eager_mask

    AttentionInterface.register("kvx", attention)
    AttentionMaskInterface.register("kvx", eager_mask)
    hf, gguf = (ROOT / p for p in MODELS[model_key])
    cfg = AutoConfig.from_pretrained(hf, local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="kvx")
    phi, llama_order = model_key == "phi4-mini", model_key == "smollm3-3b"
    small, packed = {}, {}
    for name, x in read_gguf(gguf):
        part = name.split(".")
        if name == "token_embd.weight":
            new = "model.embed_tokens"
        elif name == "output_norm.weight":
            new = "model.norm"
        elif name == "output.weight":
            new = "lm_head"
        elif part[0] == "blk" and part[2] in NAMES:
            sub = {"ffn_up": "mlp.gate_up_proj"}.get(part[2], NAMES[part[2]]) if phi else NAMES[part[2]]
            new = f"model.layers.{part[1]}.{sub}"
        else:
            continue
        if isinstance(x, Packed):
            if llama_order and len(part) > 2 and part[2] in ("attn_q", "attn_k"):  # undo the rotary reordering of llama.cpp
                h = cfg.num_attention_heads if part[2] == "attn_q" else cfg.num_key_value_heads
                n = x.q.shape[0]
                order = torch.arange(n).reshape(h, n // h // 2, 2).transpose(1, 2).flatten()
                x = Packed(*(None if t is None else t[order] for t in (x.q, x.d, x.off)))
            packed[new] = x.to(device)
        else:
            small[f"{new}.weight"] = x.to(device)
    packed.setdefault("lm_head", packed["model.embed_tokens"])
    model.load_state_dict(small, strict=False, assign=True)
    for name, mod in model.named_modules():
        if name in packed:
            w = packed.pop(name)
            assert tuple(mod.weight.shape) == tuple(w.q.shape), name
            assert getattr(mod, "bias", None) is None, name
            mod.packed = w
            mod.forward = w.rows if name.endswith("embed_tokens") else w.linear
        else:
            for pname, par in mod.named_parameters(recurse=False):
                assert par.device.type != "meta", f"{name}.{pname}"
    assert not packed, list(packed)
    model.model.rotary_emb = type(model.model.rotary_emb)(cfg).to(device)
    watch(model)
    return model.eval().requires_grad_(False), cfg


# --------------------------------------------------------------------------- attention
class S:
    bits: list | None = None  # (Key bits, Value bits) per layer; a list instead of a number gives the bits per KV head
    mk: dict = {}  # layer -> (M, M^-1), each [KV heads, d, d]
    mv: dict = {}
    stats: dict | None = None
    code = "max"  # see quant, kivi and CODECS
    clip = False
    rope = None  # the rotary module of the model
    sinks = None  # rotatekv: tokens kept unquantized in the current layer
    order: dict = {}  # rotatekv: layer -> channel order over all KV heads
    group, window = 32, 128  # kivistream: G and R of the paper (section 4.1)


CLIPS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4)


def quant(x, bits):
    """One scale per vector. S.code selects the integer codes, S.clip the scale:

    max   codes -m..m with m = 2^(b-1) - 1 (the quantizer of the paper)
    mid   codes (i + 1/2) for i = -2^(b-1)..2^(b-1) - 1, so all 2^b levels are used
    clip  the scale with the smallest squared error among CLIPS times the max-abs scale
    """
    if bits == 16:
        return x
    if S.code == "quarot":  # arXiv 2404.00456, section 5: asymmetric, group 128, clipping ratio 0.95; use with `rot,rot`
        return asym(x, bits, 0.95)
    n = 2 ** (bits - 1)
    top = x.abs().amax(-1, keepdim=True)
    top = torch.where(top == 0, torch.ones_like(top), top)

    def code(c):
        if S.code == "mid":
            s = top * c / n
            return (torch.clamp(torch.floor(x / s), -n, n - 1) + 0.5) * s
        s = top * c / (n - 1)
        return torch.clamp(torch.round(x / s), 1 - n, n - 1) * s

    if not S.clip:
        return code(1.0)
    best, err = None, None
    for c in CLIPS:
        y = code(c)
        e = (y - x).pow(2).sum(-1, keepdim=True)
        best, err = (y, e) if best is None else (torch.where(e < err, y, best), torch.minimum(e, err))
    return best


def kivi(x, bits, side):
    """Asymmetric codes as in KIVI (arXiv 2402.02750): Keys per channel over 64 tokens, Values per token.

    Stricter than KIVI: there the newest, incomplete group stays unquantized; here every token is quantized.
    """
    parts = x.split(64, 2) if side == 0 else (x,)
    dim, out = (2 if side == 0 else -1), []
    for part in parts:
        lo, hi = part.amin(dim, keepdim=True), part.amax(dim, keepdim=True)
        s = (hi - lo) / (2**bits - 1)
        s = torch.where(s == 0, torch.ones_like(s), s)
        out.append(torch.round((part - lo) / s) * s + lo)
    return torch.cat(out, 2)


# --------------------------------------------------------------------------- published quantizers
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


def kivi_groups(x, bits, side):
    """KIVI (arXiv 2402.02750, quant/new_pack.py): Keys per channel over G tokens, Values per token over G channels.
    `attention` reads the newest tokens unquantized, as the streaming cache does."""
    if side:
        return asym(x.unflatten(-1, (-1, S.group)), bits).flatten(-2)
    return torch.cat([asym(p.transpose(2, 3), bits).transpose(2, 3) for p in x.split(S.group, 2)], 2)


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
    """Rotation, centroids, cell edges and QJL matrix; made in FP64 on the CPU, FP32 on the device."""
    rng = torch.Generator().manual_seed(0)
    rot = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64, generator=rng))[0]
    c = torch.from_numpy(lloyd_max(d, bits).copy())
    return tuple(t.float().to(device) for t in (rot, c, (c[1:] + c[:-1]) / 2, torch.randn(d, d, dtype=torch.float64, generator=rng)))


def turbo(x, bits, prod=False):
    """TurboQuant (arXiv 2504.19874) with one FP16 norm per vector. Algorithm 1 (MSE), or with `prod` algorithm 2:
    b - 1 bits, then the signs of a random projection of the residual and a second FP16 norm."""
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


HOT = 32  # TurboQuant, section 4.3: 32 of 128 channels get one more bit


def turbo_split(x, bits, pair):
    """The KV setting of TurboQuant's Table 1: two instances, `bits` + 1 on the HOT channels and `bits` on the others.
    The paper does not say how it picks the channels; here: largest second moment on the calibration articles (kind `hot`)."""
    order, back = (p[None, :, None].long().expand(x.shape) for p in pair)
    x = x.gather(-1, order)
    return torch.cat([turbo(x[..., :HOT], bits + 1), turbo(x[..., HOT:], bits)], -1).gather(-1, back)


CODECS = {
    "kivistream": kivi_groups,
    "turboprod": lambda x, bits, side: turbo(x, bits, True),
    "turbo": lambda x, bits, side: turbo(x, bits),
}
CODES = ("kivistream", "turbosplit", "turboprod", "turbo", "quarot", "rotatekv", "mid", "kivi")  # longer names first


def rope(k, module, inverse=False):
    """Applies or removes the rotary embedding of positions 0, 1, ... (also partial or scaled ones)."""
    if not getattr(module, "use_rope", True):
        return k
    cos, sin = (t[:, None] for t in S.rope(k, torch.arange(k.shape[2], device=k.device)[None]))
    n = cos.shape[-1]
    a, rest = k[..., :n], k[..., n:]
    turned = torch.cat([-a[..., n // 2 :], a[..., : n // 2]], -1) * sin
    return torch.cat([(a * cos - turned) / (cos**2 + sin**2) if inverse else a * cos + turned, rest], -1)


@functools.lru_cache(maxsize=None)
def walsh(d, device):
    h = hadamard(d)
    return (h * h[0].sign()).float().to(device)  # symmetric, so it is its own inverse


def head_groups(k):
    """Rotates 4 KV heads together: [1, heads, T, d] -> [1, T, heads * d] (RotateKV, section 4.2)."""
    _, h, n, d = k.shape
    assert h % 4 == 0
    return (k.transpose(1, 2).reshape(1, n, -1, 4 * d) @ walsh(4 * d, k.device)).flatten(-2)


SINKS = 20  # RotateKV code: entries of the layer input with the largest magnitude; their tokens stay unquantized


def rotatekv(module, k, v, kb, vb):
    """RotateKV (arXiv 2501.16383 and its code): Keys before the rotary embedding, 4 heads rotated together, channels
    sorted by their calibration mean, min-max codes per token and 128 channels. The range is cut to 0.8 at 2 bits."""
    assert isinstance(kb, int) and isinstance(vb, int)
    _, h, n, d = k.shape
    kept = torch.zeros(n, dtype=torch.bool, device=k.device)
    kept[S.sinks] = True
    clip = lambda b: 0.8 if b == 2 else 1.0  # noqa: E731
    if kb < 16:
        order = S.order[module.layer_idx]
        flat = head_groups(rope(k, module, inverse=True))[..., order]
        flat = asym(flat.unflatten(-1, (h, d)), kb, clip(kb)).flatten(-2)[..., order.argsort()]
        back = head_groups(flat.unflatten(-1, (h, d)).transpose(1, 2)).unflatten(-1, (h, d)).transpose(1, 2)
        k = torch.where(kept[:, None], k, rope(back, module))
    if vb < 16:
        w = walsh(d, v.device)
        v = torch.where(kept[:, None], v, asym(v @ w, vb, clip(vb)) @ w)
    return k, v


def watch(model):
    """What RotateKV needs besides Keys and Values: the rotary module and the tokens with massive activations."""
    S.rope = model.model.rotary_emb

    def note(_, args):
        if S.code == "rotatekv":
            x = args[0][0]
            S.sinks = x.abs().flatten().topk(min(SINKS, x.shape[0])).indices // x.shape[-1]

    for layer in model.model.layers:
        layer.register_forward_pre_hook(note)


def stored_bits(n, d):
    """Mean bits per cached value after `n` tokens, with scales, zero-points and tokens kept in FP16.
    For kivistream: mean over the caches of 1, ..., n tokens, which are the ones that the loss sees."""
    t = np.arange(n)
    share = {  # quantized share of the tokens, for Keys and Values
        "kivistream": [np.sum(q) / np.sum(t + 1) for q in (t // S.window * S.window, np.maximum(t - S.window, 0))],
        "rotatekv": [1 - min(SINKS, n) / n] * 2,
    }.get(S.code, [1.0, 1.0])
    extra = {
        "kivi": (32 / 64, 32 / d),
        "kivistream": (32 / S.group, 32 / S.group),
        "turbo": (16 / d, 16 / d),
        "turboprod": (32 / d, 32 / d),
        "turbosplit": (HOT / d + 32 / d,) * 2,  # HOT channels with one more bit, two norms
        "quarot": (24 / d, 24 / d),  # FP16 scale, INT8 zero-point
        "rotatekv": (24 / d, 24 / d),
    }.get(S.code, (32 / d, 32 / d))  # one FP32 scale, as in the Rust engine
    cells = [16.0 if b == 16 else q * (b + e) + (1 - q) * 16 for pair in S.bits for b_side, q, e in zip(pair, share, extra) for b in np.atleast_1d(b_side)]
    return float(np.mean(cells))


def coded(x, bits, pair, side):
    if isinstance(bits, (list, tuple)):
        return torch.cat([coded(x[:, h : h + 1], b, pair and tuple(m[h : h + 1] for m in pair), side) for h, b in enumerate(bits)], 1)
    if bits == 16:
        return x
    if S.code == "kivi":
        assert pair is None
        return kivi(x, bits, side)
    if S.code in CODECS:
        assert pair is None
        return CODECS[S.code](x, bits, side)
    if S.code == "turbosplit":
        return turbo_split(x, bits, pair)
    if pair is None:
        return quant(x, bits)
    m, inv = pair
    return quant(x @ m.transpose(-1, -2), bits) @ inv.transpose(-1, -2)


def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **_):
    layer = module.layer_idx
    rep = query.shape[1] // key.shape[1]
    if S.stats is not None:
        q = query.reshape(key.shape[1], -1, key.shape[-1])
        row = S.stats.setdefault(layer, {"q": 0.0, "k": 0.0, "v": 0.0, "mean": 0.0, "scale": 0.0, "n": 0})
        k, v = key[0], value[0]
        for name, x in (("q", q), ("k", k), ("v", v)):
            row[name] = row[name] + (x.transpose(-1, -2) @ x / x.shape[1]).cpu().double()
        row["mean"] = row["mean"] + rope(key, module, inverse=True).mean(2, keepdim=True).cpu()
        row["scale"] += float(k.abs().amax(-1).mean())
        row["n"] += 1
    if S.bits is not None:
        kb, vb = S.bits[layer]
        if S.code == "rotatekv":
            key, value = rotatekv(module, key, value, kb, vb)
        else:
            exact = key, value
            key, value = coded(key, kb, S.mk.get(layer), 0), coded(value, vb, S.mv.get(layer), 1)
    key, value = key.repeat_interleave(rep, 1), value.repeat_interleave(rep, 1)
    scores = query @ key.transpose(2, 3) * scaling
    stream = S.bits is not None and S.code == "kivistream"
    if stream:  # the token at t reads Keys from t // R * R on, and the Values of the last R tokens and itself, unquantized
        t = torch.arange(key.shape[2], device=key.device)
        exact = [x.repeat_interleave(rep, 1) for x in exact]
        scores = torch.where(t < (t // S.window * S.window)[:, None], scores, query @ exact[0].transpose(2, 3) * scaling)
    if attention_mask is not None:
        scores = scores + attention_mask
    probs = torch.softmax(scores, dim=-1)
    if stream:
        old = t < (t - S.window)[:, None]
        return ((probs * old) @ value + (probs * ~old) @ exact[1]).transpose(1, 2).contiguous(), probs
    return (probs @ value).transpose(1, 2).contiguous(), probs


# --------------------------------------------------------------------------- transforms
def spd_power(a, p):
    w, u = torch.linalg.eigh(a)
    return (u * w.clamp(min=w.amax(-1, keepdim=True) * 1e-12).pow(p)[..., None, :]) @ u.transpose(-1, -2)


def shrink(a, eps):
    d = a.shape[-1]
    return a + eps * a.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * torch.eye(d, dtype=a.dtype)


def hadamard(d, seed=0):
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < d:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    if h.shape[0] != d:  # not a power of two: random orthogonal matrix
        return torch.linalg.qr(torch.randn(d, d, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)))[0]
    sign = torch.randint(0, 2, (d,), generator=torch.Generator().manual_seed(seed)).double() * 2 - 1
    return h * sign / math.sqrt(d)


KINDS = """  none   per-token scale only (the quantizer of the paper)
  rot    P = I, randomized Hadamard                       (data-free)
  kdiag  P = diag(1 / Sk), Hadamard                       (Key statistics only)
  diag   P = diag(sqrt(Sq / Sk)), Hadamard                (Query and Key statistics)
  diagn  as diag without the Hadamard step
  full   P = Sk^-1 # Sq, Hadamard; this is WUSH-KV (arXiv 2609.38121), T^T T = L (L^T Sk L)^-1/2 L^T
  qfull  P = Sq in the eigenbasis of Sq^1/2 Sk Sq^1/2     (score metric, one scale)
  hot    no map; channels sorted by second moment, only for the code `turbosplit`

published quantizers, as codes:
  turbo       TurboQuant, algorithm 1        none,none     turboprod  algorithm 2          none,none
  turbosplit  TurboQuant, its KV setting     hot,hot       kivistream KIVI, G 32, R 128    none,none
  quarot      QuaRot, KV part                rot,rot       rotatekv   RotateKV             none,none"""


def transform(kind, cov, weight, eps):
    """(M, M^-1) for stored vectors with second moment `cov` and error weight `weight`; see KINDS."""
    d = cov.shape[-1]
    if kind == "hot":
        order = cov.diagonal(dim1=-2, dim2=-1).argsort(-1, descending=True)
        return order, order.argsort(-1)
    cov, weight = shrink(cov, eps), shrink(weight, eps)
    vc, vw = cov.diagonal(dim1=-2, dim2=-1), weight.diagonal(dim1=-2, dim2=-1)
    u = hadamard(d)
    if kind == "rot":
        half = torch.eye(d, dtype=torch.float64).expand_as(cov)
    elif kind == "kdiag":
        half = torch.diag_embed(vc.pow(-0.5))
    elif kind in ("diag", "diagn"):
        half = torch.diag_embed((vw / vc).pow(0.25))
        u = torch.eye(d, dtype=torch.float64) if kind == "diagn" else u
    elif kind == "full":
        root, inv = spd_power(cov, 0.5), spd_power(cov, -0.5)
        half = spd_power(inv @ spd_power(root @ weight @ root, 0.5) @ inv, 0.5)
    elif kind == "qfull":
        half = spd_power(weight, 0.5)
        u = torch.linalg.eigh(half @ cov @ half)[1].transpose(-1, -2)
    else:
        raise ValueError(kind)
    m = u @ half
    return m, torch.linalg.inv(m)


def fit(model, cfg, stats, kinds, eps, device):
    S.mk, S.mv = {}, {}
    for layer, row in stats.items():
        if S.code == "rotatekv":
            S.order[layer] = head_groups(row["mean"]).flatten().argsort().to(device)
        o = model.model.layers[layer].self_attn.o_proj.packed.rows(slice(None)).cpu().double()
        d = row["k"].shape[-1]
        o = o.reshape(o.shape[0], row["k"].shape[0], -1, d)  # [out, KV head, group, d]
        wo = torch.einsum("ohgc,ohge->hce", o, o)
        for store, kind, cov, weight in ((S.mk, kinds[0], row["k"], row["q"]), (S.mv, kinds[1], row["v"], wo)):
            if kind != "none":
                store[layer] = tuple(x.float().to(device) for x in transform(kind, cov / row["n"], weight, eps))


def export(path, cfg, n_layers, rotary_pairs):
    """Writes the current maps for `KvConditioner::load`; layers without a map get the identity.

    With `rotary_pairs` the GGUF file stores Key and Query dimensions as (0, d/2, 1, d/2 + 1, ...)
    of the order used here, so the columns of the Key maps are reordered for the engine.
    """
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    order = torch.arange(d).reshape(2, d // 2).T.flatten() if rotary_pairs else torch.arange(d)
    eye = torch.eye(d).expand(cfg.num_key_value_heads, d, d)
    if path.stem.split("_")[1:] in (["rot", "rot"], ["diag", "diag"], ["kdiag", "kdiag"]) and d & (d - 1) == 0:
        # M = H D with H orthonormal and a first row of 1 / sqrt(d), so D = sqrt(d) * M[0]
        with open(path, "wb") as f:
            f.write(b"MKVCONDH" + struct.pack("<3I", n_layers, cfg.num_key_value_heads, d))
            for i in range(n_layers):
                for m in (S.mk[i][0][..., order.to(S.mk[i][0].device)], S.mv[i][0]):
                    f.write((m[:, 0] * math.sqrt(d)).float().cpu().contiguous().numpy().astype("<f4").tobytes())
        return
    with open(path, "wb") as f:
        f.write(b"MKVCOND1" + struct.pack("<3I", n_layers, cfg.num_key_value_heads, d))
        for i in range(n_layers):
            m, m_inv = S.mk.get(i, (eye, eye))
            w, w_inv = S.mv.get(i, (eye, eye))
            at = order.to(m.device)
            for x in (m[..., at], m_inv.transpose(-1, -2)[..., at], w, w_inv):
                f.write(x.float().cpu().contiguous().numpy().astype("<f4").tobytes())


# --------------------------------------------------------------------------- schedules
def schedule(spec, stats, n_layers):
    """`4,4` for all layers, or `8,4*scale*14+4,4`: 14 layers chosen by `scale` get 8,4, the others 4,4."""
    pair = lambda t: tuple(int(b) for b in t.split(","))  # noqa: E731
    if "*" not in spec:
        return [pair(spec)] * n_layers
    hi, rank, rest = spec.split("*")
    n, lo = rest.split("+")
    if rank == "scale":  # P1: largest mean Key scale first
        order = sorted(range(n_layers), key=lambda i: -stats[i]["scale"])
    elif rank == "first":
        order = list(range(n_layers))
    else:  # r0, r1, ...: random
        order = np.random.default_rng(int(rank[1:])).permutation(n_layers).tolist()
    chosen = set(order[: int(n)])
    return [pair(hi) if i in chosen else pair(lo) for i in range(n_layers)]


def measure(model, docs, n_layers, device, bits=(2, 3, 4, 8), heads=0):
    """KL(unquantized || quantized) with a single tensor quantized: D[layer][0 = Key, 1 = Value][b].

    Layers before the quantized one do not change, so each run starts from their stored output.
    With `heads`, one KV head at a time is quantized: D[layer][side][b][head].
    """
    saved, S.bits = S.bits, None
    keep, layers = torch.arange(16, len(docs[0]), 4, device=device), model.model.layers

    def logp(**inputs):
        out = model(**inputs, use_cache=False, logits_to_keep=keep)
        return torch.log_softmax(out.logits[0].float(), -1), out.hidden_states

    ref = [logp(input_ids=torch.tensor([ids], device=device), output_hidden_states=True) for ids in docs]
    table = [[{}, {}] for _ in range(n_layers)]
    for i in range(n_layers):
        model.model.layers = layers[i:]
        assert torch.equal(logp(inputs_embeds=ref[0][1][i])[0], ref[0][0]), "resumed run differs"
        for side in (0, 1):
            for b in bits:
                found = []
                for pick in [[b if h == g else 16 for h in range(heads)] for g in range(heads)] or [b]:
                    S.bits = [(16, 16)] * n_layers
                    S.bits[i] = (pick, 16) if side == 0 else (16, pick)
                    kl = sum(float((r.exp() * (r - logp(inputs_embeds=hidden[i])[0])).sum(-1).mean()) for r, hidden in ref)
                    found.append(kl / len(ref))
                table[i][side][b] = found if heads else found[0]
        S.bits = None
    model.model.layers, S.bits = layers, saved
    return table


def allocate(table, mean_bits):
    """Bits per tensor that minimize the summed KL at the given mean (exact dynamic program)."""
    cells = [cell for row in table for cell in row]
    budget = round(mean_bits * len(cells))
    best = {0: (0.0, ())}
    for cell in cells:
        step = {}
        for used, (cost, picks) in best.items():
            for b, d in cell.items():
                key = used + b
                if key <= budget and (key not in step or cost + d < step[key][0]):
                    step[key] = (cost + d, (*picks, b))
        best = step
    picks = best[max(best)][1]
    return [tuple(picks[2 * i : 2 * i + 2]) for i in range(len(table))]


def allocate_heads(table, by_head, mean_bits):
    """As `allocate`, for every KV head. KL is measured per head at 3 bits; its ratio to other bits is the one of the layer."""
    cells = [
        {b: max(kl, 0.0) * d / row[side][3] for b, d in row[side].items()}
        for row, heads in zip(table, by_head) for side in (0, 1) for kl in heads[side][3]
    ]  # fmt: skip
    n = len(by_head[0][0][3])
    flat = [b for pair in allocate([cells[i : i + 2] for i in range(0, len(cells), 2)], mean_bits) for b in pair]
    return [(flat[2 * n * i : 2 * n * i + n], flat[2 * n * i + n : 2 * n * (i + 1)]) for i in range(len(table))]


def number_keys(x):
    """Undoes the string keys that JSON gives to the tables of `measure`."""
    if isinstance(x, dict):
        return {int(k): v for k, v in x.items()}
    return [number_keys(v) for v in x]


# --------------------------------------------------------------------------- evaluation
@torch.no_grad()
def nll(model, docs, device):
    out = []
    for ids in docs:
        x = torch.tensor([ids], device=device)
        logits = model(input_ids=x, use_cache=False).logits[0, :-1].float()
        out.append(float(F.cross_entropy(logits, x[0, 1:])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODELS, default="qwen3-1.7b")
    ap.add_argument("--articles", type=int, default=8)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--eps", type=float, default=1e-2)
    ap.add_argument("--arms", nargs="+", default=["16,16:none,none", "8,4:none,none", "4,4:none,none", "4,4:rot,rot", "4,4:diag,diag", "4,4:full,full", "4,4:full,none", "4,4:none,full", "3,3:full,full"], help="Kbits,Vbits:Kkind,Vkind")
    ap.epilog = "transforms:\n" + KINDS
    ap.add_argument("--measure", type=int, default=3, help="tune articles for the measured sensitivities (arms dpX)")
    ap.add_argument("--tables", type=Path, help="earlier result file whose measured sensitivities are reused")
    ap.add_argument("--export", type=Path, help="folder for the maps of every arm")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    dev = json.loads(DEV.read_text(encoding="utf-8"))
    ids = {s: [a["by_model"][args.model]["token_ids"] for a in dev[s]] for s in ("calibration", "tune", "validation")}
    t0 = time.time()
    model, cfg = load(args.model, args.device)
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    S.stats = {}
    nll(model, ids["calibration"] + ids["tune"], args.device)
    stats, S.stats = S.stats, None
    result = {"status": "exploratory", "model": args.model, "eps": args.eps, "articles": args.articles, "arms": {}}
    if args.tables:
        result["measured"] = {k: number_keys(v) for k, v in json.loads(args.tables.read_text())["measured"].items()}
    for arm in args.arms:
        t0 = time.time()
        spec, kinds, *code = arm.split(":")
        kinds = kinds.split(",")
        S.code = next((c for c in CODES if c in "".join(code)), "max")
        size = {t[0]: int(t[1:]) for t in code if t[1:].isdigit()}  # kivistream:g128:r32
        S.group, S.window = size.get("g", 32), size.get("r", 128)
        S.clip = "clip" in "".join(code)
        fit(model, cfg, stats, kinds, args.eps, args.device)
        if spec[:2] in ("dp", "hp"):  # dp3: measured sensitivities on tune articles, mean of 3 bits; hp3: per KV head
            measured, case = result.setdefault("measured", {}), ":".join([",".join(kinds), *(t for t in code if not t.startswith("x"))])
            if case not in measured:
                measured[case] = torch.no_grad()(measure)(model, ids["tune"][: args.measure], cfg.num_hidden_layers, args.device)
            if spec[0] == "h":
                by_head = result.setdefault("measured_heads", {})
                if case not in by_head:
                    by_head[case] = torch.no_grad()(measure)(model, ids["tune"][: args.measure], cfg.num_hidden_layers, args.device, (3,), cfg.num_key_value_heads)
                S.bits = allocate_heads(measured[case], by_head[case], float(spec[2:]))
            else:
                S.bits = allocate(measured[case], float(spec[2:]))
            result.setdefault("allocations", {})[arm] = S.bits
        else:
            S.bits = schedule(spec, stats, cfg.num_hidden_layers)
        mean_bits = float(np.mean(S.bits))
        # x1.1: scale the maps by a constant. Neutral in exact arithmetic, so it samples rounding noise.
        c = next((float(t[1:]) for t in code if t.startswith("x")), 1.0)
        for store in (S.mk, S.mv):
            store.update({i: (m * c, m_inv / c) for i, (m, m_inv) in store.items()})
        if args.export:
            export(args.export / f"{args.model}_{'_'.join(kinds)}.mkvc", cfg, cfg.num_hidden_layers, args.model == "smollm3-3b")
        d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        stored = result.setdefault("stored_bits", {})[arm] = [stored_bits(n, d) for n in (len(ids["validation"][0]), 32768)]
        rows = nll(model, ids["validation"][: args.articles], args.device)
        result["arms"][arm] = rows
        print(f"{arm:40} {mean_bits:5.2f} bits ({stored[0]:5.2f} stored, {stored[1]:5.2f} at 32K)  ppl {math.exp(np.mean(rows)):12.3f}   ({time.time() - t0:.0f}s)", flush=True)
        if args.out:
            args.out.write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
