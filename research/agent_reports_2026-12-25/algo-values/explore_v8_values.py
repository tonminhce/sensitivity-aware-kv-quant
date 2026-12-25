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
    return model.eval().requires_grad_(False), cfg


# --------------------------------------------------------------------------- attention
class S:
    bits: list | None = None  # (Key bits, Value bits) per layer; a list instead of a number gives the bits per KV head
    mk: dict = {}  # layer -> (M, M^-1), each [KV heads, d, d]
    mv: dict = {}
    stats: dict | None = None
    code = "max"  # see quant and kivi
    clip = False
    skip = 0  # first tokens kept unquantized; count 16 * skip / tokens bits per value


CLIPS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4)


def quant(x, bits):
    """One scale per vector. S.code selects the integer codes, S.clip the scale:

    max   codes -m..m with m = 2^(b-1) - 1 (the quantizer of the paper)
    mid   codes (i + 1/2) for i = -2^(b-1)..2^(b-1) - 1, so all 2^b levels are used
    clip  the scale with the smallest squared error among CLIPS times the max-abs scale
    """
    if bits == 16:
        return x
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


DIMS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)  # channels that one byte can cover
GAINS = (0.75, 0.87, 1.0, 1.15, 1.32, 1.6, 2.0, 2.8, 4.0)  # the large ones are for vectors with a few very large channels


@functools.lru_cache(None)
def book(n):
    """256 code words for a standard normal vector of n channels (seeded k-means, no model data) and their error per channel."""
    gen = torch.Generator().manual_seed(n)
    x, test = torch.randn(65536, n, generator=gen), torch.randn(16384, n, generator=gen)
    near = lambda x, c: torch.cat([(c.pow(2).sum(-1) - 2 * p @ c.T).argmin(-1) for p in x.split(8192)])  # noqa: E731
    c = x[:256].clone()
    for _ in range(30):
        i = near(x, c)
        count = torch.zeros(256).index_add_(0, i, torch.ones(len(x)))
        c = torch.where(count[:, None] > 0, torch.zeros_like(c).index_add_(0, i, x) / count.clamp(min=1)[:, None], c)
    return c, float((c[near(test, c)] - test).pow(2).mean())


@functools.lru_cache(None)
def layout(lam, n_bytes):
    """Channels per byte, for channels in order of decreasing weight lam: smallest expected error (dynamic program)."""
    total = np.concatenate([[0.0], np.cumsum(lam)])
    best = {0: (0.0, ())}
    for _ in range(n_bytes):
        step = {}
        for used, (cost, picks) in best.items():
            for n in DIMS:
                if used + n < len(total):
                    c = cost + (total[used + n] - total[used]) * book(n)[1]
                    if used + n not in step or c < step[used + n][0]:
                        step[used + n] = (c, (*picks, n))
        best = step
    return min((c + total[-1] - total[used], picks) for used, (c, picks) in best.items())[1]


def byte_codes(x, bits, triple):
    """bits * d / 8 bytes per vector plus one byte for its gain. Every byte covers 1 to 32 channels of the eigenbasis.

    The layout is the same for all KV heads of a layer. Channels left over at the end are not stored (decoded as 0).
    """
    m, inv, lam = triple
    y = x @ m.transpose(-1, -2)
    sizes = layout(tuple(lam.cpu().double().mean(0).tolist()), round(bits * x.shape[-1] / 8))
    root = lam.sqrt()[:, None]  # [heads, 1, d]
    g = y[..., : sum(sizes)].pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-9)
    g = torch.stack([torch.exp2(torch.round(torch.log2(g * c) * 8) / 8) for c in GAINS])  # eighths of an octave: one byte
    out, at = torch.zeros((len(GAINS), *y.shape), device=x.device), 0
    for n in sizes:
        part, c = slice(at, at + n), book(n)[0].to(x.device)
        w = root[..., part]
        cw = c * w  # [heads, 256, n]
        i = (cw.pow(2).sum(-1)[:, None] - 2 * (y[..., part] / g * w) @ cw.transpose(-1, -2)).argmin(-1)
        out[..., part] = c[i] * g
        at += n
    pick = ((out - y) * root).pow(2).sum(-1, keepdim=True).argmin(0, keepdim=True)
    return out.gather(0, pick.expand(1, *y.shape))[0] @ inv.transpose(-1, -2)


def coded(x, bits, pair, side):
    if isinstance(bits, (list, tuple)):
        return torch.cat([coded(x[:, h : h + 1], b, pair and tuple(m[h : h + 1] for m in pair), side) for h, b in enumerate(bits)], 1)
    if bits == 16:
        return x
    if S.code == "kivi":
        assert pair is None
        return kivi(x, bits, side)
    if pair is None:
        return quant(x, bits)
    if len(pair) == 3:
        return byte_codes(x, bits, pair)
    m, inv = pair
    return quant(x @ m.transpose(-1, -2), bits) @ inv.transpose(-1, -2)


def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **_):
    layer = module.layer_idx
    rep = query.shape[1] // key.shape[1]
    if S.stats is not None:
        q = query.reshape(key.shape[1], -1, key.shape[-1])
        row = S.stats.setdefault(layer, {"q": 0.0, "k": 0.0, "v": 0.0, "scale": 0.0, "n": 0})
        k, v = key[0], value[0]
        for name, x in (("q", q), ("k", k), ("v", v)):
            row[name] = row[name] + (x.transpose(-1, -2) @ x / x.shape[1]).cpu().double()
        row["scale"] += float(k.abs().amax(-1).mean())
        row["n"] += 1
    if S.bits is not None:
        kb, vb = S.bits[layer]
        k, v = coded(key, kb, S.mk.get(layer), 0), coded(value, vb, S.mv.get(layer), 1)
        if S.skip:
            k, v = (torch.cat([a[:, :, : S.skip], b[:, :, S.skip :]], 2) for a, b in ((key, k), (value, v)))
        key, value = k, v
    key, value = key.repeat_interleave(rep, 1), value.repeat_interleave(rep, 1)
    scores = query @ key.transpose(2, 3) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    probs = torch.softmax(scores, dim=-1)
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
  evq    Values: eigenbasis of Sv weighted by W_O^T W_O, byte codes (see byte_codes); Keys: as diag
  qfull  P = Sq in the eigenbasis of Sq^1/2 Sk Sq^1/2     (score metric, one scale)"""


def transform(kind, cov, weight, eps):
    """(M, M^-1) for stored vectors with second moment `cov` and error weight `weight`; see KINDS."""
    d = cov.shape[-1]
    cov, weight = shrink(cov, eps), shrink(weight, eps)
    vc, vw = cov.diagonal(dim1=-2, dim2=-1), weight.diagonal(dim1=-2, dim2=-1)
    if kind == "evq":  # unit variance per channel; lam is the weight of its error, in decreasing order
        root, inv = spd_power(weight, 0.5), spd_power(weight, -0.5)
        lam, u = torch.linalg.eigh(root @ cov @ root)
        lam, u = lam.flip(-1).clamp(min=1e-12), u.flip(-1)
        half = lam.sqrt()[..., None, :]
        return (root @ u / half).transpose(-1, -2), inv @ u * half, lam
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
        o = model.model.layers[layer].self_attn.o_proj.packed.rows(slice(None)).cpu().double()
        d = row["k"].shape[-1]
        o = o.reshape(o.shape[0], row["k"].shape[0], -1, d)  # [out, KV head, group, d]
        wo = torch.einsum("ohgc,ohge->hce", o, o)
        for store, kind, cov, weight in ((S.mk, kinds[0], row["k"], row["q"]), (S.mv, kinds[1], row["v"], wo)):
            if kind == "evq" and store is S.mk:
                kind = "diag"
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
    pair = lambda t: tuple(float(b) if "." in b else int(b) for b in t.split(","))  # noqa: E731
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
        S.code = next((c for c in ("mid", "kivi") if c in "".join(code)), "max")
        S.clip = "clip" in "".join(code)
        S.skip = next((int(t[4:]) for t in code if t.startswith("skip")), 0)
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
            store.update({i: (m * c, m_inv / c, *lam) for i, (m, m_inv, *lam) in store.items()})
        if args.export:
            export(args.export / f"{args.model}_{'_'.join(kinds)}.mkvc", cfg, cfg.num_hidden_layers, args.model == "smollm3-3b")
        rows = nll(model, ids["validation"][: args.articles], args.device)
        result["arms"][arm] = rows
        print(f"{arm:40} {mean_bits:5.2f} bits  ppl {math.exp(np.mean(rows)):12.3f}   ({time.time() - t0:.0f}s)", flush=True)
        if args.out:
            args.out.write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
