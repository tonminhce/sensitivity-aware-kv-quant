#!/usr/bin/env python3
"""EXPLORATORY: does removing what is predictable from a Key pay on top of the conditioned quantizer?

Development articles only; the sealed test file is never opened. Uses explore_allocation.py for scoring (KL from the
unquantized cache, NLL next to it) and changes nothing in it.

    python research/explore_redundancy.py check
    python research/explore_redundancy.py run --model qwen3-1.7b --out DIR --articles 12

Stored: Q(M (k_j - R_j c)), c = mean Key of the KV head before the rotary embedding R_j (positions >= 1), M fitted on the
residual. The part R_j c is added back when the Key is read. It is a constant of the model, so nothing is stored per token.
Shaped rounding as in the folder algo-correction. Removing the mean is NOT new: CarrierKV (arXiv 2611.26857, per prompt, Hadamard), FlagRot (2611.03992, mean after RoPE), KVTC (2511.01815).
`+1`: the first token is stored at 8 bits by the plain map. Extra bytes: (8 - b) / T bits per value, 0.01 at b = 3, T = 512.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import explore_allocation as al

ex = al.ex
QUANTIZERS = {  # name: (map kind, remove the Key mean, bits of the first token or 0, shaped rounding of the Keys)
    "diag": ("diag", False, 0, False), "diag+1": ("diag", False, 8, False), "mean+1": ("diag", True, 8, False),
    "shape+1": ("diag", False, 8, True), "mean+shape+1": ("diag", True, 8, True), "meanfull+1": ("full", True, 8, False),
}  # fmt: skip
MOVES = 24  # upper limit of code changes per Key; about 9 to 12 are used
SPLITS = ("2,2", "3,2", "2,3", "3,3", "4,3", "3,4", "4,4")


class R:
    rope = None  # length -> (cos, sin), each [T, rotary dims]
    mean: dict = {}  # layer -> c, [KV heads, 1, d]
    plain: dict = {}  # layer -> map of the first token's Key
    on, first, shape = False, 0, False
    query: dict = {}  # layer -> second moment of the Query, [KV heads, d, d]
    sums: dict | None = None


def rotate(x, cos, sin, inverse=False):
    """Rotary embedding in the order (i, i + r/2); dimensions beyond r stay as they are. The inverse also undoes a gain."""
    r = cos.shape[-1]
    if inverse:
        gain = cos.square() + sin.square()
        cos, sin = cos / gain, -sin / gain
    y, rest = x[..., :r], x[..., r:]
    half = torch.cat([-y[..., r // 2 :], y[..., : r // 2]], -1)
    return torch.cat([y * cos + half * sin, rest], -1)


def turn(module, x, inverse=False):
    if not getattr(module, "use_rope", True):  # SmolLM3 has layers without a rotary embedding
        return x
    return rotate(x, *R.rope(x.shape[-2], x.device), inverse)


def shaped(x, bits, pair, weight):
    """`mid+clip` codes, then the one-step code changes that lower e' W e most, e the error of the mapped Key, W the mapped
    second moment of the Query. Same codes, scales and bytes. x: [1, KV heads, T, d]."""
    m, inv = pair
    w = inv.transpose(-1, -2) @ weight @ inv
    x = (x @ m.transpose(-1, -2))[0]
    n = 2 ** (bits - 1)
    top = x.abs().amax(-1, keepdim=True)
    top = torch.where(top == 0, torch.ones_like(top), top)
    y = err = s = None
    for c in ex.CLIPS:
        t = top * c / n
        z = (torch.clamp(torch.floor(x / t), -n, n - 1) + 0.5) * t
        e = (z - x).square().sum(-1, keepdim=True)
        y, err, s = (z, e, t) if y is None else tuple(torch.where(e < err, a, b) for a, b in ((z, y), (e, err), (t, s)))
    limit, g = (n - 0.25) * s, (y - x) @ w
    own, head = w.diagonal(dim1=-2, dim2=-1)[:, None], torch.arange(x.shape[0], device=x.device)[:, None]
    for _ in range(MOVES):  # no early stop: a test would wait for the GPU in every round
        d = torch.where(g > 0, -s, s)
        change = 2 * d * g + d * d * own
        change = torch.where((y + d).abs() > limit, torch.full_like(change, 1e30), change)
        best, at = change.min(-1, keepdim=True)
        step = torch.where(best < 0, d.gather(-1, at), torch.zeros_like(best))
        y = y + torch.zeros_like(y).scatter(-1, at, step)
        g = g + step * w[head, at[..., 0]]
    return (y @ inv.transpose(-1, -2))[None]


def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **_):
    i, S = module.layer_idx, ex.S
    if R.sums is not None:  # calibration
        k = turn(module, key[0], True)[:, 1:]
        n, total = R.sums.get(i, (0, 0.0))
        R.sums[i] = n + k.shape[1], total + k.sum(1, keepdim=True)
    if S.stats is not None and R.on:  # second moments of the residual, first token left out
        carrier = turn(module, R.mean[i].expand(-1, key.shape[2], -1))
        al.BASE(module, query[:, :, 1:], (key - carrier)[:, :, 1:], value[:, :, 1:], None, scaling)
        stats, S.stats = S.stats, None
        out = al.BASE(module, query, key, value, attention_mask, scaling)
        S.stats = stats
        return out
    if S.bits is None or S.stats is not None:
        return al.attention(module, query, key, value, attention_mask, scaling)
    kb, vb = S.bits[i]
    carrier = turn(module, R.mean[i].expand(-1, key.shape[2], -1)) if R.on else 0.0
    k = shaped(key - carrier, kb, S.mk[i], R.query[i]) if R.shape and kb < 16 else ex.coded(key - carrier, kb, S.mk[i], 0)
    k, v = k + carrier, ex.coded(value, vb, S.mv[i], 1)
    if R.first:
        k = torch.cat([ex.coded(key[:, :, :1], R.first, R.plain[i], 0), k[:, :, 1:]], 2)
        v = torch.cat([ex.coded(value[:, :, :1], R.first, S.mv[i], 1), v[:, :, 1:]], 2)
    bits, S.bits = S.bits, None
    out = al.BASE(module, query, k, v, attention_mask, scaling)
    S.bits = bits
    return out


def maps_for(model, cfg, docs, device):
    def rope(n, dev):
        cos, sin = model.model.rotary_emb(torch.zeros(1, device=dev), torch.arange(n, device=dev)[None])
        return cos[0].float(), sin[0].float()

    R.rope, R.on, R.sums = rope, False, {}
    ex.S.bits, ex.S.stats = None, {}
    ex.nll(model, docs, device)
    plain, ex.S.stats = ex.S.stats, {}
    R.mean, R.sums = {i: t / n for i, (n, t) in R.sums.items()}, None
    R.on = True
    ex.nll(model, docs, device)
    residual, ex.S.stats, R.on = ex.S.stats, None, False
    R.query = {i: (row["q"] / row["n"]).float().to(device) for i, row in plain.items()}
    maps = {}
    for kind in ("diag", "full"):
        ex.fit(model, cfg, plain, [kind, kind], 1e-2, device)
        mk, mv = ex.S.mk, ex.S.mv
        ex.fit(model, cfg, residual, [kind, kind], 1e-2, device)
        maps[kind] = mk, mv, ex.S.mk
    return maps


def use(maps, name):
    kind, R.on, R.first, R.shape = QUANTIZERS[name]
    R.plain, ex.S.mv, residual = maps[kind]
    ex.S.mk = residual if R.on else R.plain
    ex.S.code, ex.S.clip = "mid", True


def run(args):
    ex.attention = attention  # `load` registers this name
    al.QUANTIZERS, al.use = QUANTIZERS, use
    dev = json.loads(ex.DEV.read_text(encoding="utf-8"))
    ids = {s: [a["by_model"][args.model]["token_ids"] for a in dev[s]] for s in ("calibration", "tune", "validation")}
    model, cfg = ex.load(args.model, args.device)
    maps = maps_for(model, cfg, ids["calibration"] + ids["tune"], args.device)
    n = cfg.num_hidden_layers
    arms = {f"{q}_{s}": (q, [tuple(map(int, s.split(",")))] * n, 0) for q in QUANTIZERS for s in SPLITS}
    out = args.out / args.model
    out.mkdir(parents=True, exist_ok=True)
    done = al.score(model, ids["validation"][: args.articles], arms, maps, args.device, out / "redundancy.json")
    for s in SPLITS:  # paired log2 ratio of the KL, halved: bits per value gained at (almost) equal bytes
        for q in QUANTIZERS:
            if q != "diag":
                x = torch.tensor([row[f"diag_{s}"][0] / row[f"{q}_{s}"][0] for row in done["rows"]]).log2() / 2
                half = 2.0 * float(x.std()) / len(x) ** 0.5 if len(x) > 1 else float("nan")
                print(f"{s} {q:11} {float(x.mean()):+.2f} +- {half:.2f} bit against diag")


def check():
    """Tiny random models on the CPU: the rotary embedding is undone exactly, 16 bits change nothing, a planted mean is removed."""
    from transformers import AttentionInterface, AutoModelForCausalLM, Phi3Config, Qwen3Config, SmolLM3Config
    from transformers.masking_utils import AttentionMaskInterface, eager_mask

    AttentionInterface.register("kvx", attention)
    AttentionMaskInterface.register("kvx", eager_mask)
    al.QUANTIZERS, al.use = QUANTIZERS, use
    size = dict(vocab_size=64, hidden_size=128, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, pad_token_id=0)
    for cfg in (Qwen3Config(head_dim=32, **size), SmolLM3Config(**size), Phi3Config(partial_rotary_factor=0.75, **size)):
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="kvx").eval().requires_grad_(False)
        for layer in model.model.layers:  # `fit` reads the output weights through this interface
            layer.self_attn.o_proj.packed = argparse.Namespace(rows=lambda at, w=layer.self_attn.o_proj.weight: w[at])
        docs = [torch.randint(1, 64, (96,)).tolist() for _ in range(3)]
        maps = maps_for(model, cfg, docs, "cpu")
        module = model.model.layers[1].self_attn
        x = torch.randn(2, 96, 32)
        assert torch.allclose(turn(module, turn(module, x), True), x, atol=1e-5)
        # the Key before the rotary embedding, straight from the projection of layer 0
        seen, layer = {}, model.model.layers[0]
        hook = layer.input_layernorm.register_forward_hook(lambda m, a, o: seen.update(h=o))
        R.sums = {}
        ex.nll(model, docs[:1], "cpu")
        (count, total), R.sums = R.sums[0], None
        hook.remove()
        a = layer.self_attn
        k = a.k_proj(seen["h"]) if hasattr(a, "k_proj") else a.qkv_proj(seen["h"]).split([128, 64, 64], -1)[1]
        k = k.view(96, 2, 32)
        k = (a.k_norm(k) if hasattr(a, "k_norm") else k).transpose(0, 1)
        assert count == 95 and torch.allclose(total[:, 0], k[:, 1:].sum(1), atol=1e-3)
        ref = model(torch.tensor(docs[:1])).logits
        for q in QUANTIZERS:
            use(maps, q)
            first, R.first = R.first, 0
            ex.S.bits = [(16, 16)] * 4
            assert torch.allclose(model(torch.tensor(docs[:1])).logits, ref, atol=1e-4), q
            R.first = first
            ex.S.bits = [(3, 3)] * 4
            assert torch.isfinite(model(torch.tensor(docs[:1])).logits).all()
            ex.S.bits = None
        # planted mean: Keys = R_j c + small noise must be stored with far less error
        c = 5 * torch.randn(1, 2, 1, 32)
        key, q = turn(module, c.expand(1, 2, 96, 32)) + 0.1 * torch.randn(1, 2, 96, 32), torch.randn(1, 4, 96, 32)
        R.mean[1], err = c[0], {}
        for on in (False, True):
            R.on, R.first, seen = on, 0, {}
            base, al.BASE = al.BASE, lambda m, a, k, v, *_: (seen.update(k=k), None)
            ex.S.bits = [(4, 4)] * 4
            unit = torch.eye(32).expand(2, 32, 32)
            ex.S.mk, ex.S.mv = {1: (unit, unit)}, {1: (unit, unit)}
            attention(module, q, key, key, None, 1.0)
            al.BASE, ex.S.bits = base, None
            err[on] = float((seen["k"] - key).square().mean())
        assert err[True] < err[False] / 100, err
    a = torch.randn(2, 32, 32)
    weight, unit, x = a @ a.transpose(1, 2), torch.eye(32).expand(2, 32, 32), torch.randn(1, 2, 50, 32)
    ex.S.code, ex.S.clip = "mid", True
    for b in (2, 3, 4):  # shaped rounding lowers the weighted error of every vector or leaves it, and stays on the grid
        near, y = ex.quant(x, b), shaped(x, b, (unit, unit), weight)
        cost = [((t - x) @ weight * (t - x)).sum(-1) for t in (near, y)]
        assert (cost[1] <= cost[0] + 1e-3).all() and cost[1].mean() < 0.9 * cost[0].mean(), b
        assert max(len(row.mul(1e4).round().unique()) for row in y[0].flatten(0, 1)) <= 2**b
    print("self-check passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("check", "run"))
    ap.add_argument("--model", choices=ex.MODELS, default="qwen3-1.7b")
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--articles", type=int, default=12)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    if args.step == "check":
        torch.set_grad_enabled(False)
        return check()
    run(args)


if __name__ == "__main__":
    main()
