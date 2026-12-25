#!/usr/bin/env python3
"""EXPLORATORY: what can bit allocation still gain once the KV quantizer is conditioned?

Development articles only; the sealed test file is never opened. Two steps per model:

    python research/explore_allocation.py fisher --model qwen3-1.7b --out DIR
    python research/explore_allocation.py arms   --model qwen3-1.7b --out DIR --articles 12

`fisher` needs one backward sweep per sampled label sequence. For labels y ~ p and s = grad of log p(y)
with respect to a stored tensor, KL(p || p_quantized) = 1/2 E[(s . e)^2] to second order, e being the
actual quantization error. One sweep therefore gives the sensitivity of every layer, side (Key, Value),
KV head, bit width and quantizer together. The projections z = s . e are kept, not only their squares,
so sums over tensors, interactions included, can be formed later.

`arms` scores schedules by the KL from the unquantized cache at every position. The KL is never below zero
and does not contain the token noise of the NLL, which is stored next to it.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import explore_kv_transforms as ex

BITS = (2, 3, 4, 5, 6, 8)
QUANTIZERS = {  # name: (map kind, code); diagX = scaling to the power X, then Hadamard
    "paper": ("none", ""), "kivi": ("none", "kivi"), "rot": ("rot", "mid+clip"),
    "diag0.25": ("diag0.25", "mid+clip"), "diag0.5": ("diag0.5", "mid+clip"), "diag": ("diag", "mid+clip"),
    "mid": ("none", "mid+clip"),  # the codes of rot and diag without a map
}  # fmt: skip
LARGE_ERRORS = ("paper", "mid")  # outside the second-order regime: allocated with the KL tables measured in ex6 only
GROUP = 64  # tokens per Key group of KIVI
SHAPED = {  # uniform arms only, not in the `fisher` tables: `shape` picks the Key codes for a small query-weighted error,
    # `center` subtracts the calibrated mean Key (as FlagRot, arXiv 2611.03992). Neither adds bytes that grow with tokens.
    "diag_shape": ("diag", "mid+clip+shape"), "diag_center": ("diag", "mid+clip+center"),
    "diag_center_shape": ("diag", "mid+clip+center+shape"), "rot_shape": ("rot", "mid+clip+shape"),
}  # fmt: skip
FLIPS = 32  # upper limit; at 2 to 4 bits a Key needs 9 to 12 on average


class A:
    skip = 0  # first tokens kept unquantized
    leaf = None  # gradient pass: [Key, Value, their zero offsets]
    tap = False
    shape = center = False  # see SHAPED
    mean, count = {}, {}  # layer -> sum of the Keys of each KV head, and their number
    second = {}  # layer -> second moment of the Queries
    weight = {}  # map kind -> layer -> second moment of the mapped Queries, mean diagonal 1


# --------------------------------------------------------------------------- shaped rounding
def shaped(x, bits, weight, flips):
    """mid+clip codes of x, then `flips` greedy moves of one code by one step that lower e' W e, e = output - x.

    Scale, bit width and decoder stay as they are; only the writer of the cache works more: d^2 + flips * d
    multiplications per Key. x is [1, H, T, d], weight [H, d, d].
    """
    n = 2 ** (bits - 1)
    top = x.abs().amax(-1, keepdim=True)
    top = torch.where(top == 0, torch.ones_like(top), top)
    y = err = step = None
    for c in ex.CLIPS:
        s = top * c / n
        z = (torch.clamp(torch.floor(x / s), -n, n - 1) + 0.5) * s
        e = (z - x).pow(2).sum(-1, keepdim=True)
        y, step, err = (z, s, e) if y is None else (torch.where(e < err, z, y), torch.where(e < err, s, step), torch.minimum(e, err))
    grad, own = (y - x) @ weight, weight.diagonal(dim1=-2, dim2=-1)[:, None]
    head = torch.arange(x.shape[1], device=x.device)[None, :, None]
    for _ in range(flips):
        move = -torch.sign(grad) * step
        gain = 2 * move * grad + step * step * own  # change of e' W e
        gain = torch.where((y + move).abs() > (n - 0.25) * step, torch.full_like(gain, math.inf), gain)
        best, at = gain.min(-1, keepdim=True)
        move = torch.where(best < 0, move.gather(-1, at), torch.zeros_like(best))
        y = y.scatter_add(-1, at, move)
        grad = grad + move * weight[head, at[..., 0]]
    return y


def keys(x, bits, i, kind):
    if bits == 16 or not (A.shape or A.center):
        return ex.coded(x, bits, ex.S.mk.get(i), 0)
    assert isinstance(bits, int), "uniform bits per tensor only"
    m, inv = ex.S.mk[i]
    mean = (A.mean[i] / A.count[i])[None, :, None].float().to(x) if A.center else 0.0
    u = (x - mean) @ m.transpose(-1, -2)
    y = shaped(u, bits, A.weight[kind][i], FLIPS) if A.shape else ex.quant(u, bits)
    return y @ inv.transpose(-1, -2) + mean


# --------------------------------------------------------------------------- attention
def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **_):
    """As in explore_kv_transforms, plus: offsets for gradients, unquantized first tokens, causal KIVI groups."""
    i, S = module.layer_idx, ex.S
    if S.stats is not None:
        A.mean[i] = A.mean.get(i, 0.0) + key[0, :, 1:].sum(1).cpu().double()  # without the first token, an outlier
        A.count[i] = A.count.get(i, 0) + key.shape[2] - 1
        return BASE(module, query, key, value, attention_mask, scaling)
    rep = query.shape[1] // key.shape[1]
    exact = None
    if A.tap:
        off = [torch.zeros_like(x, requires_grad=True) for x in (key, value)]
        A.leaf = [key.detach(), value.detach(), *off]
        key, value = key + off[0], value + off[1]
    elif S.bits is not None:
        kb, vb = S.bits[i]
        k, v = keys(key, kb, i, A.kind), ex.coded(value, vb, S.mv.get(i), 1)
        if A.skip:
            k, v = (torch.cat([x[:, :, : A.skip], y[:, :, A.skip :]], 2) for x, y in ((key, k), (value, v)))
        if S.code == "kivi":  # the scale of a group exists only once its 64 tokens do; until then they stay as they are
            exact = key, value
        key, value = k, v
    many = lambda x: x.repeat_interleave(rep, 1)  # noqa: E731
    scores = query @ many(key).transpose(2, 3) * scaling
    if exact is not None:
        block = torch.arange(query.shape[2], device=query.device) // GROUP
        own = block[:, None] == block[None]
        scores = torch.where(own, query @ many(exact[0]).transpose(2, 3) * scaling, scores)
    if attention_mask is not None:
        scores = scores + attention_mask
    probs = torch.softmax(scores, dim=-1)
    out = probs @ many(value)
    if exact is not None:
        out = out + (probs * own) @ many(exact[1] - value)
    return out.transpose(1, 2).contiguous(), probs


BASE, ex.attention = ex.attention, attention


# --------------------------------------------------------------------------- maps
def transform(kind, cov, weight, eps):
    if kind.startswith("diag") and kind[4:]:
        c, w = (ex.shrink(x, eps).diagonal(dim1=-2, dim2=-1) for x in (cov, weight))
        m = ex.hadamard(cov.shape[-1]) @ torch.diag_embed((w / c).pow(0.25 * float(kind[4:])))
        return m, torch.linalg.inv(m)
    return TRANSFORM(kind, cov, weight, eps)


TRANSFORM, ex.transform = ex.transform, transform


def all_maps(model, cfg, ids, device):
    ex.S.stats = {}
    ex.nll(model, ids["calibration"] + ids["tune"], device)
    stats, ex.S.stats = ex.S.stats, None
    maps = {}
    A.second = {i: row["q"] / row["n"] for i, row in stats.items()}
    for kind in {k for k, _ in QUANTIZERS.values()}:
        ex.fit(model, cfg, stats, [kind, kind], 1e-2, device)
        maps[kind] = ex.S.mk, ex.S.mv
        for i, (_, inv) in ex.S.mk.items():
            inv = inv.cpu().double()
            w = ex.shrink(inv.transpose(-1, -2) @ A.second[i] @ inv, 1e-2)
            w = w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
            A.weight.setdefault(kind, {})[i] = w.float().to(device)
    return maps


def use(maps, name):
    kind, code = {**QUANTIZERS, **SHAPED}[name]
    A.kind, A.shape, A.center = kind, "shape" in code, "center" in code
    ex.S.mk, ex.S.mv = maps[kind]
    ex.S.code, ex.S.clip = next((c for c in ("mid", "kivi") if c in code), "max"), "clip" in code


# --------------------------------------------------------------------------- sensitivities
def sweep(model, ids, maps, device, samples, seed, tap=None):
    """Projections z[sample, layer, side, head, quantizer, bits] for one article, and its number of scored positions."""
    layers, core = model.model.layers, model.model
    x = torch.tensor([ids], device=device)
    seen = {}
    hook = layers[0].register_forward_pre_hook(lambda m, a, kw: seen.update(kw), with_kwargs=True)
    with torch.no_grad():
        states = core(input_ids=x, use_cache=False, output_hidden_states=True).hidden_states
    hook.remove()
    kw = {k: v for k, v in seen.items() if k != "hidden_states"}
    # the last element of hidden_states is already normalized, so the last layer is run again below
    with torch.no_grad():
        last = layers[-1](states[len(layers) - 1], **kw)
        last = last[0] if isinstance(last, tuple) else last
        w = model.lm_head.packed
        logits = w.linear(core.norm(last))[0]
        p = torch.softmax(logits.float(), -1)
        gen = torch.Generator().manual_seed(seed)
        labels = torch.multinomial(p.cpu(), samples, replacement=True, generator=gen).T.to(device)  # [samples, T]
        mean = sum(p[:, i : i + 16384] @ w.rows(slice(i, i + 16384)) for i in range(0, w.q.shape[0], 16384))
        g = [(w.rows(y) - mean) for y in labels]
        for t in g:
            t[-1] = 0  # the NLL has no target for the last position
    leaf = last.detach().requires_grad_()
    with torch.enable_grad():
        out = core.norm(leaf)
        g = [torch.autograd.grad(out, leaf, t[None], retain_graph=True)[0] for t in g]
    heads = None
    for i in reversed(range(len(layers))):
        leaf = states[i].detach().requires_grad_()
        A.tap = True
        with torch.enable_grad():
            out = layers[i](leaf, **kw)
            out = out[0] if isinstance(out, tuple) else out
            key, value, dk, dv = A.leaf
            A.tap = False
            grads = [torch.autograd.grad(out, (leaf, dk, dv), t, retain_graph=True) for t in g]
        del out
        g = [t[0] for t in grads]
        with torch.no_grad():
            if heads is None:
                heads = key.shape[1]
                z = np.zeros((samples, len(layers), 2, heads, len(QUANTIZERS), len(BITS)), np.float32)
            for side, tensor in ((0, key), (1, value)):
                s = torch.stack([t[1 + side][0] for t in grads])  # [samples, head, T, d]
                if tap:
                    tap(i, side, s)
                    continue
                for a, name in enumerate(QUANTIZERS):
                    use(maps, name)
                    pair = (ex.S.mk, ex.S.mv)[side].get(i)
                    e = torch.stack([ex.coded(tensor, b, pair, side)[0] - tensor[0] for b in BITS])  # [bits, head, T, d]
                    z[:, i, side, :, a] = torch.einsum("shtd,bhtd->shb", s, e).cpu().numpy()
        A.leaf = grads = None
    return z, len(ids) - 1


def fisher(model, cfg, ids, maps, device, out, samples):
    for split in ("tune", "validation"):
        path = out / f"fisher_{split}.npz"
        if path.exists():
            continue
        zs, t0 = [], time.time()
        for n, doc in enumerate(ids[split]):
            z, count = sweep(model, doc, maps, device, samples, 1000 * n + (split == "tune"))
            zs.append(z / math.sqrt(count))  # so that mean(z^2) / 2 is the KL per token
        np.savez(path, z=np.stack(zs), bits=BITS, quantizers=list(QUANTIZERS))
        print(f"{split}: {len(zs)} articles, {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- allocation
def allocate(cost, bits, mean_bits):
    """Exact dynamic program: one bit width per row of cost [cells, bits] with the given mean, smallest sum."""
    n = len(cost)
    budget = round(mean_bits * n)
    best, back = np.full(budget + 1, np.inf), []
    best[0] = 0.0
    for row in cost:
        options = np.full((len(bits), budget + 1), np.inf)
        for a, b in enumerate(bits):
            options[a, b:] = best[: budget + 1 - b] + row[a]
        back.append(options.argmin(0))
        best = options.min(0)
    used, picks = budget, []
    assert np.isfinite(best[used])
    for choice in reversed(back):
        a = choice[used]
        picks.append(bits[a])
        used -= bits[a]
    return picks[::-1]


def tables(out, split, articles=None):
    """KL per token of each tensor alone: [layer, side, head, quantizer, bits], and the same with whole layers quantized."""
    z = np.load(out / f"fisher_{split}.npz")["z"][:articles]  # [article, sample, layer, side, head, quantizer, bits]
    return (z**2).mean((0, 1)) / 2, (z.sum(4) ** 2).mean((0, 1)) / 2


def build_arms(model_key, out, quantizers, articles):
    rng = np.random.default_rng(0)
    head, layer = tables(out, "tune")
    head_o, layer_o = tables(out, "validation", articles)
    n, heads = layer.shape[0], head.shape[2]
    old = json.loads((ex.ROOT / "benchmarks" / "exploratory" / f"ex6_{model_key}.json").read_text())["measured"]
    arms = {"f16": ("paper", [(16, 16)] * n, 0), "k8v4": ("paper", [(8, 4)] * n, 0), "diag_8,8": ("diag", [(8, 8)] * n, 0)}
    for skip in (1, 4):
        for b in (3, 4):
            arms[f"paper_{b},{b}_skip{skip}"] = ("paper", [(b, b)] * n, skip)
    for b in (3, 4):
        arms[f"paper_{b},{b}_layer0"] = ("paper", [(8, b)] + [(b, b)] * (n - 1), 0)
    orders = [np.stack([rng.permutation(n) for _ in (0, 1)]) for _ in range(3)]  # the same shuffles for every quantizer
    pairs = lambda flat: [tuple(flat[2 * i : 2 * i + 2]) for i in range(n)]  # noqa: E731
    for q in quantizers:
        a = list(QUANTIZERS).index(q)
        for split in ("3,2", "3,3", "4,2", "4,3", "5,2", "4,4", "5,3", "2,2"):
            arms[f"{q}_{split}"] = (q, [tuple(map(int, split.split(",")))] * n, 0)
        for m in (2.5, 3, 3.5, 4):
            if q not in LARGE_ERRORS:
                arms[f"{q}_dp{m}"] = (q, pairs(allocate(layer[..., a, :].reshape(2 * n, -1), BITS, m)), 0)
                arms[f"{q}_best{m}"] = (q, pairs(allocate(layer_o[..., a, :].reshape(2 * n, -1), BITS, m)), 0)  # fitted on the scored articles
                for j, order in enumerate(orders if m <= 3 else orders[:1]):
                    mixed = np.stack([layer[order[s], s, a] for s in (0, 1)], 1)
                    arms[f"{q}_shuffled{m}_{j}"] = (q, pairs(allocate(mixed.reshape(2 * n, -1), BITS, m)), 0)
                for tag, t in (("head", head), ("headbest", head_o)):
                    flat = np.array(allocate(t[..., a, :].reshape(2 * n * heads, -1), BITS, m)).reshape(n, 2, heads)
                    arms[f"{q}_{tag}{m}"] = (q, [tuple(tuple(int(b) for b in s) for s in row) for row in flat], 0)
            kinds, code = QUANTIZERS[q]
            case = f"{kinds},{kinds}" + (f":{code}" if code else "")
            if case in old:  # single-tensor KL measured on three articles (ex6)
                cost = np.array([[c[str(b)] for b in (2, 3, 4, 8)] for row in old[case] for c in row])
                arms[f"{q}_kl{m}"] = (q, pairs(allocate(cost, (2, 3, 4, 8), m)), 0)
    return arms


def shaped_arms(n):
    "Uniform schedules of the SHAPED quantizers with their controls; needs no `fisher` tables."
    arms = {}
    for q in ("diag", "rot", *SHAPED):
        for k, v in ((2, 2), (3, 3), (4, 4)):
            arms[f"{q}_{k},{v}"] = (q, [(k, v)] * n, 0)
            if q in ("diag", "diag_shape", "diag_center_shape"):
                arms[f"{q}_{k},{v}_skip1"] = (q, [(k, v)] * n, 1)
    return arms


# --------------------------------------------------------------------------- scoring
@torch.no_grad()
def score(model, docs, arms, maps, device, path):
    bits_of = json.loads(json.dumps({k: v[1] for k, v in arms.items()}))
    done = json.loads(path.read_text()) if path.exists() else {"bits": bits_of, "rows": []}
    assert done["bits"] == bits_of, f"{path} holds other schedules"
    order = sorted(arms, key=lambda k: list({**QUANTIZERS, **SHAPED}).index(arms[k][0]))
    for n, ids in enumerate(docs):
        if n < len(done["rows"]):
            continue
        t0, x, row = time.time(), torch.tensor([ids], device=device), {}

        def logp():
            return torch.log_softmax(model(input_ids=x, use_cache=False).logits[0, :-1].float(), -1)

        ex.S.bits = None
        ref = logp()
        prob = ref.exp()
        for name in order:
            q, bits, A.skip = arms[name]
            use(maps, q)
            ex.S.bits = bits
            y = logp()
            row[name] = float((prob * (ref - y)).sum(-1).mean()), float(F.nll_loss(y, x[0, 1:]))
        ex.S.bits, A.skip = None, 0
        done["rows"].append(row)
        part = path.with_suffix(".part")
        part.write_text(json.dumps(done), encoding="utf-8")
        part.replace(path)
        print(f"article {n}: {len(arms)} arms, {time.time() - t0:.0f}s", flush=True)
    return done


def self_check():
    rng = np.random.default_rng(1)
    from itertools import product

    for _ in range(50):
        c = rng.random((4, 3))
        got = allocate(c, (2, 3, 4), 3)
        want = min((sum(c[i, b - 2] for i, b in enumerate(p)), p) for p in product((2, 3, 4), repeat=4) if sum(p) == 12)
        assert abs(sum(c[i, b - 2] for i, b in enumerate(got)) - want[0]) < 1e-12 and sum(got) == 12
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(1, 2, 40, 16, generator=gen)
    root = torch.randn(2, 16, 16, generator=gen) * torch.linspace(0.1, 2, 16)
    w = ex.shrink((root @ root.transpose(-1, -2)).double(), 1e-2).float()
    cost = lambda y, w: (((y - x) @ w) * (y - x)).sum(-1)  # noqa: E731
    ex.S.code, ex.S.clip = "mid", True
    for b in (2, 3, 4):
        plain, y = ex.quant(x, b), shaped(x, b, w, 200)
        assert torch.equal(shaped(x, b, w, 0), plain)  # same scale and codes as the plain quantizer
        assert torch.allclose(shaped(x, b, torch.eye(16).expand(2, 16, 16), 50), plain)  # nearest codes are best for W = I
        assert (cost(y, w) <= cost(plain, w) * (1 + 1e-5)).all() and cost(y, w).mean() < 0.8 * cost(plain, w).mean()
        assert max(len(v.unique()) for v in (y / y.abs().amin(-1, keepdim=True)).round().flatten(0, 2)) <= 2**b
        step = 2 * y.abs().amin(-1, keepdim=True)  # smallest level is half a step; holds when a vector uses it
        for j in range(16):  # no single move improves the result any further
            for sign in (-1, 1):
                z = y.clone()
                z[..., j] += sign * step[..., 0]
                inside = z[..., j].abs() < (2 ** (b - 1) - 0.25) * step[..., 0]
                assert (cost(z, w) >= cost(y, w) * (1 - 1e-4))[inside].all()
    print("self-check passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("fisher", "arms", "shaped", "check"))
    ap.add_argument("--model", choices=ex.MODELS, default="qwen3-1.7b")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--articles", type=int, default=12)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--quantizers", nargs="+", default=["paper", "mid", "rot", "diag"], help="kivi needs longer texts: on 512 tokens its unquantized window dominates the bytes")
    args = ap.parse_args()
    if args.step == "check":
        return self_check()
    out = args.out / args.model
    out.mkdir(parents=True, exist_ok=True)
    device = "mps"
    dev = json.loads(ex.DEV.read_text(encoding="utf-8"))
    ids = {s: [a["by_model"][args.model]["token_ids"] for a in dev[s]] for s in ("calibration", "tune", "validation")}
    model, cfg = ex.load(args.model, device)
    maps = all_maps(model, cfg, ids, device)
    if args.step == "fisher":
        fisher(model, cfg, ids, maps, device, out, args.samples)
    elif args.step == "shaped":
        score(model, ids["validation"][: args.articles], shaped_arms(cfg.num_hidden_layers), maps, device, out / "shaped.json")
    else:
        arms = build_arms(args.model, out, args.quantizers, args.articles)
        score(model, ids["validation"][: args.articles], arms, maps, device, out / "arms.json")


if __name__ == "__main__":
    main()
