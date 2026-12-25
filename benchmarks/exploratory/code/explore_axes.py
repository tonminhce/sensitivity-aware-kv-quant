#!/usr/bin/env python3
"""EXPLORATORY: allocation axes x quantizers in one runner, all arms at the same mean bits per stored value.

Axes: kv (one Key and one Value width), layeronly (one width per layer), layer (layer x K/V), head (layer x K/V x KV head),
first (token 0 at 8 bits), recent (a ladder by age in blocks of 64 tokens), age (both). Token rules use no side information, look only at the
past, keep the mean at every step, and cut an old token by quantizing its STORED vector again, as a real cache must.
Every arm stretches the quantized Keys so that x . Q(x) = x . x (a factor in the stored scale; without it a cut Key loses score next to
others). The product is the one the rounding minimizes: Euclidean, or x' W y for shaped rounding, where the Euclidean factor undoes part of the
gain (real tensors of Qwen3-1.7B, six layers). Arms ending in _plain do not.
Controls that tell why a cache that is cut late does better: `fixed` is `age` with a memory of constant size, mean x full length, filled at up to
8 bits first. `_late` lets every block but the last read the exact cache, so all stored vectors were computed from clean reads and only the
reading of the last block is quantized. Compare those in the last block only: KL is stored per 64 positions.
Layer and head schedules come from the tune articles (gradient sensitivities measured here for every quantizer, and single-tensor KL of ex6).

    python explore_axes.py --model qwen3-1.7b --out DIR --articles 12
    python explore_axes.py --check
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import explore_stack_alloc as sa

es, al, ex, A = sa.es, sa.al, sa.ex, sa.A
es.KINDS = ("none", "rot", "diag", "tdiag")
al.QUANTIZERS = {"paper": ("none", ""), "mid": ("none", "mid+clip"), "rot": ("rot", "mid+clip"), "diag": ("diag", "mid+clip"), "shape": ("tdiag", "mid+clip+shape")}
al.SHAPED, al.use = {}, sa.USE
SPLITS = {2.5: ((3, 2),), 3: ((3, 3), (4, 2)), 4: ((4, 4), (5, 3)), 5: ((5, 5), (6, 4)), 6: ((6, 6), (8, 4))}
# At equal bits a weak code leaves a broken model and a strong one does not. These budgets let every quantizer reach the same range of
# uniform KL, so that gains can also be compared at equal damage. Token rules and controls run at 3 and 4 bits only.
BUDGETS = {"paper": (3, 4, 5, 6), "mid": (3, 4, 5, 6), "rot": (2.5, 3, 4, 5), "diag": (2.5, 3, 4), "shape": (2.5, 3, 4)}
BLOCK, WIDTHS = 64, range(2, 9)
AGE = (1.0, 0.10, 0.04, 0.03)  # damage per token by age in blocks, two tune articles of Qwen3-1.7B with `diag` (first-round agent)
INNER, ERR = ex.attention, []


def stretch(x, y, i):
    """x, y after the map of layer i."""
    a = x @ A.weight[A.kind][i] if A.shape else x
    return y * ((a * x).sum(-1, keepdim=True) / (a * y).sum(-1, keepdim=True).clamp(min=1e-12))


def keys(x, bits, i, kind):
    y = sa.coded(x, bits, ex.S.mk.get(i), 0)
    if bits == 16 or A.plain:
        return y
    if i not in ex.S.mk:
        return stretch(x, y, i)
    m, inv = (p.transpose(-1, -2) for p in ex.S.mk[i])
    return stretch(x @ m, y @ m, i) @ inv


al.keys, A.plain, A.rule = keys, False, None


def widths(weight, total, cap):
    """Bits per token, 2..8 and at most cap, that minimize sum(weight * ERR[bits]) with sum(bits) <= total."""
    if not ERR:  # relative squared error of `mid+clip` on Gaussian vectors: one ladder for all quantizers
        x, code = torch.randn(4096, 128, generator=torch.Generator().manual_seed(0)), (ex.S.code, ex.S.clip)
        ex.S.code, ex.S.clip = "mid", True
        ERR.extend(float((ex.quant(x, b) - x).pow(2).sum() / x.pow(2).sum()) for b in WIDTHS)
        ex.S.code, ex.S.clip = code
        steps = -np.diff(ERR)
        assert (np.diff(steps) < 0).all()  # each further bit gains less, so the greedy choice is exact
    n, low = len(weight), WIDTHS[0]
    gain = weight[:, None] * torch.tensor(-np.diff(ERR))[None]
    gain = torch.where(torch.arange(low + 1, 9)[None] <= cap[:, None], gain, torch.zeros_like(gain)).flatten()
    order = torch.sort(gain, descending=True, stable=True)[1][: max(0, int(total + 1e-6) - low * n)]
    order = order[gain[order] > 0]
    return low + torch.zeros(n, dtype=torch.long).index_add_(0, order // (8 - low), torch.ones_like(order))


def token_attention(query, key, value, mask, scaling, i):
    rule, mean, late = A.rule
    n, rep = key.shape[2], query.shape[1] // key.shape[1]
    pairs = [store.get(i) for store in (ex.S.mk, ex.S.mv)]
    source = [x if p is None else x @ p[0].transpose(-1, -2) for x, p in zip((key, value), pairs)]
    stored, cap, out, used = [torch.zeros_like(x) for x in source], torch.full((n,), 8), [], []
    for t0 in range(0, n, BLOCK):
        t1 = min(t0 + BLOCK, n)
        age = (t0 // BLOCK - torch.arange(t1) // BLOCK).clamp(max=len(AGE) - 1)
        w = torch.ones(t1, dtype=torch.float64) if rule in ("one", "first") else torch.tensor(AGE, dtype=torch.float64)[age]
        w = w * (1 - 1e-6 * torch.arange(t1) / n)  # ties: the tokens after token 0 are cut last, some are sinks too
        if rule not in ("one", "recent"):
            w[0] = 1e3
        bits = widths(w, min(8 * t1, mean * n) if rule == "fixed" else mean * t1, cap[:t1])
        change = (bits < cap[:t1]) | (torch.arange(t1) >= t0)
        for b in bits[change].unique().tolist():
            at = torch.nonzero(change & (bits == b))[:, 0]
            new, old = at[at >= t0].to(key.device), at[at < t0].to(key.device)
            for side in (0, 1):
                for idx, src in ((new, source[side]), (old, source[side] if rule == "ideal" else stored[side])):
                    if len(idx):
                        x = src[:, :, idx]
                        y = al.shaped(x, b, A.weight[A.kind][i], al.FLIPS) if A.shape and side == 0 and b < 6 else ex.quant(x, b)
                        stored[side][:, :, idx] = stretch(x, y, i) if side == 0 else y
        cap[:t1] = bits
        used.append(bits)
        if late and t1 < n:
            k, v = key[:, :, :t1], value[:, :, :t1]
        else:
            k, v = (x[:, :, :t1] if p is None else x[:, :, :t1] @ p[1].transpose(-1, -2) for x, p in zip(stored, pairs))
        scores = query[:, :, t0:t1] @ k.repeat_interleave(rep, 1).transpose(2, 3) * scaling + mask[:, :, t0:t1, :t1]
        out.append(torch.softmax(scores, -1) @ v.repeat_interleave(rep, 1))
    A.used = used
    return torch.cat(out, 2)


def attention(module, query, key, value, mask, scaling, *args, **kw):
    if A.rule is None or ex.S.bits is None or ex.S.stats is not None:
        return INNER(module, query, key, value, mask, scaling, *args, **kw)
    return token_attention(query, key, value, mask, scaling, module.layer_idx).transpose(1, 2).contiguous(), None


ex.attention = attention


def sensitivities(model, docs, maps, path):
    if not path.exists():
        A.rule, A.plain = None, False
        z = [al.sweep(model, doc, maps, "mps", 8, 1000 * n + 1) for n, doc in enumerate(docs)]
        np.savez(path, z=np.stack([a / c**0.5 for a, c in z]), bits=al.BITS, quantizers=list(al.QUANTIZERS))
        print(f"sensitivities on {len(docs)} tune articles", flush=True)
    return path


def build(model_key, fisher, n):
    f = np.load(fisher)
    names, z = list(f["quantizers"]), f["z"]  # [article, sample, layer, side, head, quantizer, bits]
    head, layer = (z**2).mean((0, 1)) / 2, (z.sum(4) ** 2).mean((0, 1)) / 2
    old = json.loads((ex.ROOT / f"benchmarks/exploratory/ex6_{model_key}.json").read_text())["measured"]
    pairs = lambda flat: [tuple(flat[2 * i : 2 * i + 2]) for i in range(n)]  # noqa: E731
    arms = {"f16": ("paper", [(16, 16)] * n, None, False)}
    for q, (kind, code) in al.QUANTIZERS.items():
        a = names.index(q)
        cost, by_head = layer[..., a, :], head[..., a, :]
        case = f"{kind},{kind}" + (f":{code}" if code else "")
        for m in BUDGETS[q]:
            for s in SPLITS[m]:
                arms[f"{q}_{s[0]},{s[1]}"] = (q, [s] * n, None, False)
            arms[f"{q}_layer{m}"] = (q, pairs(al.allocate(cost.reshape(2 * n, -1), al.BITS, m)), None, False)
            flat = np.array(al.allocate(by_head.reshape(-1, len(al.BITS)), al.BITS, m)).reshape(n, 2, -1)
            arms[f"{q}_head{m}"] = (q, [tuple(tuple(int(b) for b in s) for s in row) for row in flat], None, False)
            if case in old:
                c = np.array([[t[str(b)] for b in (2, 3, 4, 8)] for row in old[case] for t in row])
                arms[f"{q}_kl{m}"] = (q, pairs(al.allocate(c, (2, 3, 4, 8), m)), None, False)
            if m not in (3, 4):
                continue
            arms[f"{q}_{m},{m}_plain"] = (q, [(m, m)] * n, None, True)
            arms[f"{q}_layeronly{m}"] = (q, [(b, b) for b in al.allocate(cost.sum(1), al.BITS, m)], None, False)
            for rule in ("first", "recent", "age", "fixed") + ("ideal",) * (q == "diag"):
                arms[f"{q}_{rule}{m}"] = (q, [(m, m)] * n, (rule, m, False), False)
            for rule in ("one", "age", "fixed"):
                arms[f"{q}_{rule}{m}_late"] = (q, [(m, m)] * n, (rule, m, True), False)
    return arms


def score(model, docs, arms, maps, path):
    bits_of = json.loads(json.dumps({k: v[1:] for k, v in arms.items()}))
    done = json.loads(path.read_text()) if path.exists() else {"status": "exploratory", "arms": bits_of, "rows": []}
    assert done["arms"] == bits_of, f"{path} holds other arms"
    for ids in docs[len(done["rows"]) :]:
        t0, x, row = time.time(), torch.tensor([ids], device="mps"), {}
        logp = lambda: torch.log_softmax(model(input_ids=x, use_cache=False).logits[0, :-1].float(), -1)  # noqa: E731
        ex.S.bits, A.rule, A.skip, A.first = None, None, 0, False
        ref = logp()
        prob = ref.exp()
        for name, (q, bits, A.rule, A.plain) in arms.items():
            al.use(maps, q)
            ex.S.bits = bits
            y = logp()
            kl = (prob * (ref - y)).sum(-1)
            row[name] = float(kl.mean()), float(F.nll_loss(y, x[0, 1:])), [float(b.mean()) for b in kl.split(BLOCK)]
        done["rows"].append(row)
        part = path.with_suffix(".part")
        part.write_text(json.dumps(done), encoding="utf-8")
        part.replace(path)
        print(f"article {len(done['rows'])}: {len(arms)} arms, {time.time() - t0:.0f}s", flush=True)


def check():
    sa.check()
    torch.manual_seed(0)
    H, T, d = 2, 256, 64
    q, k, v = torch.randn(1, 2 * H, T, d), torch.randn(1, H, T, d), torch.randn(1, H, T, d)
    cov = torch.eye(d, dtype=torch.float64).expand(H, d, d)
    r = torch.randn(H, d, d, dtype=torch.float64) * torch.linspace(0.1, 2, d)
    w = ex.shrink(r @ r.transpose(-1, -2), 1e-2)
    pair = tuple(x.float() for x in ex.transform("diag", cov, w, 1e-2))
    none, some = ({}, {}), ({0: pair}, {0: pair})
    maps = {"none": none, "rot": some, "diag": some, "tdiag": some}
    A.weight["tdiag"], A.first, A.skip = {0: (w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]).float()}, False, 0
    mask = torch.full((T, T), -torch.inf).triu(1)[None, None]

    class Layer:
        layer_idx = 0

    run = lambda q, k, v: ex.attention(Layer, q, k, v, mask, d**-0.5)[0]  # noqa: E731
    ex.S.bits = [(16, 16)]
    A.rule = None
    exact = run(q, k, v)
    for name in al.QUANTIZERS:
        al.use(maps, name)
        A.rule, ex.S.bits = None, [(3, 3)]
        uniform = run(q, k, v)
        A.rule = "one", 3, True
        ex_last, all_last = run(q, k, v), uniform
        assert torch.allclose(ex_last[:, :192], exact[:, :192], atol=1e-5) and torch.allclose(ex_last[:, 192:], all_last[:, 192:], atol=2e-4), name
        A.rule = "fixed", 3, False
        run(q, k, v)
        assert [int(u.sum()) for u in A.used][-1] <= 3 * T and int(A.used[0].min()) == 8 and int(A.used[1].sum()) > 3 * 128, name
        A.rule = "one", 3, False
        assert torch.allclose(run(q, k, v), uniform, atol=2e-4), name  # equal weights: the same as uniform 3 bits
        for rule in ("first", "recent", "age"):
            A.rule = rule, 3, False
            a, used = run(q, k, v), A.used
            for j, u in enumerate(used):
                assert 3 * len(u) - 8 <= int(u.sum()) <= 3 * len(u) and int(u.min()) >= 2, (name, rule, j, int(u.sum()))
                assert j == 0 or bool((u[: len(used[j - 1])] <= used[j - 1]).all()), (name, rule, j, "a width grew")
            assert (int(used[-1][0]) == 8) == (rule != "recent")
            q2, k2, v2 = (x.clone() for x in (q, k, v))
            for x in (q2, k2, v2):
                x[:, :, 192:] = torch.randn_like(x[:, :, 192:])
            assert torch.allclose(run(q2, k2, v2)[:, :192], a[:, :192], atol=1e-5), (name, rule, "sees the future")
        print(name, [tuple(int((u == b).sum()) for b in WIDTHS) for u in used], f"error uniform {float((uniform - exact).pow(2).mean()):.2e} age {float((a - exact).pow(2).mean()):.2e}")
    al.use(maps, "diag")
    y = keys(k, 2, 0, "diag") @ pair[0].transpose(-1, -2)
    u = k @ pair[0].transpose(-1, -2)
    assert torch.allclose((u * y).sum(-1), u.pow(2).sum(-1), rtol=1e-4)
    print("axes self-check passed")


@torch.no_grad()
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
    maps = es.all_maps(model, cfg, ids, "mps")
    with torch.enable_grad():
        table = sensitivities(model, ids["tune"], maps, out / "fisher_tune.npz")
    score(model, ids["validation"][: args.articles], build(args.model, table, cfg.num_hidden_layers), maps, out / "arms.json")


if __name__ == "__main__":
    main()
