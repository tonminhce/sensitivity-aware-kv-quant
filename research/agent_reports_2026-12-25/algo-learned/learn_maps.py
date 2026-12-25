#!/usr/bin/env python3
"""EXPLORATORY: conditioning maps for the KV cache learned end to end with frozen weights.

A stored vector x of one KV head becomes  dec(Q(enc x)),  enc = H . G(phi) . diag(exp theta),  dec = enc^-1.
H is the Hadamard matrix of the harness and never learned. Per layer, side (Key, Value) and KV head:
  theta  d numbers, start at the closed-form `diag`
  gamma  1 number, multiplies the clip factor that the harness picks per token, starts at 0
  phi    d/2 angles per butterfly stage (7 stages for d = 128), start at 0, only with --learn ...r
Loss: KL(unquantized || quantized) on training articles. The rounding uses a straight-through estimator in
units of the step (LSQ style), so the step itself carries gradient. Bytes per value do not change.

    python learn_maps.py --model qwen3-1.7b --bits 3,3 --learn d --out maps_qwen3-1.7b_33.pt     (GPU, by the owner)
    python learn_maps.py --check                                                                  (CPU, tiny random model)
"""
import argparse, functools, importlib.util, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
REPO = Path("/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant")
_spec = importlib.util.spec_from_file_location("explore_v8", HERE.parents[1] / "explore_v8.py")
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)
ex.ROOT, ex.DEV = REPO, REPO / "benchmarks/j7_revision/dev_splits_v1.json"
ex.S.code, ex.S.clip = "mid", True


# --------------------------------------------------------------------------- quantizer and maps
def quant_ste(x, bits, gamma=None):
    """Same values as `ex.quant` with mid+clip (when gamma is 0); gradients through x and through the step."""
    n = 2 ** (bits - 1)
    top = x.abs().amax(-1, keepdim=True)
    top = torch.where(top == 0, torch.ones_like(top), top)
    with torch.no_grad():  # the search of the harness, on x in units of top / n and in place
        best = err = None
        u = x / top * n
        y = torch.empty_like(u)
        for c in ex.CLIPS:
            torch.div(u, c, out=y).floor_().clamp_(-n, n - 1).add_(0.5).mul_(c).sub_(u).square_()
            e = y.sum(-1, keepdim=True)
            best, err = (torch.full_like(e, c), e) if best is None else (torch.where(e < err, c, best), torch.minimum(e, err))
    s = top * best / n
    if gamma is not None:
        s = s * gamma.exp()[:, None, None]
    r = (x / s).clamp(-n, n)
    code = torch.clamp(torch.floor(r), -n, n - 1) + 0.5
    return s * (r + (code - r).detach())


def turn(x, phi, back=False):
    """Butterfly of Givens rotations; phi [heads, stages, d/2]. Stage j pairs channels that are 2^j apart."""
    stages = range(phi.shape[1])
    for j in reversed(stages) if back else stages:
        a, b = x.unflatten(-1, (-1, 2, 2**j)).unbind(-2)
        w = phi[:, j].unflatten(-1, (-1, 2**j))[:, None]
        c, s = w.cos(), w.sin() * (-1 if back else 1)
        x = torch.stack((c * a - s * b, s * a + c * b), -2).flatten(-3)
    return x


@functools.lru_cache
def had(d, device):
    return ex.hadamard(d).float().to(device)


def enc(x, p):
    x = x * p["theta"].exp()[:, None]
    return (turn(x, p["phi"]) if "phi" in p else x) @ had(x.shape[-1], x.device).T


def dec(y, p):
    y = y @ had(y.shape[-1], y.device)
    return (turn(y, p["phi"], True) if "phi" in p else y) * (-p["theta"]).exp()[:, None]


def matrices(p):
    """(M, M^-1) as in `ex.transform`, for `ex.export` and for scoring with the untouched harness (gamma must be 0)."""
    eye = torch.eye(p["theta"].shape[-1], device=p["theta"].device).expand(p["theta"].shape[0], -1, -1)
    return enc(eye, p).transpose(-1, -2), dec(eye, p).transpose(-1, -2)


MAPS = {}  # (layer, side) -> {"theta", "gamma", "phi"}
PROBE = None  # (layer, side) -> zero tensor added to the stored vectors, to collect dLoss/dx
NOW = [0]
harness_coded, harness_attention = ex.coded, ex.attention


def coded(x, bits, pair, side):
    key = (NOW[0], side)
    if PROBE is not None:
        PROBE.setdefault(key, []).append((x.detach(), torch.zeros_like(x, requires_grad=True)))
        return x + PROBE[key][-1][1]
    if key not in MAPS or bits == 16:
        return harness_coded(x, bits, pair, side)
    return through(x, bits, MAPS[key])


def through(x, bits, p):
    m, inv = matrices(p)
    return quant_ste(x @ m.transpose(-1, -2), bits, p.get("gamma")) @ inv.transpose(-1, -2)


def attention(module, *a, **kw):
    NOW[0] = module.layer_idx
    return harness_attention(module, *a, **kw)


ex.coded, ex.attention = coded, attention


# --------------------------------------------------------------------------- balanced diagonal (no gradient steps)
def balance(a, eps=1e-2, steps=200):
    """argmin over theta of sum_li a[l, i] exp(2 theta_l - 2 theta_i), a[l, i] = sum over tokens of x_l^2 g_i^2.

    That is the expected loss when the step of a token follows |diag(exp theta) x| and g is the loss gradient at x.
    Convex; its solution balances the matrix a (Osborne 1960). For a of rank one it is the closed form of `diag`.
    """
    a = a.double() + eps * a.double().mean((-1, -2), keepdim=True)
    a = a - torch.diag_embed(a.diagonal(dim1=-2, dim2=-1))
    t = torch.zeros(a.shape[:-1], dtype=torch.float64)
    for _ in range(steps):
        up, down = torch.einsum("...li,...i->...l", a, (-2 * t).exp()), torch.einsum("...li,...l->...i", a, (2 * t).exp())
        t = (t + (down / up).log() / 4) / 2
        t = t - t.mean(-1, keepdim=True)
    return t.float()


# --------------------------------------------------------------------------- memory: weights stay packed in the graph
class PackedLinear(torch.autograd.Function):
    """x @ W^T; the backward pass decodes W again instead of keeping it in FP32."""

    @staticmethod
    def forward(ctx, x, w):
        ctx.w = w
        return w.linear(x)

    @staticmethod
    def backward(ctx, g):
        w, out = ctx.w, 0
        for i in range(0, w.q.shape[0], 16384):
            out = out + g[..., i : i + 16384] @ w.rows(slice(i, i + 16384))
        return out, None


def prepare(model):
    """Makes the graph cheap: packed weights are decoded twice, every decoder layer is checkpointed."""
    for name, mod in model.named_modules():
        if hasattr(mod, "packed") and not name.endswith("embed_tokens"):
            mod.forward = lambda x, w=mod.packed: PackedLinear.apply(x, w)
    for layer in model.model.layers:
        run = layer.forward
        layer.forward = lambda *a, run=run, **kw: checkpoint(run, *a, use_reentrant=False, preserve_rng_state=False, **kw) if torch.is_grad_enabled() else run(*a, **kw)


# --------------------------------------------------------------------------- loss
def positions(ids, device):
    return torch.arange(16, len(ids), 4, device=device)  # as in `ex.measure`


def logp(model, ids, device):
    out = model(input_ids=torch.tensor([ids], device=device), use_cache=False, logits_to_keep=positions(ids, device))
    return torch.log_softmax(out.logits[0].float(), -1)


@torch.no_grad()
def teacher(model, ids, device, k):
    """Top-k classes of the unquantized model; the others form one class, so 124 x 200k numbers need not be stored."""
    bits, ex.S.bits = ex.S.bits, None
    top = logp(model, ids, device).topk(k, -1)
    ex.S.bits = bits
    return top.values, top.indices


def rest(lp):
    return (1 - lp.exp().sum(-1)).clamp(min=1e-6).log()


def kl(model, ids, ref, device):
    lp, at = ref
    lq = logp(model, ids, device).gather(-1, at)
    return ((lp.exp() * (lp - lq)).sum(-1) + rest(lp).exp() * (rest(lp) - rest(lq))).mean()


# --------------------------------------------------------------------------- start values
def start(model, cfg, stats, learn, device, eps=1e-2):
    """Closed-form `diag` as theta; gamma and phi neutral."""
    ex.fit(model, cfg, stats, ("diag", "diag"), eps, "cpu")
    MAPS.clear()
    for side, store in enumerate((ex.S.mk, ex.S.mv)):
        for i, (m, _) in store.items():
            h, d = m.shape[0], m.shape[-1]
            p = {"theta": (m[:, 0].abs() * math.sqrt(d)).log()}  # m = H D and |H| = 1 / sqrt(d)
            if "c" in learn:
                p["gamma"] = torch.zeros(h)
            if "r" in learn:
                p["phi"] = torch.zeros(h, int(math.log2(d)), d // 2)
            MAPS[i, side] = {k: v.to(device).requires_grad_(True) for k, v in p.items()}
    ex.S.mk, ex.S.mv = {}, {}


def fisher_start(model, docs, device, draws=2):
    """theta from `balance` with g = gradient of the log-likelihood of labels drawn from the model (Fisher)."""
    global PROBE
    total, saved = {}, ex.S.bits
    ex.S.bits = [(4, 4)] * len(model.model.layers)  # any value but None: the probe returns x unquantized
    for ids in docs:
        for _ in range(draws):
            PROBE = {}
            lp = logp(model, ids, device)
            y = torch.multinomial(lp.detach().exp().cpu(), 1).to(device)
            (-lp.gather(-1, y).sum() / lp.shape[0] ** 0.5).backward()
            for key, seen in PROBE.items():
                # checkpointing runs a layer twice; the copy with a gradient is the one that counts
                for x, z in seen:
                    if z.grad is not None:
                        total[key] = total.get(key, 0) + torch.einsum("htl,hti->hli", x[0] ** 2, z.grad[0] ** 2).cpu()
            PROBE = None
    ex.S.bits = saved
    with torch.no_grad():
        for key, a in total.items():
            MAPS[key]["theta"].copy_(balance(a).to(device))


# --------------------------------------------------------------------------- training
def snapshot():
    return {k: {n: t.detach().cpu().clone() for n, t in p.items()} for k, p in MAPS.items()}


def restore(saved, device):
    for k, p in saved.items():
        MAPS[k] = {n: t.to(device).requires_grad_(True) for n, t in p.items()}


def train(model, train_docs, held_docs, device, epochs, accum=3, lr=0.02, topk=1024, log=print, save=None):
    refs = [teacher(model, ids, device, topk) for ids in train_docs + held_docs]
    tr, he = list(zip(train_docs, refs)), list(zip(held_docs, refs[len(train_docs):]))

    @torch.no_grad()
    def score(pairs):
        return float(np.mean([float(kl(model, ids, ref, device)) for ids, ref in pairs]))

    rates = {"theta": lr, "gamma": lr, "phi": lr / 2}
    opt = torch.optim.Adam([{"params": [p[n] for p in MAPS.values() if n in p], "lr": r} for n, r in rates.items() if any(n in p for p in MAPS.values())])
    updates = epochs * math.ceil(len(tr) / accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(updates, 1))
    rng = np.random.default_rng(0)
    history = [{"epoch": 0, "train": score(tr), "held": score(he)}]
    log(history[0], flush=True)
    best = (history[0]["held"], 0, snapshot())
    for epoch in range(1, epochs + 1):
        t0, order = time.time(), rng.permutation(len(tr))
        for i in range(0, len(tr), accum):
            group = order[i : i + accum]
            for j in group:  # one article at a time in memory
                (kl(model, *tr[j], device) / len(group)).backward()
            opt.step(), opt.zero_grad(), sched.step()
        row = {"epoch": epoch, "train": score(tr), "held": score(he), "seconds": round(time.time() - t0)}
        if not math.isfinite(row["held"]):
            raise RuntimeError(f"loss is not finite: {row}")
        history.append(row)
        log(row, flush=True)
        if row["held"] < best[0]:
            best = (row["held"], epoch, snapshot())
        if save:
            torch.save({"history": history, "best_epoch": best[1], "best": best[2], "last": snapshot()}, save)
    return history, best


def paired(a, b):
    d = 100 * (np.array(a) - np.array(b))
    half = 2.069 * d.std(ddof=1) / math.sqrt(len(d)) if len(d) == 24 else float("nan")  # t(23), 95%
    return f"{d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--model", choices=ex.MODELS, default="qwen3-1.7b")
    ap.add_argument("--bits", default="3,3", help="Key bits, Value bits in all layers")
    ap.add_argument("--learn", default="d", help="d = diagonal, c = clip factor, r = rotation angles")
    ap.add_argument("--start", choices=("diag", "fisher"), default="diag")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.check:
        return check()
    assert "d" in args.learn
    dev = json.loads(ex.DEV.read_text())
    ids = {s: [a["by_model"][args.model]["token_ids"] for a in dev[s]] for s in ("calibration", "tune", "validation")}
    fit_docs, held = ids["calibration"] + ids["tune"][:8], ids["tune"][8:]  # validation is only scored at the end
    model, cfg = ex.load(args.model, args.device)
    n, bits = cfg.num_hidden_layers, tuple(int(b) for b in args.bits.split(","))
    ex.S.bits = None
    refs = [teacher(model, x, args.device, 1024) for x in ids["validation"]]
    rows = {}

    @torch.no_grad()
    def put(name):  # KL is far less noisy than NLL (see research/explore_allocation.py); both on 24 validation articles
        rows[name] = {"nll": ex.nll(model, ids["validation"], args.device), "kl": [float(kl(model, x, r, args.device)) for x, r in zip(ids["validation"], refs)]}
        print(f"{name:6} NLL {np.mean(rows[name]['nll']):.4f}  KL {np.mean(rows[name]['kl']):.5f}", flush=True)

    def moments(docs):
        saved, ex.S.bits, ex.S.stats = ex.S.bits, None, {}
        ex.nll(model, docs, args.device)
        stats, ex.S.stats, ex.S.bits = ex.S.stats, None, saved
        return stats

    put("fp16")
    ex.S.bits = [bits] * n
    for kind in ("diag", "full"):  # closed forms on all 15 articles, scored by the untouched harness
        ex.fit(model, cfg, moments(ids["calibration"] + ids["tune"]), (kind, kind), 1e-2, args.device)
        put(kind)
    prepare(model)
    start(model, cfg, moments(fit_docs), args.learn, args.device)
    if args.start == "fisher":
        fisher_start(model, fit_docs, args.device)
    put("start")
    history, best = train(model, fit_docs, held, args.device, args.epochs, lr=args.lr, save=args.out)
    if args.epochs:
        put("last")
        restore(best[2], args.device)
        put("best")
    print("best epoch on held-out articles:", best[1])
    for k in [k for k in ("full", "start", "last", "best") if k in rows]:
        for what in ("nll", "kl"):
            print(f"{k:6} minus diag, 100 x {what.upper():3}, 95% t: {paired(rows[k][what], rows['diag'][what])}")
    if args.out:
        torch.save({"args": vars(args), "history": history, "best_epoch": best[1], "best": best[2], "scores": rows}, args.out)


# --------------------------------------------------------------------------- self-check
def check():
    """Tiny random Qwen3 with packed weights, on the CPU."""
    torch.set_num_threads(1)
    from transformers import AttentionInterface, Qwen3Config, Qwen3ForCausalLM
    from transformers.masking_utils import AttentionMaskInterface, eager_mask

    torch.manual_seed(0)
    AttentionInterface.register("kvx", ex.attention)
    AttentionMaskInterface.register("kvx", eager_mask)
    cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=False)
    model = Qwen3ForCausalLM._from_config(cfg, attn_implementation="kvx", dtype=torch.float32).eval().requires_grad_(False)
    for layer in model.model.layers:  # channels of very different size, as in real Keys and Values
        layer.self_attn.k_norm.weight.mul_(torch.randn(16).mul(1.2).exp())
        layer.self_attn.q_norm.weight.mul_(torch.randn(16).mul(1.2).exp() * 3)
        layer.self_attn.v_proj.weight.mul_(torch.randn(32).mul(1.2).exp()[:, None])
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):  # Q8 blocks of 32 weights
            w = mod.weight.reshape(mod.weight.shape[0], -1, 16)
            d = w.abs().amax(-1) / 127
            mod.packed = ex.Packed(torch.round(w / d[..., None]).to(torch.int8).flatten(1), d, None)
            mod.forward = mod.packed.linear
    docs = [torch.randint(0, 97, (96,)).tolist() for _ in range(6)]
    ex.S.stats = {}
    ex.nll(model, docs, "cpu")
    stats, ex.S.stats = ex.S.stats, None

    ex.S.bits = [(3, 3)] * 2
    x = torch.randn(1, 2, 40, 16) * torch.randn(16).exp()
    g = torch.zeros(2)
    for b in (2, 3, 4):
        assert torch.allclose(quant_ste(x, b, g), ex.quant(x, b), atol=1e-6), "values differ from the harness"
    print("ok  quantizer values equal the harness at 2, 3 and 4 bits")

    start(model, cfg, stats, "dcr", "cpu")
    before = ex.nll(model, docs, "cpu")
    maps = dict(MAPS)
    ex.fit(model, cfg, stats, ("diag", "diag"), 1e-2, "cpu")
    MAPS.clear()
    assert np.allclose(before, ex.nll(model, docs, "cpu"), atol=1e-5)
    with torch.no_grad():
        for p in maps.values():
            p["phi"].normal_(0, 0.3)
        for side, store in enumerate((ex.S.mk, ex.S.mv)):
            store.update({i: matrices(maps[i, side]) for i in range(2)})
    b = ex.nll(model, docs, "cpu")
    MAPS.update(maps)
    assert np.allclose(b, ex.nll(model, docs, "cpu"), atol=1e-4)
    ex.S.mk, ex.S.mv = {}, {}
    print("ok  factored maps equal the matrix maps of the harness, with and without rotation")

    plain = kl_grad(model, docs[0])
    for name, mod in model.named_modules():
        assert not hasattr(mod, "weight") or not mod.weight.requires_grad
    prepare(model)
    for a, c in zip(plain, kl_grad(model, docs[0])):
        assert torch.allclose(a, c, atol=1e-6, rtol=1e-3), (a - c).abs().max()
    print("ok  packed backward pass and checkpointing do not change the gradients")

    # The straight-through gradient is the exact gradient of the loss with the rounding residual (in steps) and the
    # clip choice held fixed. Finite differences must match that one, in float64.
    torch.manual_seed(1)
    y, w = (x[0] * 1.0).double(), torch.randn(2, 40, 16, dtype=torch.float64)
    p = {"theta": torch.randn(2, 16).double() * 0.3, "gamma": torch.randn(2).double() * 0.1, "phi": torch.randn(2, 4, 8).double() * 0.3}
    global had
    old, had = had, lambda d, device: ex.hadamard(d)
    z = enc(y, p)
    n, top = 4, z.abs().amax(-1, keepdim=True)
    clip = torch.stack([ex_err(z, top, c, n) for c in ex.CLIPS]).argmin(0)
    clip = torch.tensor(ex.CLIPS, dtype=torch.float64)[clip]
    s = top * clip / n * p["gamma"].exp()[:, None, None]
    r = (z / s).clamp(-n, n)
    res = torch.clamp(torch.floor(r), -n, n - 1) + 0.5 - r

    def frozen(q):
        z = enc(y, q)
        s = z.abs().amax(-1, keepdim=True) * clip / n * q["gamma"].exp()[:, None, None]
        return ((dec(s * ((z / s).clamp(-n, n) + res), q) - y) * w).pow(2).sum()

    leaf = {k: v.clone().requires_grad_(True) for k, v in p.items()}
    ((dec(quant_ste(enc(y, leaf), 3, leaf["gamma"]), leaf) - y) * w).pow(2).sum().backward()
    for k, v in p.items():
        for at in [tuple(int(torch.randint(0, m, ())) for m in v.shape) for _ in range(6)]:
            e = torch.zeros_like(v)
            e[at] = 1e-6
            fd = float(frozen({**p, k: v + e}) - frozen({**p, k: v - e})) / 2e-6
            assert abs(fd - float(leaf[k].grad[at])) < 1e-4 * (1 + abs(fd)), (k, at, fd, float(leaf[k].grad[at]))
    assert leaf["theta"].grad.sum(-1).abs().max() < 1e-9 * leaf["theta"].grad.abs().max() + 1e-9
    had = old
    print("ok  gradients equal finite differences of the loss with frozen residuals; scaling a head by a constant has gradient 0")

    a = torch.rand(3, 16, 16).double() ** 4
    t = balance(a, eps=0.0).double()
    off = a - torch.diag_embed(a.diagonal(dim1=-2, dim2=-1))
    bal = off * (2 * t[..., :, None] - 2 * t[..., None, :]).exp()
    assert torch.allclose(bal.sum(-1), bal.sum(-2), rtol=1e-4)
    u, v = torch.rand(16).double() + 0.1, torch.rand(16).double() + 0.1
    one = balance(torch.outer(u, v), eps=0.0).double()
    ref = (v / u).log() / 4
    assert torch.allclose(one, ref - ref.mean(), atol=1e-5)
    print("ok  balance() equalises row and column sums, and is the closed form for a rank-one matrix")

    start(model, cfg, stats, "d", "cpu")
    fisher_start(model, docs[:4], "cpu")
    assert all(torch.isfinite(p["theta"]).all() for p in MAPS.values())
    for learn in ("d", "dcr"):  # from a disturbed start, so that there is something to learn on a random model
        start(model, cfg, stats, learn, "cpu")
        torch.manual_seed(3)
        with torch.no_grad():
            for p in MAPS.values():
                p["theta"].add_(torch.randn_like(p["theta"]))
        h, best = train(model, docs[:4], docs[4:], "cpu", 15, accum=2, lr=0.1, topk=97, log=lambda *a, **k: None)
        print(f"ok  --learn {learn}: training KL {h[0]['train']:.5f} -> {h[-1]['train']:.5f}, held-out {h[0]['held']:.5f} -> {h[-1]['held']:.5f}")
        assert h[-1]["train"] < 0.8 * h[0]["train"]


def ex_err(z, top, c, n):
    s = top * c / n
    return ((torch.clamp(torch.floor(z / s), -n, n - 1) + 0.5) * s - z).pow(2).sum(-1, keepdim=True)


def kl_grad(model, ids):
    for p in MAPS.values():
        for t in p.values():
            t.grad = None
    kl(model, ids, teacher(model, ids, "cpu", 97), "cpu").backward()
    return [t.grad.clone() for p in MAPS.values() for t in p.values()]


if __name__ == "__main__":
    main()
