#!/usr/bin/env python3
"""EXPLORATORY: precision per token on top of the `stack` quantizer (position-averaged maps, shaped Keys, exact first token).

    OFFSET=0 python run_token_axis.py --model qwen3-1.7b --out DIR/p0 --articles 12                    # MPS
    OFFSET=3584 python run_token_axis.py --model qwen3-1.7b --out DIR/p3584 --articles 12
    python run_token_axis.py --model qwen3-1.7b --out DIR/long --articles 6 --length 4096 --arms ...   # articles of wiki.valid.raw
    python run_token_axis.py --model qwen3-1.7b --out DIR/profile --length 4096 --articles 6 --profile # attention^2 by age, no codes
    python run_token_axis.py --check                                                                   # CPU, no model file

The harness (folder STACK2) is imported and not edited. Score: KL from the unquantized cache per token, NLL, and KL per 64 positions.

Arm = QUANTIZER:RULE:MEAN[:OPTION...]. MEAN counts every token but the first, which is exact (`stack`) or like the others (`tdiag`)
in ALL arms of that quantizer, so arms of equal QUANTIZER and MEAN hold the same bytes at every moment, not only at the end.
RULE  u     one width; a mean between two integers gives the wider one to evenly spread tokens (static, no tags)
      pos   age ladder: greedy whole bits for damage(age) * error(bits), from the token's position alone; a stored token only loses bits
      new   only the newest block is raised, all older tokens count alike
      att   pos times sqrt(attention received so far / that of the tokens of the same age); 11 bits per token and layer are paid
OPTION fN   no token below N bits
      gS,P  guard: of every block that stops being the newest, the P percent with the highest signal S keep MEAN + 2 bits for
            ever, or what they have if that is less (the first block of a text never holds more than MEAN). S: att (past attention, per layer), nll (surprise), new (first use of a rare token id), rand (control).
            One tag bit per token and layer is paid.
      xnew, xold   take the ladder apart, NOT at equal bytes: xnew reads old tokens at floor(MEAN) bits and only the newest block from the
            ladder (what new tokens gain); xold keeps the newest block uniform at floor(MEAN) bits (what the cuts of old tokens cost).
            A stored token never gains bits, so with the newest block at MEAN no equal-byte ladder differs from the uniform cache.
      orig  a cut starts from the original vector, a bound that no cache reaches; default: from the decoded vector
      len   Key length correction x.Q(x) = x.x, written into the stored scale; for shaped Keys x'W Q(x) = x'W x, the metric of the rounding
      fix   quantize late: a memory of constant size, MEAN x the full length, filled at up to 8 bits first. Same bytes as MEAN only at the end
      late  all but the last 512 positions (the last block of a text up to 1024 tokens) read the exact cache, so the stored vectors were
            computed from clean reads. Compare `fix` and `late` in the last positions only
      bN    widths are set again every N tokens (default 64)
"""
import argparse, json, math, os, re, sys, time
from pathlib import Path

sys.dont_write_bytecode = True  # leaves the harness folder as it is
sys.path.insert(0, os.environ.get("STACK2", str(Path(__file__).resolve().parents[2] / "stack2")))
import torch
import torch.nn.functional as F

import explore_stack_alloc as sa

es, al, ex, A = sa.es, sa.al, sa.ex, sa.A
BLOCK = 64
# Damage of one token for one query by age in tokens, first token left out: cuts.py on tune0 and tune1 of Qwen3-1.7B, shaped Keys +
# Values, 3 bits, queries 256..511. From age 64 on it is flat; the sum over old tokens grew like their number to the power 0.2.
AGE = {0: 1.0, 1: 0.76, 2: 0.244, 4: 0.079, 8: 0.0252, 16: 0.0075, 32: 0.0032}
TAIL, TAIL_TOKENS, TAIL_POWER = 0.0011, 320, 0.2
# Relative squared error of the plain code at 1..8 bits on Gaussian vectors (algo-tokens/stats1.txt).
ERR = torch.tensor([0.362726, 0.116913, 0.035643, 0.010195, 0.002701, 0.000676, 0.000169, 0.000042], dtype=torch.float64)
QUANT = {"stack": ("tdiag", True, True), "tdiag": ("tdiag", False, False)}  # maps, shaped Keys, first token exact

ARMS = [f"{q}:u:{b}" for q in ("tdiag", "stack") for b in (2, 3, 4)] + [
    "stack:u:2.5", "stack:u:3.25", "stack:u:3.5",
    *(f"stack:{r}:{b}" for b in (2, 3, 4) for r in ("pos", "new")),
    *(f"stack:u:{b}" for b in (2.25, 3.125, 4.25)), "stack:pos:2.25:f2", "stack:pos:3.125:f3", "stack:pos:3.25:f3", "stack:pos:3.5:f3", "stack:pos:4.25:f4",
    "stack:pos:3.25:f3:xnew", "stack:pos:3.25:f3:xold", "stack:pos:3:xnew", "stack:pos:3:xold",
    "stack:pos:3:orig", *(f"stack:pos:{b}.25:f{b}:b16" for b in (2, 3, 4)), "stack:att:3.25:f3", "tdiag:pos:3:len",
    "stack:pos:3.25:f3:gatt,5", "stack:pos:3.25:f3:gnll,5", "stack:pos:3.25:f3:gnew,5", "stack:pos:3.25:f3:grand,5",
]  # fmt: skip
LONG = [  # --length above 512: one block of 64 at 8 bits costs 0.08 bits per value at 4096 tokens
    "stack:u:3", "stack:u:3.125", "stack:pos:3.125:f3", "stack:pos:3.125:f3:fix", "stack:u:3.125:late", "stack:pos:3.125:f3:late", "stack:u:4",
    "stack:pos:3.125:f3:len", "stack:u:2.125", "stack:pos:2.125:f2", "stack:pos:2.125:f2:fix", "tdiag:u:3",
]  # fmt: skip


class P:
    """The arm in use and what the rules may look at."""

    arm = None  # parsed arm, or None: unquantized
    signal = {}  # name -> value per token of this text, known when the token arrives
    used = guarded = None  # widths after every block of the last layer that ran, and its guarded tokens, for the checks
    profile = None


def parse(arm):
    q, rule, mean, *opts = arm.split(":")
    a = {"q": q, "rule": rule, "mean": float(mean), "floor": 1, "guard": None, "orig": False, "len": False, "fix": False, "late": False, "part": None, "block": BLOCK}
    for o in opts:
        if o in ("orig", "len", "fix", "late"):
            a[o] = True
        elif o in ("xnew", "xold"):
            a["part"] = o[1:]
        elif o[0] == "b":
            a["block"] = int(o[1:])
        elif o[0] == "f":
            a["floor"] = int(o[1:])
        else:
            assert o[0] == "g", o
            s, p = o[1:].split(",")
            a["guard"] = s, float(p) / 100
    assert rule in ("u", "pos", "new", "att") and q in QUANT
    return a


# --------------------------------------------------------------------------- widths
def fill(weight, total, low, high):
    """Whole bits that minimize sum(weight * ERR[bits]) with sum(bits) <= total and low <= bits <= high."""
    n = len(weight)
    left = int(total + 1e-6) - int(low.sum())
    assert left >= 0, "budget below the floor"
    step = torch.arange(2, 9)[None]  # ERR is convex, so the best steps of a token come in order
    gain = weight[:, None] * (ERR[:-1] - ERR[1:])
    gain = torch.where((step > low[:, None]) & (step <= high[:, None]), gain, torch.zeros_like(gain)).flatten()
    gain, at = torch.sort(gain, descending=True, stable=True)
    at = at[:left][gain[:left] > 0]
    return low + torch.zeros(n, dtype=torch.long).index_add_(0, at // 7, torch.ones_like(at))


def damage(t0, t1):
    """Expected damage of the tokens 0..t1 - 1 over the queries t0..t1 - 1, by age only."""
    w = torch.full((t1,), TAIL * (max(t1 - 64, TAIL_TOKENS) / TAIL_TOKENS) ** (TAIL_POWER - 1), dtype=torch.float64)
    for lag, x in AGE.items():
        w[lag : max(2 * lag, 1)] = x
    c = torch.cat([torch.zeros(1, dtype=torch.float64), w.cumsum(0)])
    i = torch.arange(t1)
    return c[t1 - i] - c[(t0 - i).clamp(min=0)]


def widths(a, t0, t1, cap, seen, guarded, layer, tag_bits):  # len(cap) is the full length
    """Bits of the tokens 0..t1 - 1 while the block t0..t1 is written. cap: bits they hold now (8 for new ones)."""
    first = int(QUANT[a["q"]][2])  # an exact first token is outside the budget
    i, mean, low_mean, block = torch.arange(t1), a["mean"], math.floor(a["mean"]), a["block"]
    if a["rule"] == "u":
        return low_mean + ((i * 0.6180339887498949) % 1 < mean - low_mean).long()
    age, w = t0 // block - i // block, damage(t0, t1)
    low, high = torch.full((t1,), a["floor"]), cap[:t1].clone()
    if t0:
        if a["rule"] == "new":
            w[:t0] = w[first:t0].mean()
        elif a["rule"] == "att":
            got = seen[:t0] / age[:t0] + 1e-9
            for g in range(1, int(age[0]) + 1):
                at = torch.nonzero(age[:t0] == g)[:, 0]
                at = at[at > 0]
                w[at] *= (got[at] / got[at].mean()).sqrt()
        if a["guard"]:  # the block that has just stopped being the newest
            name, share = a["guard"]
            s = seen[:t1] if name == "att" else P.signal[name][:t1].double()
            s = torch.where((age == 1) & (i > 0), s, torch.full_like(s, -math.inf, dtype=torch.float64))
            guarded[s.topk(round(share * block)).indices] = True
            low = torch.where(guarded[:t1], torch.full_like(low, low_mean + 2).minimum(high), low)
    w = w * (1 - 1e-6 * i / len(cap))  # ties: the oldest tokens are cut last, some of the first are attention sinks too
    total = min(8 * (t1 - first), mean * (len(cap) - first)) if a["fix"] else (mean - tag_bits) * (t1 - first)
    if not first and a["rule"] != "u":
        w[0] = 1e3  # `tdiag`: the first token is an attention sink and stays at 8 bits inside the budget
    else:
        w[0], low[0], high[0] = 0.0, 0, 0
    return fill(w, total, low, high)


# --------------------------------------------------------------------------- codes
def code(u, bits, side, layer, shape, length):
    """u [1, H, T, d] in mapped space."""
    y = al.shaped(u, bits, A.weight["tdiag"][layer], al.FLIPS) if shape and side == 0 else ex.quant(u, bits)
    if length and side == 0:
        w = u @ A.weight["tdiag"][layer] if shape else u
        y = y * ((w * u).sum(-1, keepdim=True) / (w * y).sum(-1, keepdim=True).clamp(min=1e-12))
    return y


def ladder(query, key, value, mask, scaling, layer):
    """Attention over a cache whose tokens lose bits while the text grows. The rules see only the past."""
    a, n, rep = P.arm, key.shape[2], query.shape[1] // key.shape[1]
    _, shape, first = QUANT[a["q"]]
    pairs = [store[layer] for store in (ex.S.mk, ex.S.mv)]
    source = [x @ m.transpose(-1, -2) for x, (m, _) in zip((key, value), pairs)]  # mapped originals
    now, plain = [torch.zeros_like(x) for x in source], [x.clone() for x in (key, value)]  # decoded: mapped, and mapped back
    if a["part"]:
        flat = [code(u, math.floor(a["mean"]), side, layer, shape, a["len"]) @ pairs[side][1].transpose(-1, -2) for side, u in enumerate(source)]
        for x, y in zip(flat, (key, value)):
            x[:, :, :1] = y[:, :, :1] if first else x[:, :, :1]
    values = 2 * key.shape[1] * key.shape[-1]
    tag_bits = (11 / values if a["rule"] == "att" else 0) + (1 / values if a["guard"] else 0)
    cap, held = torch.full((n,), 8), torch.zeros(n, dtype=torch.long)
    seen, guarded, out, used = torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.bool), [], []
    for t0 in range(0, n, a["block"]):
        t1 = min(t0 + a["block"], n)
        bits = widths(a, t0, t1, cap, seen, guarded, layer, tag_bits)
        change = bits != held[:t1]
        change[0] &= not first  # an exact first token stays as it came
        for b in bits[change].unique().tolist():
            for new in (True, False):
                at = torch.nonzero(change & (bits == b) & ((torch.arange(t1) >= t0) == new))[:, 0]
                if not len(at):
                    continue
                at = at.to(key.device)
                for side, origin in enumerate(source if new or a["orig"] else now):
                    y = code(origin.index_select(2, at), b, side, layer, shape, a["len"])
                    now[side].index_copy_(2, at, y)
                    plain[side].index_copy_(2, at, y @ pairs[side][1].transpose(-1, -2))
        held[:t1] = cap[:t1] = bits
        used.append(bits)
        clean = a["late"] and t1 <= n - (512 if n > 1024 else a["block"])
        k, v = (x[:, :, :t1] for x in ((key, value) if clean else plain))
        if a["part"]:
            k, v = (torch.cat([o[:, :, :t0], x[:, :, t0:t1]] if a["part"] == "new" else [x[:, :, :t0], o[:, :, t0:t1]], 2) for x, o in zip((k, v), flat))
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        scores = query[:, :, t0:t1] @ k.transpose(2, 3) * scaling + mask[:, :, t0:t1, :t1]
        probs = torch.softmax(scores, dim=-1)
        out.append(probs @ v)
        if a["rule"] == "att" or a["guard"] and a["guard"][0] == "att":
            seen[:t1] += probs.sum((0, 1, 2)).cpu().double()
    P.used, P.guarded = used, guarded
    return torch.cat(out, 2)


LAGS = (0, 1, 4, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


def exact(query, key, value, mask, scaling, layer):
    """Unquantized attention in blocks, so that long texts fit; with P.profile, sums attention^2 by age and query position."""
    rep, n, out = query.shape[1] // key.shape[1], key.shape[2], []
    k, v = (x.repeat_interleave(rep, 1) for x in (key, value))
    for t0 in range(0, n, 512):
        t1 = min(t0 + 512, n)
        p = torch.softmax(query[:, :, t0:t1] @ k[:, :, :t1].transpose(2, 3) * scaling + mask[:, :, t0:t1, :t1], -1)
        out.append(p @ v[:, :, :t1])
        if P.profile is not None:
            s = p[0].pow(2).sum(0)  # [queries, tokens]
            age = torch.arange(t0, t1, device=p.device)[:, None] - torch.arange(t1, device=p.device)[None]
            row = [float(s[:, 0].sum())] + [float((s[:, 1:] * ((age[:, 1:] >= lo) & (age[:, 1:] < hi))).sum()) for lo, hi in zip(LAGS, LAGS[1:])]
            P.profile.setdefault(str(layer), []).append([x / (t1 - t0) for x in row])
    return torch.cat(out, 2)


INNER = ex.attention


def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    if ex.S.stats is not None:
        return INNER(module, query, key, value, attention_mask, scaling, **kw)
    if attention_mask is None:
        t = query.shape[2]
        attention_mask = torch.full((t, t), -torch.inf, device=query.device).triu(1)[None, None]
    f = exact if P.arm is None else ladder
    return f(query, key, value, attention_mask, scaling, module.layer_idx).transpose(1, 2).contiguous(), None


ex.attention = attention  # before ex.load, which registers it with the model


# --------------------------------------------------------------------------- texts and scoring
def set_signals(ids, nll):
    """All four are known when the token arrives: nll[j] is the loss of token j given its past."""
    seen, new = set(), []
    for t in ids:
        new.append(0.0 if t in seen else 1.0 + t)  # merge order of the tokenizer: a higher id is a rarer token
        seen.add(t)
    P.signal = {"nll": nll, "new": torch.tensor(new), "rand": torch.rand(len(ids), generator=torch.Generator().manual_seed(len(ids)))}


def long_texts(model_key, n, count):
    """First n tokens of the articles of wiki.valid.raw that are long enough. The sealed splits use only wiki.train.raw."""
    from transformers import AutoTokenizer

    text = (ex.ROOT / "benchmarks/corpora/wikitext-2-raw-v1/wikitext-2-raw/wiki.valid.raw").read_text(encoding="utf-8")
    at = [m.start() for m in re.finditer(r"^ = [^=\n].* = \n", text, re.M)] + [len(text)]
    tok = AutoTokenizer.from_pretrained(ex.ROOT / ex.MODELS[model_key][0], local_files_only=True)
    docs = [d for a, b in zip(at, at[1:]) if len(d := tok.encode(text[a:b].strip(), add_special_tokens=False)) >= n]
    assert len(docs) >= count, f"only {len(docs)} articles have {n} tokens"
    return [d[:n] for d in docs[:count]]


@torch.no_grad()
def score(model, docs, arms, maps, device, path):
    done = json.loads(path.read_text()) if path.exists() else {"status": "exploratory", "offset": es.OFFSET, "rows": []}
    assert done["offset"] == es.OFFSET, f"{path} was made at other positions"
    head = lambda h: torch.log_softmax(model.lm_head(h).float(), -1)  # noqa: E731
    for n, ids in enumerate(docs):
        if n == len(done["rows"]):
            done["rows"].append({})
        row = done["rows"][n]
        todo = [a for a in arms if a not in row]
        if not todo:
            continue
        t0, x = time.time(), torch.tensor([ids], device=device)
        states = lambda: model.model(input_ids=x, use_cache=False).last_hidden_state[0, :-1]  # noqa: E731
        P.arm, ex.S.bits = None, None
        ref, y = states(), x[0, 1:]
        nll = torch.cat([F.nll_loss(head(h), t, reduction="none") for h, t in zip(ref.split(512), y.split(512))]).cpu()
        set_signals(ids, torch.cat([torch.zeros(1), nll]))
        row.setdefault("f16", [0.0, float(nll.mean()), []])
        for name in todo:
            P.arm = parse(name)
            ex.S.mk, ex.S.mv = maps[QUANT[P.arm["q"]][0]]
            ex.S.code, ex.S.clip = "mid", True
            got, kl, loss = states(), [], []
            for r, g, t in zip(ref.split(512), got.split(512), y.split(512)):  # in pieces: 4096 x vocabulary does not fit twice
                r, g = head(r), head(g)
                kl.append((r.exp() * (r - g)).sum(-1).cpu())
                loss.append(F.nll_loss(g, t, reduction="none").cpu())
            kl = torch.cat(kl)
            row[name] = float(kl.mean()), float(torch.cat(loss).mean()), [float(b.mean()) for b in kl.split(64)]
            part = path.with_suffix(".part")
            part.write_text(json.dumps(done), encoding="utf-8")
            part.replace(path)
        P.arm = None
        print(f"article {n}: {len(todo)} arms, {time.time() - t0:.0f}s", flush=True)
    return done


# --------------------------------------------------------------------------- check
def check():
    from transformers import AttentionInterface, Qwen3Config, Qwen3ForCausalLM
    from transformers.masking_utils import AttentionMaskInterface, eager_mask
    import tempfile

    torch.manual_seed(0)
    torch.set_num_threads(1)
    H, n, d = 2, 320, 32
    r = torch.randn(H, d, d, dtype=torch.float64) * torch.linspace(0.3, 2, d)
    w = ex.shrink(r @ r.transpose(-1, -2) / d, 1e-2)
    pair = tuple(t.float() for t in ex.transform("diag", torch.eye(d, dtype=torch.float64).expand(H, d, d), w, 1e-2))
    ex.S.mk, ex.S.mv, ex.S.code, ex.S.clip = {0: pair, 1: pair}, {0: pair, 1: pair}, "mid", True
    A.weight["tdiag"] = {i: (w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]).float() for i in (0, 1)}
    q, k, v = torch.randn(1, 2 * H, n, d), torch.randn(1, H, n, d), torch.randn(1, H, n, d)
    ids = torch.randint(0, 99, (n,)).tolist()
    set_signals(ids, torch.rand(n))
    mask = torch.full((n, n), -torch.inf).triu(1)[None, None]

    def run(arm, q=q, k=k, v=v):
        P.arm = arm and parse(arm)
        return (ladder if arm else exact)(q, k, v, mask, d**-0.5, 0)

    # 1. the ladder code at one width is the harness's own uniform arm
    A.kind, A.shape, A.first = "tdiag", True, True
    kq, vq = (sa.coded(x, 3, pair, s).repeat_interleave(2, 1) for s, x in ((0, k), (1, v)))
    want = torch.softmax(q @ kq.transpose(2, 3) * d**-0.5 + mask, -1) @ vq
    assert torch.allclose(run("stack:u:3"), want, atol=1e-5)
    ref = run(None)
    err = {}
    for arm in ARMS + LONG + ["stack:pos:2.5", "stack:pos:3:grand,10"]:
        a = parse(arm)
        got, used, first = run(arm), P.used, int(QUANT[a["q"]][2])
        err[arm] = float((got - ref)[:, :, -64:].pow(2).mean())
        pay = (11 if a["rule"] == "att" else 0) + (1 if a["guard"] else 0)
        for j, u in enumerate(used):  # 2. same bytes at every moment, 3. a width never grows
            limit = (a["mean"] - pay / (2 * H * d)) * (len(u) - first)
            total = int(u[first:].sum())
            slack = 3 if a["rule"] == "u" else 1  # evenly spread wider tokens cannot be exact at every moment
            if a["fix"]:
                limit = min(8 * (len(u) - first), a["mean"] * (n - first))
            assert total <= limit + (slack if a["rule"] == "u" else 1e-6) and total >= limit - slack, (arm, j, total, limit)
            assert j == 0 or bool((u[: len(used[j - 1])] <= used[j - 1]).all()), (arm, j, "a width grew")
            assert int(u[first:].min()) >= a["floor"]
        if a["guard"]:  # 4. the guarded share keeps its bits to the end
            m, at = math.floor(a["mean"]) + 2, torch.nonzero(P.guarded)[:, 0].tolist()
            assert len(at) == round(a["guard"][1] * 64) * (n // 64 - 1) > 0
            assert all(used[-1][t] >= min(m, used[t // 64][t]) for t in at), arm
        q2, k2, v2 = (torch.cat([x[:, :, :192], torch.randn_like(x[:, :, 192:])], 2) for x in (q, k, v))
        assert torch.allclose(run(arm, q2, k2, v2)[:, :, :192], got[:, :, :192], atol=1e-5), (arm, "looks ahead")  # 5.
    ref = run(None)
    for arm in ("u:3", "pos:3"):
        x, y = run(f"stack:{arm}:late"), run(f"stack:{arm}")
        assert torch.allclose(x[:, :, :-64], ref[:, :, :-64], atol=1e-5) and torch.allclose(x[:, :, -64:], y[:, :, -64:], atol=1e-5), arm
    u, x, y, z = (run(f"stack:{r}") for r in ("u:3", "pos:3:xnew", "pos:3:xold", "pos:3"))
    assert torch.equal(x[:, :, :64], z[:, :, :64]) and torch.allclose(y[:, :, :64], u[:, :, :64], atol=1e-5) and not torch.allclose(y[:, :, 64:], u[:, :, 64:], atol=1e-3)
    # 6. whole path with a tiny model: scoring in pieces, resuming, blocks of `exact`
    AttentionInterface.register("kvx", ex.attention)
    AttentionMaskInterface.register("kvx", eager_mask)
    cfg = Qwen3Config(vocab_size=99, hidden_size=32, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=d, attn_implementation="kvx")
    model = Qwen3ForCausalLM(cfg).eval()
    docs, maps = [torch.randint(0, 99, (600,)).tolist() for _ in range(2)], {"tdiag": (ex.S.mk, ex.S.mv)}
    arms = ["stack:u:2", "stack:pos:2", "stack:pos:3:gatt,5"]
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        one = score(model, docs, arms, maps, "cpu", Path(tmp) / "a.json")
        score(model, docs[:1], arms[:2], maps, "cpu", Path(tmp) / "b.json")
        two = score(model, docs, arms, maps, "cpu", Path(tmp) / "b.json")
        assert json.loads(json.dumps(one)) == json.loads(json.dumps(two)), "resuming changes the result"
    with torch.no_grad():
        x = torch.tensor([docs[0]])
        P.arm = None
        a = torch.log_softmax(model(input_ids=x).logits[0, :-1], -1)
        P.arm = parse(arms[0])
        b = torch.log_softmax(model(input_ids=x).logits[0, :-1], -1)
    assert abs(float((a.exp() * (a - b)).sum(-1).mean()) - one["rows"][0][arms[0]][0]) < 1e-6
    P.arm, P.profile = None, {}
    with torch.no_grad():
        model(input_ids=x)
    assert len(P.profile["0"]) == 2 and len(P.profile["0"][0]) == len(LAGS)
    P.profile = None
    print("token-axis self-check passed;", len(ARMS), "+", len(LONG), "arms")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen3-1.7b")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--articles", type=int, default=12)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--arms", nargs="+", help="default: ARMS, or LONG for --length above 512")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        return check()
    args.arms = args.arms or (ARMS if args.length == 512 else LONG)
    [parse(a) for a in args.arms]
    out = args.out / args.model
    out.mkdir(parents=True, exist_ok=True)
    dev = json.loads(ex.DEV.read_text(encoding="utf-8"))
    ids = {s: [a["by_model"][args.model]["token_ids"] for a in dev[s]] for s in ("calibration", "tune", "validation")}
    docs = ids["validation"][: args.articles] if args.length == 512 else long_texts(args.model, args.length, args.articles)
    model, cfg = ex.load(args.model, "mps")
    if args.profile:
        ex.S.offset, P.profile, rows = es.OFFSET, {}, []
        for d in docs:
            with torch.no_grad():
                model.model(input_ids=torch.tensor([d], device="mps"), use_cache=False)
            rows.append(P.profile)
            P.profile = {}
        text = json.dumps({"lags": LAGS, "query_block": 512, "columns": "first token, then attention^2 summed over the tokens of each age bin", "rows": rows})
        return (out / f"profile_{args.length}.json").write_text(text, encoding="utf-8")
    length = args.length
    es.KINDS = ("tdiag",)
    if length > 512:  # all_maps averages over the positions 0..OFFSET + 511
        keep, es.OFFSET = es.OFFSET, es.OFFSET + length - 512
    maps = es.all_maps(model, cfg, ids, "mps")
    if length > 512:
        es.OFFSET = ex.S.offset = keep
    score(model, docs, args.arms, maps, "mps", out / f"arms_{length}.json")


if __name__ == "__main__":
    main()
