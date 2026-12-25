#!/usr/bin/env python3
"""EXPLORATORY: real tasks with free-running greedy generation from the cache codes behind our KL numbers.

    python run_tasks.py --check codes | tasks | run | stats       # CPU, tiny random models, one part at a time
    python run_tasks.py --plan                                    # items and hours, from the constants below
    python run_tasks.py --out pilot.jsonl --arms exact tcq@2 tcqw@2 wmean_r@2 tdiag@4 --tasks kv:2@4096 gsm --contexts 5 --questions 64
    python run_tasks.py --analyze pilot.jsonl [--pairs wmean_r@2,tcqw@2 ...]

Arms: exact, or NAME@BITS / NAME@KEYBITS,VALUEBITS with any arm of latent_arm.py / published_arms.py that codes each token alone and
has no shared code (tcq, tcqw, mean, wmean, wmean_n, wmean_r, tdiag, white_v, wush_pos, turbo ...). The codes come from pa.quantized.
Cache: the prompt runs once with exact Keys and Values and is then coded (--fill coded: every prompt token already reads codes). Each later
token reads codes of all earlier tokens and its own exact Key and Value (regime s1n1, first token exact), and is then coded itself.
Tasks: kv, vt, agg of eval-design/long_tasks.py as TASK:LEVEL@TOKENS, several questions per context; gsm = GSM8K, 8 worked examples."""
import argparse, collections, contextlib, copy, functools, json, math, random, re, sys, tempfile, time  # noqa: E401
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "round5"), str(HERE.parent / "eval-design")]
import latent_arm as la  # noqa: E402
import long_tasks as lt  # noqa: E402

pa, rel, ex = la.pa, la.rel_arms, la.pa.ex
R, GSM = rel.R, ex.ROOT / "benchmarks/corpora/gsm8k/test.jsonl"
SHOTS, NEW_GSM, CHUNK = 8, 320, 256
for name in [n for n, r in la.ARMS.items() if r]:  # shared codes need all layers of a token before it can be stored: not built here
    del pa.ARMS[name]
    if la.ARMS[name] > 64:  # rank 64 stays, so that the fit never sees an empty basis
        del la.ARMS[name]


# --------------------------------------------------------------------------- cache
class G:
    cache = None  # the cache that the running pass reads and fills; None: the harness works as always
    table = None  # position of every vector that is being coded
    block = 128  # Keys whose weights are built at once; memory only
    own = "coded"  # what the weight of a token's own Query is computed from (wmean_r): the coded cache, or `raw` as in the KL runs


class Cache:
    "kv[layer] = (Keys, Values) [batch, heads, tokens, d] as later tokens see them. A child reads its parent and stores its own tokens."

    def __init__(self, arm=None, parent=None, weigh=False, dtype=torch.float32):
        self.arm, self.parent, self.dtype, self.kv, self.wq = arm, parent, dtype, {}, {}
        self.weigh = weigh or bool(arm) and arm[0] in rel.NEW and bool(rel.NEW[arm[0]][1])
        self.raw = {} if arm and G.own == "raw" else None  # uncoded copy, read only by the weight of the own Query
        self.pos = self.ok = None  # positions of the running chunk (on the CPU); False marks padding

    def pieces(self, i, raw=False):
        mine = (self.raw if raw and self.raw is not None else self.kv).get(i)
        return (self.parent.pieces(i, raw) if self.parent else []) + ([mine] if mine else [])

    def add(self, store, i, *new):
        new = tuple(x.to(self.dtype) for x in new)
        store[i] = tuple(torch.cat(p, 2) for p in zip(store[i], new)) if i in store else new

    def fork(self):
        c = copy.copy(self)
        c.kv, c.raw = dict(self.kv), None if self.raw is None else dict(self.raw)
        return c

    def select(self, rows):
        for store in (self.kv, self.raw or {}):
            store.update({i: tuple(x[rows] for x in p) for i, p in store.items()})
        self.pos, self.ok = self.pos[rows], None if self.ok is None else self.ok[rows]


def read(q, past, k, v, kc, vc, ok, scaling):
    "Queries [B, heads, rep, T, d] read `past`, the codes kc, vc of earlier tokens of the chunk, and k, v of their own token."
    up, T, at, y = (lambda x: x[:, :, None].float()), q.shape[3], 0, 0.0
    t = torch.arange(T, device=q.device)
    s = q @ up(kc).mT
    if kc is not k:
        s = torch.where(t[:, None] == t, q @ up(k).mT, s)
    s = torch.cat([*(q @ up(a).mT for a, _ in past), s.masked_fill(t > t[:, None], -math.inf)], -1) * scaling
    if ok is not None:
        s = torch.cat([s[..., : -ok.shape[1]], s[..., -ok.shape[1] :].masked_fill(~ok[:, None, None, None], -math.inf)], -1)
    p = torch.softmax(s, -1)
    for _, b in (*past, (kc, vc)):
        y, at = y + p[..., at : at + b.shape[2]] @ up(b), at + b.shape[2]
    own = p[..., -T:].diagonal(dim1=-2, dim2=-1)
    return (y if kc is k else y + own[..., None] * up(v - vc)), own


def code(arm, side, i, x, pos, wq):
    "What later tokens read instead of x [B, heads, T, d]. wq: Queries times the root of their own weight."
    if int(pos[0, 0]) == 0:  # the first token of a text stays exact
        rest = [] if x.shape[2] == 1 else [code(arm, side, i, x[:, :, 1:], pos[:, 1:], None if wq is None else wq[:, :, 1:])]
        return torch.cat([x[:, :, :1], *rest], 2)
    (B, _, T, _), flat = x.shape, lambda t: t.transpose(0, 1).flatten(1, 2)[None].float()
    n, wq = B * T, x if wq is None else flat(wq)
    G.table, la.L.z, R.block, R.own[i] = pos.flatten(), x.new_zeros(n, 1), G.block, torch.ones(wq.shape[1], n, device=x.device)
    y = pa.quantized(arm[0], flat(x), arm[1 + side], side, i, torch.arange(n, device=x.device), wq)
    G.table = None
    return y[0].unflatten(1, (B, T)).transpose(0, 1)


def attention(module, query, key, value, mask, scaling, dropout=0.0, **kw):
    c, i = G.cache, module.layer_idx
    if c is None:
        return G.inner(module, query, key, value, mask, scaling)
    q, T, y, wq, kc, vc = query.unflatten(1, (key.shape[1], -1)), key.shape[2], None, None, key, value
    if c.weigh:  # rel_arms.scan for the newest tokens: a_tt^2 |(v_t - o_t) Wo|^2
        y, a = read(q, c.pieces(i, raw=True), key, value, key, value, c.ok, scaling)
        e, g = value[:, :, None] - y, R.G[i].to(q.device).unflatten(0, (key.shape[1], -1))
        wq = (q * (a * a * ((e @ g) * e).sum(-1).clamp(min=0)).sqrt()[..., None]).flatten(1, 2)
    if c.arm:
        kc, vc = (code(c.arm, side, i, x, c.pos, wq) for side, x in enumerate((key, value)))
    if y is None or c.arm and (T > 1 or c.raw is not None):  # one token alone has read the codes and itself already
        y = read(q, c.pieces(i), key, value, kc, vc, c.ok, scaling)[0]
    c.add(c.kv, i, kc, vc)
    if c.raw is not None:
        c.add(c.raw, i, key, value)
    if c.weigh and not c.arm:
        c.add(c.wq, i, wq)
    return y.flatten(1, 2).transpose(1, 2).contiguous(), None


def fit(model, cfg, windows, n, device, stats=None):
    "Statistics and maps of the harness, then our attention in front of it. n: tokens of the texts that will be read."
    if stats is None:
        ex.S.rotary = ex.rotary_table(model)
        stats = pa.statistics(model, windows, device)
        if ex.attention is not attention:
            G.inner = ex.attention
            rel.fitted = functools.lru_cache(maxsize=None)(rel.fitted)  # solved once per layer, not at every token
        rel.fitted.cache_clear()
        real = ex.S.rotary
        ex.S.rotary = lambda i, pos, dev: real(i, pos if G.table is None else G.table[pos.cpu()], dev)
        ex.attention = attention
    pa.fit_maps(model, cfg, stats, n, device)
    return stats


# --------------------------------------------------------------------------- running a model on a cache
@torch.no_grad()
def step(model, c, ids, pos, ok=None):
    "Hidden states of the tokens ids [B, T]; c is extended by them."
    c.pos = pos
    if ok is not None or c.ok is not None:
        old = c.ok if c.ok is not None else ok[:, :0]
        c.ok = torch.cat([old, torch.ones_like(ids, dtype=torch.bool) if ok is None else ok], 1)
    G.cache = c
    try:
        return model.model(input_ids=ids, position_ids=pos.to(ids.device), use_cache=False).last_hidden_state
    finally:
        G.cache = None


def prefill(model, ids, device, arm=None, weigh=False, dtype=torch.float32):
    c, h = Cache(arm, None, weigh, dtype), []
    for a in range(0, len(ids), CHUNK):
        part = torch.tensor([ids[a : a + CHUNK]], device=device)
        h.append(step(model, c, part, torch.arange(a, a + part.shape[1])[None])[:, -1:])
    c.size = len(ids)
    return c, h[-1]


@torch.no_grad()
def encode(exact, arm):
    "The codes of a prompt that ran with exact Keys and Values."
    if not arm:
        return exact
    c, pos = Cache(arm, None, False, exact.dtype), torch.arange(exact.size)[None]
    for i, pair in exact.kv.items():
        c.add(c.kv, i, *(code(arm, side, i, x, pos, exact.wq[i][0] if c.weigh else None) for side, x in enumerate(pair)))
    c.size, c.raw = exact.size, exact.kv if G.own == "raw" else None
    return c


def ask(model, prefix, asks, device):
    "All questions behind one shared prefix, padded on the left. Returns the cache and the logits of the first new token."
    width = max(map(len, asks))
    pad = torch.tensor([width - len(a) for a in asks])[:, None]
    ids = torch.tensor([[0] * (width - len(a)) + a for a in asks], device=device)
    at, c = torch.arange(width)[None] - pad, Cache(prefix.arm, prefix, False, prefix.dtype)
    h = step(model, c, ids, prefix.size + at.clamp(min=0), (at >= 0).to(device) if pad.any() else None)
    return c, model.lm_head(h[:, -1]).float()


def greedy(model, c, logits, new, banned=(), stop=None):
    out, live = [[] for _ in logits], list(range(len(logits)))
    for n in range(new):
        logits[:, list(banned)] = -math.inf
        t = logits.argmax(-1)
        for row, x in zip(live, t.tolist()):
            out[row].append(x)
        if n == new - 1:
            break
        if stop and n % 8 == 7:
            on = [j for j, row in enumerate(live) if not stop(out[row])]
            if not on:
                break
            if len(on) < len(live):
                live, t = [live[j] for j in on], t[on]
                c.select(on)
        logits = model.lm_head(step(model, c, t[:, None], c.pos[:, -1:] + 1)[:, -1]).float()
    return out


def gold_nll(model, c, logits, golds):
    "Mean negative log-probability per token of the right answers (equal lengths), from the same cache."
    y, all_logits = torch.tensor(golds, device=logits.device), logits[:, None]
    if y.shape[1] > 1:
        n = y.shape[1] - 1
        h = step(model, c, y[:, :-1], c.pos[:, -1:] + 1 + torch.arange(n)[None])
        all_logits = torch.cat([all_logits, model.lm_head(h).float()], 1)
    return (-torch.log_softmax(all_logits, -1).gather(-1, y[..., None])[..., 0].mean(-1)).tolist()


# --------------------------------------------------------------------------- tasks
def number(text):
    m = re.search(r"####\s*\$?(-?[\d,]*\.?\d+)", text)
    return float(m[1].replace(",", "")) if m else None


def gsm_prompts(enc, count, batch):
    """Worked examples (never scored), then questions in a fixed random order, so a run can be stopped early or extended; blocks of
    8 batches are sorted by length to keep the padding small."""
    rows = [json.loads(s) for s in GSM.read_text(encoding="utf-8").splitlines()]
    order = random.Random(0).sample(range(len(rows)), len(rows))
    clean = lambda s: re.sub(r"<<[^>]*>>", "", s)  # noqa: E731
    shots = "".join(f"Question: {rows[i]['question']}\nAnswer: {clean(rows[i]['answer'])}\n\n" for i in order[:SHOTS])
    use = [(i, enc(f"Question: {rows[i]['question']}\nAnswer:"), number(rows[i]["answer"])) for i in order[SHOTS : SHOTS + count]]
    blocks = [sorted(use[a : a + 8 * batch], key=lambda r: len(r[1])) for a in range(0, len(use), 8 * batch)]
    return enc(shots), [b[a : a + batch] for b in blocks for a in range(0, len(b), batch)]


def parse(arm):
    if arm == "exact":
        return None
    name, bits = arm.split("@")
    k, v = (int(b) for b in (bits.split(",") * 2)[:2])
    assert pa.ARMS[name][0] in ("ours", "wush", "turbo"), f"{name} does not code every token alone"
    return name, k, v


def dense(model):
    "Unpacks the weights once (FP32, 4 bytes per weight) instead of at every token."
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear) and isinstance(getattr(mod, "packed", None), ex.Packed):
            w = mod.packed.rows(slice(None))
            mod.packed, mod.forward = pa.Dense(w), lambda x, w=w: x @ w.T


def run(args):
    from transformers import AutoTokenizer

    dev = args.device
    tok = AutoTokenizer.from_pretrained(ex.ROOT / ex.MODELS[args.model][0], local_files_only=True)
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    sets = json.loads(ex.DEV.read_text(encoding="utf-8"))
    joined = sum((a["by_model"][args.model]["token_ids"] for s in ("calibration", "tune") for a in sets[s]), [])
    windows = [w for w in (joined[a : a + pa.FIT] for a in range(0, len(joined), pa.FIT)) if len(w) > pa.BLOCK]
    model, cfg = ex.load(args.model, dev)
    arms, G.own = {a: parse(a) for a in args.arms}, args.own
    weigh = any(a and a[0] in rel.NEW and rel.NEW[a[0]][1] for a in arms.values())
    eos = getattr(model.generation_config, "eos_token_id", None) if getattr(model, "generation_config", None) else None
    ends = {t for t in [tok.eos_token_id, *tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]), *(eos if isinstance(eos, list) else [eos])] if t is not None}
    done = {(r["arm"], r["task"], r["level"], r["ctx"], r["context"]) for r in map(json.loads, args.out.read_text().splitlines()) if "arm" in r} if args.out.exists() else set()
    stats, state = None, {"n": 0}

    def maps(n):
        nonlocal stats
        if state["n"] != n:
            t0 = time.time()
            stats = fit(model, cfg, windows, n, dev, stats)
            if args.dense and state["n"] == 0:
                dense(model)
                if dev == "mps":
                    torch.mps.empty_cache()
            state["n"] = n
            print(f"maps for {n} tokens: {time.time() - t0:.0f}s", flush=True)

    def wait():
        if dev == "mps":
            torch.mps.synchronize()
        return time.time()

    def exact(ids):
        t0 = wait()
        dtype = torch.float32 if len(ids) <= 4096 else torch.float16  # FP32 as in the KL runs while the memory allows it: 0.94 GB for 4,096 tokens, three such copies
        c = prefill(model, ids, dev, parse(arm) if args.fill == "coded" else None, weigh and args.fill == "exact", dtype)[0]
        return c, wait() - t0

    def save(rows, name, text):
        f.write("".join(json.dumps({"model": args.model, "arm": name, "fill": args.fill, **r}) + "\n" for r in rows))
        f.flush()
        print(f"{text} {name:12} {sum(r['hit'] for r in rows)}/{len(rows)}", {k: v for k, v in rows[0].items() if k.endswith("_s")}, flush=True)

    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps({"meta": {k: str(v) for k, v in vars(args).items()}, "torch": torch.__version__}) + "\n")
        for task in [t for t in args.tasks if t != "gsm"]:  # retrieval: all arms of a context before the next one
            kind, level, ctx = re.fullmatch(r"(\w+):(\d)@(\d+)", task).groups()
            level, ctx = int(level), int(ctx)
            assert args.model != "phi4-mini" or ctx <= 4096, "Phi-4-mini changes its rotary factors at 4,096 tokens: not handled here"
            maps(ctx)
            for seed in range(args.seed0, args.seed0 + args.contexts):
                body, qs = lt.build(kind, level, seed, enc, ctx - lt.RESERVE, args.per_context)
                asks, golds = [enc(q["ask"]) for q in qs], [enc(q["gold"]) for q in qs]
                base = None
                for arm, spec in arms.items():
                    if (arm, kind, level, ctx, seed) in done:
                        continue
                    if base is None or args.fill == "coded":
                        base, prefill_s = exact(body)
                    t0 = wait()
                    prefix = base if args.fill == "coded" else encode(base, spec)
                    t1, rows = wait(), []
                    for a in range(0, len(qs), args.batch):
                        c, logits = ask(model, prefix, asks[a : a + args.batch], dev)
                        nll = gold_nll(model, c.fork(), logits, golds[a : a + args.batch])
                        out = greedy(model, c, logits, lt.NEW[kind](lt.LEVELS[kind][level]), ends)
                        for q, o, x in zip(qs[a:], out, nll):
                            text = tok.decode(o)
                            rows.append({"task": kind, "level": level, "ctx": ctx, "context": seed, "q": len(rows), "gold": q["gold"], "depth": q["depth"], "out": text, "hit": lt.hit(kind, q["gold"], text), "nll": x})
                    times = {"prefill_s": round(prefill_s, 1), "code_s": round(t1 - t0, 1), "answer_s": round(wait() - t1, 1)}
                    save([r | times for r in rows], arm, f"{task} context {seed}")
                    del prefix
                    if dev == "mps":
                        torch.mps.empty_cache()
        if "gsm" in args.tasks:
            maps(2048)
            shots, batches = gsm_prompts(enc, args.questions, args.batch)
            stop = lambda t: bool(ends & set(t)) or bool(re.search(r"####[^\n]*\n|Question:", tok.decode(t)))  # noqa: E731
            base, ready = None, {}
            for b, part in enumerate(batches):
                for arm, spec in arms.items():
                    todo = [r for r in part if (arm, "gsm", 0, 0, r[0]) not in done]
                    if not todo:
                        continue
                    if arm not in ready:
                        base = exact(shots)[0] if base is None or args.fill == "coded" else base
                        ready[arm] = base if args.fill == "coded" else encode(base, spec)
                    t0 = wait()
                    c, logits = ask(model, ready[arm], [r[1] for r in todo], dev)
                    out = greedy(model, c, logits, args.new, stop=stop)
                    spent, rows = round(wait() - t0, 1), []
                    for (at, _, gold), o in zip(todo, out):
                        o = o[: next((j for j, t in enumerate(o) if t in ends), len(o))]
                        text = tok.decode(o).split("Question:")[0]
                        rows.append({"task": "gsm", "level": 0, "ctx": 0, "context": at, "q": 0, "gold": gold, "out": text, "new": len(o), "hit": number(text) == gold, "nll": None, "answer_s": spent})
                    save(rows, arm, f"gsm batch {b}, {sum(r['new'] for r in rows)} tokens")


# --------------------------------------------------------------------------- statistics
def needed(d, psi, deff=1.0, za=1.96, zb=0.8416):
    "Paired items for 80% power at two-sided 5%; psi: share of items that exactly one of the two arms solves; deff: design effect."
    psi = max(psi, d)
    return math.ceil(((za * math.sqrt(psi) + zb * math.sqrt(psi - d * d)) / d) ** 2 * deff)


def analyze(rows, pairs):
    rng, cells, spent = np.random.default_rng(0), collections.defaultdict(dict), collections.defaultdict(dict)
    for r in rows:
        cells[f"{r['task']}:{r['level']}@{r['ctx']}", r["arm"]][r["context"], r["q"]] = r
        spent[f"{r['task']}:{r['level']}@{r['ctx']}", r["arm"]][r["context"], r["answer_s"]] = r.get("code_s", 0) + r["answer_s"]
    result = {}
    for task in dict.fromkeys(t for t, _ in cells):
        for (t, arm), got in cells.items():
            if t == task:
                print(f"{task:12} {arm:12} {np.mean([r['hit'] for r in got.values()]):.3f} of {len(got)}, {sum(spent[t, arm].values()) / len(got):.1f}s per item")
        for a, b in pairs:
            one, two = cells.get((task, a), {}), cells.get((task, b), {})
            keys = sorted(set(one) & set(two))
            if len({k[0] for k in keys}) < 5:
                continue
            d = np.array([float(one[k]["hit"]) - float(two[k]["hit"]) for k in keys])
            c, psi = lt.compare(d, [k[0] for k in keys], rng, 4000), float(np.abs(d).mean())
            line = result[task, a, b] = {**c, "n": len(d), "psi": psi, "only_first": int((d > 0).sum()), "only_second": int((d < 0).sum())}
            print(f"  {a} - {b}: {100 * c['mean']:+.1f} points [{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}], p {c['p']:.4f}, only one right {line['only_first']} / {line['only_second']}, design effect {c['deff']:.2f}; items for 3 / 5 / 10 points: " + " / ".join(str(needed(x, psi, max(1.0, c["deff"]))) for x in (0.03, 0.05, 0.1)))
            if all(r["nll"] is not None for r in (*one.values(), *two.values())):
                e = lt.compare(np.array([one[k]["nll"] - two[k]["nll"] for k in keys]), [k[0] for k in keys], rng, 4000)
                line["nll"] = e
                print(f"      loss of the right answer {e['mean']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}], p {e['p']:.4f}")
    return result


# Seconds on the GPU, Qwen3-1.7B. CODE: ms per token for all layers, from the logged times of 2,048-token texts (ex20, ex26) minus PASS.
# PASS, STEP (low, high) are calculations, not measurements: the pilot replaces them.
CODE = {"exact": 0.0, "tcq@2": 1.4, "tcqw@2": 2.1, "wmean_r@2": 21.2, "tdiag@4": 1.0}
PASS, STEP = {2048: 5, 4096: 12, 8192: 28, 16384: 75}, (0.15, 1.0)  # exact pass over a prompt; one step of a batch: weights unpacked once / at every step


def hours(task, items, arms, per_context=16, batch=16, step_s=0):
    "GPU hours for all arms together; items: questions."
    if task == "gsm":  # 65 tokens of question (counted), about 135 of answer (assumed; the reference answers have 92); about 250 steps per batch of 32 (assumed)
        return items * sum(CODE[a] * 0.2 + 250 * STEP[step_s] / 32 for a in arms) / 3600
    n, ask_, new = task
    each = PASS[n] + sum(CODE[a] / 1000 * (n + per_context * (ask_ + 2 * new)) + math.ceil(per_context / batch) * (new + 2) * STEP[step_s] for a in arms)
    return items / per_context * each / 3600


def plan():
    print("items for 80% power, paired, two-sided 5%; psi = share of items that only one of the two arms solves")
    for psi in (0.1, 0.2, 0.3):
        print(f"  psi {psi}: " + "  ".join(f"{100 * d:.0f} points {needed(d, psi):5} (retrieval, 16 questions per context, correlation 0.05 -> x1.75: {needed(d, psi, 1.75):5})" for d in (0.03, 0.05, 0.1)))
    print("GPU hours for the five arms, weights unpacked once / at every step")
    for name, task in (("gsm", "gsm"), *((f"{k}@{n}", (n, a, b)) for n in (4096, 8192, 16384) for k, a, b in (("kv", 27, 10), ("vt", 40, 16), ("agg", 20, 6)))):
        for psi in (0.1, 0.2, 0.3):
            cells = [needed(d, psi, 1.0 if task == "gsm" else 1.75) for d in (0.03, 0.05, 0.1)]
            print(f"  {name:9} psi {psi}: " + "   ".join(f"{100 * d:.0f} points {n:5} items {hours(task, n, CODE):5.1f} / {hours(task, n, CODE, step_s=1):5.1f} h" for d, n in zip((0.03, 0.05, 0.1), cells)))
    hard = [hours((4096, a, b), 23 * 16, CODE, step_s=j) for j in (0, 1) for a, b in ((27, 10), (37, 24), (19, 6))]
    far, gsm = ([hours(t, n, CODE, step_s=j) for j in (0, 1)] for t, n in (((16384, 27, 10), 17 * 16), ("gsm", 640)))
    print(f"recommended: 3 tasks x 23 contexts at 4,096 tokens {sum(hard[:3]):.1f} / {sum(hard[3:]):.1f} h; kv, 17 contexts at 16,384 tokens {far[0]:.1f} / {far[1]:.1f} h; 640 GSM8K questions {gsm[0]:.1f} / {gsm[1]:.1f} h; together {sum(hard[:3]) + far[0] + gsm[0]:.0f} / {sum(hard[3:]) + far[1] + gsm[1]:.0f} h")
    pilot = [12 * 5 * hours((4096, 28, 13), 16, ["exact", "tcqw@2"], step_s=j) + hours("gsm", 64, CODE, step_s=j) for j in (0, 1)]
    print(f"pilot: 12 levels x 5 contexts, two arms, and 64 GSM8K questions, five arms: {pilot[0]:.1f} / {pilot[1]:.1f} h")
    for a in CODE:
        print(f"  one arm {a:10}: 1,000 GSM8K questions {hours('gsm', 1000, [a]):.1f} / {hours('gsm', 1000, [a], step_s=1):.1f} h")


# --------------------------------------------------------------------------- checks (CPU, random models)
def tiny(vocab=300, layers=2, hidden=128):
    from transformers import AttentionInterface, AutoConfig, AutoModelForCausalLM
    from transformers.masking_utils import AttentionMaskInterface, eager_mask

    torch.manual_seed(0)
    rel.TOP, rel.ROWS, G.block, la.CAP = 8, 32, 8, 256  # less memory: fewer pairs in the calibration sums, smaller pieces
    AttentionInterface.register("kvx", lambda *a, **kw: ex.attention(*a, **kw))
    AttentionMaskInterface.register("kvx", eager_mask)
    cfg = AutoConfig.for_model("qwen3", vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers, num_attention_heads=8, num_key_value_heads=4, head_dim=128, max_position_embeddings=32768, pad_token_id=0, tie_word_embeddings=False)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="kvx").eval().requires_grad_(False)
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            mod.packed = pa.Dense(mod.weight)
    model.lm_head.weight.mul_(30)
    return model, cfg


@torch.no_grad()
def harness(model, ids, arm=None, first=0):
    "Logits of the full-sequence pass of published_arms.states. first: tokens before it read exact states, as in an exact prefill."
    pa.states(model, ids, "cpu")  # the exact pass comes first in every KL run; it also sets the number of positions
    inner = G.inner

    def mixed(*a, **kw):
        y, keep = inner(*a, **kw)[0].clone(), pa.P.arm
        if first and keep:
            pa.P.arm = None
            y[:, :first], pa.P.arm = inner(*a, **kw)[0][:, :first], keep
        return y, None

    G.inner = mixed
    h = pa.states(model, ids, "cpu", arm and (arm[0], "s1n1", arm[1]))
    G.inner = inner
    return model.lm_head(h)


def check_codes():
    model, cfg = tiny()
    draw = lambda n: torch.randint(1, 300, (n,)).tolist()  # noqa: E731
    fit(model, cfg, [draw(256) for _ in range(3)], 256, "cpu")
    P, Q, N = 180, 200, 230  # prompt, end of the question (one chunk), then token by token
    globals()["CHUNK"], real_code, log, vectors, edges = 64, pa.quantized, [], 0, 0

    def spy(name, x, bits, side, i, pos, query):
        y = real_code(name, x, bits, side, i, pos, query)
        log.append((side, i, x[0], y[0]))
        return y

    pa.quantized = spy

    def coded_in(f):  # the result of a pass and everything it coded: (side, layer) -> inputs, outputs of tokens 1, 2, ...
        log.clear()
        out, table = f(), {}
        for side, i, x, y in log:
            table.setdefault((i, side), []).append((x, y))
        return out, {k: [torch.cat(p, 1) for p in zip(*v)] for k, v in sorted(table.items())}

    def same_until(a, b):
        """First token with other codes, and the input difference there. Keys and Values that differ by a rounding error of FP32 can
        fall on two sides of a cell edge; from then on two correct programs differ."""
        nonlocal vectors, edges
        found, count = [N, 0.0], 0
        for k in a:
            (x, y), (u, v) = a[k], b[k]
            m = min(x.shape[1], u.shape[1])  # the last token of an answer is never coded in the cache
            x, y, u, v, size = x[:, :m], y[:, :m], u[:, :m], v[:, :m], y.pow(2).mean().sqrt()
            other = ((y - v).abs().amax(-1) / size > 1e-3).any(0).nonzero()
            vectors, count = vectors + y.shape[0] * y.shape[1], count + int(((y - v).abs().amax(-1) / size > 1e-3).sum())
            if len(other) and int(other[0]) + 1 < found[0]:
                at = int(other[0])
                found = [at + 1, float((x[:, at] - u[:, at]).abs().max() / size)]
        edges += found[0] < N
        assert found[1] < 1e-5, f"other codes for other inputs at token {found}"
        if found[0] < N:
            print(f"    cell edge at token {found[0]}, inputs differ by {found[1]:.1e} there; from then on {count} vectors with other codes", flush=True)
        return found[0]

    def cached(arm, fill):
        weigh = bool(arm) and arm[0] in rel.NEW
        if fill == "coded":
            c = Cache(arm)
            h = [step(model, c, torch.tensor([ids[a : min(a + 64, P)]]), torch.arange(a, min(a + 64, P))[None]) for a in range(0, P, 64)]
            c.size = P
        else:
            base, last = prefill(model, ids[:P], "cpu", None, weigh)
            c, h = encode(base, arm), [last]
        one = Cache(arm, c)
        h.append(step(model, one, torch.tensor([ids[P:Q]]), torch.arange(P, Q)[None]))
        h += [step(model, one, torch.tensor([[ids[t]]]), torch.tensor([[t]])) for t in range(Q, N)]
        return model.lm_head(torch.cat(h, 1)[0])

    print("largest logit difference over all tokens / spread of the logits; damage = the same for codes against the exact cache")
    for text in ("exact", "tcq@2", "tcqw@2", "mean@2", "wmean@2", "wmean_r@2", "wmean_n@2", "tdiag@4", "tcqw@4"):
        arm = parse(text)
        for fill in ("exact", "coded"):
            gaps, damages, compared, seed, G.own = [], [], 0, 0, "raw"
            while len(gaps) < 3:
                torch.manual_seed(seed)
                seed += 1
                assert seed < 9, "too many texts meet a cell edge inside the prompt"
                ids, start = draw(N), P - 1 if fill == "exact" else 0
                exact = harness(model, ids)
                unit = float(exact.std())
                want, a = coded_in(lambda: harness(model, ids, arm, P if fill == "exact" else 0)[start:])
                got, b = coded_in(lambda: cached(arm, fill))
                assert want.shape == got.shape
                n = same_until(a, b) + 1 - start  # the token with other codes still reads itself exactly
                if n < 10:  # the prompt itself met a cell edge: nothing to compare, take another text
                    continue
                gaps.append(float((got - want)[:n].abs().max()) / unit), damages.append(float((want - exact[start:]).abs().max()) / unit)
                compared += min(n, len(want))
            line = f"{text:10} prompt {fill:5}: cache against full pass {max(gaps):.1e}, damage {min(damages):.1e}, tokens compared {compared} of {3 * len(want)}"
            assert max(gaps) < 1e-4 and (arm is None or min(damages) > 1000 * max(gaps)) and compared > 1.5 * len(want), line
            if text == "wmean_r@2":
                G.own = "coded"
                line += f"; own Query weighted from the coded cache instead of the raw one: {float((cached(arm, fill) - want).abs().max()) / unit:.1e}"
            print(line, flush=True)
    print(f"runs that met a cell edge: {edges}; vectors coded: {vectors}")
    # the comparison can fail: positions off by one inside the coder
    arm, real, plain, G.own = parse("wmean_r@2"), ex.S.rotary, ex.rotary_table(model), "raw"
    ex.S.rotary = lambda i, pos, dev: real(i, pos, dev) if G.table is None else plain(i, G.table[pos.cpu()] + 1, dev)
    want = harness(model, ids, arm, P)[P - 1 :]
    print(f"control, coder positions off by one: {float((cached(arm, 'exact') - want).abs().max()) / unit:.1e}")
    ex.S.rotary = real
    # other codes, equally good? FP16 storage of the prompt before it is coded (used above 4,096 tokens), and the two weights of the own Query
    kl = collections.defaultdict(list)
    for seed in range(16):
        torch.manual_seed(100 + seed)
        ids = draw(N)
        ref = torch.log_softmax(harness(model, ids)[P:], -1)
        for name in ("tcqw@2", "wmean_r@2"):
            for dtype, G.own in ((torch.float32, "raw"), (torch.float16, "raw"), (torch.float32, "coded")):
                arm = parse(name)
                one, got = Cache(arm, encode(prefill(model, ids[:P], "cpu", None, True, dtype)[0], arm), False, dtype), []
                for t in range(P, N):
                    got.append(step(model, one, torch.tensor([[ids[t]]]), torch.tensor([[t]])))
                q = torch.log_softmax(model.lm_head(torch.cat(got, 1)[0]), -1)
                kl[name, str(dtype)[6:], G.own].append(float((ref.exp() * (ref - q)).sum(-1).mean()))
    for name in ("tcqw@2", "wmean_r@2"):
        base = np.array(kl[name, "float32", "raw"])
        for k, v in kl.items():
            if k[0] == name:
                d = np.array(v) - base
                print(f"{name:10} {k[1]} own Query from {k[2]:5}: KL {np.mean(v):.4f}, difference to the first line {d.mean():+.4f} +/- {d.std(ddof=1) / len(d) ** 0.5:.4f} (standard error, {len(d)} texts)", flush=True)
    # free running: every generated token is the arg-max of the full pass over prompt + question + answer
    G.own = "raw"
    for text in ("exact", "tcq@2", "tcqw@2", "wmean_r@2", "tdiag@4"):
        arm, seed, off = parse(text), 0, []
        while len(off) < 3:  # losses are compared on questions where neither prompt nor question met a cell edge
            torch.manual_seed(seed)
            seed += 1
            assert seed < 8, "too many cell edges"
            ids, asks, golds = draw(P), [draw(20), draw(13), draw(17)], [draw(5) for _ in range(3)]
            base, _ = prefill(model, ids, "cpu", None, True)
            prefix = encode(base, arm)
            c, logits = ask(model, prefix, asks, "cpu")
            out = greedy(model, c, logits, 24)
            for a, o, g in zip(asks, out, golds):
                full = harness(model, ids + a + o, arm, P)[P + len(a) - 1 : -1]
                assert full.argmax(-1).tolist() == o, (text, full.argmax(-1).tolist(), o)
                lp, u = coded_in(lambda: torch.log_softmax(harness(model, ids + a + g, arm, P)[P + len(a) - 1 : -1], -1))
                (x,), v = coded_in(lambda: gold_nll(model, *ask(model, encode(base, arm), [a], "cpu"), [g]))
                if not arm or same_until(u, v) == N:
                    off.append(abs(x + float(lp.gather(-1, torch.tensor(g)[:, None]).mean())))
            c, logits = ask(model, prefix, asks, "cpu")  # rows that stop early leave the batch and change nothing for the others
            ends = iter([True, False, False])
            short = greedy(model, c, logits, 24, stop=lambda t: next(ends, False))
            assert short[0] == out[0][:8] and short[1:] == out[1:], text
        assert max(off) < 1e-4
        print(f"{text:10} free running: {3 * seed} answers of 24 tokens in padded batches, each token the arg-max of the full pass; loss of a given answer off by at most {max(off):.1e} ({len(off)} answers)")


def check_tasks():
    from transformers import AutoTokenizer

    for name in ("qwen3-1.7b", "qwen3-4b"):
        tok = AutoTokenizer.from_pretrained(ex.ROOT / ex.MODELS[name][0], local_files_only=True)
        enc = lambda s, tok=tok: tok.encode(s, add_special_tokens=False)  # noqa: E731
        for ctx in (4096, 8192, 16384):
            for kind, levels in lt.LEVELS.items():
                for level, par in enumerate(levels):
                    try:
                        body, qs = lt.build(kind, level, 1, enc, ctx - lt.RESERVE, 16)
                    except AssertionError as e:
                        print(f"{name} {kind}:{level}@{ctx}: {e} for 16 questions of one length")
                        continue
                    text = tok.decode(body)
                    for q in qs:  # gold answers recomputed from the text by a second program
                        assert lt.parse(kind, q["gold"], q["gold"].count(",") + 1) == lt.solve(kind, text, q["ask"])
                        assert lt.hit(kind, q["gold"], q["gold"] + ".\n") and not lt.hit(kind, q["gold"], "")
                    asks, golds = [enc(q["ask"]) for q in qs], [enc(q["gold"]) for q in qs]
                    assert len({len(a) for a in asks}) == len({len(g) for g in golds}) == 1 and len(body) == ctx - lt.RESERVE
                    if name == "qwen3-1.7b" and ctx != 8192:
                        near = f", keys that share a word with the first asked key: {len({m[0] for m in re.findall(r'((%s) (%s)) is' % ('[a-z]+', '[a-z]+'), text) if set(m[1:]) & set(re.search(r'code of (.+?)[?]', qs[0]['ask'])[1].split())}) - 1}" if kind == "kv" else ""
                        print(f"{kind}:{level}@{ctx} {len(body)} tokens, question {len(asks[0])}, answer {len(golds[0])}, generated {lt.NEW[kind](par)}{near}")
        shots, batches = gsm_prompts(enc, 1311, 32)
        flat = [r for b in batches for r in b]
        assert len(flat) == 1311 == len({r[0] for r in flat}) and None not in [r[2] for r in flat]
        small = gsm_prompts(enc, 512, 32)[1]
        assert [r[0] for b in small for r in b] == [r[0] for r in flat[:512]], "a longer run must extend a shorter one"
        rows = [json.loads(s) for s in GSM.read_text(encoding="utf-8").splitlines()]
        size = [len(enc(re.sub(r"<<[^>]*>>", "", rows[r[0]]["answer"]))) for r in flat]
        print(f"{name} gsm: examples {len(shots)} tokens; question {np.mean([len(r[1]) for r in flat]):.0f} tokens on average, longest {max(len(r[1]) for r in flat)}; reference answer {np.mean(size):.0f}, 95% below {np.quantile(size, 0.95):.0f}, longer than {NEW_GSM}: {np.mean(np.array(size) > NEW_GSM):.4f}")
    assert number("so 3\n#### 1,234\n") == 1234 and number("#### $-5.50") == -5.5 and number("none") is None


def check_run():
    "The whole program on a random model with the real vocabulary: every arm, resuming, output, analysis."
    model, cfg = tiny(151936, 2, 16)
    real, ex.load, pa.FIT = ex.load, lambda *_: (model, cfg), 600
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        out = Path(folder, "o.jsonl")
        args = argparse.Namespace(model="qwen3-1.7b", device="cpu", fill="exact", own="coded", dense=False, arms=["exact", "tcqw@2", "wmean_r@2", "tdiag@4,2"], tasks=["kv:1@512", "gsm"], contexts=1, seed0=0, per_context=3, batch=2, questions=2, new=10, out=out)
        with contextlib.redirect_stdout(None):
            run(args)
            args.contexts, args.questions = 2, 6
            run(args)
            args.fill, args.own, args.arms, args.tasks, args.contexts, args.out = "coded", "raw", ["exact", "wmean_r@2"], ["vt:1@512"], 1, Path(folder, "p.jsonl")
            run(args)
            args.arms, args.tasks = ["exact", "tcqw@2", "wmean_r@2", "tdiag@4,2"], ["kv:1@512", "gsm"]
        rows = [r for r in map(json.loads, out.read_text().splitlines()) if "arm" in r]
        assert len(rows) == len({(r["arm"], r["task"], r["context"], r["q"]) for r in rows}) == 4 * (2 * 3 + 6), len(rows)
        nll = {a: np.array([r["nll"] for r in rows if r["arm"] == a and r["task"] == "kv"]) for a in args.arms}
        with contextlib.redirect_stdout(None):
            assert ("gsm:0@0", "exact", "tcqw@2") in analyze(rows, [("exact", "tcqw@2")])
        assert min(np.abs(nll[a] - nll["exact"]).max() for a in args.arms[1:]) > 1e-4, "the arms do not differ"
        other = [r["nll"] for r in map(json.loads, args.out.read_text().splitlines()) if "arm" in r]
        assert len(other) == 6 and np.isfinite(other).all()
    ex.load = real
    layer = torch.nn.Linear(64, 40, bias=False)  # weights unpacked once against weights unpacked at every step
    layer.packed = ex.Packed(torch.randint(-8, 8, (40, 64), dtype=torch.int8), torch.rand(40, 2), None)
    x, holder = torch.randn(3, 1, 64), torch.nn.ModuleList([layer])
    want = layer.packed.linear(x)
    dense(holder)
    assert torch.allclose(layer(x), want, atol=1e-5)
    print(f"run ok: {len(rows)} rows, 4 arms, resumed once")


def check_stats():
    rng = np.random.default_rng(0)
    for d, psi in ((0.03, 0.1), (0.05, 0.1), (0.05, 0.2), (0.1, 0.2), (0.1, 0.3)):
        n = needed(d, psi)
        counts = rng.multinomial(n, [(psi + d) / 2, (psi - d) / 2, 1 - psi], 20000)[:, :2]
        z = np.abs(counts[:, 0] - counts[:, 1]) / np.sqrt(np.maximum(counts.sum(1), 1))
        share = float((z > 1.96).mean())
        contexts = math.ceil(needed(d, psi, 1.75) / 16)
        clustered = lt.power(contexts, 16, psi, d, 0.05, 0.05, 2000)[0]
        print(f"{100 * d:.0f} points, psi {psi}: {n} items, simulated power {share:.3f}; in {contexts} contexts of 16 with correlation 0.05: {clustered:.3f}")
        assert 0.76 < share < 0.85 and 0.74 < clustered < 0.88
    make = lambda a, c, p: {"task": "gsm", "level": 0, "ctx": 0, "arm": a, "context": c, "q": 0, "hit": bool(rng.random() < p), "nll": None, "answer_s": 1.0}  # noqa: E731
    got = analyze([make(a, c, p) for c in range(300) for a, p in (("A", 0.8), ("B", 0.5))], [("A", "B")])["gsm:0@0", "A", "B"]
    assert 0.2 < got["mean"] < 0.4 and got["p"] < 0.01


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", choices=("codes", "tasks", "run", "stats"))
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--analyze", type=Path, nargs="+")
    ap.add_argument("--pairs", nargs="+", default=["wmean_r@2,tcqw@2", "tcqw@2,tcq@2", "exact,wmean_r@2", "exact,tdiag@4", "exact,tcq@2"], help="FIRST,SECOND")
    ap.add_argument("--model", choices=ex.MODELS, default="qwen3-1.7b")
    ap.add_argument("--arms", nargs="+", default=["exact", "tcq@2", "tcqw@2", "wmean_r@2", "tdiag@4"])
    ap.add_argument("--tasks", nargs="+", default=["kv:2@4096", "vt:2@4096", "agg:1@4096", "gsm"])
    ap.add_argument("--contexts", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=9000, help="9000 and up: pilot; 0 and up: main run")
    ap.add_argument("--per-context", type=int, default=16, help="questions per context")
    ap.add_argument("--questions", type=int, default=64, help="GSM8K questions; more questions extend a run")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--new", type=int, default=NEW_GSM)
    ap.add_argument("--fill", choices=("exact", "coded"), default="exact")
    ap.add_argument("--own", choices=("coded", "raw"), default="coded")
    ap.add_argument("--dense", action="store_true", help="unpack the weights once: 6.9 GB for Qwen3-1.7B, too much for the 3B and 4B models")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.check:
        torch.set_num_threads(1)
        la.pa.trellis.fastpath.THREADS, la.pa.trellis.fastpath.POOL = 1, __import__("concurrent.futures").futures.ThreadPoolExecutor(1)
        return globals()[f"check_{args.check}"]()
    if args.plan:
        return plan()
    if args.analyze:
        rows = [r for p in args.analyze for r in map(json.loads, p.read_text().splitlines()) if "arm" in r]
        # NAME@4,2 holds a comma itself: split at the comma that leaves two known arms
        names = {r["arm"] for r in rows}
        pairs = [(p[:j], p[j + 1 :]) for p in args.pairs for j in range(len(p)) if p[j] == "," and {p[:j], p[j + 1 :]} <= names]
        return analyze(rows, pairs) and None
    run(args)


if __name__ == "__main__":
    main()
