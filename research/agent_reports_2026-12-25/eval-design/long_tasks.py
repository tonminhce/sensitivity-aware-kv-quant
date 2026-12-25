#!/usr/bin/env python3
"""EXPLORATORY: long-cache tasks scored by greedy generation from a quantized KV cache.

RULER-like tasks (arXiv 2404.06654) made from word lists and a seed; nothing is downloaded:
  kv    multi-key retrieval: every line is a code record; with v > 1 each key is overwritten v - 1 times
  vt    variable tracking: chains of assignments, interleaved; name all variables of one chain
  agg   aggregation: which item did one person buy most often (counts over many people)
One context is prefilled once per arm and `--questions` questions are answered from that cache, so
questions of one context are correlated: every interval and test below resamples whole contexts.
Arms, maps and codes are those of explore_v8.py (same syntax, plus the code word `span`: maps fitted
with the calibration text moved over all positions up to --ctx; rotary attention does not change).

    python long_tasks.py --self-check                      # no weights needed: tokenizers and tiny random models
    python long_tasks.py --power
    python long_tasks.py --model qwen3-1.7b --contexts 5 --seed0 9000 --arms 16,16:none,none \\
        --tasks kv:0 kv:1 kv:2 kv:3 vt:0 vt:1 vt:2 vt:3 agg:0 agg:1 agg:2 agg:3 --out pilot.jsonl
    python long_tasks.py --model qwen3-1.7b --tasks kv:2 vt:1 agg:1 --tables ex6_qwen3-1.7b.json --out run.jsonl
    python long_tasks.py --analyze run.jsonl --pairs "dp3:diag,diag:mid+clip|3,3:diag,diag:mid+clip"
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import itertools
import json
import os
import random
import re
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("KVX_REPO", "/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant"))
HARNESS = Path(os.environ.get("KVX_HARNESS", Path(__file__).resolve().parents[2] / "explore_v8.py"))
_spec = importlib.util.spec_from_file_location("kvx_harness", HARNESS)
x = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x)
x.ROOT = REPO  # the harness normally lives in <repo>/research
S = x.S

RESERVE = 128  # tokens of --ctx kept for the question and the answer
ARMS = [
    "16,16:none,none", "8,4:none,none", "dp4:none,none",
    "3,3:rot,rot:mid+clip", "dp3:rot,rot:mid+clip",
    "4,4:diag,diag:mid+clip", "3,3:diag,diag:mid+clip", "dp3:diag,diag:mid+clip",
    "3,2:diag,diag:mid+clip", "dp2.5:diag,diag:mid+clip",
    "3,3:diag,diag:mid+clip:x1.1",  # same arm in exact arithmetic: its discordance is the noise floor
]  # fmt: skip
PAIRS = [
    "16,16:none,none|3,3:diag,diag:mid+clip", "16,16:none,none|3,2:diag,diag:mid+clip",  # the loss that allocation could recover
    "dp3:diag,diag:mid+clip|3,3:diag,diag:mid+clip", "dp2.5:diag,diag:mid+clip|3,2:diag,diag:mid+clip",
    "dp3:rot,rot:mid+clip|3,3:rot,rot:mid+clip", "3,3:diag,diag:mid+clip|dp3:rot,rot:mid+clip",
    "4,4:diag,diag:mid+clip|8,4:none,none", "3,3:diag,diag:mid+clip:x1.1|3,3:diag,diag:mid+clip",
]  # fmt: skip

# --------------------------------------------------------------------------- tasks
ADJ = "amber ancient bitter blue brave bright broken calm clever cold copper crimson dark distant early empty fancy fast gentle golden grand green happy heavy hidden hollow honest humble icy jolly late lazy little lonely loud lucky mighty narrow noble quiet".split()
NOUN = "anchor arrow badge barrel basket beacon bell bridge bucket candle canyon castle cloud compass crown desert engine falcon feather forest garden hammer harbor island kettle ladder lantern marble meadow mirror needle orchard palace pebble pillar river rocket saddle temple tower".split()
FIRST = "Adam Alice Anna Brian Carol Clara Daniel David Diana Edward Ellen Emma Frank George Grace Hannah Henry Irene Jack James Julia Karen Kevin Laura Linda Lucas Maria Martin Nancy Oliver Paul Peter Rachel Robert Sarah Simon Susan Thomas Victor Wendy".split()
LAST = "Adams Baker Barnes Bennett Brooks Butler Carter Clark Collins Cooper Davis Dixon Ellis Evans Fisher Foster Gibson Graham Harris Hughes Jackson Jenkins Kelly Knight Lewis Marshall Mason Miller Morgan Murphy Nelson Parker Perry Porter Reed Russell Scott Turner Walker Watson".split()
ITEMS = "apples bananas bottles boxes brushes buttons cakes cameras candles carpets chairs clocks coats cookies cups curtains dolls eggs flowers forks glasses gloves hats keys knives lamps lemons magazines mushrooms onions oranges paintings pencils pillows plates potatoes ribbons shoes spoons tomatoes".split()
NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n"
HEAD = {
    "kv": "Below is a log of access codes. A later record replaces an earlier record of the same object.\n\n",
    "vt": "Below is a list of variable assignments.\nExample: VAR ZZA = 10001, VAR ZZB = VAR ZZA. The 2 variables with the value 10001 are ZZA, ZZB.\n\n",
    "agg": "Below is a list of purchases.\n\n",
}
# Difficulty ladders, easiest first; the last entry is the share of the context filled with records (rest: NOISE).
LEVELS = {
    "kv": [(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)],  # versions per key
    "vt": [(1, 0.25), (1, 1.0), (2, 1.0), (4, 1.0)],  # hops per chain (RULER default: one chain, 4 hops)
    "agg": [(6, 6, 1.0), (4, 8, 1.0), (3, 9, 1.0), (2, 10, 1.0)],  # count of the answer, other items bought once
}
NEW = {"kv": lambda p: 10, "vt": lambda p: 8 * (p[0] + 1), "agg": lambda p: 6}


def make_kv(rng, versions):
    keys = [f"{a} {n}" for a in ADJ for n in NOUN]
    rng.shuffle(keys)
    codes = iter(rng.sample(range(10000, 100000), len(keys) * versions))
    for key in keys:
        c = [next(codes) for _ in range(versions)]
        ask = f"\nQuestion: What is the current code of {key}? Use the last record of it.\nAnswer: The code of {key} is"
        yield [f"The code of {key} is {v}.\n" for v in c], ask, f" {c[-1]}"


def make_vt(rng, hops):
    names = ["".join(t) for t in itertools.product("ABCDEFGHJKLMNPQRSTUWXYZ", repeat=3) if "".join(t) not in ("ZZA", "ZZB")]
    rng.shuffle(names)  # "V" is left out, so no name equals VAR
    values = rng.sample(range(10002, 100000), len(names) // (hops + 1))
    for i, value in enumerate(values):
        c = names[i * (hops + 1) : (i + 1) * (hops + 1)]
        ask = f"\nQuestion: Which variables have the value {value}, directly or through other variables?\nAnswer: The {hops + 1} variables with the value {value} are"
        yield [f"VAR {c[0]} = {value}\n"] + [f"VAR {b} = VAR {a}\n" for a, b in zip(c, c[1:])], ask, " " + ", ".join(c)


def make_agg(rng, top, others):
    people = [f"{a} {b}" for a in FIRST for b in LAST]
    rng.shuffle(people)
    for who in people:
        best, *rest = rng.sample(ITEMS, others + 1)
        bought = [best] * top + rest
        rng.shuffle(bought)
        ask = f"\nQuestion: What did {who} buy most often?\nAnswer: Most often, {who} bought"
        yield [f"{who} bought {b}.\n" for b in bought], ask, f" {best}"


MAKE = {"kv": make_kv, "vt": make_vt, "agg": make_agg}


def build(task, level, seed, enc, size, questions):
    """One context of exactly `size` tokens and its questions: (ids, [{ask, gold, depth}])."""
    rng = random.Random(f"{task}|{level}|{seed}")
    *par, share = LEVELS[task][level]
    head, noise = enc(HEAD[task]), enc(NOISE)
    room = size - len(head)
    units, used = [], 0
    for lines, ask, gold in MAKE[task](rng, *par):
        ids = [enc(t) for t in lines]
        n = sum(map(len, ids))
        if used + n > room * share:
            break
        units.append((ids, ask, gold))
        used += n
    else:
        raise ValueError("word lists too small for this context length")
    same = defaultdict(list)  # questions of equal token lengths form one batch: no padding, and half the decode time
    for u, (_, ask, gold) in enumerate(units):
        same[len(enc(ask)), len(enc(gold))].append(u)
    same = max(same.values(), key=len)
    assert len(same) >= questions, "context too short"
    fill, pad = divmod(room - used, len(noise))
    placed = [(at, u, t) for u, (ids, _, _) in enumerate(units) for at, t in zip(sorted(rng.random() for _ in ids), ids)]
    placed += [(rng.random(), -1, noise) for _ in range(fill)]
    placed.sort(key=lambda p: p[0])  # lines of one unit keep their order
    body = head + noise[len(noise) - pad :] + [i for _, _, t in placed for i in t]
    assert len(body) == size
    last = {u: i / len(placed) for i, (_, u, _) in enumerate(placed)}  # relative place of the last line of a unit
    picks = rng.sample(same, questions)
    return body, [{"ask": units[u][1], "gold": units[u][2], "depth": round(last[u], 3)} for u in picks]


def parse(task, text, n):
    """The answer in a text: first number, first item, or the first n distinct variable names (any order)."""
    if task == "kv":
        return (re.findall(r"\d+", text) or [None])[0]
    if task == "agg":
        return (re.findall("|".join(ITEMS), text) or [None])[0]
    return sorted(list(dict.fromkeys(w for w in re.findall(r"[A-Z]{3}", text) if w != "VAR"))[:n])


def hit(task, gold, text):
    n = gold.count(",") + 1
    return parse(task, text, n) == parse(task, gold, n)


# --------------------------------------------------------------------------- quantized cache
from transformers import DynamicCache  # noqa: E402


class KV(DynamicCache):
    """Quantizes every Key and Value once, when it is written; all reads see the quantized vectors.

    A fork (`prefix` given) stores only its own tokens, so all questions share one prefilled context.
    KIVI codes take one range per channel from 64 Keys, so a group is quantized only when it is complete.
    Until then its Keys are read unquantized, as in the residual buffer of KIVI; otherwise early tokens
    would see later ones. This needs chunks of 64 tokens. Question and answer never fill a group here.
    """

    def __init__(self, bits, prefix=None, dtype=torch.float16):
        super().__init__()
        self.bits, self.prefix, self.dtype = bits, prefix, dtype

    def update(self, k, v, layer, *_, **__):
        kb, vb = self.bits[layer]
        raw, new = k, k.shape[2]
        if S.code != "kivi" or new == 64:
            k = x.coded(k, kb, S.mk.get(layer), 0)
        assert S.code != "kivi" or new <= 64
        v = x.coded(v, vb, S.mv.get(layer), 1)
        k, v = super().update(k.to(self.dtype), v.to(self.dtype), layer)
        if S.code == "kivi":
            k = torch.cat([k[:, :, :-new], raw.to(self.dtype)], 2)
        if self.prefix is not None:
            p = self.prefix.layers[layer]
            k, v = (torch.cat([a.expand(len(b), -1, -1, -1), b], 2) for a, b in ((p.keys, k), (p.values, v)))
        return k.float(), v.float()

    def get_seq_length(self, layer_idx=0):
        return super().get_seq_length(layer_idx) + (self.prefix.get_seq_length(layer_idx) if self.prefix is not None else 0)

    def get_mask_sizes(self, query_length, layer_idx):
        return self.get_seq_length(layer_idx) + query_length, 0


@torch.no_grad()
def prefill(model, bits, ids, chunk, device, dtype=torch.float16):
    cache, chunk = KV(bits, dtype=dtype), 64 if S.code == "kivi" else chunk
    for i in range(0, len(ids), chunk):
        model(input_ids=torch.tensor([ids[i : i + chunk]], device=device), cache=cache, use_cache=True, logits_to_keep=1)
    return cache


@torch.no_grad()
def generate(model, prefix, asks, new, banned, device):
    """Greedy, `new` tokens for every row; end-of-text is banned because an empty answer says nothing about the cache."""
    cache, ids, out = KV(prefix.bits, prefix, prefix.dtype), torch.tensor(asks, device=device), []
    for _ in range(new):
        logits = model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1].float()
        logits[:, banned] = -torch.inf
        ids = logits.argmax(-1, keepdim=True)
        out.append(ids)
    return torch.cat(out, 1).tolist()


@torch.no_grad()
def gold_nll(model, prefix, asks, golds, device):
    """Mean negative log-probability per token of the right answer: finer than a hit, same cache."""
    ids = torch.tensor([a + g for a, g in zip(asks, golds)], device=device)
    n = len(golds[0])
    logits = model(input_ids=ids, cache=KV(prefix.bits, prefix, prefix.dtype), use_cache=True, logits_to_keep=n + 1).logits
    lp = torch.log_softmax(logits[:, -n - 1 : -1].float(), -1)
    return (-lp.gather(-1, ids[:, -n:, None])[..., 0].mean(-1)).tolist()


def force_long_rope(model):
    """Phi-4-mini uses other rotary factors once a position reaches 4096. Fixes the long ones for every position,
    as Hugging Face does for a prompt that long; without it a chunked prefill would mix both."""
    rot = model.model.rotary_emb
    limit = rot.config.rope_parameters["original_max_position_embeddings"]
    probe = torch.zeros(1, 1, 1, device=rot.inv_freq.device)
    rot(probe, position_ids=torch.tensor([[limit]], device=probe.device))
    rot.original_inv_freq = rot.long_inv_freq.clone()


# --------------------------------------------------------------------------- arms
@torch.no_grad()
def statistics(model, docs, span, device):
    """Second moments for the maps. With `span`, documents start at positions spread over 0..span."""
    S.bits, S.stats = None, {}
    for i, ids in enumerate(docs):
        start = i * max(0, span - len(ids)) // max(1, len(docs) - 1)
        at = torch.arange(start, start + len(ids), device=device)[None]
        model(input_ids=torch.tensor([ids], device=device), position_ids=at, use_cache=False, logits_to_keep=1)
    stats, S.stats = S.stats, None
    return stats


def prepare(model, cfg, arm, stats, tables, device):
    spec, kinds, *code = arm.split(":")
    x.fit(model, cfg, stats["span" in code], kinds.split(","), 1e-2, device)
    c = next((float(t[1:]) for t in code if re.fullmatch(r"x[\d.]+", t)), 1.0)
    mk, mv = ({i: (m * c, inv / c) for i, (m, inv) in store.items()} for store in (S.mk, S.mv))
    case = ":".join([kinds, *(t for t in code if t != "span" and not re.fullmatch(r"x[\d.]+", t))])
    if spec[:2] in ("dp", "hp"):
        measured = next((t["measured"][case] for t in tables if case in t.get("measured", {})), None)
        if measured is None:
            raise SystemExit(f"{arm}: no table for {case!r}; pass the ex6/ex7 result file with --tables")
        bits = x.allocate(measured, float(spec[2:]))
        if spec[0] == "h":
            by_head = next(t["measured_heads"][case] for t in tables if case in t.get("measured_heads", {}))
            bits = x.allocate_heads(measured, by_head, float(spec[2:]))
    else:
        bits = x.schedule(spec, stats[False], cfg.num_hidden_layers)
    text = "".join(code)
    return {"bits": bits, "mk": mk, "mv": mv, "code": next((t for t in ("mid", "kivi") if t in text), "max"), "clip": "clip" in text}


def select(arm):
    S.bits, S.mk, S.mv, S.code, S.clip = None, arm["mk"], arm["mv"], arm["code"], arm["clip"]
    return arm["bits"]


def run(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(REPO / x.MODELS[args.model][0], local_files_only=True)
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    dev = json.loads((REPO / "benchmarks/j7_revision/dev_splits_v1.json").read_text(encoding="utf-8"))
    docs = [a["by_model"][args.model]["token_ids"] for s in ("calibration", "tune") for a in dev[s]]
    tables = [{k: ({c: x.number_keys(t) for c, t in v.items()} if k.startswith("measured") else v) for k, v in json.loads(p.read_text()).items()} for p in args.tables]
    model, cfg = x.load(args.model, args.device)
    if args.model == "phi4-mini" and args.ctx > 4096:
        force_long_rope(model)
    stats = {False: statistics(model, docs, 0, args.device)}
    if any("span" in a.split(":") for a in args.arms):
        stats[True] = statistics(model, docs, args.ctx, args.device)
    arms = {a: prepare(model, cfg, a, stats, tables, args.device) for a in args.arms}
    heads = cfg.num_attention_heads
    chunk = max(1, min(512, 2**26 // (heads * args.ctx)) // 64) * 64  # attention scores of a chunk: at most 256 MB
    eos = model.generation_config.eos_token_id if model.generation_config else None
    banned = sorted({t for t in [tok.eos_token_id, *(eos if isinstance(eos, list) else [eos])] if t is not None})
    done = set()
    if args.out.exists():
        done = {(r["arm"], r["task"], r["level"], r["ctx"], r["context"]) for r in map(json.loads, args.out.read_text().splitlines()) if "arm" in r}
    with open(args.out, "a", encoding="utf-8") as f:
        meta = {"meta": {k: str(v) for k, v in vars(args).items()}, "banned": banned, "chunk": chunk, "torch": torch.__version__}
        meta |= {"sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), HARNESS)}}
        f.write(json.dumps(meta | {"mean_bits": {a: float(np.mean([np.mean(b) for pair in v["bits"] for b in pair])) for a, v in arms.items()}}) + "\n")
        for seed in range(args.seed0, args.seed0 + args.contexts):  # all arms of a context before the next one
            for task, level in args.tasks:
                body, qs = build(task, level, seed, enc, args.ctx - RESERVE, args.questions)
                asks, golds, new = [enc(q["ask"]) for q in qs], [enc(q["gold"]) for q in qs], NEW[task](LEVELS[task][level])
                assert max(map(len, asks)) + max(new, *map(len, golds)) <= RESERVE
                batches = [range(i, min(i + args.batch, len(qs))) for i in range(0, len(qs), args.batch)]
                for name, arm in arms.items():
                    if (name, task, level, args.ctx, seed) in done:
                        continue
                    t0 = time.time()
                    prefix = prefill(model, select(arm), body, chunk, args.device)
                    float(prefix.layers[-1].keys[0, 0, -1, 0])  # waits for the GPU
                    t1, rows = time.time(), {}
                    for b in batches:
                        out = generate(model, prefix, [asks[i] for i in b], new, banned, args.device)
                        lps = gold_nll(model, prefix, [asks[i] for i in b], [golds[i] for i in b], args.device)
                        for i, o, lp in zip(b, out, lps):
                            text = tok.decode(o)
                            rows[i] = {"model": args.model, "arm": name, "task": task, "level": level, "ctx": args.ctx, "context": seed, "q": i, "gold": qs[i]["gold"], "depth": qs[i]["depth"], "out": text, "hit": hit(task, qs[i]["gold"], text), "nll": lp}
                    times = {"prefill_s": round(t1 - t0, 2), "answer_s": round(time.time() - t1, 2)}
                    f.write("".join(json.dumps(rows[i] | times) + "\n" for i in sorted(rows)))  # a context is written whole
                    f.flush()
                    print(f"{seed} {task}:{level} {name:34} {sum(r['hit'] for r in rows.values())}/{len(rows)}  {times}", flush=True)
                    del prefix


# --------------------------------------------------------------------------- analysis
def compare(d, clusters, rng, draws=20000):
    """Paired differences d with whole clusters resampled: mean, 90% and 95% interval, sign-flip p, design effect."""
    names = sorted(set(clusters))
    where = {c: i for i, c in enumerate(names)}
    at = np.array([where[c] for c in clusters])
    size = np.bincount(at)
    total = np.bincount(at, d)
    pick = rng.integers(0, len(names), (draws, len(names)))
    boot = total[pick].sum(1) / size[pick].sum(1)
    flips = rng.choice((-1.0, 1.0), (draws, len(names))) @ total
    p = (1 + (np.abs(flips) >= abs(total.sum()) - 1e-9).sum()) / (draws + 1)
    iid = d.var() / len(d)
    return {"mean": float(d.mean()), "ci90": np.quantile(boot, (0.05, 0.95)).tolist(), "ci95": np.quantile(boot, (0.025, 0.975)).tolist(), "p": float(p), "deff": float(boot.var() / iid) if iid else 1.0}


def analyze(rows, pairs, margin):
    rng, cells = np.random.default_rng(0), defaultdict(dict)
    for r in rows:
        cells[r["model"], r["arm"]][r["task"], r["level"], r["ctx"], r["context"], r["q"]] = (float(r["hit"]), r["nll"])
    result = {"accuracy": {}, "pairs": {}}
    for (model, arm), got in cells.items():
        for cell in sorted({k[:3] for k in got}):
            v = [h for k, (h, _) in got.items() if k[:3] == cell]
            result["accuracy"].setdefault(f"{model} {cell[0]}:{cell[1]} {cell[2]}", {})[arm] = (round(float(np.mean(v)), 3), len(v))
    for model in sorted({m for m, _ in cells}):
        for pair in pairs:
            a, b = (cells.get((model, t), {}) for t in pair.split("|"))
            keys = sorted(set(a) & set(b))
            if len({k[:4] for k in keys}) < 5:
                continue
            for name, pick in [("all", keys)] + [(t, [k for k in keys if k[0] == t]) for t in sorted({k[0] for k in keys})]:
                d = np.array([[a[k][j] - b[k][j] for k in pick] for j in (0, 1)])
                h, n = (compare(e, [k[:4] for k in pick], rng) for e in d)
                lo, hi = h["ci90"]
                result["pairs"][f"{model} {pair} [{name}]"] = {"n": len(pick), "contexts": len({k[:4] for k in pick}), "only_first": int((d[0] > 0).sum()), "only_second": int((d[0] < 0).sum()), "hits": h, "equivalent": -margin < lo and hi < margin, "gold_nll": n}
    return result


def power(contexts, questions, psi, delta, rho, margin, sims=4000, seed=0):
    """Share of simulated studies that (a) find delta at two-sided 5%, (b) show |difference| < margin (two one-sided 5% tests).

    psi: share of questions where only one of the two arms is right; rho: correlation of the paired
    difference between questions of one context. Test: t interval over context means.
    """
    rng = np.random.default_rng(seed)
    cut = [(psi + delta) / 2, psi]
    draw = lambda shape: (u := rng.random(shape), (u < cut[0]) * 1.0 - ((u >= cut[0]) & (u < cut[1])))[1]  # noqa: E731
    shared = rng.random((sims, contexts, questions)) < rho**0.5
    d = np.where(shared, draw((sims, contexts, 1)), draw((sims, contexts, questions))).mean(-1)
    m, se = d.mean(-1), np.maximum(d.std(-1, ddof=1), 1e-9) / contexts**0.5
    t95 = 1.96 + 2.4 / contexts  # t quantiles to within 0.01 for 20 or more contexts
    t90 = 1.645 + 1.55 / contexts
    return float((np.abs(m) > t95 * se).mean()), float((np.abs(m) + t90 * se < margin).mean())


def power_table():
    print("contexts x 8 questions; psi = discordant share; cells: rho 0.05 / 0.2")
    print("contexts   psi   find 3 pts     find 5 pts     find 10 pts    show |d| < 5 pts when d = 0")
    for contexts in (20, 40, 60, 120, 240):
        for psi in (0.05, 0.10, 0.20, 0.30):
            cells = [[power(contexts, 8, psi, d, r, 0.05)[d == 0] for r in (0.05, 0.2)] if d <= psi else None for d in (0.03, 0.05, 0.10, 0)]
            print(f"{contexts:8} {psi:5.2f}   " + "   ".join(f"{c[0]:5.2f} /{c[1]:5.2f}" if c else "     -      " for c in cells), flush=True)


# --------------------------------------------------------------------------- self-check
def solve(task, text, ask):
    """Answers a question from the text alone, without the generator: an independent check of the gold answers."""
    if task == "kv":
        key = re.search(r"code of (.+?)\?", ask)[1]
        return re.findall(rf"The code of {key} is (\d+)\.", text)[-1]
    if task == "agg":
        who = re.search(r"What did (.+?) buy", ask)[1]
        (best, n), (_, second) = Counter(re.findall(rf"{who} bought (\w+)\.", text)).most_common(2)
        assert n > second
        return best
    value = re.search(r"the value (\d+),", ask)[1]
    of = dict(re.findall(r"^VAR ([A-Z]{3}) = (?:VAR )?(\w+)$", text, re.M))
    root = lambda n: root(of[n]) if of[n] in of else of[n]  # noqa: E731
    return sorted(n for n in of if root(n) == value)


def tiny(kind, **extra):
    from transformers import AttentionInterface, AutoModelForCausalLM, Phi3Config, Qwen3Config
    from transformers.masking_utils import AttentionMaskInterface, eager_mask

    AttentionInterface.register("kvx", x.attention)
    AttentionMaskInterface.register("kvx", eager_mask)
    common = {"vocab_size": 300, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2, "pad_token_id": 0}
    cfg = (Qwen3Config if kind == "qwen3" else Phi3Config)(**{**common, **extra})
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="kvx").eval(), cfg


def self_check():
    from transformers import AutoTokenizer

    torch.set_num_threads(2)
    longest = 0
    for name, (folder, _) in x.MODELS.items():
        tok = AutoTokenizer.from_pretrained(REPO / folder, local_files_only=True)
        enc = lambda s, tok=tok: tok.encode(s, add_special_tokens=False)
        for task, levels in LEVELS.items():
            for level, par in enumerate(levels):
                for ctx, seed in ((4096, 0), (4096, 1), (8192, 0)):
                    size = ctx - RESERVE
                    body, qs = build(task, level, seed, enc, size, 8)
                    assert size % 64 == 0 and len(body) == size and (body, qs) == build(task, level, seed, enc, size, 8)
                    assert body != build(task, level, seed + 1, enc, size, 8)[0]
                    text, asks, golds = tok.decode(body), [enc(q["ask"]) for q in qs], [enc(q["gold"]) for q in qs]
                    need = max(map(len, asks)) + max(NEW[task](par), *map(len, golds))
                    longest = max(longest, need)
                    assert len({(len(a), len(g)) for a, g in zip(asks, golds)}) == 1 and need <= RESERVE and max(map(len, golds)) <= NEW[task](par), (name, task, level, need)
                    assert len({q["gold"] for q in qs}) > 1
                    for i, q in enumerate(qs):
                        n = q["gold"].count(",") + 1
                        assert parse(task, q["gold"], n) == solve(task, text, q["ask"]), (task, q)
                        assert hit(task, q["gold"], q["gold"] + ".\nVAR QQQ = 12345 cups") and not hit(task, q["gold"], "")
                        other = next(p["gold"] for p in qs if p["gold"] != q["gold"])
                        assert not hit(task, q["gold"], other)
                    if seed == 0 and ctx == 4096 and name in ("qwen3-1.7b", "phi4-mini"):
                        lines = text.count("\n")
                        print(f"{name:11} {task}:{level} {par}  {len(body)} tokens, {lines} lines, question + answer {need}")
    print(f"tasks ok: 4 tokenizers, longest question + answer {longest} of {RESERVE} tokens")

    model, cfg = tiny("qwen3", head_dim=16)
    rng = torch.Generator().manual_seed(1)
    ids = torch.randint(1, 300, (1, 256 + 20), generator=rng)
    spd = lambda: (a := torch.randn(2, 16, 16, dtype=torch.float64, generator=rng) * torch.logspace(-1, 1, 16, dtype=torch.float64), a @ a.transpose(-1, -2))[1]  # noqa: E731
    maps = [{i: tuple(m.float() for m in x.transform("diag", spd(), spd(), 1e-2)) for i in range(3)} for _ in (0, 1)]
    with torch.no_grad():
        plain = model(input_ids=ids, use_cache=False).logits[0]
        for bits, code, clip, use in (((16, 16), "max", False, 0), ((4, 4), "max", False, 0), ((4, 3), "mid", True, 1), ((3, 2), "mid", True, 1), (([3, 4], 3), "mid", True, 1), ((2, 2), "kivi", False, 0)):
            arm = {"bits": [bits] * 3, "mk": maps[0] if use else {}, "mv": maps[1] if use else {}, "code": code, "clip": clip}
            S.bits = select(arm)  # reference: the whole text at once, quantized inside the attention of the harness
            full = model(input_ids=ids, use_cache=False).logits[0]
            select(arm)
            pre = prefill(model, arm["bits"], ids[0, :256].tolist(), 64, "cpu", torch.float32)
            c = KV(arm["bits"], dtype=torch.float32)
            got, want = [model(input_ids=ids[:, i : i + 64], cache=c, use_cache=True).logits[0] for i in range(0, 256, 64)], full[:256]
            if code == "kivi":  # the harness is no reference: its Key groups read future tokens. Test that this cache does not
                other, c = ids.clone(), KV(arm["bits"], dtype=torch.float32)
                other[0, 100:103] = 7
                want = torch.cat([model(input_ids=other[:, i : i + 64], cache=c, use_cache=True).logits[0] for i in range(0, 256, 64)])
                assert torch.equal(torch.cat(got)[:100], want[:100]) and not torch.equal(torch.cat(got)[100:], want[100:])
                assert len(pre.layers[0].keys[0, 0, :64, 0].unique()) <= 4, "a complete group is not in 2-bit codes"
                want = torch.cat(got)
            else:
                step, want = KV(arm["bits"], pre, torch.float32), full
                got += [model(input_ids=ids[:, 256:270], cache=step, use_cache=True).logits[0]]
                got += [model(input_ids=ids[:, i : i + 1], cache=step, use_cache=True).logits[0] for i in range(270, 276)]
                lp = torch.log_softmax(full[269:275], -1).gather(-1, ids[0, 270:276, None]).mean()
                assert abs(-lp - gold_nll(model, pre, [ids[0, 256:270].tolist()], [ids[0, 270:276].tolist()], "cpu")[0]) < 1e-3
            unit = float(plain[: len(want)].std())
            gap, effect = float((torch.cat(got) - want).abs().max()) / unit, float((want - plain[: len(want)]).abs().max()) / unit
            assert gap < 1e-3 and (bits == (16, 16) or effect > 50 * gap), (bits, code, gap, effect)
            pair = [ids[0, 256:270].tolist(), ids[0, 200:214].tolist()]
            both = generate(model, pre, pair, 6, [0], "cpu")
            assert both == [generate(model, pre, [p], 6, [0], "cpu")[0] for p in pair], "batched answers differ"
            assert pre.get_seq_length() == 256, "a fork changed the shared context"
            same = "reads no future token" if code == "kivi" else f"cached against uncached {gap:.1e}"
            print(f"cache {str(bits):14} {code:4}: {same}, quantized against exact {effect:.1e} (largest logit difference / spread of logits)")
        base = [statistics(model, [ids[0].tolist()] * 2, span, "cpu") for span in (0, 4096)]
        assert not torch.allclose(base[0][0]["k"], base[1][0]["k"]) and torch.allclose(base[0][0]["v"], base[1][0]["v"])
        shift = model(input_ids=ids, position_ids=torch.arange(3000, 3276)[None], use_cache=False).logits[0]
        assert (shift - plain).abs().max() < 1e-2 * plain.std(), "moving the text changed the output"

        select({"mk": {}, "mv": {}, "code": "max", "clip": False, "bits": None})
        rope = {"rope_type": "longrope", "rope_theta": 10000.0, "short_factor": [1.0] * 8, "long_factor": [1.0 + i for i in range(8)], "original_max_position_embeddings": 128}
        phi, _ = tiny("phi3", max_position_embeddings=1024, original_max_position_embeddings=128, rope_parameters=rope, bos_token_id=1, eos_token_id=2)
        want = phi(input_ids=ids[:, :256], use_cache=False).logits[0, -1]
        unit, gaps = float(want.std()), []
        for fixed in (False, True):
            if fixed:
                force_long_rope(phi)
            c = KV([(16, 16)] * 3, dtype=torch.float32)
            gaps.append(float((torch.cat([phi(input_ids=ids[:, i : i + 64], cache=c, use_cache=True).logits[0] for i in range(0, 256, 64)])[-1] - want).abs().max()) / unit)
        assert gaps[1] < 1e-3 < gaps[0], gaps
        print(f"long rotary factors: chunked prefill off by {gaps[0]:.2f} without the fix, {gaps[1]:.1e} with it")

    # the whole run on a random model with the real vocabulary: arms, tables, resuming, output, analysis
    small, small_cfg = tiny("qwen3", head_dim=16, vocab_size=151936)
    for layer in small.model.layers:
        weight = layer.self_attn.o_proj.weight.detach()
        layer.self_attn.o_proj.packed = type("Weight", (), {"rows": lambda self, at, w=weight: w[at]})()
    real, x.load = x.load, lambda *_: (small, small_cfg)
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
        table, out = Path(folder, "t.json"), Path(folder, "o.jsonl")
        kl = [[{str(b): (i + 1) * 4.0**-b for b in (2, 3, 4, 8)} for _ in (0, 1)] for i in range(3)]
        table.write_text(json.dumps({"measured": {"diag,diag:mid+clip": kl, "none,none:kivi": kl}}))
        arms = ["16,16:none,none", "3,3:diag,diag:mid+clip", "3,3:diag,diag:mid+clip:x1.1", "3,3:diag,diag:mid+clip:span", "dp3:diag,diag:mid+clip", "dp3:none,none:kivi", "8,4:none,none"]
        args = argparse.Namespace(model="qwen3-1.7b", ctx=1024, contexts=2, seed0=0, questions=4, batch=3, tasks=[("kv", 1), ("vt", 0), ("agg", 1)], arms=arms, tables=[table], device="cpu", out=out)
        with contextlib.redirect_stdout(None):
            run(args)
            args.contexts = 5
            run(args)
        rows = [r for r in map(json.loads, out.read_text().splitlines()) if "arm" in r]
        meta = json.loads(out.read_text().splitlines()[0])
    x.load = real
    assert len(rows) == len({(r["arm"], r["task"], r["context"], r["q"]) for r in rows}) == 7 * 3 * 5 * 4
    assert abs(meta["mean_bits"]["dp3:diag,diag:mid+clip"] - 3) < 1e-9 and meta["mean_bits"]["8,4:none,none"] == 6
    nll = {a: np.array([r["nll"] for r in rows if r["arm"] == a]) for a in arms}
    noise, effect = (np.abs(nll[a] - nll[arms[1]]).max() for a in (arms[2], arms[0]))
    assert noise < effect, (noise, effect)
    assert len(analyze(rows, [f"{arms[4]}|{arms[1]}"], 0.05)["pairs"]) == 4
    print(f"run ok on a random model: {len(rows)} rows, 7 arms, resumed once")

    r = np.random.default_rng(3)
    rows = [{"model": "m", "arm": a, "task": "kv", "level": 0, "ctx": 1, "context": c, "q": q, "hit": bool(h), "nll": 1.0 - 0.1 * (a == "A")} for c in range(60) for q in range(8) for a, h in zip("AB", (r.random() < 0.8, r.random() < 0.5))]
    got = analyze(rows, ["A|B", "A|A"], 0.05)["pairs"]
    ab, aa = got["m A|B [all]"], got["m A|A [all]"]
    assert ab["n"] == 480 and ab["contexts"] == 60 and 0.2 < ab["hits"]["mean"] < 0.4 and ab["hits"]["p"] < 1e-3 and not ab["equivalent"]
    assert aa["hits"]["p"] == 1.0 and aa["equivalent"] and abs(ab["gold_nll"]["mean"] + 0.1) < 1e-9 and 0.6 < ab["hits"]["deff"] < 1.6
    false_alarm = power(60, 8, 0.1, 0.0, 0.1, 0.05)[0]
    assert 0.035 < false_alarm < 0.065, false_alarm
    print(f"analysis ok; simulated false-alarm rate at 5%: {false_alarm:.3f}\nself-check passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--power", action="store_true")
    ap.add_argument("--analyze", type=Path, nargs="+")
    ap.add_argument("--pairs", nargs="+", default=PAIRS, help="first|second")
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--model", choices=x.MODELS)
    ap.add_argument("--tasks", nargs="+", default=["kv:1", "vt:1", "agg:1"], help="task:level")
    ap.add_argument("--ctx", type=int, default=4096, help="prompt, question and answer together; a multiple of 64")
    ap.add_argument("--contexts", type=int, default=40)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--questions", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--tables", type=Path, nargs="*", default=[])
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.self_check:
        self_check()
    elif args.power:
        power_table()
    elif args.analyze:
        rows = [r for p in args.analyze for r in map(json.loads, p.read_text().splitlines()) if "arm" in r]
        print(json.dumps(analyze(rows, args.pairs, args.margin), indent=1))
    else:
        if not (args.model and args.out) or args.ctx % 64:
            ap.error("--model and --out are required and --ctx must be a multiple of 64")
        args.tasks = [(t.split(":")[0], int(t.split(":")[1])) for t in args.tasks]
        run(args)


if __name__ == "__main__":
    main()
