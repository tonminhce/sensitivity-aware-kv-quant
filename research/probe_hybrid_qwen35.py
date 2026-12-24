#!/usr/bin/env python3
"""Key-only allocation on a hybrid 2026 model (Qwen3.5-4B).

Qwen3.5-4B has 32 layers, of which 24 use linear attention with a fixed-size state and 8
(3, 7, ..., 31) keep a KV cache. With 8 KV layers every half-budget schedule can be measured,
so this study needs no layer ranking to compare Key-only, Joint and Value-only allocation:

  named       selected schedules and uniform anchors on 30 held-out articles
  exhaustive  all 70 Key-only, 28 Joint and 70 Value-only schedules on the first 10 of them

The Rust engine does not implement linear attention. Values here come from PyTorch with the
engine's quantizer applied to every cached tensor (`probe_modern_mechanism.py`), FP32 arithmetic
on the BF16 checkpoint weights, and the same articles and 512-token windows as the main cells.

Usage:
  python research/probe_hybrid_qwen35.py lock      # calibrates, then fixes every schedule
  python research/probe_hybrid_qwen35.py run       # resumable
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT / "benchmarks" / "j7_revision")]
import build_corpus_splits as splits  # noqa: E402
import j7_host  # noqa: E402
import probe_modern_mechanism as pm  # noqa: E402

KEY = "qwen3.5-4b"
MODEL_DIR = pm.HYBRID_MODELS[KEY]
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
J7 = ROOT / "benchmarks" / "j7_revision"
LOCK = J7 / "stage6_hybrid_qwen35_protocol.json"
OUT = j7_host.result_path(ROOT / "benchmarks" / "baselines", "j8_hybrid_qwen3_5_4b")
RAW = j7_host.raw_dir(J7) / "stage6_hybrid_qwen35.json"
CAL_ARTICLE = "wt_train_0534"  # first calibration passage of the main evaluation
T = 512
N_NAMED, N_EXHAUSTIVE, BATCH = 30, 10, 5
F16 = (16, 16)
Schedule = tuple[tuple[int, int], ...]  # (Key bits, Value bits) per KV layer


def articles() -> dict[str, str]:
    """Same article ids as `build_corpus_splits.py`, which numbers them before filtering."""
    return {a["article_id"]: a["text"] for a in splits.parse_wiki_articles(splits.WIKI_DIR / "wiki.train.raw")}


def kv_bytes(schedule: Schedule, heads: int, dim: int) -> int:
    """Bytes per token: payload plus one FP32 scale per head and tensor (none for F16)."""
    return sum(heads * dim * (k + v) // 8 + (0 if (k, v) == F16 else 8 * heads) for k, v in schedule)


def upgrade(n: int, layers: Any, one: tuple[int, int]) -> Schedule:
    return tuple(one if i in set(layers) else (4, 4) for i in range(n))


def scores(r: pm.Runner, ids: torch.Tensor) -> dict[str, list[float]]:
    """One unquantized 128-token pass: S_l, reciprocal rank fusion, and causal-prefix Query weighting."""
    pm.State.bits, pm.State.record = None, {}
    with torch.no_grad():
        r.full(ids)
    rec, pm.State.record = pm.State.record, None
    s_l, causal = [], []
    for i in r.kv_layers:
        q, k = rec[i]["q"].double(), rec[i]["k"].double()
        s = k.abs().amax(-1) / 127.0  # [1, H_kv, T]
        prefix = s.pow(2).cumsum(-1) / torch.arange(1, s.shape[-1] + 1)
        q2 = q.pow(2).sum(-1).reshape(1, s.shape[1], -1, s.shape[-1]).mean(2)
        s_l.append(float(s.mean()))
        causal.append(float((q2 * prefix / k.shape[-1]).mean()))
    n = len(s_l)
    c = math.ceil(n / 10)
    rank = {l: p + 1 for p, l in enumerate(sorted(range(n), key=lambda i: (-s_l[i], i)))}
    return {"P1": s_l, "P4_causal": causal, "RRF": [1 / (c + rank[i]) + 1 / (c + i + 1) for i in range(n)]}


def top(x: list[float], m: int) -> list[int]:
    return sorted(sorted(range(len(x)), key=lambda i: (-x[i], i))[:m])


def named_schedules(sc: dict[str, list[float]]) -> dict[str, Schedule]:
    n = len(sc["P1"])
    m, k = n // 2, n // 4
    first = list(range(m))
    return {
        "uniform_f16": (F16,) * n,
        "uniform_k8v8": ((8, 8),) * n,
        "uniform_k8v4": ((8, 4),) * n,
        "uniform_k4v4": ((4, 4),) * n,
        "P1_key": upgrade(n, top(sc["P1"], m), (8, 4)),
        "RRF_key": upgrade(n, top(sc["RRF"], m), (8, 4)),
        "P4_causal_key": upgrade(n, top(sc["P4_causal"], m), (8, 4)),
        "First_key": upgrade(n, first, (8, 4)),
        "P1_joint": upgrade(n, top(sc["P1"], k), (8, 8)),
        "First_joint": upgrade(n, first[:k], (8, 8)),
        "P1_val_only": upgrade(n, top(sc["P1"], m), (4, 8)),
    }


def families(n: int) -> dict[str, list[Schedule]]:
    return {
        "key": [upgrade(n, c, (8, 4)) for c in itertools.combinations(range(n), n // 2)],
        "joint": [upgrade(n, c, (8, 8)) for c in itertools.combinations(range(n), n // 4)],
        "value": [upgrade(n, c, (4, 8)) for c in itertools.combinations(range(n), n // 2)],
    }


def name(s: Schedule) -> str:
    return ",".join(f"k{k}v{v}" for k, v in s)


def sequence_nll(r: pm.Runner, h: torch.Tensor, ids: torch.Tensor) -> list[float]:
    """Summed next-token loss per sequence; the vocabulary is processed in slices to bound memory."""
    x, y = h[:, :-1].flatten(0, 1), ids[:, 1:].flatten()
    weight = r.model.lm_head.weight
    total = torch.full((len(y),), -torch.inf, dtype=torch.float64)
    target = torch.zeros(len(y), dtype=torch.float64)
    for a in range(0, weight.shape[0], pm.ROWS):
        logits = x @ weight[a : a + pm.ROWS].to(torch.float32).T
        total = torch.logaddexp(total, torch.logsumexp(logits, dim=-1).double())
        here = ((y >= a) & (y < a + pm.ROWS)).nonzero().squeeze(1)
        target[here] = logits[here, y[here] - a].double()
    return (total - target).view(len(ids), -1).sum(1).tolist()


def evaluate(r: pm.Runner, ids: torch.Tensor, schedules: list[Schedule]) -> dict[str, list[float]]:
    """Loss of every schedule; schedules with a common prefix share the computation of those layers."""
    out: dict[str, list[float]] = {}
    kv, last = r.kv_layers, len(r.layers)
    pm.State.replace_key, pm.State.record = {}, None

    def layers(h: torch.Tensor, a: int, b: int) -> torch.Tensor:
        for i in range(a, b):
            h = r.layers[i](h, **r.calls[i]["kwargs"])
            h = h[0] if isinstance(h, tuple) else h
        return h

    def walk(h: torch.Tensor, depth: int, group: list[Schedule]) -> None:
        if depth == len(kv):
            out[name(group[0])] = sequence_nll(r, r.body.norm(h), ids)
            return
        end = kv[depth + 1] if depth + 1 < len(kv) else last
        for bits in sorted({s[depth] for s in group}):
            pm.State.bits = {kv[depth]: bits}
            walk(layers(h, kv[depth], end), depth + 1, [s for s in group if s[depth] == bits])

    with torch.no_grad():
        pm.State.bits = None
        r.full(ids, capture=True)
        walk(r.calls[kv[0]]["h"], 0, sorted(set(schedules)))
    pm.State.bits = None
    return out


def windows(tok: Any, texts: dict[str, str], ids: list[str], length: int) -> torch.Tensor:
    rows = [tok.encode(texts[i], add_special_tokens=False)[:length] for i in ids]
    assert all(len(x) == length for x in rows)
    return torch.tensor(rows, dtype=torch.long)


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def lock(threads: int) -> None:
    if LOCK.exists():
        raise SystemExit(f"{LOCK.name} already exists; refusing to change a locked protocol")
    torch.set_num_threads(threads)
    texts = articles()
    ids = [a["article_id"] for a in json.loads((J7 / "sealed_test_splits_v1.json").read_text(encoding="utf-8"))["test_ppl"][:N_NAMED]]
    r = pm.Runner(KEY)
    sc = scores(r, windows(r.tok, texts, [CAL_ARTICLE], 128))
    attn = r.layers[r.kv_layers[0]].self_attn
    heads, dim = attn.config.num_key_value_heads, attn.head_dim
    arms = named_schedules(sc)
    size = {a: kv_bytes(s, heads, dim) for a, s in arms.items()}
    assert len({v for a, v in size.items() if not a.startswith("uniform")}) == 1
    doc = {
        "schema": "j8_hybrid_qwen35_protocol_v1",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "Requested by the author after the paper was drafted. Schedules come from one calibration pass; no held-out loss of this model was computed before this file was written.",
        "model": {"dir": MODEL_DIR, "source": "Qwen/Qwen3.5-4B", "revision": REVISION, "layers": len(r.layers), "kv_layers": r.kv_layers, "kv_heads": heads, "head_dim": dim},
        "calibration": {"article": CAL_ARTICLE, "tokens": 128, "scores": sc, "spread": max(sc["P1"]) / min(sc["P1"])},
        "articles": ids,
        "tokens_per_article": T,
        "token_ids_sha256": sha(windows(r.tok, texts, ids, T).tolist()),
        "named": {a: {"schedule": name(s), "kv_bytes_per_token": size[a]} for a, s in arms.items()},
        "exhaustive": {"articles": N_EXHAUSTIVE, "schedules": {f: len(v) for f, v in families(len(r.kv_layers)).items()}},
        "primary_contrasts": [["P1_key", "P1_joint"], ["P1_key", "P1_val_only"], ["P1_key", "First_key"], ["RRF_key", "First_key"]],
        "test": "Paired two-sided sign-flip test over the 30 articles, Holm over the four contrasts, article bootstrap intervals.",
        "exhaustive_analysis": [
            "Best, median and worst schedule of each family.",
            "Rank of P1, RRF, P4_causal and Early among the 70 Key-only schedules, and their loss above the best one.",
            "Number of Key-only schedules that beat the best Joint and the best Value-only schedule. The best schedules are picked on the same 10 articles, so these numbers describe the budget and are no test of a selector.",
        ],
        "sensitivity": "Single-layer probes of stage5_modern_mechanism_protocol.json are repeated on the 8 KV layers and reported apart from the four-model means; 8 layers are too few for a precise rank correlation.",
        "reporting_rule": "Everything is reported whatever the outcome. Linear-attention states have a fixed size and stay unquantized.",
    }
    pm._write(LOCK, doc)
    print(f"locked {LOCK.relative_to(ROOT)} sha256={hashlib.sha256(LOCK.read_bytes()).hexdigest()}")
    print(json.dumps({"spread": doc["calibration"]["spread"], "named": doc["named"]}, indent=1))


def run(threads: int) -> None:
    import run_j7_pipeline as j7

    protocol = json.loads(LOCK.read_text(encoding="utf-8"))
    lock_sha = hashlib.sha256(LOCK.read_bytes()).hexdigest()
    torch.set_num_threads(threads)
    RAW.parent.mkdir(parents=True, exist_ok=True)
    raw = json.loads(RAW.read_text(encoding="utf-8")) if RAW.exists() else {"lock_sha256": lock_sha, "nll": {}, "wall_s": {}}
    assert raw["lock_sha256"] == lock_sha, "stored values belong to a different lock"
    n = len(protocol["model"]["kv_layers"])
    parse = lambda s: tuple((int(x[1 : x.index("v")]), int(x[x.index("v") + 1 :])) for x in s.split(","))  # noqa: E731
    named = {a: parse(v["schedule"]) for a, v in protocol["named"].items()}
    plan = []
    for b in range(0, N_NAMED, BATCH):
        plan.append((f"named:{b}", b, list(named.values())))
        if b < N_EXHAUSTIVE:
            plan += [(f"{f}:{b}", b, s) for f, s in families(n).items()]
    todo = [p for p in plan if p[0] not in raw["wall_s"]]
    if todo:
        r = pm.Runner(KEY)
        ids = windows(r.tok, articles(), protocol["articles"], T)
        assert sha(ids.tolist()) == protocol["token_ids_sha256"]
        for label, b, schedules in todo:
            t0 = time.perf_counter()
            have = raw["nll"]
            missing = [s for s in schedules if protocol["articles"][b] not in have.get(name(s), {})]
            for s, vals in evaluate(r, ids[b : b + BATCH], missing).items() if missing else ():
                have.setdefault(s, {}).update(zip(protocol["articles"][b : b + BATCH], vals))
            raw["wall_s"][label] = round(time.perf_counter() - t0, 1)
            pm._write(RAW, raw)
            print(f"hybrid {label}: {len(missing)} schedules, {raw['wall_s'][label]} s", flush=True)
    steps = T - 1
    arts = protocol["articles"]
    rows = {a: [(raw["nll"][name(s)][i], steps) for i in arts] for a, s in named.items()}
    res: dict[str, Any] = {
        "schema": "j8_hybrid_qwen35_v1",
        "lock_sha256": lock_sha,
        "torch": torch.__version__,
        "articles": arts,
        "named": {
            a: {"pooled_ppl": math.exp(sum(x for x, _ in v) / (steps * len(v))), "kv_bytes_per_token": protocol["named"][a]["kv_bytes_per_token"], "nll_sum": [x for x, _ in v]}
            for a, v in rows.items()
        },
        "contrasts": {f"{a}_vs_{b}": j7.paired_ppl_bootstrap(rows[a], rows[b]) for a, b in protocol["primary_contrasts"]},
    }
    order = sorted(res["contrasts"], key=lambda c: res["contrasts"][c]["perm_p_two_sided"])
    prev = 0.0
    for i, c in enumerate(order):
        prev = max(prev, min(1.0, (len(order) - i) * res["contrasts"][c]["perm_p_two_sided"]))
        res["contrasts"][c]["p_holm"] = prev
    sub = arts[:N_EXHAUSTIVE]
    mean = {s: sum(raw["nll"][s][i] for i in sub) / (steps * len(sub)) for f in families(n).values() for s in map(name, f)}
    fam = {f: sorted((mean[name(s)], name(s)) for s in v) for f, v in families(n).items()}
    keys = [s for _, s in fam["key"]]
    res["exhaustive"] = {
        "n_articles": len(sub),
        "families": {f: {"best": v[0], "median_nll": float(np.median([x for x, _ in v])), "worst": v[-1], "n": len(v)} for f, v in fam.items()},
        "selectors": {
            a: {"rank": keys.index(name(named[a])) + 1, "nll_above_best": mean[name(named[a])] - fam["key"][0][0]}
            for a in ("P1_key", "RRF_key", "P4_causal_key", "First_key")
        },
        "key_schedules_better_than_best_joint": sum(x < fam["joint"][0][0] for x, _ in fam["key"]),
        "key_schedules_better_than_best_value": sum(x < fam["value"][0][0] for x, _ in fam["key"]),
        "nll": mean,
    }
    res["wall_s"] = raw["wall_s"]
    pm._write(OUT, res)
    print(json.dumps({"ppl": {a: round(v["pooled_ppl"], 3) for a, v in res["named"].items()}, **{k: v for k, v in res["exhaustive"].items() if k != "nll"}}, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("lock", "run"))
    ap.add_argument("--threads", type=int, default=14)
    args = ap.parse_args()
    lock(args.threads) if args.command == "lock" else run(args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
