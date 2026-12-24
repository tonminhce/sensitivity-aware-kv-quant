#!/usr/bin/env python3
"""Post-review extension of the J7 held-out evaluation.

Adds the comparisons that the locked confirmation run did not contain. Every part
is locked (schedules, samples, caps, contrasts) before it is executed:

  ppl    F16 and K8V8 anchors plus a schedule chosen by the offline single-layer
         KL sweep, on the same held-out articles as the confirmation run.
  tasks  QA and passkey retrieval with a larger generation cap, QA on further models.

Usage:
  python benchmarks/j7_revision/run_j7_extension.py lock-ppl
  python benchmarks/j7_revision/run_j7_extension.py ppl
  python benchmarks/j7_revision/run_j7_extension.py lock-tasks
  python benchmarks/j7_revision/run_j7_extension.py tasks [--parts qa:qwen3-4b ret:1024 ...]
  python benchmarks/j7_revision/run_j7_extension.py all      # ppl and every task part, 1-3 GB of memory
  python benchmarks/j7_revision/run_j7_extension.py probes   # PyTorch probes, up to 11 GB of memory

`ppl`, `tasks`, `all` and `probes` can be stopped at any time (Ctrl+C, shutdown). Every finished job is
on disk, so the same command continues with the first missing job. The thread count may change
between sessions: outputs do not depend on it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import j7_host  # noqa: E402
import run_j7_pipeline as j7  # noqa: E402

ROOT = j7.ROOT
BASELINES = ROOT / "benchmarks" / "baselines"
CONFIRM_PPL = BASELINES / "j7_confirm_ppl_windows_x86_64.json"
PPL_LOCK = j7.J7_DIR / "stage4_extension_ppl_protocol.json"
PPL_OUT = BASELINES / "j7_ext_ppl_windows_x86_64.json"

CONFIRM_TASKS = BASELINES / "j7_confirm_tasks_qwen3_1_7b_windows_x86_64.json"
TASKS_LOCK = j7.J7_DIR / "stage4_extension_tasks_protocol.json"
TASKS_OUT = j7_host.result_path(BASELINES, "j7_ext_tasks")

# Single-layer conditional Key KL (degrade one layer from K8V4) measured offline.
SWEEP_FILES = {
    "qwen3-1.7b": "j5_modern_rq1_rq2_qwen3_1_7b_windows_x86_64.json",
    "phi4-mini": "j5_modern_rq1_rq2_phi4_mini_windows_x86_64.json",
    "smollm3-3b": "j5_modern_rq1_rq2_smollm3_3b_windows_x86_64.json",
    "qwen3-4b": "j5_modern_rq1_rq2_qwen3_4b_windows_x86_64.json",
}
SWEEP_TARGET = "k_degrade_from_k8v4"
PPL_CELLS = [
    ("qwen3-1.7b", "half", 60),
    ("qwen3-1.7b", "tight", 40),
    ("phi4-mini", "half", 60),
    ("smollm3-3b", "half", 30),
    ("qwen3-4b", "half", 30),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _provenance(threads: int) -> dict[str, Any]:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    return {
        "timestamp_utc": _now(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty_crates": bool(git("status", "--porcelain", "--", "crates")),
        "binary": j7.BATCH_BIN.name,
        "binary_sha256": _sha256(j7.BATCH_BIN),
        "host": platform.platform(),
        "processor": platform.processor(),
        "threads": threads,
    }


def _arm(name: str, dtype: str, profile: str, protected: list[int], expected: int) -> dict[str, Any]:
    return {
        "name": name,
        "kv_dtype": dtype,
        "kv_profile": profile,
        "protected": sorted(protected),
        "expected_bytes": expected,
        "sig": j7.sched_signature(dtype, profile),
        "sha256": j7.sched_sha256(dtype, profile),
    }


def anchor_arms(mkey: str) -> dict[str, dict[str, Any]]:
    s = j7.MODEL_SPECS[mkey]
    n, h, d = s["L"], s["h_kv"], s["head_dim"]
    return {
        # F16 stores Keys and Values as 2-byte floats without scale headers.
        "uniform_f16": _arm("uniform_f16", "f16", "uniform", [], n * h * d * 2 * 2),
        "uniform_k8v8": _arm("uniform_k8v8", "int8", "uniform", list(range(n)), j7.kv_logical_bytes(n, h, d, 0, n)),
    }


def sweep_arm(mkey: str, budget: str) -> dict[str, Any]:
    s = j7.MODEL_SPECS[mkey]
    n, h, d = s["L"], s["h_kv"], s["head_dim"]
    m = 2 * s["budgets"][budget]
    kl = _load(BASELINES / SWEEP_FILES[mkey])["evaluation"]["targets"][SWEEP_TARGET]
    if len(kl) != n:
        raise ValueError(f"{mkey}: sweep covers {len(kl)} layers, expected {n}")
    top = sorted(j7.ordered_desc(kl)[:m])
    return _arm("KL_sweep_key", "int4", j7.make_layer_list(n, top, "int8k4v", "int4"), top, j7.kv_logical_bytes(n, h, d, m, 0))


def lock_ppl() -> None:
    if PPL_LOCK.exists():
        raise SystemExit(f"{PPL_LOCK.name} already exists; refusing to change a locked protocol")
    sealed = _load(j7.SEALED_TEST_PATH)
    confirm = _load(CONFIRM_PPL)
    cells = {}
    for mkey, budget, n_docs in PPL_CELLS:
        cid = f"{mkey}__{budget}"
        ids = [a["article_id"] for a in sealed["test_ppl"][:n_docs]]
        assert ids == [r["article_id"] for r in confirm["cells"][cid]["per_article"]["P1_key"]]
        arms = anchor_arms(mkey)
        arms["KL_sweep_key"] = sweep_arm(mkey, budget)
        assert arms["KL_sweep_key"]["expected_bytes"] == confirm["cells"][cid]["expected_iso_bytes"]
        cells[cid] = {
            "model": mkey,
            "budget": budget,
            "n_articles": n_docs,
            "article_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "arms": arms,
            "sweep_layers_shared_with_P1": len(
                set(arms["KL_sweep_key"]["protected"]) & set(confirm["cells"][cid]["arms"]["P1_key"]["protected"])
            ),
        }
    lock = {
        "schema": "j7_extension_ppl_protocol_v1",
        "locked_at_utc": _now(),
        "status": "Extension defined after the confirmation results were known; the added arms and contrasts are fixed here before any of them is run.",
        "rationale": [
            "uniform_f16 and uniform_k8v8 measure the total loss from KV quantization, which K8V4 alone cannot show.",
            "KL_sweep_key asks whether the expensive offline sweep chooses better layers than one-pass scale metadata at the same bytes.",
        ],
        "sweep_source": {m: {"file": f, "sha256": _sha256(BASELINES / f), "target": SWEEP_TARGET} for m, f in SWEEP_FILES.items()},
        "sweep_note": "Sweep KL was measured on 6 WikiText-2 test passages (96 positions) with FP32 weights in PyTorch. It shares no article with the held-out training-split articles.",
        "contrasts": [
            "KL_sweep_key vs P1_key, vs RRF_key, vs P4_causal_key, vs First_key (two-sided sign-flip over articles; Holm over the five cells per contrast)",
            "uniform_k8v8 vs uniform_f16, uniform_k8v4 vs uniform_k8v8, uniform_k8v4 vs uniform_f16 (descriptive, interval reported)",
        ],
        "decision_rule": "All arms and cells are reported whatever the outcome. No cell or article is dropped.",
        "confirm_ppl_sha256": _sha256(CONFIRM_PPL),
        "sealed_split_sha256": _sha256(j7.SEALED_TEST_PATH),
        "cells": cells,
    }
    PPL_LOCK.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(f"locked {PPL_LOCK.relative_to(ROOT)} sha256={_sha256(PPL_LOCK)}")
    for cid, c in cells.items():
        print(f"  {cid}: sweep layers {c['arms']['KL_sweep_key']['protected']} (shared with P1: {c['sweep_layers_shared_with_P1']})")


def run_ppl(threads: int) -> None:
    lock = _load(PPL_LOCK)
    if not j7_host.matches(CONFIRM_PPL, lock["confirm_ppl_sha256"]):
        raise RuntimeError("Confirmation results changed since the lock")
    sealed = _load(j7.SEALED_TEST_PATH)
    confirm = _load(CONFIRM_PPL)
    out = _load(PPL_OUT) if PPL_OUT.exists() else {"schema": "j7_extension_ppl_v1", "lock_sha256": _sha256(PPL_LOCK), "cells": {}}
    if out["lock_sha256"] != _sha256(PPL_LOCK):
        raise RuntimeError("Existing results belong to a different lock")
    caches: dict[str, dict] = {}
    for cid, c in lock["cells"].items():
        if cid in out["cells"]:
            print(f"{cid}: done, skipping")
            continue
        mkey, docs = c["model"], sealed["test_ppl"][: c["n_articles"]]
        prov = _provenance(threads)
        by_arm, meta = j7.eval_deduplicated_arms_ppl(
            mkey, c["arms"], docs, tag=f"stage4_ppl_{cid}", threads=threads, cache=caches.setdefault(mkey, {})
        )
        old = confirm["cells"][cid]["per_article"]
        rows = {**{a: old[a] for a in ("uniform_k8v4", "P1_key", "RRF_key", "P4_causal_key", "First_key")}, **by_arm}

        def pair(a: str, b: str) -> dict[str, Any]:
            assert [r["article_id"] for r in rows[a]] == [r["article_id"] for r in rows[b]]
            assert [r["token_ids_sha256"] for r in rows[a]] == [r["token_ids_sha256"] for r in rows[b]]
            return j7.paired_ppl_bootstrap(
                [(r["nll_sum"], r["eval_steps"]) for r in rows[a]], [(r["nll_sum"], r["eval_steps"]) for r in rows[b]]
            )

        contrasts = {f"KL_sweep_key_vs_{b}": pair("KL_sweep_key", b) for b in ("P1_key", "RRF_key", "P4_causal_key", "First_key")}
        contrasts["uniform_k8v8_vs_uniform_f16"] = pair("uniform_k8v8", "uniform_f16")
        contrasts["uniform_k8v4_vs_uniform_k8v8"] = pair("uniform_k8v4", "uniform_k8v8")
        contrasts["uniform_k8v4_vs_uniform_f16"] = pair("uniform_k8v4", "uniform_f16")
        out["cells"][cid] = {
            "model": mkey,
            "budget": c["budget"],
            "n_articles": c["n_articles"],
            "provenance": prov,
            "meta": meta,
            "arms": c["arms"],
            "summaries": {a: j7.summarize_arm_rows(v) for a, v in by_arm.items()},
            "contrasts": contrasts,
            "per_article": by_arm,
        }
        _write_json(PPL_OUT, out, 2)
        print(cid, {a: round(s["pooled_ppl"], 3) for a, s in out["cells"][cid]["summaries"].items()}, meta["wall_s"], "s", flush=True)


# ---------------------------------------------------------------------------
# Tasks: larger generation cap, F16 / K8V8 anchors, sweep schedule, further models
# ---------------------------------------------------------------------------
TASK_CAP = 48
CONTEXT_SLACK = 64
STORED_CAP = {"qa": 20, "ret": 16}
N_QA = 80
RET_PLAN = {1024: 20, 2048: 16, 4096: 10}
DEPTHS = (0.15, 0.50, 0.85)
STORED_ARMS = [
    "uniform_k8v4", "uniform_k4v4", "P1_key", "RRF_key", "First_key",
    "P1_joint", "P1_val_only", "rand_keepL0_s1", "rand_dropL0_s1",
]  # fmt: skip
NEW_ARMS = ["uniform_f16", "uniform_k8v8", "KL_sweep_key"]
# Arms without a single hit in the confirmation run are extended last.
ZERO_ARMS = ["uniform_k4v4", "P1_val_only", "rand_dropL0_s1"]
FURTHER_ARMS = [
    "uniform_f16", "uniform_k8v4", "uniform_k4v4", "P1_key", "RRF_key", "P4_causal_key",
    "First_key", "P1_joint", "P1_val_only",
]  # fmt: skip
TASK_PARTS = [
    "qa:qwen3-1.7b", "qa:qwen3-4b", "ret:1024", "ret:2048", "ret:4096", "qa:phi4-mini", "qa:smollm3-3b",
]  # fmt: skip
PRIMARY = [("P1_key", "P1_joint"), ("P1_key", "P1_val_only"), ("P1_key", "First_key"), ("RRF_key", "First_key")]
SECONDARY = [
    ("RRF_key", "P1_joint"), ("P1_key", "KL_sweep_key"), ("RRF_key", "KL_sweep_key"), ("P4_causal_key", "P1_joint"),
    ("P4_causal_key", "First_key"), ("P1_key", "uniform_k8v4"), ("RRF_key", "uniform_k8v4"),
    ("uniform_k8v4", "uniform_k8v8"), ("uniform_k8v4", "uniform_f16"), ("uniform_k8v8", "uniform_f16"),
]  # fmt: skip


def _tokenizer(mkey: str) -> Any:
    return j7.AutoTokenizer.from_pretrained(str(ROOT / j7.MODEL_SPECS[mkey]["hf_dir"]), local_files_only=True)


def qa_items(mkey: str) -> list[dict[str, Any]]:
    """Same construction as the confirmation run, tokenized for `mkey`."""
    tok = _tokenizer(mkey)
    arts = _load(j7.SEALED_TEST_PATH)["test_qa"][:N_QA]
    items = []
    for i, (art, fact) in enumerate(zip(arts, j7.build_fresh_qa_facts(len(arts)))):
        ids = tok.encode(art["text"], add_special_tokens=False)
        pre = tok.decode(ids[:240], skip_special_tokens=True)
        suf = tok.decode(ids[240:380], skip_special_tokens=True)
        prompt = (
            "Read the passage carefully and answer the question concisely."
            f"\n\n{pre}\n\n{fact['fact']}\n\n{suf}\n\n{fact['question']}"
        )
        items.append(
            {
                "id": f"{i:03d}",
                "article_id": art["article_id"],
                "gold": fact["gold"],
                "type": fact["type"],
                "token_ids": tok.encode(prompt, add_special_tokens=False),
            }
        )
    return items


def retrieval_items(ctx: int) -> list[dict[str, Any]]:
    """Same construction as the confirmation run (Qwen3-1.7B only)."""
    tok = _tokenizer("qwen3-1.7b")
    arts = _load(j7.SEALED_TEST_PATH)["test_retrieval"][:30]
    keys = j7.build_fresh_passkeys(len(arts))
    question = tok.encode(
        "\n\nQuestion: What is the exact verification passkey mentioned in the document above? "
        "Answer with ONLY the passkey.\nAnswer:",
        add_special_tokens=False,
    )
    items = []
    for a in range(RET_PLAN[ctx]):
        needle = tok.encode(
            f"\n\nIMPORTANT RECORD: The verification passkey for this document is {keys[a]}. "
            "Repeat it verbatim when asked.\n\n",
            add_special_tokens=False,
        )
        budget = ctx - len(needle) - len(question)
        body = tok.encode(arts[a]["text"], add_special_tokens=False)[:budget]
        assert len(body) == budget
        for d, depth in enumerate(DEPTHS):
            at = int(round(depth * budget))
            items.append(
                {
                    "id": f"a{a:02d}_d{d}",
                    "article_id": arts[a]["article_id"],
                    "depth": depth,
                    "gold": keys[a],
                    "token_ids": body[:at] + needle + body[at:] + question,
                }
            )
    return items


def part_items(part: str) -> list[dict[str, Any]]:
    kind, what = part.split(":")
    return qa_items(what) if kind == "qa" else retrieval_items(int(what))


def _items_sha(items: list[dict[str, Any]]) -> str:
    payload = [[it["id"], it["article_id"], it["gold"], it["token_ids"]] for it in items]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def part_model(part: str) -> str:
    kind, what = part.split(":")
    return what if kind == "qa" else "qwen3-1.7b"


def part_arms(part: str) -> dict[str, dict[str, Any]]:
    mkey = part_model(part)
    cid = f"{mkey}__half"
    arms = {**_load(CONFIRM_PPL)["cells"][cid]["arms"], **_load(PPL_LOCK)["cells"][cid]["arms"]}
    names = STORED_ARMS + NEW_ARMS if mkey == "qwen3-1.7b" else FURTHER_ARMS
    keep = ("kv_dtype", "kv_profile", "protected", "expected_bytes", "sig", "sha256")
    return {n: {k: arms[n][k] for k in keep} for n in names}


def stored_outputs(part: str) -> dict[str, dict[str, Any]]:
    """Raw outputs of the confirmation run, keyed by `<schedule sha>_<item id>`."""
    kind, what = part.split(":")
    if part_model(part) != "qwen3-1.7b" or not j7_host.IS_STORED_HOST:
        return {}  # another machine generates every output itself (stage4_amendment_second_host.md)
    name = "stage3_qa_qwen3_1_7b" if kind == "qa" else f"stage3_ret{what}_qwen3_1_7b"
    path = j7.J7_DIR / "raw_runs" / f"{name}_qwen3-1.7b_out.jsonl"
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        out[row["job_id"].split("_", 1)[1]] = row
    return out


def is_final(kind: str, gold: str, row: dict[str, Any]) -> bool:
    """Whether more tokens could not change the score of a stored output."""
    if row["generated_tokens"] < STORED_CAP[kind]:
        return True
    text = row["generated_text"]
    if kind == "ret":
        return j7.score_retrieval_strict(gold, text)
    return any(line.strip() for line in text.splitlines(keepends=True) if line.endswith(("\n", "\r")))


def lock_tasks() -> None:
    if TASKS_LOCK.exists():
        raise SystemExit(f"{TASKS_LOCK.name} already exists; refusing to change a locked protocol")
    confirm = _load(CONFIRM_TASKS)
    parts = {}
    for part in TASK_PARTS:
        kind, what = part.split(":")
        items, arms, old = part_items(part), part_arms(part), stored_outputs(part)
        reused = 0
        if old:
            block = confirm["qa_80_articles"]["items"] if kind == "qa" else confirm["retrieval_long_context"][what]["trials"]
            for name in STORED_ARMS:
                for it, r in zip(items, block[name], strict=True):
                    raw = old[f"{arms[name]['sha256']}_{it['id']}"]
                    assert raw["generated_text"] == r["generated_text"] and raw["prompt_tokens"] == len(it["token_ids"])
                    reused += is_final(kind, it["gold"], raw)
        parts[part] = {
            "model": part_model(part),
            "n_items": len(items),
            "n_articles": len({it["article_id"] for it in items}),
            "items_sha256": _items_sha(items),
            "arms": arms,
            "stored_outputs_already_final": reused,
        }
    lock = {
        "schema": "j7_extension_tasks_protocol_v1",
        "locked_at_utc": _now(),
        "status": "Extension defined after the confirmation results were known; prompts, schedules, caps and tests are fixed here before any of it is run.",
        "rationale": [
            "The confirmation run stopped QA after 20 and retrieval after 16 new tokens, and part of the outputs were cut before the answer ended.",
            "uniform_f16 and uniform_k8v8 give the ceilings that uniform_k8v4 alone cannot show; KL_sweep_key tests the expensive offline sweep.",
            "QA was measured on one model only.",
        ],
        "generation_cap": TASK_CAP,
        "stored_cap": STORED_CAP,
        "extension_rule": (
            "Decoding is greedy and deterministic, so an output with a larger cap begins with the stored output. A stored output is final when it "
            "stopped before its cap, when its first non-empty line is complete (QA), or when it already contains the passkey (retrieval). Every "
            "other stored job is generated again from the prompt with the larger cap, and the run aborts unless the new output starts with the "
            "stored token ids."
        ),
        "scoring": "Unchanged: QA answer containment in the first non-empty line (exact match also reported); retrieval requires the full passkey.",
        "primary_contrasts": PRIMARY,
        "secondary_contrasts": SECONDARY,
        "tests": {
            "qa": "Two-sided exact McNemar test per contrast; Holm over the primary contrasts within a model. Paired article bootstrap interval for the difference.",
            "retrieval": (
                "Two-sided exact sign-flip test over articles on the summed hit difference; Holm over the primary contrasts within a length. The same "
                "test pooled over the three lengths (20 articles) is the main retrieval test. Secondary contrasts are reported without adjustment."
            ),
        },
        "decision_rule": "All arms, items and models are reported whatever the outcome.",
        "order": TASK_PARTS,
        "stored_arms_without_hits_run_last": ZERO_ARMS,
        "confirm_tasks_sha256": _sha256(CONFIRM_TASKS),
        "ppl_lock_sha256": _sha256(PPL_LOCK),
        "sealed_split_sha256": _sha256(j7.SEALED_TEST_PATH),
        "parts": parts,
    }
    TASKS_LOCK.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(f"locked {TASKS_LOCK.relative_to(ROOT)} sha256={_sha256(TASKS_LOCK)}")
    for part, p in parts.items():
        uniq = {a["sha256"] for a in p["arms"].values()}
        print(f"  {part}: {p['n_items']} items x {len(uniq)} schedules, {p['stored_outputs_already_final']} stored outputs final")


def exact_mcnemar(a: list[bool], b: list[bool]) -> dict[str, Any]:
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n if n else 1.0
    return {"only_a": only_a, "only_b": only_b, "p": min(1.0, 2.0 * tail)}


def exact_sign_flip(diffs: list[int]) -> float:
    """Two-sided exact sign-flip p-value for the sum of integer cluster differences."""
    counts = {0: 1}
    for d in (abs(d) for d in diffs if d):
        nxt: dict[int, int] = {}
        for total, c in counts.items():
            for v in (total + d, total - d):
                nxt[v] = nxt.get(v, 0) + c
        counts = nxt
    obs = abs(sum(diffs))
    return sum(c for total, c in counts.items() if abs(total) >= obs) / sum(counts.values())


def holm(pvals: dict[str, float]) -> dict[str, float]:
    out, prev = {}, 0.0
    for i, (name, p) in enumerate(sorted(pvals.items(), key=lambda kv: kv[1])):
        prev = max(prev, min(1.0, (len(pvals) - i) * p))
        out[name] = prev
    return out


def score_part(part: str, items: list[dict[str, Any]], arms: dict[str, Any], texts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    kind = part.split(":")[0]
    rows: dict[str, list[dict[str, Any]]] = {}
    for name, arm in arms.items():
        rows[name] = []
        for it in items:
            r = texts[f"{arm['sha256']}_{it['id']}"]
            row = {k: it[k] for k in ("id", "article_id", "gold", "type", "depth") if k in it}
            row |= {"n_tokens": len(it["token_ids"]), "generated_text": r["generated_text"], "source": r["source"]}
            if kind == "qa":
                sc = j7.score_qa(it["gold"], r["generated_text"])
                row |= {"hit": sc["contains_gold"], "exact_match": sc["exact_match"], "first_line": sc["first_line"]}
                row["first_line_open"] = (
                    r["source"] != "stored" and r["generated_tokens"] >= TASK_CAP and not is_final("qa", it["gold"], r)
                )
            else:
                row["hit"] = j7.score_retrieval_strict(it["gold"], r["generated_text"])
            rows[name].append(row)
    summary = {
        n: {
            "hits": sum(r["hit"] for r in v),
            "n": len(v),
            **({"exact_match": sum(r["exact_match"] for r in v), "first_line_open": sum(r["first_line_open"] for r in v)} if kind == "qa" else {}),
        }
        for n, v in rows.items()
    }
    return {"summary": summary, "contrasts": contrasts(kind, rows), "rows": rows}


def contrasts(kind: str, rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out = {}
    for family, pairs in (("primary", PRIMARY), ("secondary", SECONDARY)):
        for a, b in pairs:
            if a not in rows or b not in rows:
                continue
            by_art: dict[str, list[int]] = {}
            for x, y in zip(rows[a], rows[b], strict=True):
                assert (x["id"], x["article_id"]) == (y["id"], y["article_id"])
                by_art.setdefault(x["article_id"], []).append(int(x["hit"]) - int(y["hit"]))
            diffs = [sum(v) for v in by_art.values()]
            boot = j7.paired_cluster_rate_bootstrap([sum(v) / len(v) for v in by_art.values()], [0.0] * len(by_art))
            c = {"family": family, "delta_hits": sum(diffs), "n_articles": len(diffs), "delta_rate": boot["delta_a_minus_b"], "ci95": boot["ci95"]}
            if kind == "qa":
                c |= exact_mcnemar([r["hit"] for r in rows[a]], [r["hit"] for r in rows[b]])
            else:
                c["p"] = exact_sign_flip(diffs)
            out[f"{a}_vs_{b}"] = c
    adj = holm({k: c["p"] for k, c in out.items() if c["family"] == "primary"})
    for k, p in adj.items():
        out[k]["p_holm"] = p
    return out


def run_tasks(threads: int, parts: list[str]) -> None:
    lock = _load(TASKS_LOCK)
    if not j7_host.matches(CONFIRM_TASKS, lock["confirm_tasks_sha256"]) or lock["ppl_lock_sha256"] != _sha256(PPL_LOCK):
        raise RuntimeError("Inputs changed since the lock")
    out = _load(TASKS_OUT) if TASKS_OUT.exists() else {"schema": "j7_extension_tasks_v1", "lock_sha256": _sha256(TASKS_LOCK), "parts": {}}
    if out["lock_sha256"] != _sha256(TASKS_LOCK):
        raise RuntimeError("Existing results belong to a different lock")
    for part in parts:
        if part in out["parts"]:
            print(f"{part}: done, skipping")
            continue
        plan, kind = lock["parts"][part], part.split(":")[0]
        items = part_items(part)
        if _items_sha(items) != plan["items_sha256"]:
            raise RuntimeError(f"{part}: prompts differ from the locked prompts")
        stored = stored_outputs(part)
        texts: dict[str, dict[str, Any]] = {}
        jobs, seen = [], set()
        for name in sorted(plan["arms"], key=lambda n: n in ZERO_ARMS and bool(stored)):
            arm = plan["arms"][name]
            if arm["sha256"] in seen:
                continue
            seen.add(arm["sha256"])
            for it in items:
                key = f"{arm['sha256']}_{it['id']}"
                if key in stored and is_final(kind, it["gold"], stored[key]):
                    texts[key] = {**stored[key], "source": "stored"}
                    continue
                jobs.append(
                    {
                        "job_id": key,
                        "mode": "generate",
                        "kv_dtype": arm["kv_dtype"],
                        "kv_profile": arm["kv_profile"],
                        "token_ids": it["token_ids"],
                        "max_tokens": lock["generation_cap"],
                        "max_context": len(it["token_ids"]) + CONTEXT_SLACK,
                        "expected_kv_bytes_per_token": arm["expected_bytes"],
                    }
                )
        prov = _provenance(threads)
        print(f"{part}: {len(jobs)} jobs, {len(texts)} stored outputs already final", flush=True)
        t0 = time.perf_counter()
        raw = j7.run_batch_rust(plan["model"], jobs, tag=f"stage4_{part.replace(':', '_')}", threads=threads)
        extended = 0
        for job in jobs:
            r = raw[job["job_id"]]
            old = stored.get(job["job_id"])
            if old:
                extended += 1
                if r["generated_ids"][: len(old["generated_ids"])] != old["generated_ids"]:
                    raise RuntimeError(f"{part} {job['job_id']}: output does not extend the stored output")
            texts[job["job_id"]] = {**r, "source": "extended" if old else "new"}
        res = score_part(part, items, plan["arms"], texts)
        out["parts"][part] = {
            "model": plan["model"],
            "provenance": prov,
            "wall_s": round(time.perf_counter() - t0, 1),
            "jobs": {"stored": len(texts) - len(jobs), "extended": extended, "new": len(jobs) - extended},
            **res,
        }
        _write_json(TASKS_OUT, out, 1)
        print(part, {n: s["hits"] for n, s in res["summary"].items()}, out["parts"][part]["wall_s"], "s", flush=True)
    if all(f"ret:{c}" in out["parts"] for c in RET_PLAN) and "ret:pooled" not in out:
        merged: dict[str, list[dict[str, Any]]] = {}
        for c in RET_PLAN:
            for n, rows in out["parts"][f"ret:{c}"]["rows"].items():
                merged.setdefault(n, []).extend({**r, "id": f"{c}_{r['id']}"} for r in rows)
        out["ret:pooled"] = {
            "summary": {n: {"hits": sum(r["hit"] for r in v), "n": len(v)} for n, v in merged.items()},
            "contrasts": contrasts("ret", merged),
        }
        _write_json(TASKS_OUT, out, 1)
        print("pooled retrieval", {n: s["hits"] for n, s in out["ret:pooled"]["summary"].items()})


EXT_BIN = ROOT / "target" / "ext_bin" / f"mnemosyne-batch-eval-ext{j7_host.EXE}"
RAW = j7_host.raw_dir(j7.J7_DIR)


def _single_instance() -> Any:
    """Hold an exclusive lock so that two runs never write the same output files."""
    RAW.mkdir(parents=True, exist_ok=True)
    handle = (RAW / "stage4.lock").open("a+")
    handle.seek(0)
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("Another extension run is active; not starting a second one.") from None
    return handle


def _drop_partial_lines() -> None:
    """Remove an incomplete last line left by an interrupted run; complete rows are kept."""
    for path in RAW.glob("stage4_*_out.jsonl"):
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        good = []
        for line in lines:
            try:
                json.loads(line)
            except json.JSONDecodeError:
                continue
            good.append(line if line.endswith("\n") else line + "\n")
        if good != lines:
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(good), encoding="utf-8")
            tmp.replace(path)
            print(f"{path.name}: dropped {len(lines) - len(good)} incomplete line(s)")


def _write_json(path: Path, obj: Any, indent: int) -> None:
    """Replace `path` in one step, so an interruption cannot leave half a file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=indent), encoding="utf-8")
    tmp.replace(path)


def _lower_priority() -> None:
    """Keep the workstation usable: child processes inherit the below-normal class."""
    if sys.platform == "win32":
        import ctypes

        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)


def run_probes(threads: int) -> bool:
    """PyTorch probes under their own protocols (stage 5 and stage 6). A failure does not stop the queue."""

    def call(script: str, *argv: str) -> bool:
        cmd = [sys.executable, "-u", str(ROOT / "research" / script), *argv]
        code = subprocess.run([*cmd, "--threads", str(threads)], cwd=ROOT).returncode
        if code:
            print(f"{script} {' '.join(argv)}: exit code {code}", flush=True)
        return code == 0

    ok = call("probe_modern_mechanism.py", "run") and call("probe_modern_mechanism.py", "summary")
    if not (ROOT / "models" / "Qwen3.5-4B" / ".verified").exists():
        print("Qwen3.5-4B: files not downloaded and verified yet, skipping", flush=True)
        return False
    hybrid = "probe_hybrid_qwen35.py"
    locked = (j7.J7_DIR / "stage6_hybrid_qwen35_protocol.json").exists() or call(hybrid, "lock")
    return bool(ok & (locked and call(hybrid, "run")) & call("probe_modern_mechanism.py", "run", "--models", "qwen3.5-4b"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["lock-ppl", "ppl", "lock-tasks", "tasks", "all", "probes"], help="all: perplexity and tasks (1-3 GB RAM); probes: PyTorch probes (up to 11 GB RAM)")
    ap.add_argument("--threads", type=int, default=4, help="results do not depend on this for the Rust evaluator")
    ap.add_argument("--parts", nargs="+", choices=TASK_PARTS, default=TASK_PARTS)
    ap.add_argument("--bin", type=Path, default=EXT_BIN, help="mnemosyne-batch-eval executable")
    args = ap.parse_args()
    np.seterr(all="raise", under="ignore")
    j7.BATCH_BIN = args.bin.resolve()
    if args.stage == "lock-ppl":
        lock_ppl()
    elif args.stage == "lock-tasks":
        lock_tasks()
    else:
        lock = _single_instance()
        _lower_priority()
        _drop_partial_lines()
        if args.stage in ("ppl", "all"):
            run_ppl(args.threads)
        if args.stage in ("tasks", "all"):
            run_tasks(args.threads, args.parts)
        ok = args.stage != "probes" or run_probes(args.threads)
        lock.close()
        if not ok:
            print("PyTorch probes incomplete; run the same command again")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
