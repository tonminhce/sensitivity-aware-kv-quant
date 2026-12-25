#!/usr/bin/env python3
"""Stage 8: passkey retrieval with a conditioned 4-bit cache, in the Rust engine.

Documents are joined from the 60 articles of the sealed split that stages 3-6 did not use.

    python research/run_stage8_retrieval.py lock
    python research/run_stage8_retrieval.py run --model qwen3-1.7b
    python research/run_stage8_retrieval.py analyze
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
J7 = ROOT / "benchmarks" / "j7_revision"
sys.path.insert(0, str(J7))
import run_j7_pipeline as j7  # noqa: E402

LOCK = J7 / "stage8_conditioned_retrieval_protocol.json"
SEALED = J7 / "sealed_test_splits_v1.json"
PPL = ROOT / "benchmarks" / "baselines" / "j7_confirm_ppl_windows_x86_64.json"
RAW = J7 / "raw_runs_macos_arm64"
OUT = ROOT / "benchmarks" / "baselines" / "j9_conditioned_retrieval_macos_arm64.json"
EVALUATOR = ROOT / "target" / "ext_bin" / "mnemosyne-batch-eval-cond"
CONTEXTS = {"qwen3-1.7b": (2048, 4096), "qwen3-4b": (4096,)}
DEPTHS, DOCS, MARGIN = (0.15, 0.5, 0.85), 15, 0.10
WORDS = ("CEDAR", "FALCON", "MARBLE", "ORCHID", "GRANITE", "LANTERN", "PEBBLE", "THISTLE")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock() -> None:
    assert not LOCK.exists(), "already locked"
    cells = json.loads(PPL.read_text())["cells"]
    models = {}
    for m, contexts in CONTEXTS.items():
        old = cells[f"{m}__half"]["arms"]
        maps = f"target/conditioners/compact/{m}_diag_diag.mkvc"
        same = {"kv_profile": "uniform", "kv_conditioner": maps}
        u4 = old["uniform_k4v4"]["expected_bytes"]
        d = 128 * 8 * len(old["P1_key"]["kv_profile"].split(","))  # entries of K (or V) per token
        arms = {"f16": {"kv_dtype": "f16", "kv_profile": "uniform", "bytes": 4 * d}}
        for name, key in (("paper_k8v4", "uniform_k8v4"), ("paper_key", "P1_key"), ("paper_u4", "uniform_k4v4")):
            arms[name] = {"kv_dtype": old[key]["kv_dtype"], "kv_profile": old[key]["kv_profile"], "bytes": old[key]["expected_bytes"]}
        arms["diag_u4"] = {"kv_dtype": "mid4k4v", **same, "bytes": u4}
        arms["diag_u3"] = {"kv_dtype": "mid3k3v", **same, "bytes": u4 - d // 4}
        models[m] = {"contexts": contexts, "gguf_sha256": sha(ROOT / j7.MODEL_SPECS[m]["gguf"]), "maps_sha256": sha(ROOT / maps), "arms": arms}
    LOCK.write_text(json.dumps({
        "schema": "j9_conditioned_retrieval_protocol_v1",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "Locked after exploratory retrieval on development articles (Qwen3-1.7B, 2K and 4K, 18 items per cell: conditioned 4-bit 17 and 17, F16 17 and 18) and before any output on the documents below.",
        "engine": "Rust evaluator, 8 threads, prefill chunks of 64 tokens",
        "files": {str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__).resolve(), EVALUATOR, SEALED, PPL)},
        "documents": "Articles 60-119 of test_ppl joined in order. Document i starts at article 4 i (cyclic), so the 2K documents are disjoint and neighbouring 4K documents share half of their text. One passkey per document, three depths. Greedy decoding, at most 48 new tokens.",
        "scoring": "The full passkey occurs in the output (as in stages 3 and 4).",
        "n_documents": DOCS, "depths": DEPTHS, "margin": MARGIN, "models": models,
        "primary": {
            "R1": "diag_u4 > paper_u4 at equal bytes (one-sided exact sign-flip over documents, contexts pooled per document; Holm over the 2 models).",
            "R2": "diag_u4 is not worse than f16 by 10 points or more (lower 5% point of the bootstrap over documents above -0.10).",
        },
        "secondary": ["diag_u4 against paper_key (fewer bytes) and paper_k8v4, two-sided exact sign-flip", "diag_u3 against f16", "hits per context and depth"],
        "rules": ["All arms, contexts and items are reported whatever the outcome."],
    }, indent=1), encoding="utf-8")  # fmt: skip
    print(f"locked {LOCK.name} sha256 {sha(LOCK)}")


def items(model: str, contexts) -> list[dict]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(j7.MODEL_SPECS[model]["hf_dir"], local_files_only=True)
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    arts = [a["by_model"][model]["token_ids"] for a in json.loads(SEALED.read_text(encoding="utf-8"))["test_ppl"][60:120]]
    rng, out = random.Random(20261226), []
    q = enc("\n\nQuestion: What is the exact verification passkey mentioned in the document above? Answer with ONLY the passkey.\nAnswer:")
    for doc in range(DOCS):
        key = f"{rng.choice(WORDS)}-{rng.randint(1000, 9999)}-{rng.choice('BCDFGHKLM')}{rng.randint(1, 9)}"
        needle = enc(f"\n\nIMPORTANT RECORD: The verification passkey for this document is {key}. Repeat it verbatim when asked.\n\n")
        text = sum(arts[4 * doc :] + arts[: 4 * doc], [])
        for ctx in contexts:
            body = text[: ctx - len(needle) - len(q)]
            for depth in DEPTHS:
                at = round(depth * len(body))
                out.append({"id": f"{ctx}|{doc}|{depth}", "ctx": ctx, "doc": doc, "depth": depth, "gold": key, "token_ids": body[:at] + needle + body[at:] + q})
    return out


def run(model: str) -> None:
    protocol = json.loads(LOCK.read_text(encoding="utf-8"))
    for name, digest in protocol["files"].items():
        assert sha(ROOT / name) == digest, f"{name} changed after the lock"
    cell, spec = protocol["models"][model], j7.MODEL_SPECS[model]
    assert sha(ROOT / spec["gguf"]) == cell["gguf_sha256"]
    assert sha(ROOT / cell["arms"]["diag_u4"]["kv_conditioner"]) == cell["maps_sha256"]
    raw = RAW / f"stage8_{model}.jsonl"
    done = {json.loads(line)["job_id"] for line in raw.read_text().splitlines()} if raw.exists() else set()
    jobs = []
    for it in items(model, cell["contexts"]):
        for name, arm in cell["arms"].items():
            job = {"job_id": f"{name}|{it['id']}", "mode": "generate", "token_ids": it["token_ids"], "max_tokens": 48, "max_context": it["ctx"] + 64}
            job |= {k: v for k, v in arm.items() if k != "bytes"} | {"expected_kv_bytes_per_token": arm["bytes"]}
            if job["job_id"] not in done:
                jobs.append(job)
    print(f"{model}: {len(done)} done, {len(jobs)} to run", flush=True)
    path = ROOT / "target" / f"stage8_{model}_jobs.jsonl"
    path.write_text("".join(json.dumps(j) + "\n" for j in jobs))
    subprocess.run([EVALUATOR, "--model", spec["gguf"], "--tokenizer-dir", spec["hf_dir"], "--jobs", path, "--output", raw, "--append", "--threads", "8", "--chunk-size", "64"], check=True, cwd=ROOT)


def sign_flip(d: np.ndarray) -> tuple[float, float]:
    """Exact one-sided (> 0) and two-sided p values over the documents with a difference."""
    d = d[d != 0]
    if not len(d):
        return 1.0, 1.0
    signs = 1 - 2 * ((np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1)
    total = signs @ d
    return float((total >= d.sum() - 1e-9).mean()), float((np.abs(total) >= abs(d.sum()) - 1e-9).mean())


def analyze() -> None:
    protocol, res = json.loads(LOCK.read_text(encoding="utf-8")), {}
    for m, cell in protocol["models"].items():
        rows = {r["job_id"]: r for r in map(json.loads, (RAW / f"stage8_{m}.jsonl").read_text().splitlines())}
        its = items(m, cell["contexts"])
        hit = {a: np.array([j7.score_retrieval_strict(it["gold"], rows[f"{a}|{it['id']}"]["generated_text"]) for it in its], float) for a in cell["arms"]}
        doc = np.array([it["doc"] for it in its])
        per_doc = {a: np.array([h[doc == i].mean() for i in range(DOCS)]) for a, h in hit.items()}
        boot = np.random.default_rng(20261226).integers(0, DOCS, (100_000, DOCS))
        res[m] = {"n": len(its), "hits": {a: int(h.sum()) for a, h in hit.items()}, "by_cell": {}, "contrasts": {}}
        for c in cell["contexts"]:
            for d in DEPTHS:
                pick = np.array([it["ctx"] == c and it["depth"] == d for it in its])
                res[m]["by_cell"][f"{c}|{d}"] = {a: int(h[pick].sum()) for a, h in hit.items()}
        for a, b in (("diag_u4", "paper_u4"), ("diag_u4", "f16"), ("diag_u4", "paper_key"), ("diag_u4", "paper_k8v4"), ("diag_u3", "f16")):
            d = per_doc[a] - per_doc[b]
            one, two = sign_flip(d)
            lo, hi = np.quantile(d[boot].mean(1), (0.05, 0.95))
            res[m]["contrasts"][f"{a} - {b}"] = {"mean": float(d.mean()), "p_greater": one, "p_two_sided": two, "boot90": [float(lo), float(hi)]}
    ps = sorted((res[m]["contrasts"]["diag_u4 - paper_u4"]["p_greater"], m) for m in res)
    holm = [min(1.0, len(ps) * ps[0][0])]
    holm += [max(holm[0], p) for p, _ in ps[1:]]
    for (_, m), p in zip(ps, holm):
        res[m]["contrasts"]["diag_u4 - paper_u4"]["p_greater_holm"] = p
    OUT.write_text(json.dumps({"protocol_sha256": sha(LOCK), "models": res}, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("lock", "run", "analyze"))
    ap.add_argument("--model", choices=CONTEXTS)
    a = ap.parse_args()
    {"lock": lock, "run": lambda: run(a.model), "analyze": analyze}[a.step]()
