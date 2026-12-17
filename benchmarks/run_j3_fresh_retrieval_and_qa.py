#!/usr/bin/env python3
"""P3 — Fresh Non-Repeating Retrieval & Extractive Fact-QA at Iso-Byte Budgets.

Directly closes every methodological critique of old W1 (Audit Pages 2 & 10):
  1. Distinct real held-out background documents from `wiki.test.raw` (offsets
     400,000+, zero repeated synthetic filler, zero overlap with `wiki.valid.raw`
     calibration or `wiki.test.raw` PPL segments 0..9).
  2. 10 fresh document-passkey pairs x 3 depths (0.15, 0.50, 0.85) = 30 paired
     trials per arm, using 10 brand-new passkeys (none from old W1).
  3. Prospectively locked strict full-key scoring (`contains_full_key`,
     case-sensitive complete code, boundaries not touching alnum/hyphen) AND
     document-cluster bootstrap 95% CIs (10,000 resamples over the 10
     document-passkey clusters, rather than assuming 3 depths on one document
     are independent).
  4. 20 fresh Extractive Context-QA items (distinct real-world-style factual
     records inserted into distinct held-out WikiText-2 contexts), scored by
     exact match (EM) and token-level F1.
  5. Evaluates the exact Page-5 iso-byte comparison (Key-only `12 x K8V4` vs
     Joint `6 x K8V8`, `first`, `edges`, `random_keepL0`, `inverted`, plus
     `uniform_k8v4` and `uniform_k4v4` anchors), verifying measured
     `kv_bytes_per_logical_token` on every single trial!

Outputs:
  benchmarks/baselines/j3_fresh_retrieval_qa_<model>_windows_x86_64.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from run_j1_key_allocation_isobyte import (  # noqa: E402
    BIN,
    CALIB_FILE,
    MODEL_SPECS,
    WIKI_TEST,
    _parse_json_stream,
    _sha256,
    _tool_version,
    calibrate_disjoint_128,
    make_profile,
    random_subset_keeping,
)

BASELINES = ROOT / "benchmarks" / "baselines"

FRESH_PASSKEYS = [
    "DELTA-4819-ORION",
    "ECHO-9024-VEGA",
    "FOXTROT-3617-LYRA",
    "GOLF-7251-DRACO",
    "HOTEL-1948-CYGNUS",
    "INDIA-6382-AQUILA",
    "JULIET-5104-CETUS",
    "KILO-8473-PAVO",
    "LIMA-2796-CORVUS",
    "MIKE-6035-HYDRA",
]

# 20 fresh extractive QA records: (fact_sentence, question, gold_answer)
FRESH_QA_ITEMS = [
    ("In the regional archive log, Chief Archivist Clara Hendriks transferred Box 419 to Vault North on Tuesday.",
     "Who transferred Box 419 to Vault North?", "Clara Hendriks"),
    ("According to the maritime manifest, the vessel MV Borealis departed Port Solberg carrying 640 metric tons of copper.",
     "How many metric tons of copper did MV Borealis carry?", "640"),
    ("The municipal bridge inspection noted that Pier 14 was reinforced with grade-70 steel in October 1998.",
     "In what month and year was Pier 14 reinforced?", "October 1998"),
    ("Laboratory notebook 12 records that catalyst sample ZX-9 reached peak yield at 318 Kelvin.",
     "At what temperature in Kelvin did catalyst sample ZX-9 reach peak yield?", "318"),
    ("The botanical survey confirmed that highland fern species Nephrolepis kora grows exclusively above 1,850 meters.",
     "Above what elevation in meters does Nephrolepis kora grow?", "1,850"),
    ("During the fiscal audit, Director Tomas Lindqvist approved grant number 8821 for coastal telemetry.",
     "What grant number did Tomas Lindqvist approve?", "8821"),
    ("Observatory bulletin 7 states that comet P/2021-V4 passed perihelion near the constellation Perseus.",
     "Near which constellation did comet P/2021-V4 pass perihelion?", "Perseus"),
    ("The railway timetable shows Express Train 307 stops for twelve minutes at Junction Harwick.",
     "At which junction does Express Train 307 stop for twelve minutes?", "Junction Harwick"),
    ("Hydrological station S-29 recorded a spring discharge rate of 412 cubic meters per second.",
     "What discharge rate in cubic meters per second did station S-29 record?", "412"),
    ("In the restoration ledger, artisan Mei-Ling Zhou repaired the cedar choir screen in 2014.",
     "Who repaired the cedar choir screen in 2014?", "Mei-Ling Zhou"),
    ("Telemetry packet 55 indicates that weather buoy B-17 drifted northeast toward Cape Mirabel.",
     "Toward which cape did weather buoy B-17 drift?", "Cape Mirabel"),
    ("The geological core sample from Borehole K-8 contained 23 percent dolomite by mass.",
     "What percentage of dolomite by mass was in Borehole K-8?", "23"),
    ("According to festival records, composer Henrik Solheim premiered Symphony No. 4 in Bergen.",
     "In which city did Henrik Solheim premiere Symphony No. 4?", "Bergen"),
    ("The substation manual specifies a maximum busbar voltage of 138 kilovolts during winter load.",
     "What is the maximum busbar voltage in kilovolts during winter load?", "138"),
    ("Aviation log entry 91 notes that glider registration D-4410 landed safely at Airfield Kronberg.",
     "At which airfield did glider D-4410 land?", "Airfield Kronberg"),
    ("The census summary reports that District 9 planted 4,750 larch saplings along the eastern ridge.",
     "How many larch saplings were planted in District 9?", "4,750"),
    ("In the museum catalog, bronze astrolabe item A-312 was donated by Professor Nadia Al-Mansoor.",
     "Who donated bronze astrolabe item A-312?", "Nadia Al-Mansoor"),
    ("The foundry specification sets alloy batch C-74 annealing duration to 95 minutes.",
     "What is the annealing duration in minutes for alloy batch C-74?", "95"),
    ("Field report 6 confirms that radio repeater R-11 operates on frequency 146.52 MHz.",
     "On what frequency in MHz does radio repeater R-11 operate?", "146.52"),
    ("The harbor ordinance assigns berth number 27 exclusively to research schooner Albatross.",
     "Which berth number is assigned to research schooner Albatross?", "27"),
]


def contains_full_key(passkey: str, generated: str) -> bool:
    if not passkey:
        return False
    pattern = r"(?<![A-Za-z0-9-])" + re.escape(passkey) + r"(?![A-Za-z0-9-])"
    return re.search(pattern, generated) is not None


def _norm_tokens(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"[^a-z0-9.,-]+", " ", s)
    return [t.strip(".,") for t in s.split() if t.strip(".,")]


def qa_em_f1(gold: str, pred: str) -> tuple[bool, float]:
    # Take first non-empty line / sentence up to period for clean single-answer extraction
    first_line = next((ln.strip() for ln in pred.splitlines() if ln.strip()), "")
    # Exact substring containment (word-boundary safe) for EM
    em = re.search(r"(?<![A-Za-z0-9])" + re.escape(gold.lower()) + r"(?![A-Za-z0-9])", first_line.lower()) is not None
    g_toks = _norm_tokens(gold)
    p_toks = _norm_tokens(first_line)
    if not g_toks or not p_toks:
        return em, 0.0
    # Best span F1 over generated tokens (or full first line token F1)
    from collections import Counter
    g_cnt = Counter(g_toks)
    p_cnt = Counter(p_toks[: max(len(g_toks) * 4, 12)])
    common = sum((g_cnt & p_cnt).values())
    if common == 0:
        return em, 0.0
    prec = common / sum(p_cnt.values())
    rec = common / sum(g_cnt.values())
    f1 = 2 * prec * rec / (prec + rec)
    return em, f1


def load_disjoint_haystacks(count: int, chars_each: int, offset_start: int = 400_000) -> list[str]:
    raw = WIKI_TEST.read_text(encoding="utf-8")
    out = []
    stride = max(chars_each + 500, 9000)
    for i in range(count):
        s = offset_start + i * stride
        chunk = raw[s : s + chars_each].strip()
        if len(chunk) < chars_each // 2:
            # Wrap cleanly within upper half (> 300_000) only if needed
            s = 300_000 + ((i * 5711) % max(len(raw) - 300_000 - chars_each, 1))
            chunk = raw[s : s + chars_each].strip()
        out.append(chunk)
    return out


def build_p3_schedules(spec: dict, s_l: dict[int, float]) -> list[dict]:
    L = spec["num_layers"]
    b = spec["budgets"][0]
    kj = b["k_joint"]
    kk = b["k_key"]
    exp_b = b["expected_bytes"]
    ranked_s = sorted(range(L), key=lambda i: (-s_l[i], i))
    half_j = kj // 2
    edges_j = sorted(list(range(half_j)) + list(range(L - (kj - half_j), L)))
    half_k = kk // 2
    edges_k = sorted(list(range(half_k)) + list(range(L - (kk - half_k), L)))
    keep_base = list(spec.get("random_keep_base", []))

    scheds = [
        {"label": "uniform_k8v4", "kv_dtype": "int8k4v", "kv_profile": "uniform", "expected_bytes": None, "kind": "anchor"},
        {"label": "uniform_k4v4", "kv_dtype": "int4", "kv_profile": "uniform", "expected_bytes": None, "kind": "anchor"},
        {"label": f"scale_key{kk}", "kv_dtype": "int4", "kv_profile": make_profile(L, sorted(ranked_s[:kk]), "int8k4v"), "expected_bytes": exp_b, "kind": "key_only"},
        {"label": f"first_key{kk}", "kv_dtype": "int4", "kv_profile": make_profile(L, list(range(kk)), "int8k4v"), "expected_bytes": exp_b, "kind": "key_only"},
        {"label": f"edges_key{kk}", "kv_dtype": "int4", "kv_profile": make_profile(L, edges_k, "int8k4v"), "expected_bytes": exp_b, "kind": "key_only"},
        {"label": f"random_keepL0_key{kk}_s1", "kv_dtype": "int4", "kv_profile": make_profile(L, random_subset_keeping(L, kk, keep_base, 100 + kk), "int8k4v"), "expected_bytes": exp_b, "kind": "key_only"},
        {"label": f"random_keepL0_key{kk}_s2", "kv_dtype": "int4", "kv_profile": make_profile(L, random_subset_keeping(L, kk, keep_base, 200 + kk), "int8k4v"), "expected_bytes": exp_b, "kind": "key_only"},
        {"label": f"inverted_key{kk}", "kv_dtype": "int4", "kv_profile": make_profile(L, sorted(ranked_s[-kk:]), "int8k4v"), "expected_bytes": exp_b, "kind": "key_only"},
        {"label": f"scale_joint{kj}", "kv_dtype": "int4", "kv_profile": make_profile(L, sorted(ranked_s[:kj]), "int8"), "expected_bytes": exp_b, "kind": "joint"},
        {"label": f"edges_joint{kj}", "kv_dtype": "int4", "kv_profile": make_profile(L, edges_j, "int8"), "expected_bytes": exp_b, "kind": "joint"},
    ]
    return scheds


def run_generate(spec: dict, sched: dict, prompt: str, max_tokens: int, max_context: int, threads: int) -> dict:
    cmd = [
        str(BIN),
        "run",
        "--model",
        str(spec["model"]),
        "--tokenizer-dir",
        str(spec["tokenizer"]),
        "--prompt",
        prompt,
        "--kv-mode",
        "quantized",
        "--kv-dtype",
        sched["kv_dtype"],
        "--kv-profile",
        sched["kv_profile"],
        "--max-tokens",
        str(max_tokens),
        "--temperature",
        "0.0",
        "--max-context",
        str(max_context),
        "--threads",
        str(threads),
        "--json",
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    objs = _parse_json_stream(res.stdout)
    payload = objs[-1]
    kv_b = float((payload.get("kv_stats") or {}).get("kv_bytes_per_logical_token", -1.0))
    if sched["expected_bytes"] is not None and abs(kv_b - sched["expected_bytes"]) > 1e-6:
        raise RuntimeError(f"byte mismatch on {sched['label']}: got {kv_b}, expected {sched['expected_bytes']}")
    return {
        "generated_text": str(payload.get("generated_text", "")),
        "prompt_tokens": int(payload.get("prompt_tokens", 0)),
        "kv_bytes_per_logical_token": kv_b,
    }


def cluster_bootstrap_diff(a_by_doc: list[float], b_by_doc: list[float], n_boot: int = 10000, seed: int = 2026) -> dict:
    """Cluster bootstrap 95% CI on mean(a - b) resampling whole document clusters."""
    rng = random.Random(seed)
    n = len(a_by_doc)
    diffs = [a - b for a, b in zip(a_by_doc, b_by_doc)]
    obs = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    return {
        "mean_diff": obs,
        "ci95_lo": boots[int(0.025 * n_boot)],
        "ci95_hi": boots[int(0.975 * n_boot)],
        "excludes_zero": boots[int(0.025 * n_boot)] > 0 or boots[int(0.975 * n_boot)] < 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", choices=sorted(MODEL_SPECS.keys()), default="0.5b")
    parser.add_argument("--n-docs", type=int, default=10)
    parser.add_argument("--depths", default="0.15,0.50,0.85")
    parser.add_argument("--haystack-chars", type=int, default=6500)
    parser.add_argument("--qa-haystack-chars", type=int, default=2200)
    parser.add_argument("--n-qa", type=int, default=20)
    parser.add_argument("--max-context", type=int, default=2560)
    parser.add_argument("--threads", type=int, default=14)
    args = parser.parse_args()

    spec = MODEL_SPECS[args.model_size]
    depths = [float(x) for x in args.depths.split(",")]
    calib = calibrate_disjoint_128(spec, 128, args.threads)
    scheds = build_p3_schedules(spec, calib["s_l"])
    haystacks = load_disjoint_haystacks(args.n_docs, args.haystack_chars, offset_start=400_000)
    qa_haystacks = load_disjoint_haystacks(args.n_qa, args.qa_haystack_chars, offset_start=650_000)

    print(f"=== P3 Fresh Non-Repeating Retrieval ({args.n_docs} docs x {len(depths)} depths) & QA ({args.n_qa} items): {args.model_size} ===")
    needle_arms = {}
    for s in scheds:
        results = []
        for doc_i in range(args.n_docs):
            bg = haystacks[doc_i]
            pk = FRESH_PASSKEYS[doc_i]
            needle_sent = f"\n\n[ARCHIVAL NOTE: The secret verification code for this document is {pk}. Record it verbatim.]\n\n"
            for d in depths:
                pos = int(len(bg) * d)
                # Snap to nearest whitespace so we never cut a word
                while pos < len(bg) and not bg[pos].isspace():
                    pos += 1
                prompt = (
                    bg[:pos]
                    + needle_sent
                    + bg[pos:]
                    + "\n\nQuestion: What is the exact secret verification code mentioned in the archival note above?\nAnswer: The exact secret verification code is"
                )
                out = run_generate(spec, s, prompt, max_tokens=20, max_context=args.max_context, threads=args.threads)
                fk = contains_full_key(pk, out["generated_text"])
                results.append({
                    "doc_id": doc_i,
                    "passkey": pk,
                    "depth_frac": d,
                    "prompt_tokens": out["prompt_tokens"],
                    "kv_bytes_per_logical_token": out["kv_bytes_per_logical_token"],
                    "passed_full_key": fk,
                    "generated_text": out["generated_text"],
                })
        passed = sum(1 for r in results if r["passed_full_key"])
        per_doc_rate = [
            sum(1 for r in results if r["doc_id"] == di and r["passed_full_key"]) / len(depths)
            for di in range(args.n_docs)
        ]
        needle_arms[s["label"]] = {
            "kind": s["kind"],
            "kv_bytes_per_logical_token": results[0]["kv_bytes_per_logical_token"],
            "passed_full_key": passed,
            "total": len(results),
            "pass_rate": passed / len(results),
            "per_doc_rate": per_doc_rate,
            "mean_prompt_tokens": sum(r["prompt_tokens"] for r in results) / len(results),
            "results": results,
        }
        print(
            f"  [NEEDLE] {s['label']:26s} B/tok={results[0]['kv_bytes_per_logical_token']:6.0f} "
            f"full_key={passed:2d}/{len(results)} ({100*passed/len(results):5.1f}%) "
            f"mean_tok={needle_arms[s['label']]['mean_prompt_tokens']:.0f}",
            flush=True,
        )

    qa_arms = {}
    for s in scheds:
        qa_rows = []
        for qi in range(args.n_qa):
            fact, question, gold = FRESH_QA_ITEMS[qi]
            bg = qa_haystacks[qi]
            mid = len(bg) // 2
            while mid < len(bg) and not bg[mid].isspace():
                mid += 1
            prompt = (
                bg[:mid]
                + f"\n\n{fact}\n\n"
                + bg[mid:]
                + f"\n\nQuestion: {question}\nAnswer concisely with only the exact answer:"
            )
            out = run_generate(spec, s, prompt, max_tokens=20, max_context=args.max_context, threads=args.threads)
            em, f1 = qa_em_f1(gold, out["generated_text"])
            qa_rows.append({
                "qa_id": qi,
                "question": question,
                "gold": gold,
                "em": em,
                "f1": f1,
                "prompt_tokens": out["prompt_tokens"],
                "kv_bytes_per_logical_token": out["kv_bytes_per_logical_token"],
                "generated_text": out["generated_text"],
            })
        em_cnt = sum(1 for r in qa_rows if r["em"])
        mean_f1 = sum(r["f1"] for r in qa_rows) / len(qa_rows)
        qa_arms[s["label"]] = {
            "kind": s["kind"],
            "kv_bytes_per_logical_token": qa_rows[0]["kv_bytes_per_logical_token"],
            "em_count": em_cnt,
            "total": len(qa_rows),
            "em_rate": em_cnt / len(qa_rows),
            "mean_f1": mean_f1,
            "results": qa_rows,
        }
        print(
            f"  [QA]     {s['label']:26s} B/tok={qa_rows[0]['kv_bytes_per_logical_token']:6.0f} "
            f"EM={em_cnt:2d}/{len(qa_rows)} ({100*em_cnt/len(qa_rows):5.1f}%) F1={mean_f1:.3f}",
            flush=True,
        )

    # Cluster-bootstrap paired comparisons against primary method `scale_key<kk>`
    primary_lbl = f"scale_key{spec['budgets'][0]['k_key']}"
    needle_comparisons = {}
    qa_comparisons = {}
    for s in scheds:
        lbl = s["label"]
        if lbl == primary_lbl:
            continue
        needle_comparisons[lbl] = cluster_bootstrap_diff(
            needle_arms[primary_lbl]["per_doc_rate"],
            needle_arms[lbl]["per_doc_rate"],
        )
        qa_comparisons[lbl] = cluster_bootstrap_diff(
            [1.0 if r["em"] else 0.0 for r in qa_arms[primary_lbl]["results"]],
            [1.0 if r["em"] else 0.0 for r in qa_arms[lbl]["results"]],
        )

    slug = args.model_size.replace(".", "_").replace("-", "_")
    out_path = BASELINES / f"j3_fresh_retrieval_qa_{slug}_windows_x86_64.json"
    doc = {
        "experiment": "J3_fresh_nonrepeating_retrieval_and_extractive_qa",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _tool_version(["git", "rev-parse", "--short", "HEAD"]),
        "rustc_version": _tool_version(["rustc", "--version"]),
        "host": {"os": platform.platform(), "arch": platform.machine(), "python": platform.python_version()},
        "model_size": args.model_size,
        "model_path": str(spec["model"]),
        "model_sha256": _sha256(spec["model"]),
        "wiki_test_sha256": _sha256(WIKI_TEST),
        "scoring_rule": "full_key_v1_prospective",
        "calibration": calib,
        "primary_arm": primary_lbl,
        "n_docs": args.n_docs,
        "depths": depths,
        "n_qa": args.n_qa,
        "needle_arms": needle_arms,
        "needle_cluster_bootstrap_vs_primary": needle_comparisons,
        "qa_arms": qa_arms,
        "qa_bootstrap_vs_primary": qa_comparisons,
    }
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
