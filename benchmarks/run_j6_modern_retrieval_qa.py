#!/usr/bin/env python3
"""J6-Downstream — Prospective Fresh Non-Repeating Retrieval & Extractive Fact-QA
on Modern 2025-2026 Models (Scale-Key P1 vs Query-Aware-Key P4 vs Joint vs Baselines).

Reuses the exact prospectively locked fresh evaluation protocol from J3:
  - 10 distinct held-out `wiki.test.raw` documents (character offsets 400k+, zero overlap
    with calibration or PPL segments) x 10 brand-new passkeys x 3 depths (0.15, 0.50, 0.85)
    = 30 paired trials per arm, scored strictly with `full_key_v1` and 10,000-resample
    document-cluster bootstrap 95% CIs over the 10 document-passkey clusters.
  - 20 fresh extractive fact-QA records embedded in 20 disjoint `wiki.test.raw` passages
    (character offsets 650k+), scored by boundary-safe Exact Match (EM) and token-level F1.
  - Asserts exact measured `kv_bytes_per_logical_token` on EVERY single trial!

Outputs:
  benchmarks/baselines/j6_modern_retrieval_qa_<model>_windows_x86_64.json
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from run_j3_fresh_retrieval_and_qa import (  # noqa: E402
    FRESH_PASSKEYS,
    FRESH_QA_ITEMS,
    cluster_bootstrap_diff,
    contains_full_key,
    load_disjoint_haystacks,
    qa_em_f1,
)
from run_j6_modern_isobyte_and_query import (  # noqa: E402
    BASELINES,
    MNEMOSYNE,
    MODEL_SPECS,
    _git_commit,
    _tok_args,
    build_schedules,
    calibrate_rust,
)


def run_generate(
    spec: dict[str, Any],
    sched: dict[str, Any],
    prompt_text: str,
    max_tokens: int,
    max_context: int,
    threads: int,
) -> dict[str, Any]:
    cmd = [
        str(MNEMOSYNE), "run",
        "--model", str(spec["model"]),
        *_tok_args(spec),
        "--prompt", prompt_text,
        "--max-tokens", str(max_tokens),
        "--kv-mode", "quantized",
        "--kv-dtype", sched["kv_dtype"],
        "--kv-profile", sched["kv_profile"],
        "--max-context", str(max_context),
        "--threads", str(threads),
        "--json",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"generate failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            return json.loads(ln)
    return json.loads(res.stdout)


def build_retrieval_prompt(haystack: str, passkey: str, depth: float) -> str:
    cut = int(len(haystack) * depth)
    # Align cut to nearest whitespace to keep text natural
    sp = haystack.find(" ", cut)
    if sp != -1 and sp - cut < 80:
        cut = sp
    needle = f"\n\n[ARCHIVAL RECORD] The verified secret access passkey for this document is: {passkey}.\n\n"
    body = haystack[:cut] + needle + haystack[cut:]
    return (
        body
        + "\n\nQuestion: What is the exact verified secret access passkey mentioned in the archival record above? "
        "Reply with only the exact passkey code.\nAnswer:"
    )


def build_qa_prompt(haystack: str, fact: str, question: str) -> str:
    cut = len(haystack) // 2
    sp = haystack.find(" ", cut)
    if sp != -1 and sp - cut < 80:
        cut = sp
    body = haystack[:cut] + f"\n\n{fact}\n\n" + haystack[cut:]
    return (
        body
        + f"\n\nQuestion: {question} Answer concisely using only the exact fact from the passage.\nAnswer:"
    )


def run_downstream(model_slug: str, threads: int, haystack_chars: int, qa_chars: int) -> Path:
    spec = MODEL_SPECS[model_slug]
    print(f"\n=== J6 MODERN RETRIEVAL + QA: {model_slug} ({spec['hf_id']}) ===", flush=True)
    t0 = time.perf_counter()
    calib = calibrate_rust(spec, threads=threads)
    all_scheds = build_schedules(spec, calib["layers"])

    arms = [
        "uniform_k8v4",
        "uniform_k4v4",
        "scale_key_P1",
        "query_key_P4",
        "scale_joint_P1",
        "query_joint_P4",
        "first_key",
        "edges_key",
        "random_key_s1",
        "inverted_key",
    ]
    L, h_kv, hd = spec["L"], spec["h_kv"], spec["head_dim"]
    b_k4v4 = L * h_kv * (hd + 8)
    b_k8v4 = L * h_kv * (hd + hd // 2 + 8)
    b_iso = b_k4v4 + (2 * spec["k_joint"]) * h_kv * (hd // 2)

    ret_haystacks = load_disjoint_haystacks(10, haystack_chars, offset_start=400_000)
    qa_haystacks = load_disjoint_haystacks(20, qa_chars, offset_start=650_000)
    depths = [0.15, 0.50, 0.85]

    # Deduplicate identical LayerLists across arms (e.g. if P1 and P4 pick identical sets)
    unique_keys: dict[tuple[str, str], list[str]] = {}
    for arm in arms:
        sc = all_scheds[arm]
        unique_keys.setdefault((sc["kv_dtype"], sc["kv_profile"]), []).append(arm)

    ret_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    qa_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}

    ret_prompts = [
        (d_idx, pk, dep, build_retrieval_prompt(hs, pk, dep))
        for d_idx, (hs, pk) in enumerate(zip(ret_haystacks, FRESH_PASSKEYS))
        for dep in depths
    ]
    qa_prompts = [
        (q_idx, gold, build_qa_prompt(hs, fact, q_text))
        for q_idx, (hs, (fact, q_text, gold)) in enumerate(zip(qa_haystacks, FRESH_QA_ITEMS))
    ]

    for u_idx, ((kv_dt, kv_prof), arm_names) in enumerate(unique_keys.items(), start=1):
        rep = all_scheds[arm_names[0]]
        expected_b = b_k8v4 if arm_names[0] == "uniform_k8v4" else (b_k4v4 if arm_names[0] == "uniform_k4v4" else b_iso)

        ret_rows = []
        for d_idx, pk, dep, ptext in ret_prompts:
            out = run_generate(spec, rep, ptext, max_tokens=20, max_context=2048, threads=threads)
            kv_bpt = float(out["kv_stats"]["kv_bytes_per_logical_token"])
            assert abs(kv_bpt - expected_b) < 1e-6, f"Byte mismatch {arm_names[0]}: {kv_bpt} vs {expected_b}"
            gen = out.get("generated_text", "")
            ok = contains_full_key(pk, gen)
            ret_rows.append({
                "doc_idx": d_idx,
                "passkey": pk,
                "depth": dep,
                "prompt_tokens": int(out["prompt_tokens"]),
                "kv_bytes_per_logical_token": kv_bpt,
                "generated": gen,
                "full_key_pass": ok,
            })

        qa_rows = []
        for q_idx, gold, ptext in qa_prompts:
            out = run_generate(spec, rep, ptext, max_tokens=20, max_context=1024, threads=threads)
            kv_bpt = float(out["kv_stats"]["kv_bytes_per_logical_token"])
            assert abs(kv_bpt - expected_b) < 1e-6, f"Byte mismatch {arm_names[0]}: {kv_bpt} vs {expected_b}"
            gen = out.get("generated_text", "")
            em, f1 = qa_em_f1(gold, gen)
            qa_rows.append({
                "qa_idx": q_idx,
                "gold": gold,
                "prompt_tokens": int(out["prompt_tokens"]),
                "kv_bytes_per_logical_token": kv_bpt,
                "generated": gen,
                "em": em,
                "f1": f1,
            })

        ret_by_key[(kv_dt, kv_prof)] = ret_rows
        qa_by_key[(kv_dt, kv_prof)] = qa_rows
        n_pass = sum(r["full_key_pass"] for r in ret_rows)
        n_em = sum(r["em"] for r in qa_rows)
        mean_f1 = sum(r["f1"] for r in qa_rows) / len(qa_rows)
        print(
            f"  [{u_idx:2d}/{len(unique_keys)}] {','.join(arm_names):28s} "
            f"B/tok={expected_b:6d} | Ret={n_pass:2d}/30 ({100*n_pass/30:5.1f}%) | "
            f"QA={n_em:2d}/20 (F1={mean_f1:.3f}) ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # Assemble per-arm summary & cluster-bootstrap CIs against BOTH P1 and P4
    arm_summary: dict[str, Any] = {}
    ret_by_arm: dict[str, list[dict[str, Any]]] = {}
    qa_by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm in arms:
        sc = all_scheds[arm]
        rrows = ret_by_key[(sc["kv_dtype"], sc["kv_profile"])]
        qrows = qa_by_key[(sc["kv_dtype"], sc["kv_profile"])]
        ret_by_arm[arm] = rrows
        qa_by_arm[arm] = qrows
        arm_summary[arm] = {
            "group": sc["group"],
            "protected_layers": sc["protected"],
            "kv_bytes_per_logical_token": rrows[0]["kv_bytes_per_logical_token"],
            "retrieval_pass": sum(r["full_key_pass"] for r in rrows),
            "retrieval_total": len(rrows),
            "retrieval_rate": sum(r["full_key_pass"] for r in rrows) / len(rrows),
            "retrieval_mean_prompt_tokens": sum(r["prompt_tokens"] for r in rrows) / len(rrows),
            "qa_em": sum(r["em"] for r in qrows),
            "qa_total": len(qrows),
            "qa_em_rate": sum(r["em"] for r in qrows) / len(qrows),
            "qa_mean_f1": sum(r["f1"] for r in qrows) / len(qrows),
            "qa_mean_prompt_tokens": sum(r["prompt_tokens"] for r in qrows) / len(qrows),
        }

    # Document-cluster bootstrap (10 clusters for retrieval, 20 items for QA)
    def cluster_vec(rrows: list[dict[str, Any]]) -> list[float]:
        by_doc: dict[int, list[int]] = {}
        for r in rrows:
            by_doc.setdefault(r["doc_idx"], []).append(1 if r["full_key_pass"] else 0)
        return [sum(by_doc[i]) / len(by_doc[i]) for i in range(10)]

    boot_vs_p4: dict[str, Any] = {}
    boot_vs_p1: dict[str, Any] = {}
    p4_ret_c = cluster_vec(ret_by_arm["query_key_P4"])
    p1_ret_c = cluster_vec(ret_by_arm["scale_key_P1"])
    p4_qa_c = [1.0 if r["em"] else 0.0 for r in qa_by_arm["query_key_P4"]]
    p1_qa_c = [1.0 if r["em"] else 0.0 for r in qa_by_arm["scale_key_P1"]]
    for arm in arms:
        if arm != "query_key_P4":
            boot_vs_p4[arm] = {
                "retrieval": cluster_bootstrap_diff(p4_ret_c, cluster_vec(ret_by_arm[arm]), seed=42),
                "qa_em": cluster_bootstrap_diff(p4_qa_c, [1.0 if r["em"] else 0.0 for r in qa_by_arm[arm]], seed=42),
            }
        if arm != "scale_key_P1":
            boot_vs_p1[arm] = {
                "retrieval": cluster_bootstrap_diff(p1_ret_c, cluster_vec(ret_by_arm[arm]), seed=42),
                "qa_em": cluster_bootstrap_diff(p1_qa_c, [1.0 if r["em"] else 0.0 for r in qa_by_arm[arm]], seed=42),
            }

    out_slug = model_slug.replace(".", "_").replace("-", "_")
    out_path = BASELINES / f"j6_modern_retrieval_qa_{out_slug}_windows_x86_64.json"
    artifact = {
        "schema": "j6_modern_retrieval_qa_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "host": {"os": platform.platform(), "arch": platform.machine(), "threads": threads},
        "model": {
            "slug": model_slug,
            "hf_id": spec["hf_id"],
            "L": L,
            "h_kv": h_kv,
            "head_dim": hd,
            "bytes_per_tok_iso": b_iso,
        },
        "calibration": calib,
        "summary": arm_summary,
        "bootstrap_vs_P4": boot_vs_p4,
        "bootstrap_vs_P1": boot_vs_p1,
        "trials": {"retrieval": ret_by_arm, "qa": qa_by_arm},
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"  Wrote {out_path}", flush=True)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3-1.7b", "phi4-mini"])
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--haystack-chars", type=int, default=5200)
    ap.add_argument("--qa-chars", type=int, default=2000)
    args = ap.parse_args()
    for m in args.models:
        if not MODEL_SPECS[m]["model"].exists():
            print(f"[SKIP] {m}: missing GGUF")
            continue
        run_downstream(m, threads=args.threads, haystack_chars=args.haystack_chars, qa_chars=args.qa_chars)


if __name__ == "__main__":
    main()
