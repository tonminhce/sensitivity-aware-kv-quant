#!/usr/bin/env python3
"""Strict 3-Stage Exploration -> Validation -> Locked Confirmation Pipeline (J7 Major Revision).

Enforces zero test-set leakage:
  - Stage 0 (`--stage calibrate`): Exact 128-token ID Rust calibration on cal_0..cal_4
    (verifying prompt_tokens == 128, token_ids SHA-256, multi-prompt top-m stability).
  - Stage 1 (`--stage explore`): Evaluates Tier 1 (Metadata: P1, M2, MeanPlusSD, CVaR10,
    RRF, Pareto, P1_cal5), Tier 2 (Query/Mechanism: P2, P4, P4_causal, AttentionReplay MSE &
    CVaR), Tier 3 (Budgeted Local Search 3x3 swaps strictly on `tune`), plus iso-byte K4V8,
    Joint, and L0-paired random controls on 10 disjoint `tune` articles.
  - Stage 2 (`--stage validate`): Evaluates all deduplicated candidates + controls on 24
    disjoint `validation` articles, computes paired delta-NLL bootstrap CIs + pilot SDs,
    selects locked Tier 1/2/3 representatives, and writes `stage2_locked_protocol.json`.
  - Stage 3 (`--stage confirm`): Reads ONLY after `stage2_locked_protocol.json` is locked!
    Evaluates locked arms on untouched `sealed_test_splits_v1.json` (high-powered PPL across
    4 models including held-out SmolLM3-3B & Qwen3-4B, 1K/2K/4K long-context retrieval, and
    multi-article QA with separated answer_containment / exact_match / untruncated F1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import j7_host  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
J7_DIR = ROOT / "benchmarks" / "j7_revision"
DEV_SPLITS_PATH = J7_DIR / "dev_splits_v1.json"
SEALED_TEST_PATH = J7_DIR / "sealed_test_splits_v1.json"
LOCK_PATH = J7_DIR / "stage2_locked_protocol.json"
BATCH_BIN = ROOT / "target" / "release" / f"mnemosyne-batch-eval{j7_host.EXE}"
REPLAY_AUDIT_PATH = ROOT / "benchmarks" / "baselines" / "j7_audit_postrope_and_replay_windows_x86_64.json"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen3-1.7b": {
        "hf_dir": "models/Qwen3-1.7B",
        "gguf": "models/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q4_0.gguf",
        "L": 28,
        "h_kv": 8,
        "head_dim": 128,
        "budgets": {"half": 7, "tight": 4},  # k_joint -> m_key = 2*k_joint
    },
    "phi4-mini": {
        "hf_dir": "models/Phi-4-mini-instruct",
        "gguf": "models/Phi-4-mini-instruct-GGUF/microsoft_Phi-4-mini-instruct-Q4_0.gguf",
        "L": 32,
        "h_kv": 8,
        "head_dim": 128,
        "budgets": {"half": 8, "tight": 4},
    },
    "smollm3-3b": {
        "hf_dir": "models/SmolLM3-3B",
        "gguf": "models/SmolLM3-3B-GGUF/HuggingFaceTB_SmolLM3-3B-Q4_0.gguf",
        "L": 36,
        "h_kv": 4,
        "head_dim": 128,
        "budgets": {"half": 9, "tight": 5},
    },
    "qwen3-4b": {
        "hf_dir": "models/Qwen3-4B-Instruct-2507",
        "gguf": "models/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_0.gguf",
        "L": 36,
        "h_kv": 8,
        "head_dim": 128,
        "budgets": {"half": 9, "tight": 5},
    },
}


# ---------------------------------------------------------------------------
# Pure deterministic helpers (exact match to candidates.py & revision_helpers.py)
# ---------------------------------------------------------------------------
def kv_logical_bytes(L: int, h: int, d: int, n84: int, n88: int, n48: int = 0) -> int:
    assert min(L, h, d) > 0 and d % 2 == 0 and min(n84, n88, n48) >= 0 and n84 + n88 + n48 <= L
    return L * h * (d + 8) + (n84 + n48) * h * d // 2 + n88 * h * d


def make_layer_list(L: int, protected: list[int], prot_tag: str, base_tag: str = "int4") -> str:
    pset = set(protected)
    tags = [prot_tag if i in pset else base_tag for i in range(L)]
    return "layers-" + ",".join(tags)


def ordered_desc(scores: list[float]) -> list[int]:
    a = np.asarray(scores, dtype=np.float64)
    return [int(i) for i in np.argsort(-a, kind="stable")]


def rank1(scores: list[float]) -> np.ndarray:
    ord_idx = ordered_desc(scores)
    r = np.empty(len(scores), dtype=np.int64)
    for pos, idx in enumerate(ord_idx):
        r[idx] = pos + 1
    return r


def compute_all_tier1_scores(layers: list[dict[str, Any]]) -> dict[str, list[float]]:
    ls = sorted(layers, key=lambda r: r["layer"])
    L = len(ls)
    s = np.array([r["k_scale_mean"] for r in ls], dtype=np.float64)
    m2 = np.array([r["k_scale_sq_mean"] for r in ls], dtype=np.float64)
    cvar10 = np.array([r["k_scale_sq_cvar10"] for r in ls], dtype=np.float64)
    sd = np.sqrt(np.maximum(0.0, m2 - s * s))
    first = -np.arange(L, dtype=np.float64)
    edges = np.array([-min(i, L - 1 - i) for i in range(L)], dtype=np.float64)
    r_s = rank1(s.tolist())
    r_d = rank1(first.tolist())
    c = max(1, math.ceil(L / 10))
    rrf = 1.0 / (c + r_s) + 1.0 / (c + r_d)

    front = np.ones(L, dtype=np.int64)
    for i in range(1, L):
        dom = front[:i][s[:i] >= s[i]]
        if len(dom):
            front[i] = 1 + int(np.max(dom))
    pareto = -(front * (L + 1) + r_s).astype(np.float64)

    return {
        "P1": s.tolist(),
        "M2": m2.tolist(),
        "MeanPlusSD": (s + sd).tolist(),
        "CVaR10": cvar10.tolist(),
        "RRF": rrf.tolist(),
        "Pareto": pareto.tolist(),
        "First": first.tolist(),
        "Edges": edges.tolist(),
        "Inverted": (-s).tolist(),
        "P2": [float(r["q_rms"]) for r in ls],
        "P3": [float(r["scale_q_rms"]) for r in ls],
        "P4": [float(r["scale_sq_q_sq_mean"]) for r in ls],
        "P4_causal": [float(r["scale_sq_q_sq_causal_mean"]) for r in ls],
    }


def paired_random_L0(L: int, m: int, seed: int) -> dict[str, list[int]]:
    r = random.Random(seed).sample(range(1, L), m)
    return {"keep_L0": sorted([0] + r[:-1]), "drop_L0": sorted(r)}


def sched_signature(kv_dtype: str, kv_profile: str) -> str:
    return f"{kv_dtype}::{kv_profile}"


def sched_sha256(kv_dtype: str, kv_profile: str) -> str:
    return hashlib.sha256(sched_signature(kv_dtype, kv_profile).encode("utf-8")).hexdigest()[:16]


def run_batch_rust(
    mkey: str,
    jobs: list[dict[str, Any]],
    tag: str,
    threads: int = 8,
    chunk_size: int = 64,
) -> dict[str, dict[str, Any]]:
    spec = MODEL_SPECS[mkey]
    work_dir = j7_host.raw_dir(J7_DIR)
    work_dir.mkdir(parents=True, exist_ok=True)
    jp = work_dir / f"{tag}_{mkey}_jobs.jsonl"
    op = work_dir / f"{tag}_{mkey}_out.jsonl"

    # Crash-safe job-level resume: load any already-completed job_ids in `op`
    out: dict[str, dict[str, Any]] = {}
    if op.exists():
        for line in op.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    row = json.loads(line)
                    out[row["job_id"]] = row
                except json.JSONDecodeError:
                    pass
    remaining = [j for j in jobs if j["job_id"] not in out]
    if out and remaining:
        print(f"  [resume] {tag}_{mkey}: {len(out)}/{len(jobs)} jobs already done, running remaining {len(remaining)}...")
    elif out and not remaining:
        print(f"  [resume] {tag}_{mkey}: all {len(jobs)} jobs already completed on disk.")
        return out

    if remaining:
        rem_jp = work_dir / f"{tag}_{mkey}_jobs_rem.jsonl" if out else jp
        rem_jp.write_text("\n".join(json.dumps(j) for j in remaining) + "\n", encoding="utf-8")
        if not out:
            jp.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")
        cmd = [
            str(BATCH_BIN),
            "--model",
            str(ROOT / spec["gguf"]),
            "--tokenizer-dir",
            str(ROOT / spec["hf_dir"]),
            "--jobs",
            str(rem_jp),
            "--output",
            str(op),
            "--threads",
            str(threads),
            "--chunk-size",
            str(chunk_size),
        ]
        if out:
            cmd.append("--append")
        subprocess.run(cmd, check=True)
        out = {}
        for line in op.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["job_id"]] = row
    return out


# ---------------------------------------------------------------------------
# QA scorer (exact match to revision_helpers.py::score_qa)
# ---------------------------------------------------------------------------
def _qa_tokens(text: str) -> list[str]:
    return [w.strip(".,") for w in re.sub(r"[^a-z0-9.,-]+", " ", text.lower()).split() if w.strip(".,")]


def score_qa(gold: str, generated: str) -> dict[str, Any]:
    line = next((ln.strip() for ln in generated.splitlines() if ln.strip()), "")
    gold_s = gold.strip()
    g, p = _qa_tokens(gold_s), _qa_tokens(line)
    if not g:
        raise ValueError("Empty answer key")
    contains = bool(re.search(r"(?<![A-Za-z0-9])" + re.escape(gold_s.lower()) + r"(?![A-Za-z0-9])", line.lower()))
    f1 = 2.0 * sum((Counter(g) & Counter(p)).values()) / (len(g) + len(p)) if (g or p) else 0.0
    return {
        "first_line": line,
        "contains_gold": contains,
        "exact_match": g == p,
        "f1": float(f1),
    }


def score_retrieval_strict(gold_key: str, generated: str) -> bool:
    return gold_key.upper() in generated.upper()


# ---------------------------------------------------------------------------
# Paired article-level bootstrap for pooled NLL / PPL differences
# ---------------------------------------------------------------------------
def paired_ppl_bootstrap(
    rows_a: list[tuple[float, int]],
    rows_b: list[tuple[float, int]],
    n_boot: int = 10000,
    seed: int = 20261218,
) -> dict[str, Any]:
    assert len(rows_a) == len(rows_b) and len(rows_a) > 0
    na = np.array([x[0] for x in rows_a], dtype=np.float64)
    ta = np.array([x[1] for x in rows_a], dtype=np.float64)
    nb = np.array([x[0] for x in rows_b], dtype=np.float64)
    tb = np.array([x[1] for x in rows_b], dtype=np.float64)
    assert np.array_equal(ta, tb), "Unpaired eval_steps!"

    nll_a = float(na.sum() / ta.sum())
    nll_b = float(nb.sum() / tb.sum())
    diff_nll = nll_a - nll_b  # negative favors A
    per_doc_diff = (na / ta) - (nb / tb)
    sd_doc = float(np.std(per_doc_diff, ddof=1)) if len(per_doc_diff) > 1 else 0.0
    wins_a = int(np.sum(per_doc_diff < 0.0))

    # Leave-one-article-out stability
    loo_wins = 0
    for i in range(len(per_doc_diff)):
        mask = np.ones(len(per_doc_diff), dtype=bool)
        mask[i] = False
        if (na[mask].sum() / ta[mask].sum()) < (nb[mask].sum() / tb[mask].sum()):
            loo_wins += 1

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_doc_diff), size=(n_boot, len(per_doc_diff)))
    boot_a = na[idx].sum(axis=1) / ta[idx].sum(axis=1)
    boot_b = nb[idx].sum(axis=1) / tb[idx].sum(axis=1)
    boot_diff = boot_a - boot_b
    lo, hi = np.percentile(boot_diff, [2.5, 97.5])
    # Exact two-sided paired sign-flip p-value approximation via 10k Rademacher flips
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(per_doc_diff)))
    perm_diffs = (signs * (na - nb)[None, :]).sum(axis=1) / ta.sum()
    p_perm = float((np.sum(np.abs(perm_diffs) >= abs(diff_nll)) + 1) / (n_boot + 1))

    return {
        "n_articles": len(per_doc_diff),
        "total_tokens": int(ta.sum()),
        "nll_a": nll_a,
        "nll_b": nll_b,
        "ppl_a": math.exp(nll_a),
        "ppl_b": math.exp(nll_b),
        "delta_nll_a_minus_b": diff_nll,
        "ci95_delta_nll": [float(lo), float(hi)],
        "ci95_excludes_zero": bool(hi < 0.0 or lo > 0.0),
        "perm_p_two_sided": p_perm,
        "per_doc_sd_delta_nll": sd_doc,
        "wins_a": wins_a,
        "loo_wins_a": loo_wins,
    }


def paired_cluster_rate_bootstrap(
    rates_a: list[float],
    rates_b: list[float],
    n_boot: int = 10000,
    seed: int = 20261218,
) -> dict[str, Any]:
    a = np.array(rates_a, dtype=np.float64)
    b = np.array(rates_b, dtype=np.float64)
    diff = float(a.mean() - b.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    bdiff = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.percentile(bdiff, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(a)))
    p_perm = float((np.sum(np.abs((signs * (a - b)[None, :]).mean(axis=1)) >= abs(diff)) + 1) / (n_boot + 1))
    return {
        "n_clusters": len(a),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "delta_a_minus_b": diff,
        "ci95": [float(lo), float(hi)],
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "perm_p_two_sided": p_perm,
    }


# ---------------------------------------------------------------------------
# Stage 0: Exact 128-token Calibration across cal_0..cal_4
# ---------------------------------------------------------------------------
def stage_calibrate(threads: int) -> None:
    print("\n=== [Stage 0] Exact 128-Token Rust Calibration (cal_0..cal_4) ===")
    dev = json.loads(DEV_SPLITS_PATH.read_text(encoding="utf-8"))
    out_all: dict[str, Any] = {"schema": "j7_calibration_exact128_v1", "models": {}}

    for mkey, spec in MODEL_SPECS.items():
        L, h, d = spec["L"], spec["h_kv"], spec["head_dim"]
        exp_b = kv_logical_bytes(L, h, d, n84=L, n88=0)
        jobs = []
        for row in dev["calibration"]:
            ids = row["by_model"][mkey]["token_ids"]
            assert len(ids) == 128
            jobs.append(
                {
                    "job_id": f"cal_{row['idx']}",
                    "mode": "kv_stats",
                    "kv_dtype": "int8k4v",
                    "kv_profile": "uniform",
                    "token_ids": ids,
                    "record_query_stats": True,
                    "expected_kv_bytes_per_token": exp_b,
                }
            )
        res = run_batch_rust(mkey, jobs, tag="stage0_cal", threads=threads)
        per_prompt = []
        for row in dev["calibration"]:
            r = res[f"cal_{row['idx']}"]
            assert r["prompt_tokens"] == 128
            ls = sorted(r["layers"], key=lambda x: x["layer"])
            sl = [x["k_scale_mean"] for x in ls]
            spread = max(sl) / max(min(sl), 1e-12)
            per_prompt.append(
                {
                    "cal_idx": row["idx"],
                    "article_id": row["article_id"],
                    "title": row["title"],
                    "token_ids_sha256": row["by_model"][mkey]["token_ids_sha256"],
                    "prompt_tokens": r["prompt_tokens"],
                    "prefill_ms": r["prefill_ms"],
                    "score_ms": r["score_ms"],
                    "spread_S_l": spread,
                    "layers": ls,
                }
            )

        # Multi-prompt stability of top-m (half budget) across cal_0..cal_4
        m_half = 2 * spec["budgets"]["half"]
        top_sets = [set(ordered_desc([x["k_scale_mean"] for x in p["layers"]])[:m_half]) for p in per_prompt]
        jaccards = []
        overlaps = []
        for i in range(len(top_sets)):
            for j in range(i + 1, len(top_sets)):
                inter = len(top_sets[i] & top_sets[j])
                union = len(top_sets[i] | top_sets[j])
                jaccards.append(inter / union)
                overlaps.append(inter / m_half)

        # Compute 5-prompt mean scores
        mean_layers = []
        for l_idx in range(L):
            mean_layers.append(
                {
                    "layer": l_idx,
                    "k_scale_mean": float(np.mean([p["layers"][l_idx]["k_scale_mean"] for p in per_prompt])),
                    "k_scale_sq_mean": float(np.mean([p["layers"][l_idx]["k_scale_sq_mean"] for p in per_prompt])),
                    "k_scale_sq_cvar10": float(np.mean([p["layers"][l_idx]["k_scale_sq_cvar10"] for p in per_prompt])),
                    "q_rms": float(np.mean([p["layers"][l_idx]["q_rms"] for p in per_prompt])),
                    "scale_q_rms": float(np.mean([p["layers"][l_idx]["scale_q_rms"] for p in per_prompt])),
                    "scale_sq_q_sq_mean": float(np.mean([p["layers"][l_idx]["scale_sq_q_sq_mean"] for p in per_prompt])),
                    "scale_sq_q_sq_causal_mean": float(np.mean([p["layers"][l_idx]["scale_sq_q_sq_causal_mean"] for p in per_prompt])),
                }
            )

        out_all["models"][mkey] = {
            "L": L,
            "h_kv": h,
            "head_dim": d,
            "cal0_spread": per_prompt[0]["spread_S_l"],
            "cal5_spread_range": [min(p["spread_S_l"] for p in per_prompt), max(p["spread_S_l"] for p in per_prompt)],
            "multi_prompt_top50_overlap_mean": float(np.mean(overlaps)),
            "multi_prompt_top50_jaccard_mean": float(np.mean(jaccards)),
            "per_prompt": per_prompt,
            "cal5_mean_layers": mean_layers,
        }
        print(
            f"  {mkey:12s}: T=128 exact | cal0 Spread={per_prompt[0]['spread_S_l']:.2f}x "
            f"(5-prompt range {min(p['spread_S_l'] for p in per_prompt):.2f}x-{max(p['spread_S_l'] for p in per_prompt):.2f}x) | "
            f"5-prompt top-50% overlap={100*np.mean(overlaps):.1f}% | "
            f"prefill={per_prompt[0]['prefill_ms']:.1f}ms score={per_prompt[0]['score_ms']:.3f}ms"
        )

    out_path = J7_DIR / "stage0_calibration_exact128.json"
    out_path.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"Wrote {out_path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Schedule builder for a (model, budget) cell
# ---------------------------------------------------------------------------
def build_candidate_arms(
    mkey: str,
    budget_name: str,
    cal_data: dict[str, Any],
    replay_data: dict[str, Any] | None,
    n_random_pairs: int = 3,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]], int]:
    spec = MODEL_SPECS[mkey]
    L, h, d = spec["L"], spec["h_kv"], spec["head_dim"]
    k_joint = spec["budgets"][budget_name]
    m_key = 2 * k_joint
    exp_iso = kv_logical_bytes(L, h, d, n84=m_key, n88=0)
    assert exp_iso == kv_logical_bytes(L, h, d, n84=0, n88=k_joint)
    assert exp_iso == kv_logical_bytes(L, h, d, n84=0, n88=0, n48=m_key)

    mcal = cal_data["models"][mkey]
    cal0_scores = compute_all_tier1_scores(mcal["per_prompt"][0]["layers"])
    cal5_scores = compute_all_tier1_scores(mcal["cal5_mean_layers"])
    all_scores = dict(cal0_scores)
    all_scores["P1_cal5"] = cal5_scores["P1"]
    all_scores["CVaR10_cal5"] = cal5_scores["CVaR10"]

    if replay_data and mkey in replay_data:
        rl = sorted(replay_data[mkey]["layers"], key=lambda x: x["layer"])
        all_scores["ReplayMSE"] = [float(x["replay_mean_mse"]) for x in rl]
        all_scores["ReplayCVaR"] = [float(x["replay_tail10_mse"]) for x in rl]

    arms: dict[str, dict[str, Any]] = {}

    def add_arm(name: str, tier: str, axis: str, kv_dtype: str, kv_profile: str, protected: list[int], expected_b: int) -> None:
        arms[name] = {
            "name": name,
            "tier": tier,
            "axis": axis,
            "kv_dtype": kv_dtype,
            "kv_profile": kv_profile,
            "protected": sorted(protected),
            "expected_bytes": expected_b,
            "sig": sched_signature(kv_dtype, kv_profile),
            "sha256": sched_sha256(kv_dtype, kv_profile),
        }

    # Anchors
    add_arm("uniform_k8v4", "anchor", "uniform", "int8k4v", "uniform", list(range(L)), kv_logical_bytes(L, h, d, n84=L, n88=0))
    add_arm("uniform_k4v4", "anchor", "uniform", "int4", "uniform", [], kv_logical_bytes(L, h, d, n84=0, n88=0))
    add_arm("uniform_k4v8", "anchor", "uniform", "int4k8v", "uniform", list(range(L)), kv_logical_bytes(L, h, d, n84=0, n88=0, n48=L))

    # Tier 1 Key-only (2k x K8V4)
    for sc_name in ("P1", "M2", "MeanPlusSD", "CVaR10", "RRF", "Pareto", "P1_cal5", "First", "Edges", "Inverted"):
        top = sorted(ordered_desc(all_scores[sc_name])[:m_key])
        add_arm(f"{sc_name}_key", "tier1_metadata", "key_only", "int4", make_layer_list(L, top, "int8k4v", "int4"), top, exp_iso)

    # Iso-byte Joint controls (k x K8V8)
    for sc_name in ("P1", "First", "Edges", "RRF", "P4"):
        top = sorted(ordered_desc(all_scores[sc_name])[:k_joint])
        add_arm(f"{sc_name}_joint", "control_joint", "joint", "int4", make_layer_list(L, top, "int8", "int4"), top, exp_iso)

    # Iso-byte Value-only controls (2k x K4V8) — real native Rust!
    for sc_name in ("P1", "First"):
        top = sorted(ordered_desc(all_scores[sc_name])[:m_key])
        add_arm(f"{sc_name}_val_only", "control_val_only", "val_only", "int4", make_layer_list(L, top, "int4k8v", "int4"), top, exp_iso)

    # Tier 2 Query-Aware & Causal Attention Replay (2k x K8V4)
    for sc_name in ("P2", "P4", "P4_causal", "ReplayMSE", "ReplayCVaR"):
        if sc_name in all_scores:
            top = sorted(ordered_desc(all_scores[sc_name])[:m_key])
            add_arm(f"{sc_name}_key", "tier2_query_replay", "key_only", "int4", make_layer_list(L, top, "int8k4v", "int4"), top, exp_iso)

    # Paired L0-stratified random controls (keep_L0 vs drop_L0 differing by exactly 1 layer!)
    for s_idx in range(n_random_pairs):
        seed = 1001 + s_idx * 101
        pair = paired_random_L0(L, m_key, seed)
        add_arm(
            f"rand_keepL0_s{s_idx+1}",
            "control_random_L0",
            "key_only",
            "int4",
            make_layer_list(L, pair["keep_L0"], "int8k4v", "int4"),
            pair["keep_L0"],
            exp_iso,
        )
        add_arm(
            f"rand_dropL0_s{s_idx+1}",
            "control_random_L0",
            "key_only",
            "int4",
            make_layer_list(L, pair["drop_L0"], "int8k4v", "int4"),
            pair["drop_L0"],
            exp_iso,
        )

    return arms, all_scores, exp_iso


def eval_deduplicated_arms_ppl(
    mkey: str,
    arms: dict[str, dict[str, Any]],
    docs: list[dict[str, Any]],
    tag: str,
    threads: int,
    cache: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Run Rust batch evaluator ONCE per unique schedule signature across all docs (with optional cross-budget cache)."""
    unique_sigs: dict[str, dict[str, Any]] = {}
    for arm in arms.values():
        unique_sigs.setdefault(arm["sig"], arm)

    jobs = []
    for sig, rep_arm in unique_sigs.items():
        sh = rep_arm["sha256"]
        for drow in docs:
            ck = (sh, drow["article_id"])
            if cache is not None and ck in cache:
                continue
            ids = drow["by_model"][mkey]["token_ids"]
            jobs.append(
                {
                    "job_id": f"{sh}__{drow['article_id']}",
                    "mode": "ppl",
                    "kv_dtype": rep_arm["kv_dtype"],
                    "kv_profile": rep_arm["kv_profile"],
                    "token_ids": ids,
                    "chunk_size": 64,
                    "expected_kv_bytes_per_token": rep_arm["expected_bytes"],
                }
            )
    t0 = time.perf_counter()
    raw = run_batch_rust(mkey, jobs, tag=tag, threads=threads) if jobs else {}
    wall_s = time.perf_counter() - t0
    if cache is not None:
        for sig, rep_arm in unique_sigs.items():
            sh = rep_arm["sha256"]
            for drow in docs:
                jid = f"{sh}__{drow['article_id']}"
                if jid in raw:
                    cache[(sh, drow["article_id"])] = raw[jid]

    by_arm: dict[str, list[dict[str, Any]]] = {}
    for aname, arm in arms.items():
        sh = arm["sha256"]
        rows = []
        for drow in docs:
            ck = (sh, drow["article_id"])
            r = cache[ck] if (cache is not None and ck in cache) else raw[f"{sh}__{drow['article_id']}"]
            rows.append(
                {
                    "article_id": drow["article_id"],
                    "token_ids_sha256": drow["by_model"][mkey]["token_ids_sha256"],
                    "nll_sum": float(r["nll_sum"]),
                    "eval_steps": int(r["eval_steps"]),
                    "mean_nll": float(r["mean_nll"]),
                    "perplexity": float(r["perplexity"]),
                    "kv_bytes_per_logical_token": float(r["kv_stats"]["kv_bytes_per_logical_token"]),
                    "elapsed_ms": float(r["elapsed_ms"]),
                }
            )
        by_arm[aname] = rows

    meta = {
        "n_arm_labels": len(arms),
        "n_distinct_schedules": len(unique_sigs),
        "n_docs": len(docs),
        "n_jobs_executed": len(jobs),
        "wall_s": round(wall_s, 2),
    }
    return by_arm, meta


def summarize_arm_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    nll_tot = sum(r["nll_sum"] for r in rows)
    tok_tot = sum(r["eval_steps"] for r in rows)
    mean_nll = nll_tot / tok_tot
    per_doc_nll = [r["nll_sum"] / r["eval_steps"] for r in rows]
    return {
        "n_articles": len(rows),
        "total_eval_tokens": tok_tot,
        "pooled_mean_nll": mean_nll,
        "pooled_ppl": math.exp(mean_nll),
        "p95_doc_nll": float(np.percentile(per_doc_nll, 95)),
        "max_doc_nll": float(np.max(per_doc_nll)),
        "kv_bytes_per_logical_token": rows[0]["kv_bytes_per_logical_token"],
    }


# ---------------------------------------------------------------------------
# Stage 1: Exploration on `tune` (10 articles) + Tier 3 Budgeted Local Search
# ---------------------------------------------------------------------------
def stage_explore(threads: int) -> None:
    print("\n=== [Stage 1] Exploration on `tune` (10 disjoint articles) + Tier-3 Local Search ===")
    dev = json.loads(DEV_SPLITS_PATH.read_text(encoding="utf-8"))
    cal = json.loads((J7_DIR / "stage0_calibration_exact128.json").read_text(encoding="utf-8"))
    replay = json.loads(REPLAY_AUDIT_PATH.read_text(encoding="utf-8")) if REPLAY_AUDIT_PATH.exists() else None
    tune_docs = dev["tune"]

    explore_out: dict[str, Any] = {
        "schema": "j7_stage1_explore_v1",
        "split": "tune",
        "n_articles": len(tune_docs),
        "article_ids": [d["article_id"] for d in tune_docs],
        "cells": {},
    }

    # Explore ONLY on Qwen3-1.7B and Phi-4-mini (holding SmolLM3-3B & Qwen3-4B out of algorithm design!)
    for mkey in ("qwen3-1.7b", "phi4-mini"):
        spec = MODEL_SPECS[mkey]
        L, h, d = spec["L"], spec["h_kv"], spec["head_dim"]
        for budget_name in ("half", "tight"):
            cell_id = f"{mkey}__{budget_name}"
            print(f"\n--- Stage 1 Cell: {cell_id} ---")
            arms, scores, exp_iso = build_candidate_arms(mkey, budget_name, cal, replay, n_random_pairs=3)

            # Build Tier-3 1-round 3x3 swap candidates around P1_key (at most 9 swaps + initial P1 = 10 total!)
            m_key = 2 * spec["budgets"][budget_name]
            p1_order = ordered_desc(scores["P1"])
            kept = set(p1_order[:m_key])
            drop3 = [i for i in reversed(p1_order) if i in kept][:3]
            add3 = [i for i in p1_order if i not in kept][:3]
            swap_names = []
            for di in drop3:
                for aj in add3:
                    sw = sorted((kept - {di}) | {aj})
                    sname = f"swap_drop{di}_add{aj}"
                    swap_names.append((sname, di, aj, sw))
                    arms[sname] = {
                        "name": sname,
                        "tier": "tier3_search_candidate",
                        "axis": "key_only",
                        "kv_dtype": "int4",
                        "kv_profile": make_layer_list(L, sw, "int8k4v", "int4"),
                        "protected": sw,
                        "expected_bytes": exp_iso,
                        "sig": sched_signature("int4", make_layer_list(L, sw, "int8k4v", "int4")),
                        "sha256": sched_sha256("int4", make_layer_list(L, sw, "int8k4v", "int4")),
                    }

            by_arm, meta = eval_deduplicated_arms_ppl(mkey, arms, tune_docs, tag=f"stage1_{cell_id}", threads=threads)
            summaries = {k: summarize_arm_rows(v) for k, v in by_arm.items()}

            # Select best 1-round swap strictly on tune pooled NLL
            init_nll = summaries["P1_key"]["pooled_mean_nll"]
            best_name = "P1_key"
            best_nll = init_nll
            best_layers = arms["P1_key"]["protected"]
            swap_trace = [{"label": "P1_key", "layers": best_layers, "tune_mean_nll": init_nll, "tune_ppl": summaries["P1_key"]["pooled_ppl"]}]
            for sname, di, aj, sw in swap_names:
                snll = summaries[sname]["pooled_mean_nll"]
                swap_trace.append(
                    {
                        "label": sname,
                        "drop": di,
                        "add": aj,
                        "layers": sw,
                        "tune_mean_nll": snll,
                        "tune_ppl": summaries[sname]["pooled_ppl"],
                        "delta_vs_P1": snll - init_nll,
                    }
                )
                if snll < best_nll:
                    best_nll = snll
                    best_name = sname
                    best_layers = sw

            print(
                f"  Executed {meta['n_jobs_executed']} jobs ({meta['n_distinct_schedules']} unique scheds) in {meta['wall_s']}s:"
            )
            for k in (
                "uniform_k8v4",
                "uniform_k4v4",
                "uniform_k4v8",
                "P1_key",
                "M2_key",
                "MeanPlusSD_key",
                "CVaR10_key",
                "RRF_key",
                "Pareto_key",
                "P1_cal5_key",
                "First_key",
                "Edges_key",
                "P1_joint",
                "First_joint",
                "P1_val_only",
                "P4_key",
                "P4_causal_key",
                "ReplayMSE_key",
                "ReplayCVaR_key",
                "rand_keepL0_s1",
                "rand_dropL0_s1",
            ):
                if k in summaries:
                    print(f"    {k:18s}: PPL={summaries[k]['pooled_ppl']:10.3f} (NLL={summaries[k]['pooled_mean_nll']:.5f}, B={summaries[k]['kv_bytes_per_logical_token']:.0f})")
            print(
                f"    Tier-3 Best Swap  : {best_name} -> PPL={math.exp(best_nll):.3f} (delta={best_nll - init_nll:+.5f} nat/tok)"
            )

            explore_out["cells"][cell_id] = {
                "model": mkey,
                "budget": budget_name,
                "k_joint": spec["budgets"][budget_name],
                "m_key": m_key,
                "expected_iso_bytes": exp_iso,
                "meta": meta,
                "arms": {k: v for k, v in arms.items() if not k.startswith("swap_")},
                "summaries": {k: v for k, v in summaries.items() if not k.startswith("swap_")},
                "tier3_search": {
                    "init_label": "P1_key",
                    "best_label": best_name,
                    "best_layers": best_layers,
                    "best_profile": make_layer_list(L, best_layers, "int8k4v", "int4"),
                    "tune_delta_nll": best_nll - init_nll,
                    "n_evals": 1 + len(swap_names),
                    "trace": swap_trace,
                },
                "per_article": {k: v for k, v in by_arm.items() if not k.startswith("swap_")},
            }

    out_path = J7_DIR / "stage1_explore_tune_results.json"
    out_path.write_text(json.dumps(explore_out, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Stage 2: Validation on `validation` (24 disjoint articles) + Lock Protocol
# ---------------------------------------------------------------------------
def stage_validate(threads: int) -> None:
    print("\n=== [Stage 2] Validation on `validation` (24 disjoint articles) & Protocol Lock ===")
    dev = json.loads(DEV_SPLITS_PATH.read_text(encoding="utf-8"))
    cal = json.loads((J7_DIR / "stage0_calibration_exact128.json").read_text(encoding="utf-8"))
    exp = json.loads((J7_DIR / "stage1_explore_tune_results.json").read_text(encoding="utf-8"))
    replay = json.loads(REPLAY_AUDIT_PATH.read_text(encoding="utf-8")) if REPLAY_AUDIT_PATH.exists() else None
    val_docs = dev["validation"]

    val_out: dict[str, Any] = {
        "schema": "j7_stage2_validation_v1",
        "split": "validation",
        "n_articles": len(val_docs),
        "article_ids": [d["article_id"] for d in val_docs],
        "cells": {},
    }

    # Pruned validation arm set (keeps all 3 tiers + all bit-axis & L0-paired controls;
    # drops exact Stage-1 duplicates M2/MeanPlusSD/P1_cal5/uniform_k4v8/ReplayCVaR/First_val_only/RRF_joint/P4_joint).
    keep_val_arms = {
        "uniform_k8v4",
        "uniform_k4v4",
        "P1_key",
        "CVaR10_key",
        "RRF_key",
        "Pareto_key",
        "First_key",
        "Edges_key",
        "P1_joint",
        "First_joint",
        "Edges_joint",
        "P1_val_only",
        "P4_key",
        "P4_causal_key",
        "ReplayMSE_key",
        "P1_swap_key",
        "rand_keepL0_s1",
        "rand_dropL0_s1",
        "rand_keepL0_s2",
        "rand_dropL0_s2",
        "rand_keepL0_s3",
        "rand_dropL0_s3",
    }

    # Validate on Qwen3-1.7B (half + tight) and Phi-4-mini (half + tight)
    for mkey in ("qwen3-1.7b", "phi4-mini"):
        model_cache: dict[tuple[str, str], dict[str, Any]] = {}
        for budget_name in ("half", "tight"):
            cell_id = f"{mkey}__{budget_name}"
            print(f"\n--- Stage 2 Validation Cell: {cell_id} (24 articles) ---")
            all_arms, _, exp_iso = build_candidate_arms(mkey, budget_name, cal, replay, n_random_pairs=3)
            # Add the locked Tier-3 local-search schedule discovered strictly on `tune`!
            t3 = exp["cells"][cell_id]["tier3_search"]
            all_arms["P1_swap_key"] = {
                "name": "P1_swap_key",
                "tier": "tier3_local_search",
                "axis": "key_only",
                "kv_dtype": "int4",
                "kv_profile": t3["best_profile"],
                "protected": t3["best_layers"],
                "expected_bytes": exp_iso,
                "sig": sched_signature("int4", t3["best_profile"]),
                "sha256": sched_sha256("int4", t3["best_profile"]),
            }
            arms = {k: v for k, v in all_arms.items() if k in keep_val_arms}

            by_arm, meta = eval_deduplicated_arms_ppl(
                mkey, arms, val_docs, tag=f"stage2_{cell_id}", threads=threads, cache=model_cache
            )
            summaries = {k: summarize_arm_rows(v) for k, v in by_arm.items()}

            # Key paired bootstrap contrasts on validation
            def _pair(a: str, b: str) -> dict[str, Any]:
                ra = [(r["nll_sum"], r["eval_steps"]) for r in by_arm[a]]
                rb = [(r["nll_sum"], r["eval_steps"]) for r in by_arm[b]]
                return paired_ppl_bootstrap(ra, rb)

            contrasts = {}
            for cand in (
                "CVaR10_key",
                "RRF_key",
                "Pareto_key",
                "First_key",
                "P4_key",
                "P4_causal_key",
                "ReplayMSE_key",
                "P1_swap_key",
            ):
                if cand in by_arm:
                    contrasts[f"{cand}_vs_P1_key"] = _pair(cand, "P1_key")
            # Allocation axis contrasts
            contrasts["P1_key_vs_P1_joint"] = _pair("P1_key", "P1_joint")
            contrasts["First_key_vs_First_joint"] = _pair("First_key", "First_joint")
            contrasts["Edges_key_vs_Edges_joint"] = _pair("Edges_key", "Edges_joint")
            contrasts["P1_key_vs_P1_val_only"] = _pair("P1_key", "P1_val_only")
            contrasts["P1_key_vs_First_key"] = _pair("P1_key", "First_key")
            # L0-paired random contrasts (pooled across 3 keep/drop pairs!)
            keep_rows = [(float(np.mean([by_arm[f"rand_keepL0_s{s}"][i]["nll_sum"] for s in range(1, 4)])), val_docs[i]["by_model"][mkey]["n_tokens"] - 1) for i in range(len(val_docs))]
            drop_rows = [(float(np.mean([by_arm[f"rand_dropL0_s{s}"][i]["nll_sum"] for s in range(1, 4)])), val_docs[i]["by_model"][mkey]["n_tokens"] - 1) for i in range(len(val_docs))]
            p1_rows = [(r["nll_sum"], r["eval_steps"]) for r in by_arm["P1_key"]]
            contrasts["P1_key_vs_rand_keepL0_mean3"] = paired_ppl_bootstrap(p1_rows, keep_rows)
            contrasts["rand_keepL0_vs_rand_dropL0_mean3"] = paired_ppl_bootstrap(keep_rows, drop_rows)

            print(f"  Executed {meta['n_jobs_executed']} jobs ({meta['n_distinct_schedules']} unique) in {meta['wall_s']}s:")
            for k in (
                "uniform_k8v4",
                "uniform_k4v4",
                "P1_key",
                "CVaR10_key",
                "RRF_key",
                "Pareto_key",
                "First_key",
                "Edges_key",
                "P1_joint",
                "First_joint",
                "P1_val_only",
                "P4_key",
                "P4_causal_key",
                "ReplayMSE_key",
                "P1_swap_key",
            ):
                if k in summaries:
                    print(f"    {k:18s}: PPL={summaries[k]['pooled_ppl']:10.3f} (NLL={summaries[k]['pooled_mean_nll']:.5f})")
            print(
                f"    Rand keepL0 (3-seed mean PPL)={math.exp(sum(r[0] for r in keep_rows)/sum(r[1] for r in keep_rows)):.3f} | "
                f"dropL0={math.exp(sum(r[0] for r in drop_rows)/sum(r[1] for r in drop_rows)):.3f}"
            )
            c_kj = contrasts["P1_key_vs_P1_joint"]
            c_kf = contrasts["P1_key_vs_First_key"]
            c_kr = contrasts["P1_key_vs_rand_keepL0_mean3"]
            print(
                f"    P1_K vs P1_J : dNLL={c_kj['delta_nll_a_minus_b']:+.5f} CI={c_kj['ci95_delta_nll']} wins={c_kj['wins_a']}/24"
            )
            print(
                f"    P1_K vs First: dNLL={c_kf['delta_nll_a_minus_b']:+.5f} CI={c_kf['ci95_delta_nll']} wins={c_kf['wins_a']}/24"
            )
            print(
                f"    P1_K vs KeepL0: dNLL={c_kr['delta_nll_a_minus_b']:+.5f} CI={c_kr['ci95_delta_nll']} wins={c_kr['wins_a']}/24"
            )

            val_out["cells"][cell_id] = {
                "model": mkey,
                "budget": budget_name,
                "expected_iso_bytes": exp_iso,
                "meta": meta,
                "arms": arms,
                "summaries": summaries,
                "contrasts": contrasts,
                "per_article": by_arm,
            }
            # Incremental checkpoint after every cell!
            (J7_DIR / "stage2_validation_results.json").write_text(json.dumps(val_out, indent=2), encoding="utf-8")

    out_path = J7_DIR / "stage2_validation_results.json"
    out_path.write_text(json.dumps(val_out, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path.relative_to(ROOT)}")

    # Automatically synthesize & lock Stage 3 protocol based STRICTLY on Stage 2 validation results!
    t1_cands = ["CVaR10_key", "RRF_key", "Pareto_key"]
    t2_cands = ["P4_key", "P4_causal_key", "ReplayMSE_key"]

    def mean_val_delta(cand: str) -> float:
        return float(
            np.mean(
                [
                    val_out["cells"][cid]["contrasts"][f"{cand}_vs_P1_key"]["delta_nll_a_minus_b"]
                    for cid in val_out["cells"]
                ]
            )
        )

    t1_rank = sorted([(mean_val_delta(c), c) for c in t1_cands])
    t2_rank = sorted([(mean_val_delta(c), c) for c in t2_cands])
    best_t1_delta, best_t1 = t1_rank[0]
    best_t2_delta, best_t2 = t2_rank[0]

    locked_protocol = {
        "schema": "j7_locked_confirmation_protocol_v1",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection_basis": "stage2_validation_results.json (24 disjoint articles x 4 cells on Qwen3-1.7B & Phi-4-mini; zero test access)",
        "tier1_validation_ranking_vs_P1": [{"candidate": c, "mean_delta_nll": d} for d, c in t1_rank],
        "tier2_validation_ranking_vs_P1": [{"candidate": c, "mean_delta_nll": d} for d, c in t2_rank],
        "selected_tier1_challenger": best_t1,
        "selected_tier2_challenger": best_t2,
        "locked_arms_ppl": [
            "uniform_k8v4",
            "uniform_k4v4",
            "P1_key",
            best_t1,
            "First_key",
            "P1_joint",
            "First_joint",
            "P1_val_only",
            best_t2,
            "P1_swap_key",
            "rand_keepL0_s1",
            "rand_dropL0_s1",
            "rand_keepL0_s2",
            "rand_dropL0_s2",
        ],
        "locked_arms_tasks": [
            "uniform_k8v4",
            "uniform_k4v4",
            "P1_key",
            best_t1,
            "First_key",
            "P1_joint",
            "P1_val_only",
            "rand_keepL0_s1",
            "rand_dropL0_s1",
        ],
        "primary_hypotheses_holm_family": [
            "H_alloc: P1_key < P1_joint (Key-only beats byte-matched Joint under identical ranking)",
            "H_kv_dir: P1_key < P1_val_only (Key-only beats byte-matched Value-only K4V8)",
            "H_select_rand: P1_key < rand_keepL0 (Scale selection adds value beyond protecting L0 alone)",
            "H_select_first: P1_key vs First_key (Scale vs static early-layer prior, evaluated per model)",
            f"H_tier1_challenger: {best_t1} vs P1_key",
            f"H_tier2_challenger: {best_t2} vs P1_key",
        ],
        "confirmation_sample_plan": {
            "ppl_n_articles_qwen3_1_7b_half": 80,
            "ppl_n_articles_qwen3_1_7b_tight": 40,
            "ppl_n_articles_phi4_half": 60,
            "ppl_n_articles_heldout_3b_4b": 30,
            "retrieval_n_articles": [24, 16, 10],
            "retrieval_depths": [0.15, 0.50, 0.85],
            "retrieval_contexts": [1024, 2048, 4096],
            "qa_n_articles": 80,
        },
        "heldout_cross_family_models": ["smollm3-3b", "qwen3-4b"],
    }
    locked_protocol["locked_arms_ppl"] = list(dict.fromkeys(locked_protocol["locked_arms_ppl"]))
    locked_protocol["locked_arms_tasks"] = list(dict.fromkeys(locked_protocol["locked_arms_tasks"]))

    LOCK_PATH.write_text(json.dumps(locked_protocol, indent=2), encoding="utf-8")
    print(f"LOCKED Stage 3 confirmation protocol -> {LOCK_PATH.relative_to(ROOT)}")
    print(f"  Tier-1 challenger: {best_t1} (mean val dNLL vs P1 = {best_t1_delta:+.5f})")
    print(f"  Tier-2 challenger: {best_t2} (mean val dNLL vs P1 = {best_t2_delta:+.5f})")


# ---------------------------------------------------------------------------
# Stage 3A: Locked High-Powered PPL Confirmation on Untouched `test_ppl`
# ---------------------------------------------------------------------------
def stage_confirm_ppl(threads: int) -> None:
    if not LOCK_PATH.exists():
        raise RuntimeError("Refusing to open sealed test split: Stage 2 lockfile missing!")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    cal = json.loads((J7_DIR / "stage0_calibration_exact128.json").read_text(encoding="utf-8"))
    exp = json.loads((J7_DIR / "stage1_explore_tune_results.json").read_text(encoding="utf-8"))
    replay = json.loads(REPLAY_AUDIT_PATH.read_text(encoding="utf-8")) if REPLAY_AUDIT_PATH.exists() else None
    sealed = json.loads(SEALED_TEST_PATH.read_text(encoding="utf-8"))
    all_test_ppl = sealed["test_ppl"]

    print("\n=== [Stage 3A] SEALED Confirmation: High-Powered PPL (4 Models, Untouched test_ppl) ===")
    out_path = ROOT / "benchmarks" / "baselines" / "j7_confirm_ppl_windows_x86_64.json"
    if out_path.exists():
        confirm_out = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"  [resume] Loaded existing Stage 3A checkpoint with cells: {list(confirm_out.get('cells', {}).keys())}")
    else:
        confirm_out = {
            "schema": "j7_stage3_confirm_ppl_v1",
            "lock_sha256": hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest(),
            "cells": {},
        }

    plan = [
        ("qwen3-1.7b", "half", 60, False),
        ("qwen3-1.7b", "tight", 40, False),
        ("phi4-mini", "half", 60, False),
        ("smollm3-3b", "half", 30, True),
        ("qwen3-4b", "half", 30, True),
    ]

    model_caches: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for mkey, budget_name, n_docs, is_heldout in plan:
        cell_id = f"{mkey}__{budget_name}"
        if cell_id in confirm_out["cells"]:
            print(f"\n--- Stage 3A SEALED PPL Cell: {cell_id} ALREADY CHECKPOINTED, skipping ---")
            continue
        docs = all_test_ppl[:n_docs]
        print(f"\n--- Stage 3A SEALED PPL Cell: {cell_id} (N={n_docs} untouched articles, heldout={is_heldout}) ---")
        full_arms, _, exp_iso = build_candidate_arms(mkey, budget_name, cal, replay, n_random_pairs=2)
        if not is_heldout and cell_id in exp["cells"]:
            t3 = exp["cells"][cell_id]["tier3_search"]
            full_arms["P1_swap_key"] = {
                "name": "P1_swap_key",
                "tier": "tier3_local_search",
                "axis": "key_only",
                "kv_dtype": "int4",
                "kv_profile": t3["best_profile"],
                "protected": t3["best_layers"],
                "expected_bytes": exp_iso,
                "sig": sched_signature("int4", t3["best_profile"]),
                "sha256": sched_sha256("int4", t3["best_profile"]),
            }
        # Restrict strictly to locked arm names present for this model
        arms = {k: full_arms[k] for k in lock["locked_arms_ppl"] if k in full_arms}

        mcache = model_caches.setdefault(mkey, {})
        by_arm, meta = eval_deduplicated_arms_ppl(
            mkey, arms, docs, tag=f"stage3_ppl_{cell_id}", threads=threads, cache=mcache
        )
        summaries = {k: summarize_arm_rows(v) for k, v in by_arm.items()}

        def _pair(a: str, b: str) -> dict[str, Any]:
            return paired_ppl_bootstrap(
                [(r["nll_sum"], r["eval_steps"]) for r in by_arm[a]],
                [(r["nll_sum"], r["eval_steps"]) for r in by_arm[b]],
            )

        contrasts = {
            "P1_key_vs_P1_joint": _pair("P1_key", "P1_joint"),
            "First_key_vs_First_joint": _pair("First_key", "First_joint"),
            "P1_key_vs_P1_val_only": _pair("P1_key", "P1_val_only"),
            "P1_key_vs_First_key": _pair("P1_key", "First_key"),
        }
        for extra in (lock["selected_tier1_challenger"], lock["selected_tier2_challenger"], "P1_swap_key", "RRF_key", "CVaR10_key", "P4_key"):
            if extra in by_arm and extra != "P1_key" and f"{extra}_vs_P1_key" not in contrasts:
                contrasts[f"{extra}_vs_P1_key"] = _pair(extra, "P1_key")

        # L0-paired random mean across 2 seeds
        keep_rows = [(float(np.mean([by_arm[f"rand_keepL0_s{s}"][i]["nll_sum"] for s in range(1, 3)])), docs[i]["by_model"][mkey]["n_tokens"] - 1) for i in range(len(docs))]
        drop_rows = [(float(np.mean([by_arm[f"rand_dropL0_s{s}"][i]["nll_sum"] for s in range(1, 3)])), docs[i]["by_model"][mkey]["n_tokens"] - 1) for i in range(len(docs))]
        p1_rows = [(r["nll_sum"], r["eval_steps"]) for r in by_arm["P1_key"]]
        contrasts["P1_key_vs_rand_keepL0_mean2"] = paired_ppl_bootstrap(p1_rows, keep_rows)
        contrasts["rand_keepL0_vs_rand_dropL0_mean2"] = paired_ppl_bootstrap(keep_rows, drop_rows)

        print(f"  Executed {meta['n_jobs_executed']} jobs ({meta['n_distinct_schedules']} unique) in {meta['wall_s']}s:")
        for k in arms:
            if not k.startswith("rand_"):
                print(f"    {k:18s}: PPL={summaries[k]['pooled_ppl']:10.3f} (NLL={summaries[k]['pooled_mean_nll']:.5f})")
        print(
            f"    Rand keepL0 (2-seed)={math.exp(sum(r[0] for r in keep_rows)/sum(r[1] for r in keep_rows)):.3f} | "
            f"dropL0={math.exp(sum(r[0] for r in drop_rows)/sum(r[1] for r in drop_rows)):.3f}"
        )
        for ck in ("P1_key_vs_P1_joint", "P1_key_vs_P1_val_only", "P1_key_vs_First_key", "P1_key_vs_rand_keepL0_mean2"):
            c = contrasts[ck]
            print(f"    {ck:28s}: dNLL={c['delta_nll_a_minus_b']:+.5f} CI={c['ci95_delta_nll']} p={c['perm_p_two_sided']:.4f} wins={c['wins_a']}/{n_docs}")

        confirm_out["cells"][cell_id] = {
            "model": mkey,
            "budget": budget_name,
            "is_heldout_model": is_heldout,
            "n_articles": n_docs,
            "expected_iso_bytes": exp_iso,
            "meta": meta,
            "arms": arms,
            "summaries": summaries,
            "contrasts": contrasts,
            "per_article": by_arm,
        }

        # Incremental checkpoint after every cell so progress is crash-safe!
        out_path = ROOT / "benchmarks" / "baselines" / "j7_confirm_ppl_windows_x86_64.json"
        out_path.write_text(json.dumps(confirm_out, indent=2), encoding="utf-8")
        print(f"  Checkpointed -> {out_path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Stage 3B: Locked Long-Context Retrieval (1K/2K/4K) + Multi-Article Fresh QA
# ---------------------------------------------------------------------------
def build_fresh_qa_facts(n_items: int) -> list[dict[str, str]]:
    """Deterministic brand-new synthetic facts (distinct entity/place/code per article, 1 item = 1 article)."""
    first_names = [
        "Alden", "Beatrice", "Callum", "Daria", "Eamon", "Freya", "Gideon", "Helena",
        "Ivor", "Jolene", "Kieran", "Linnea", "Maren", "Nolan", "Orla", "Petra",
        "Quentin", "Rowan", "Soren", "Tessa", "Ulric", "Vera", "Willem", "Xenia",
        "Yorick", "Zelda", "Bram", "Corinne", "Declan", "Elise", "Fintan", "Greta",
        "Henrik", "Ingrid", "Jasper", "Katrin", "Lukas", "Miriam", "Niall", "Odette",
    ]
    last_names = [
        "Voss", "Keller", "Nyman", "Halvorsen", "Bauer", "Lindholm", "Sato", "Novak",
        "Morales", "Okafor", "Kowalski", "Alvarez", "De Vries", "Moretti", "Haddad", "Takahashi",
        "Bergstrom", "Silva", "Khoury", "Richter", "Mendez", "Sorensen", "Kovacs", "Tanaka",
    ]
    cities = [
        "Aarhus", "Lubeck", "Gent", "Turku", "Graz", "Basel", "Parma", "Brno",
        "Odense", "Trier", "Breda", "Oulu", "Linz", "Chur", "Siena", "Plzen",
        "Vejle", "Ulm", "Delft", "Vaasa", "Wels", "Zug", "Lucca", "Zlin",
    ]
    items = []
    rng = random.Random(20261218)
    for i in range(n_items):
        fn = first_names[i % len(first_names)]
        ln = last_names[(i * 7 + 3) % len(last_names)]
        city = cities[(i * 5 + 1) % len(cities)]
        crate = 200 + i * 13 + rng.randint(1, 9)
        code_num = 1000 + i * 73 + rng.randint(10, 89)
        mode = i % 3
        if mode == 0:
            fact = f"Archival Note {i+1}: Inspector {fn} {ln} logged Crate {crate} at Depot {city} on record {code_num}."
            q = f"Question: Who logged Crate {crate} at Depot {city}? Answer with ONLY the full name.\nAnswer:"
            gold = f"{fn} {ln}"
        elif mode == 1:
            fact = f"Archival Note {i+1}: Inspector {fn} {ln} logged Crate {crate} at Depot {city} on record {code_num}."
            q = f"Question: At which depot did {fn} {ln} log Crate {crate}? Answer with ONLY the depot city name.\nAnswer:"
            gold = city
        else:
            fact = f"Archival Note {i+1}: Inspector {fn} {ln} logged Crate {crate} at Depot {city} on record {code_num}."
            q = f"Question: What is the 4-digit record number for Crate {crate}? Answer with ONLY the 4-digit number.\nAnswer:"
            gold = str(code_num)
        items.append({"fact": fact, "question": q, "gold": gold, "type": ["person", "city", "number"][mode]})
    return items


def build_fresh_passkeys(n_articles: int) -> list[str]:
    prefixes = [
        "AMBER", "BIRCH", "CEDAR", "DRIFT", "EMBER", "FROST", "GRANITE", "HARBOR",
        "IVORY", "JASPER", "KELP", "LARCH", "MAPLE", "NORTH", "OPAL", "PINE",
        "QUARTZ", "RIDGE", "SLATE", "TIMBER", "UMBER", "VALE", "WILLOW", "YONDER",
        "ZEPHYR", "ALDER", "BASALT", "COBALT", "DUNE", "ELM", "FJORD", "GLEN",
        "HEATH", "INLET", "JADE", "KNOLL", "LOAM", "MOSS", "NEBULA", "OCHRE",
    ]
    rng = random.Random(20261219)
    return [f"{prefixes[i % len(prefixes)]}-{rng.randint(1000, 9999)}-J7" for i in range(n_articles)]


def stage_confirm_tasks(threads: int) -> None:
    if not LOCK_PATH.exists():
        raise RuntimeError("Refusing to open sealed test split: Stage 2 lockfile missing!")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    cal = json.loads((J7_DIR / "stage0_calibration_exact128.json").read_text(encoding="utf-8"))
    replay = json.loads(REPLAY_AUDIT_PATH.read_text(encoding="utf-8")) if REPLAY_AUDIT_PATH.exists() else None
    sealed = json.loads(SEALED_TEST_PATH.read_text(encoding="utf-8"))

    print("\n=== [Stage 3B] SEALED Confirmation: Long-Context Retrieval (1K/2K/4K) & Multi-Article QA ===")
    mkey = "qwen3-1.7b"
    spec = MODEL_SPECS[mkey]
    tok = AutoTokenizer.from_pretrained(str(ROOT / spec["hf_dir"]), local_files_only=True)
    full_arms, _, exp_iso = build_candidate_arms(mkey, "half", cal, replay, n_random_pairs=2)
    # Locked task arms (deduplicated)
    arm_names = [k for k in lock["locked_arms_tasks"] if k in full_arms]
    arms = {k: full_arms[k] for k in arm_names}
    unique_sigs: dict[str, dict[str, Any]] = {}
    for arm in arms.values():
        unique_sigs.setdefault(arm["sig"], arm)

    # 1. Multi-Article Extractive QA: 80 untouched articles (1 independent article per QA item!)
    qa_arts = sealed["test_qa"][:80]
    qa_facts = build_fresh_qa_facts(len(qa_arts))
    qa_items = []
    for idx, (art, fobj) in enumerate(zip(qa_arts, qa_facts)):
        # Take clean prefix (~260 tokens) + fact + clean suffix (~120 tokens) of THIS article ONLY
        a_ids = tok.encode(art["text"], add_special_tokens=False)
        pre = tok.decode(a_ids[:240], skip_special_tokens=True)
        suf = tok.decode(a_ids[240:380], skip_special_tokens=True)
        prompt = f"Read the passage carefully and answer the question concisely.\n\n{pre}\n\n{fobj['fact']}\n\n{suf}\n\n{fobj['question']}"
        p_ids = tok.encode(prompt, add_special_tokens=False)
        qa_items.append(
            {
                "idx": idx,
                "article_id": art["article_id"],
                "title": art["title"],
                "gold": fobj["gold"],
                "type": fobj["type"],
                "token_ids": p_ids,
                "n_tokens": len(p_ids),
            }
        )

    qa_jobs = []
    for sig, rep_arm in unique_sigs.items():
        sh = rep_arm["sha256"]
        for item in qa_items:
            qa_jobs.append(
                {
                    "job_id": f"qa_{sh}_{item['idx']:03d}",
                    "mode": "generate",
                    "kv_dtype": rep_arm["kv_dtype"],
                    "kv_profile": rep_arm["kv_profile"],
                    "token_ids": item["token_ids"],
                    "max_tokens": 20,
                    "max_context": len(item["token_ids"]) + 32,
                    "expected_kv_bytes_per_token": rep_arm["expected_bytes"],
                }
            )
    print(f"  Running 80-article QA ({len(qa_jobs)} jobs across {len(unique_sigs)} unique schedules)...")
    t0 = time.perf_counter()
    qa_raw = run_batch_rust(mkey, qa_jobs, tag="stage3_qa_qwen3_1_7b", threads=threads)
    qa_wall = time.perf_counter() - t0
    print(f"  80-article QA completed in {qa_wall:.1f}s!")

    qa_by_arm: dict[str, list[dict[str, Any]]] = {}
    qa_summary: dict[str, dict[str, Any]] = {}
    for aname, arm in arms.items():
        sh = arm["sha256"]
        rows = []
        for item in qa_items:
            r = qa_raw[f"qa_{sh}_{item['idx']:03d}"]
            sc = score_qa(item["gold"], r["generated_text"])
            rows.append(
                {
                    "idx": item["idx"],
                    "article_id": item["article_id"],
                    "gold": item["gold"],
                    "type": item["type"],
                    "n_tokens": item["n_tokens"],
                    "generated_text": r["generated_text"],
                    "first_line": sc["first_line"],
                    "contains_gold": sc["contains_gold"],
                    "exact_match": sc["exact_match"],
                    "f1": sc["f1"],
                    "kv_bytes_per_logical_token": r["kv_stats"]["kv_bytes_per_logical_token"],
                }
            )
        qa_by_arm[aname] = rows
        qa_summary[aname] = {
            "n_articles": len(rows),
            "answer_containment_count": sum(1 for x in rows if x["contains_gold"]),
            "answer_containment_rate": float(np.mean([1.0 if x["contains_gold"] else 0.0 for x in rows])),
            "exact_match_count": sum(1 for x in rows if x["exact_match"]),
            "exact_match_rate": float(np.mean([1.0 if x["exact_match"] else 0.0 for x in rows])),
            "mean_f1_untruncated": float(np.mean([x["f1"] for x in rows])),
            "kv_bytes_per_logical_token": rows[0]["kv_bytes_per_logical_token"],
        }
        s = qa_summary[aname]
        print(
            f"    QA {aname:18s}: Contain={s['answer_containment_count']:2d}/80 ({100*s['answer_containment_rate']:5.1f}%) | "
            f"EM={s['exact_match_count']:2d}/80 ({100*s['exact_match_rate']:4.1f}%) | F1={s['mean_f1_untruncated']:.3f}"
        )

    qa_contrasts = {}
    for metric_key in ("contains_gold", "exact_match", "f1"):
        for cmp_arm in ("P1_joint", "First_joint", "P1_val_only", "First_key", "rand_keepL0_s1", "rand_dropL0_s1", lock["selected_tier1_challenger"]):
            if cmp_arm in qa_by_arm and cmp_arm != "P1_key":
                va = [float(x[metric_key]) for x in qa_by_arm["P1_key"]]
                vb = [float(x[metric_key]) for x in qa_by_arm[cmp_arm]]
                qa_contrasts[f"P1_key_vs_{cmp_arm}__{metric_key}"] = paired_cluster_rate_bootstrap(va, vb)

    out_path = ROOT / "benchmarks" / "baselines" / "j7_confirm_tasks_qwen3_1_7b_windows_x86_64.json"
    out_obj: dict[str, Any] = {
        "schema": "j7_stage3_confirm_tasks_v1",
        "model": mkey,
        "expected_iso_bytes": exp_iso,
        "lock_sha256": hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest(),
        "qa_80_articles": {
            "wall_s": round(qa_wall, 2),
            "summary": qa_summary,
            "contrasts": qa_contrasts,
            "items": qa_by_arm,
        },
        "retrieval_long_context": {},
    }
    out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"  Checkpointed 80-article QA -> {out_path.relative_to(ROOT)}")

    # 2. Long-Context Retrieval across 1K (1024), 2K (2048), and 4K (4096)
    ret_arts = sealed["test_retrieval"][:30]
    passkeys = build_fresh_passkeys(len(ret_arts))
    depths = [0.15, 0.50, 0.85]
    ret_arm_names = [
        k for k in ("uniform_k8v4", "uniform_k4v4", "P1_key", lock["selected_tier1_challenger"], "First_key", "P1_joint", "P1_val_only", "rand_keepL0_s1", "rand_dropL0_s1")
        if k in arms
    ]
    ret_arm_names = list(dict.fromkeys(ret_arm_names))
    ret_arms = {k: arms[k] for k in ret_arm_names}
    ret_unique: dict[str, dict[str, Any]] = {}
    for arm in ret_arms.values():
        ret_unique.setdefault(arm["sig"], arm)

    retrieval_by_ctx: dict[str, Any] = {}
    ctx_plan = [(1024, 20), (2048, 16), (4096, 10)]
    for target_ctx, n_art in ctx_plan:
        trials = []
        for a_idx in range(n_art):
            art = ret_arts[a_idx]
            pkey = passkeys[a_idx]
            needle = f"\n\nIMPORTANT RECORD: The verification passkey for this document is {pkey}. Repeat it verbatim when asked.\n\n"
            q_tail = "\n\nQuestion: What is the exact verification passkey mentioned in the document above? Answer with ONLY the passkey.\nAnswer:"
            n_ids = tok.encode(needle, add_special_tokens=False)
            q_ids = tok.encode(q_tail, add_special_tokens=False)
            body_budget = target_ctx - len(n_ids) - len(q_ids)
            full_ids = tok.encode(art["text"], add_special_tokens=False)[:body_budget]
            assert len(full_ids) == body_budget, f"Article {art['article_id']} too short for {target_ctx}"
            for d_idx, depth in enumerate(depths):
                ins = int(round(depth * body_budget))
                p_ids = full_ids[:ins] + n_ids + full_ids[ins:] + q_ids
                trials.append(
                    {
                        "trial_id": f"a{a_idx:02d}_d{d_idx}",
                        "article_idx": a_idx,
                        "article_id": art["article_id"],
                        "depth": depth,
                        "passkey": pkey,
                        "token_ids": p_ids,
                        "n_tokens": len(p_ids),
                    }
                )
        jobs = []
        for sig, rep_arm in ret_unique.items():
            sh = rep_arm["sha256"]
            for tr in trials:
                jobs.append(
                    {
                        "job_id": f"ret{target_ctx}_{sh}_{tr['trial_id']}",
                        "mode": "generate",
                        "kv_dtype": rep_arm["kv_dtype"],
                        "kv_profile": rep_arm["kv_profile"],
                        "token_ids": tr["token_ids"],
                        "max_tokens": 16,
                        "max_context": len(tr["token_ids"]) + 32,
                        "expected_kv_bytes_per_token": rep_arm["expected_bytes"],
                    }
                )
        print(f"\n  Running Retrieval ctx={target_ctx} ({n_art} articles x 3 depths = {len(trials)} trials x {len(ret_unique)} unique arms = {len(jobs)} jobs)...")
        t1 = time.perf_counter()
        ret_raw = run_batch_rust(mkey, jobs, tag=f"stage3_ret{target_ctx}_qwen3_1_7b", threads=threads)
        ret_wall = time.perf_counter() - t1
        print(f"  Retrieval ctx={target_ctx} done in {ret_wall:.1f}s!")

        arm_rows = {}
        arm_sum = {}
        for aname, arm in ret_arms.items():
            sh = arm["sha256"]
            rows = []
            for tr in trials:
                r = ret_raw[f"ret{target_ctx}_{sh}_{tr['trial_id']}"]
                ok = score_retrieval_strict(tr["passkey"], r["generated_text"])
                rows.append(
                    {
                        "trial_id": tr["trial_id"],
                        "article_id": tr["article_id"],
                        "depth": tr["depth"],
                        "passkey": tr["passkey"],
                        "n_tokens": tr["n_tokens"],
                        "generated_text": r["generated_text"],
                        "full_key_match": ok,
                        "kv_bytes_per_logical_token": r["kv_stats"]["kv_bytes_per_logical_token"],
                    }
                )
            arm_rows[aname] = rows
            by_art = [
                float(np.mean([1.0 if x["full_key_match"] else 0.0 for x in rows if x["article_id"] == ret_arts[i]["article_id"]]))
                for i in range(n_art)
            ]
            arm_sum[aname] = {
                "n_articles": n_art,
                "n_trials": len(rows),
                "hits": sum(1 for x in rows if x["full_key_match"]),
                "rate": float(np.mean(by_art)),
                "cluster_rates": by_art,
                "kv_bytes_per_logical_token": rows[0]["kv_bytes_per_logical_token"],
            }
            print(f"    Ret-{target_ctx} {aname:18s}: {arm_sum[aname]['hits']:2d}/{len(rows)} ({100*arm_sum[aname]['rate']:5.1f}%)")

        ret_contrasts = {}
        for cmp_arm in ("P1_joint", "P1_val_only", "First_key", "rand_keepL0_s1", "rand_dropL0_s1", lock["selected_tier1_challenger"]):
            if cmp_arm in arm_sum and cmp_arm != "P1_key":
                ret_contrasts[f"P1_key_vs_{cmp_arm}"] = paired_cluster_rate_bootstrap(
                    arm_sum["P1_key"]["cluster_rates"], arm_sum[cmp_arm]["cluster_rates"]
                )
        retrieval_by_ctx[str(target_ctx)] = {
            "target_ctx": target_ctx,
            "n_articles": n_art,
            "depths": depths,
            "wall_s": round(ret_wall, 2),
            "summary": arm_sum,
            "contrasts": ret_contrasts,
            "trials": arm_rows,
        }
        out_obj["retrieval_long_context"] = retrieval_by_ctx
        out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
        print(f"  Checkpointed Retrieval ctx={target_ctx} -> {out_path.relative_to(ROOT)}")

    print(f"\nWrote {out_path.relative_to(ROOT)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["calibrate", "explore", "validate", "confirm_ppl", "confirm_tasks"])
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    if args.stage == "calibrate":
        stage_calibrate(args.threads)
    elif args.stage == "explore":
        stage_explore(args.threads)
    elif args.stage == "validate":
        stage_validate(args.threads)
    elif args.stage == "confirm_ppl":
        stage_confirm_ppl(args.threads)
    elif args.stage == "confirm_tasks":
        stage_confirm_tasks(args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
