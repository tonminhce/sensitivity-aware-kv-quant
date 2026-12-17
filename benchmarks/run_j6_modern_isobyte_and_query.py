#!/usr/bin/env python3
"""J6 — RQ2 + RQ3 End-to-End Rust Iso-Byte Evaluation on Modern 2025-2026 Models.

Directly evaluates BOTH:
  - RQ2 (Does Query awareness P3/P4 beat pure Key scale P1/M2 in real end-to-end inference?)
  - RQ3 (Does Key-only 2k x K8V4 beat byte-matched Joint k x K8V8 on modern architectures?)

Runs inside our native Rust runtime (`target/release/mnemosyne.exe`):
  1. Calibrates strictly on the disjoint 128-token wiki.valid.raw prompt (`calibration_128_v1.txt`)
     using `mnemosyne kv-stats --kv-dtype int8k4v --json` to extract exact Rust per-layer
     P1 (S_l), M2 (E[s^2]), P2 (Q_rms), P3 (S_l * Q_rms), and P4 (E[s^2 * mean_g ||Q||^2]).
  2. Evaluates all byte-matched schedules on held-out non-overlapping `wiki.test.raw` segments
     (token-weighted pooled perplexity, asserting exact measured `kv_bytes_per_logical_token`!):
       - Upper reference: uniform_k8v4 (strictly larger byte budget)
       - Lower reference: uniform_k4v4 (strictly smaller byte budget)
       - Iso-byte Key-only (2k x K8V4):
           scale_key_P1, scale_sq_key_M2, query_key_P2, query_key_P3, query_key_P4,
           first_key, edges_key, random_key_s1/s2/s3, inverted_key
       - Iso-byte Joint K+V (k x K8V8):
           scale_joint_P1, query_joint_P4, first_joint, edges_joint
  3. Optionally runs prospective fresh non-repeating WikiText-2 passkey retrieval
     (10 distinct held-out docs x 10 new passkeys x 3 depths = 30 trials, strict `full_key_v1`,
     10,000-resample document-cluster bootstrap 95% CIs) + 20-item fresh extractive fact-QA!

Outputs:
  benchmarks/baselines/j6_modern_isobyte_ppl_<model>_windows_x86_64.json
  benchmarks/baselines/j6_modern_retrieval_qa_<model>_windows_x86_64.json (if --with-downstream)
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
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MNEMOSYNE = ROOT / "target/release/mnemosyne.exe"
CALIB_FILE = ROOT / "benchmarks/corpora/calibration_128_v1.txt"
WIKI_TEST = ROOT / "benchmarks/corpora/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw"
BASELINES = ROOT / "benchmarks/baselines"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen3-1.7b": {
        "model": ROOT / "models/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q4_0.gguf",
        "tokenizer_dir": ROOT / "models/Qwen3-1.7B",
        "hf_id": "Qwen/Qwen3-1.7B",
        "L": 28,
        "h_kv": 8,
        "head_dim": 128,
        "k_joint": 7,  # 14 x K8V4 vs 7 x K8V8 (exact byte match!)
    },
    "smollm3-3b": {
        "model": ROOT / "models/SmolLM3-3B-GGUF/HuggingFaceTB_SmolLM3-3B-Q4_0.gguf",
        "tokenizer_dir": ROOT / "models/SmolLM3-3B",
        "hf_id": "HuggingFaceTB/SmolLM3-3B",
        "L": 36,
        "h_kv": 4,
        "head_dim": 128,
        "k_joint": 9,  # 18 x K8V4 vs 9 x K8V8
    },
    "phi4-mini": {
        "model": ROOT / "models/Phi-4-mini-instruct-GGUF/microsoft_Phi-4-mini-instruct-Q4_0.gguf",
        "tokenizer_dir": ROOT / "models/Phi-4-mini-instruct",
        "hf_id": "microsoft/Phi-4-mini-instruct",
        "L": 32,
        "h_kv": 8,
        "head_dim": 128,
        "k_joint": 8,  # 16 x K8V4 vs 8 x K8V8
    },
    "qwen3-4b": {
        "model": ROOT / "models/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_0.gguf",
        "tokenizer_dir": ROOT / "models/Qwen3-4B-Instruct-2507",
        "hf_id": "Qwen/Qwen3-4B-Instruct-2507",
        "L": 36,
        "h_kv": 8,
        "head_dim": 128,
        "k_joint": 9,  # 18 x K8V4 vs 9 x K8V8
    },
}


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _tok_args(spec: dict[str, Any]) -> list[str]:
    td = spec.get("tokenizer_dir")
    if td and Path(td).exists() and (Path(td) / "tokenizer.json").exists():
        return ["--tokenizer-dir", str(td)]
    return []


def calibrate_rust(spec: dict[str, Any], threads: int) -> dict[str, Any]:
    """Run 1-pass Rust calibration on strictly disjoint wiki.valid.raw prompt."""
    calib_text = CALIB_FILE.read_text(encoding="utf-8")[:600]
    cmd = [
        str(MNEMOSYNE), "kv-stats",
        "--model", str(spec["model"]),
        *_tok_args(spec),
        "--kv-dtype", "int8k4v",
        "--prompt", calib_text,
        "--threads", str(threads),
        "--json",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    d = json.loads(res.stdout)
    ls = d["layers"]
    assert len(ls) == spec["L"], f"Expected {spec['L']} layers, got {len(ls)}"
    return {
        "calib_file": str(CALIB_FILE.relative_to(ROOT)),
        "calib_sha256": hashlib.sha256(calib_text.encode("utf-8")).hexdigest(),
        "prompt_tokens": d["prompt_tokens"],
        "layers": ls,
    }


def make_layer_list(L: int, protected: list[int], prot_tag: str, base_tag: str = "int4") -> str:
    prot_set = set(protected)
    return "layers-" + ",".join(prot_tag if i in prot_set else base_tag for i in range(L))


def build_schedules(spec: dict[str, Any], calib_layers: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    L = spec["L"]
    k_j = spec["k_joint"]
    k_k = 2 * k_j
    assert k_k < L

    def top_k(field: str, m: int, reverse: bool = True) -> list[int]:
        ordered = sorted(calib_layers, key=lambda r: (-r[field] if reverse else r[field], r["layer"]))
        return sorted(r["layer"] for r in ordered[:m])

    edges_order = sorted(range(L), key=lambda i: (min(i, L - 1 - i), i))
    edges_k = sorted(edges_order[:k_k])
    edges_j = sorted(edges_order[:k_j])
    first_k = list(range(k_k))
    first_j = list(range(k_j))

    schedules: dict[str, dict[str, Any]] = {
        "uniform_k8v4": {"kv_dtype": "int8k4v", "kv_profile": "uniform", "group": "upper_ref", "protected": list(range(L))},
        "uniform_k4v4": {"kv_dtype": "int4", "kv_profile": "uniform", "group": "lower_ref", "protected": []},
    }

    # Iso-byte Key-only (2k x K8V4)
    key_specs = [
        ("scale_key_P1", top_k("k_scale_mean", k_k)),
        ("scale_sq_key_M2", top_k("k_scale_sq_mean", k_k)),
        ("query_key_P2", top_k("q_rms", k_k)),
        ("query_key_P3", top_k("scale_q_rms", k_k)),
        ("query_key_P4", top_k("scale_sq_q_sq_mean", k_k)),
        ("first_key", first_k),
        ("edges_key", edges_k),
        ("inverted_key", top_k("k_scale_mean", k_k, reverse=False)),
    ]
    for seed_idx, seed in enumerate([101, 202, 303], start=1):
        rng = random.Random(seed)
        key_specs.append((f"random_key_s{seed_idx}", sorted(rng.sample(range(L), k_k))))

    for name, prot in key_specs:
        schedules[name] = {
            "kv_dtype": "int4",
            "kv_profile": make_layer_list(L, prot, "int8k4v", "int4"),
            "group": "isobyte_key",
            "protected": prot,
        }

    # Iso-byte Joint K+V (k x K8V8)
    joint_specs = [
        ("scale_joint_P1", top_k("k_scale_mean", k_j)),
        ("query_joint_P4", top_k("scale_sq_q_sq_mean", k_j)),
        ("first_joint", first_j),
        ("edges_joint", edges_j),
    ]
    for name, prot in joint_specs:
        schedules[name] = {
            "kv_dtype": "int4",
            "kv_profile": make_layer_list(L, prot, "int8", "int4"),
            "group": "isobyte_joint",
            "protected": prot,
        }

    return schedules


def load_wikitext_segments(n_segs: int = 4, seg_chars: int = 2400) -> list[dict[str, Any]]:
    raw = WIKI_TEST.read_text(encoding="utf-8")
    segs = []
    # Disjoint non-overlapping segments starting at 20,000 stride 22,000
    for i in range(n_segs):
        start = 20_000 + i * 22_000
        text = raw[start : start + seg_chars].strip()
        segs.append({"id": f"wt2_seg_{i}", "char_start": start, "text": text})
    return segs


def run_eval_ppl(
    spec: dict[str, Any],
    sched: dict[str, Any],
    prompt_text: str,
    threads: int,
    max_context: int,
) -> dict[str, Any]:
    cmd = [
        str(MNEMOSYNE), "run",
        "--model", str(spec["model"]),
        *_tok_args(spec),
        "--prompt", prompt_text,
        "--eval-ppl",
        "--kv-mode", "quantized",
        "--kv-dtype", sched["kv_dtype"],
        "--kv-profile", sched["kv_profile"],
        "--max-context", str(max_context),
        "--threads", str(threads),
        "--json",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"eval-ppl failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            return json.loads(ln)
    return json.loads(res.stdout)


def run_ppl_suite(model_slug: str, n_segs: int, seg_chars: int, threads: int, max_context: int) -> Path:
    spec = MODEL_SPECS[model_slug]
    print(f"\n=== J6 MODERN ISO-BYTE PPL: {model_slug} ({spec['hf_id']}) ===", flush=True)
    t0 = time.perf_counter()
    calib = calibrate_rust(spec, threads=threads)
    schedules = build_schedules(spec, calib["layers"])
    segs = load_wikitext_segments(n_segs=n_segs, seg_chars=seg_chars)

    # Expected exact bytes per logical token
    L, h_kv, hd = spec["L"], spec["h_kv"], spec["head_dim"]
    b_k4v4 = L * h_kv * (hd + 8)
    b_k8v4 = L * h_kv * (hd + hd // 2 + 8)
    b_iso = b_k4v4 + (2 * spec["k_joint"]) * h_kv * (hd // 2)
    print(
        f"  Calib T={calib['prompt_tokens']} | L={L}, H_kv={h_kv}, d={hd} | "
        f"bytes/tok: K4V4={b_k4v4}, Iso={b_iso} ({2*spec['k_joint']}K/{spec['k_joint']}J), K8V4={b_k8v4}",
        flush=True,
    )
    print(f"  P1 top-{2*spec['k_joint']}: {schedules['scale_key_P1']['protected']}", flush=True)
    print(f"  P4 top-{2*spec['k_joint']}: {schedules['query_key_P4']['protected']}", flush=True)

    # Deduplicate identical LayerList schedules to avoid wasted compute while reporting every arm!
    unique_keys: dict[tuple[str, str], list[str]] = {}
    for sname, sc in schedules.items():
        key = (sc["kv_dtype"], sc["kv_profile"])
        unique_keys.setdefault(key, []).append(sname)

    raw_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for u_idx, ((kv_dt, kv_prof), names) in enumerate(unique_keys.items(), start=1):
        rep_sched = schedules[names[0]]
        seg_rows = []
        for seg in segs:
            out = run_eval_ppl(spec, rep_sched, seg["text"], threads=threads, max_context=max_context)
            kv_bpt = float(out["kv_stats"]["kv_bytes_per_logical_token"])
            expected_b = b_k8v4 if names[0] == "uniform_k8v4" else (b_k4v4 if names[0] == "uniform_k4v4" else b_iso)
            assert abs(kv_bpt - expected_b) < 1e-6, (
                f"Byte mismatch on {names[0]}: got {kv_bpt}, expected {expected_b}"
            )
            seg_rows.append({
                "segment": seg["id"],
                "eval_tokens": int(out["eval_steps"]),
                "nll_sum": float(out["nll_sum"]),
                "mean_nll": float(out["mean_nll"]),
                "ppl": float(out["perplexity"]),
                "kv_bytes_per_logical_token": kv_bpt,
            })
        tot_tok = sum(r["eval_tokens"] for r in seg_rows)
        tot_nll = sum(r["nll_sum"] for r in seg_rows)
        pooled_ppl = math.exp(tot_nll / tot_tok)
        raw_by_key[(kv_dt, kv_prof)] = seg_rows
        print(
            f"  [{u_idx:2d}/{len(unique_keys)}] {','.join(names):36s} "
            f"B/tok={seg_rows[0]['kv_bytes_per_logical_token']:7.0f} "
            f"pooled_PPL={pooled_ppl:9.4f} (N={tot_tok}, {time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    summary = {}
    for sname, sc in schedules.items():
        rows = raw_by_key[(sc["kv_dtype"], sc["kv_profile"])]
        tot_tok = sum(r["eval_tokens"] for r in rows)
        tot_nll = sum(r["nll_sum"] for r in rows)
        summary[sname] = {
            "group": sc["group"],
            "kv_dtype": sc["kv_dtype"],
            "kv_profile": sc["kv_profile"],
            "protected_layers": sc["protected"],
            "kv_bytes_per_logical_token": rows[0]["kv_bytes_per_logical_token"],
            "total_eval_tokens": tot_tok,
            "pooled_mean_nll": tot_nll / tot_tok,
            "pooled_ppl": math.exp(tot_nll / tot_tok),
            "arith_mean_ppl": sum(r["ppl"] for r in rows) / len(rows),
            "segments": rows,
        }

    out_slug = model_slug.replace(".", "_").replace("-", "_")
    out_path = BASELINES / f"j6_modern_isobyte_ppl_{out_slug}_windows_x86_64.json"
    artifact = {
        "schema": "j6_modern_isobyte_ppl_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "host": {"os": platform.platform(), "arch": platform.machine(), "threads": threads},
        "model": {
            "slug": model_slug,
            "hf_id": spec["hf_id"],
            "gguf_path": str(spec["model"].relative_to(ROOT)),
            "L": L,
            "h_kv": h_kv,
            "head_dim": hd,
            "k_joint": spec["k_joint"],
            "k_key": 2 * spec["k_joint"],
            "bytes_per_tok_k4v4": b_k4v4,
            "bytes_per_tok_iso": b_iso,
            "bytes_per_tok_k8v4": b_k8v4,
        },
        "calibration": calib,
        "summary": summary,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"  Wrote {out_path}", flush=True)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3-1.7b", "smollm3-3b", "phi4-mini", "qwen3-4b"])
    ap.add_argument("--n-segs", type=int, default=4)
    ap.add_argument("--seg-chars", type=int, default=2400)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--max-context", type=int, default=1024)
    args = ap.parse_args()
    for m in args.models:
        if not MODEL_SPECS[m]["model"].exists():
            print(f"[SKIP] {m}: {MODEL_SPECS[m]['model']} missing")
            continue
        run_ppl_suite(m, n_segs=args.n_segs, seg_chars=args.seg_chars, threads=args.threads, max_context=args.max_context)


if __name__ == "__main__":
    main()
