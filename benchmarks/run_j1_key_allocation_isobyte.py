#!/usr/bin/env python3
"""P1 — Decisive Iso-Byte Scale-Guided Key Precision Allocation Study.

Tests the central journal hypothesis from independent review (Page 5):
at a fixed sub-K8V4 memory budget (e.g., 4,224 B/tok on Qwen2.5-0.5B,
+768 B/tok above uniform K4V4), should the byte budget be spent upgrading:
  - Row A (Joint K+V): k layers from K4V4 -> K8V8 (+128 B/tok/layer on 0.5B), or
  - Row B (Key-only): 2k layers from K4V4 -> K8V4 (+64 B/tok/layer on 0.5B)?
And within each row, does 1-pass scale ranking (calibrated STRICTLY on the
disjoint 128-token `wiki.valid.raw` prompt `calibration_128_v1.txt`) beat:
  - `first` (first layers [0..m-1]),
  - `edges` (Pyramid first m/2 + last m/2),
  - `random_keepL0` (3 seeded random subsets that ALL preserve Layer 0),
  - `random_keepL0L8` (2 seeded random subsets preserving BOTH L0 and L8 on 0.5B),
  - `inverted` (bottom-m scale layers)?

Every single run verifies measured `kv_bytes_per_logical_token` directly from
`mnemosyne.exe` JSON output and records `nll_sum`, `eval_steps`, `perplexity`,
`git_commit`, and file SHA-256 hashes. Evaluation text comes strictly from
non-overlapping segments of `wiki.test.raw` (disjoint from `wiki.valid.raw`).

Usage:
    python benchmarks/run_j1_key_allocation_isobyte.py --model-size 0.5b
    python benchmarks/run_j1_key_allocation_isobyte.py --model-size smollm2-360m
    python benchmarks/run_j1_key_allocation_isobyte.py --model-size 1.5b
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target" / "release" / "mnemosyne.exe"
CALIB_FILE = ROOT / "benchmarks" / "corpora" / "calibration_128_v1.txt"
WIKI_TEST = ROOT / "benchmarks" / "corpora" / "wikitext-2-raw-v1" / "wikitext-2-raw" / "wiki.test.raw"
BASELINES = ROOT / "benchmarks" / "baselines"

MODEL_SPECS = {
    "0.5b": {
        "model": ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf",
        "tokenizer": ROOT / "models/Qwen2.5-0.5B-Instruct",
        "num_layers": 24,
        "kv_heads": 2,
        "head_dim": 64,
        "extra_anchors_keep": [0, 8],
        "random_keep_base": [0],
        "budgets": [
            # 4,224 B/tok (+768 B/tok above 3,456): 12 x K8V4 vs 6 x K8V8
            {"tag": "b4224", "k_joint": 6, "k_key": 12, "expected_bytes": 4224},
            # 3,840 B/tok (+384 B/tok above 3,456): 6 x K8V4 vs 3 x K8V8
            {"tag": "b3840", "k_joint": 3, "k_key": 6, "expected_bytes": 3840},
        ],
    },
    "smollm2-360m": {
        "model": ROOT / "models/SmolLM2-360M-Instruct",
        "tokenizer": ROOT / "models/SmolLM2-360M-Instruct",
        "num_layers": 32,
        "kv_heads": 5,
        "head_dim": 64,
        "extra_anchors_keep": [],
        "random_keep_base": [],
        "budgets": [
            # K4V4=360, K8V4=520 (+160), K8V8=680 (+320); base=11520; +2560 => 14080
            {"tag": "b14080", "k_joint": 8, "k_key": 16, "expected_bytes": 14080},
        ],
    },
    "1.5b": {
        "model": ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf",
        "tokenizer": ROOT / "models/Qwen2.5-0.5B-Instruct",
        "num_layers": 28,
        "kv_heads": 2,
        "head_dim": 128,
        "extra_anchors_keep": [],
        "random_keep_base": [0],
        "budgets": [
            # K4V4=272, K8V4=400 (+128), K8V8=528 (+256); base=7616; +1792 => 9408
            {"tag": "b9408", "k_joint": 7, "k_key": 14, "expected_bytes": 9408},
        ],
    },
    "tinyllama-1.1b": {
        "model": ROOT / "models/TinyLlama-1.1B-Chat-v1.0-GGUF/tinyllama-1.1b-chat-v1.0.Q4_0.gguf",
        "tokenizer": ROOT / "models/TinyLlama-1.1B-Chat-v1.0",
        "num_layers": 22,
        "kv_heads": 4,
        "head_dim": 64,
        "extra_anchors_keep": [],
        "random_keep_base": [],
        "budgets": [
            # K4V4=288, K8V4=416 (+128), K8V8=544 (+256); base=6336; +1280 => 7616
            {"tag": "b7616", "k_joint": 5, "k_key": 10, "expected_bytes": 7616},
        ],
    },
}


def _tool_version(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _sha256(path: Path) -> str:
    if not path.is_file():
        return "directory"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_json_stream(raw: str) -> list[dict]:
    dec = json.JSONDecoder()
    idx = 0
    objs = []
    n = len(raw)
    while idx < n:
        while idx < n and raw[idx] not in "{[":
            idx += 1
        if idx >= n:
            break
        obj, end = dec.raw_decode(raw, idx)
        if isinstance(obj, dict):
            objs.append(obj)
        idx = end
    return objs


def calibrate_disjoint_128(spec: dict, calib_tokens: int, threads: int) -> dict:
    """Derive S_l and M_2(l) strictly from the disjoint `wiki.valid.raw` 128-tok prompt."""
    calib_text = CALIB_FILE.read_text(encoding="utf-8")
    cmd = [
        str(BIN),
        "run",
        "--model",
        str(spec["model"]),
        "--tokenizer-dir",
        str(spec["tokenizer"]),
        "--prompt",
        calib_text,
        "--kv-mode",
        "quantized",
        "--kv-dtype",
        "int8k4v",
        "--kv-profile",
        "auto",
        "--kv-auto-base",
        "int4",
        "--auto-layer-frac",
        "0.5",
        "--auto-layer-calib-tokens",
        str(calib_tokens),
        "--max-tokens",
        "1",
        "--max-context",
        "1024",
        "--threads",
        str(threads),
        "--json",
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    objs = _parse_json_stream(res.stdout)
    if not objs or "auto_layer" not in objs[0]:
        raise RuntimeError(f"missing auto_layer JSON from calibration run: {res.stdout[:400]}")
    auto_obj = objs[0]
    ranges = auto_obj["layer_kv_ranges"]
    s_l = {int(r["layer"]): float(r["k_scale_mean"]) for r in ranges}
    m2_l = {int(r["layer"]): float(r["k_scale_sq_mean"]) for r in ranges}
    actual_calib = int(auto_obj["auto_layer"]["calibration_tokens"])
    if actual_calib != calib_tokens:
        raise RuntimeError(f"calibration_tokens={actual_calib} != requested {calib_tokens}")
    return {
        "calibration_file": str(CALIB_FILE.relative_to(ROOT)),
        "calibration_sha256": _sha256(CALIB_FILE),
        "calibration_tokens": actual_calib,
        "fast_scale_path": bool(auto_obj["auto_layer"].get("fast_scale_path")),
        "calib_prefill_ms": auto_obj["auto_layer"].get("calib_prefill_ms"),
        "calib_score_ms": auto_obj["auto_layer"].get("calib_score_ms"),
        "s_l": s_l,
        "m2_l": m2_l,
    }


def make_profile(num_layers: int, upgraded: list[int], up_prec: str, base_prec: str = "int4") -> str:
    up_set = set(upgraded)
    return "layers-" + ",".join(up_prec if i in up_set else base_prec for i in range(num_layers))


def random_subset_keeping(num_layers: int, k: int, keep: list[int], seed: int) -> list[int]:
    keep_set = set(keep)
    pool = [i for i in range(num_layers) if i not in keep_set]
    rng = random.Random(seed)
    chosen = rng.sample(pool, k - len(keep_set))
    return sorted(list(keep_set) + chosen)


def build_schedules(spec: dict, s_l: dict[int, float], m2_l: dict[int, float]) -> list[dict]:
    L = spec["num_layers"]
    ranked_s = sorted(range(L), key=lambda i: (-s_l[i], i))
    ranked_m2 = sorted(range(L), key=lambda i: (-m2_l[i], i))
    schedules: list[dict] = []

    # Anchors
    schedules.append({
        "label": "uniform_k8v8",
        "budget_tag": "anchor_upper",
        "kv_dtype": "int8",
        "kv_profile": "uniform",
        "upgraded_layers": list(range(L)),
        "upgrade_kind": "anchor",
    })
    schedules.append({
        "label": "uniform_k8v4",
        "budget_tag": "anchor_k8v4",
        "kv_dtype": "int8k4v",
        "kv_profile": "uniform",
        "upgraded_layers": list(range(L)),
        "upgrade_kind": "anchor",
    })
    schedules.append({
        "label": "uniform_k4v4",
        "budget_tag": "anchor_lower",
        "kv_dtype": "int4",
        "kv_profile": "uniform",
        "upgraded_layers": [],
        "upgrade_kind": "anchor",
    })

    for b in spec["budgets"]:
        tag = b["tag"]
        kj = b["k_joint"]
        kk = b["k_key"]
        exp_b = b["expected_bytes"]
        half_j = kj // 2
        edges_j = list(range(half_j)) + list(range(L - (kj - half_j), L))
        half_k = kk // 2
        edges_k = list(range(half_k)) + list(range(L - (kk - half_k), L))

        # Row A: Joint K+V (K8V8 on kj layers)
        schedules.append({
            "label": f"{tag}_scale_joint{kj}",
            "budget_tag": tag,
            "expected_bytes": exp_b,
            "kv_dtype": "int4",
            "kv_profile": make_profile(L, sorted(ranked_s[:kj]), "int8"),
            "upgraded_layers": sorted(ranked_s[:kj]),
            "upgrade_kind": "joint_k8v8",
        })
        schedules.append({
            "label": f"{tag}_first_joint{kj}",
            "budget_tag": tag,
            "expected_bytes": exp_b,
            "kv_dtype": "int4",
            "kv_profile": make_profile(L, list(range(kj)), "int8"),
            "upgraded_layers": list(range(kj)),
            "upgrade_kind": "joint_k8v8",
        })
        schedules.append({
            "label": f"{tag}_edges_joint{kj}",
            "budget_tag": tag,
            "expected_bytes": exp_b,
            "kv_dtype": "int4",
            "kv_profile": make_profile(L, sorted(edges_j), "int8"),
            "upgraded_layers": sorted(edges_j),
            "upgrade_kind": "joint_k8v8",
        })

        # Row B: Key-only (K8V4 on kk = 2*kj layers) — NEW METHOD
        schedules.append({
            "label": f"{tag}_scale_key{kk}",
            "budget_tag": tag,
            "expected_bytes": exp_b,
            "kv_dtype": "int4",
            "kv_profile": make_profile(L, sorted(ranked_s[:kk]), "int8k4v"),
            "upgraded_layers": sorted(ranked_s[:kk]),
            "upgrade_kind": "key_only_k8v4",
        })
        if sorted(ranked_m2[:kk]) != sorted(ranked_s[:kk]):
            schedules.append({
                "label": f"{tag}_m2_key{kk}",
                "budget_tag": tag,
                "expected_bytes": exp_b,
                "kv_dtype": "int4",
                "kv_profile": make_profile(L, sorted(ranked_m2[:kk]), "int8k4v"),
                "upgraded_layers": sorted(ranked_m2[:kk]),
                "upgrade_kind": "key_only_k8v4",
            })
        schedules.append({
            "label": f"{tag}_first_key{kk}",
            "budget_tag": tag,
            "expected_bytes": exp_b,
            "kv_dtype": "int4",
            "kv_profile": make_profile(L, list(range(kk)), "int8k4v"),
            "upgraded_layers": list(range(kk)),
            "upgrade_kind": "key_only_k8v4",
        })
        schedules.append({
            "label": f"{tag}_edges_key{kk}",
            "budget_tag": tag,
            "expected_bytes": exp_b,
            "kv_dtype": "int4",
            "kv_profile": make_profile(L, sorted(edges_k), "int8k4v"),
            "upgraded_layers": sorted(edges_k),
            "upgrade_kind": "key_only_k8v4",
        })
        schedules.append({
            "label": f"{tag}_inverted_key{kk}",
            "budget_tag": tag,
            "expected_bytes": exp_b,
            "kv_dtype": "int4",
            "kv_profile": make_profile(L, sorted(ranked_s[-kk:]), "int8k4v"),
            "upgraded_layers": sorted(ranked_s[-kk:]),
            "upgrade_kind": "key_only_k8v4",
        })

        # Random controls: keep L0 on Qwen models; unrestricted on Llama-family models where L0 is NOT peak
        keep_base = list(spec.get("random_keep_base", []))
        n_rand = 3 if tag == spec["budgets"][0]["tag"] else 1
        for seed_idx in range(1, n_rand + 1):
            r_layers = random_subset_keeping(L, kk, keep_base, seed=100 * seed_idx + kk)
            lbl = (
                f"{tag}_random_keepL0_key{kk}_s{seed_idx}"
                if keep_base
                else f"{tag}_random_key{kk}_s{seed_idx}"
            )
            schedules.append({
                "label": lbl,
                "budget_tag": tag,
                "expected_bytes": exp_b,
                "kv_dtype": "int4",
                "kv_profile": make_profile(L, r_layers, "int8k4v"),
                "upgraded_layers": r_layers,
                "upgrade_kind": "key_only_k8v4",
            })
        if spec["extra_anchors_keep"] and tag == spec["budgets"][0]["tag"]:
            for seed_idx in (1, 2):
                r_layers = random_subset_keeping(
                    L, kk, spec["extra_anchors_keep"], seed=500 * seed_idx + kk
                )
                schedules.append({
                    "label": f"{tag}_random_keepL0L8_key{kk}_s{seed_idx}",
                    "budget_tag": tag,
                    "expected_bytes": exp_b,
                    "kv_dtype": "int4",
                    "kv_profile": make_profile(L, r_layers, "int8k4v"),
                    "upgraded_layers": r_layers,
                    "upgrade_kind": "key_only_k8v4",
                })
    return schedules


def load_wiki_segments(n_segments: int, chars_per_seg: int = 16000) -> list[dict]:
    raw = WIKI_TEST.read_text(encoding="utf-8")
    segs = []
    for i in range(n_segments):
        start = i * chars_per_seg
        chunk = raw[start : start + chars_per_seg].strip()
        if not chunk:
            break
        segs.append({
            "segment": i,
            "char_start": start,
            "char_len": len(chunk),
            "text": chunk,
        })
    return segs


def eval_segment(
    spec: dict,
    sched: dict,
    seg_text: str,
    eval_prefix_len: int,
    max_context: int,
    threads: int,
    min_eval_steps: int,
) -> dict:
    cmd = [
        str(BIN),
        "run",
        "--model",
        str(spec["model"]),
        "--tokenizer-dir",
        str(spec["tokenizer"]),
        "--prompt",
        seg_text,
        "--kv-mode",
        "quantized",
        "--kv-dtype",
        sched["kv_dtype"],
        "--kv-profile",
        sched["kv_profile"],
        "--eval-ppl",
        "--eval-prefix-len",
        str(eval_prefix_len),
        "--max-context",
        str(max_context),
        "--threads",
        str(threads),
        "--json",
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    objs = _parse_json_stream(res.stdout)
    if not objs:
        raise RuntimeError(f"no JSON from eval: {res.stdout[:300]}")
    payload = objs[-1]
    steps = int(payload["eval_steps"])
    if steps < min_eval_steps:
        raise RuntimeError(f"eval_steps={steps} < min_eval_steps={min_eval_steps}")
    kv_b = float((payload.get("kv_stats") or {}).get("kv_bytes_per_logical_token", -1.0))
    if "expected_bytes" in sched and abs(kv_b - sched["expected_bytes"]) > 1e-6:
        raise RuntimeError(
            f"byte budget mismatch on {sched['label']}: got {kv_b}, expected {sched['expected_bytes']}"
        )
    return {
        "tokens": int(payload["tokens"]),
        "eval_steps": steps,
        "nll_sum": float(payload["nll_sum"]),
        "mean_nll": float(payload["mean_nll"]),
        "perplexity": float(payload["perplexity"]),
        "kv_bytes_per_logical_token": kv_b,
        "peak_tracked_bytes": int(payload.get("peak_tracked_bytes", 0)),
    }


def summarize_results(schedules: list[dict], rows: list[dict]) -> dict:
    by_label: dict[str, list[dict]] = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)

    summary_arms = {}
    for s in schedules:
        lbl = s["label"]
        arm_rows = sorted(by_label.get(lbl, []), key=lambda x: x["segment"])
        if not arm_rows:
            continue
        tot_steps = sum(r["eval_steps"] for r in arm_rows)
        tot_nll = sum(r["nll_sum"] for r in arm_rows)
        pooled_nll = tot_nll / tot_steps
        pooled_ppl = math.exp(pooled_nll)
        arith_ppl = sum(r["perplexity"] for r in arm_rows) / len(arm_rows)
        summary_arms[lbl] = {
            "budget_tag": s["budget_tag"],
            "upgrade_kind": s["upgrade_kind"],
            "upgraded_layers": s["upgraded_layers"],
            "kv_bytes_per_logical_token": arm_rows[0]["kv_bytes_per_logical_token"],
            "n_segments": len(arm_rows),
            "total_eval_steps": tot_steps,
            "pooled_mean_nll": pooled_nll,
            "pooled_perplexity": pooled_ppl,
            "arith_mean_perplexity": arith_ppl,
            "per_segment_nll": [r["mean_nll"] for r in arm_rows],
            "per_segment_ppl": [r["perplexity"] for r in arm_rows],
        }
    return summary_arms


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", choices=sorted(MODEL_SPECS.keys()), default="0.5b")
    parser.add_argument("--segments", type=int, default=5)
    parser.add_argument("--chars-per-segment", type=int, default=16000)
    parser.add_argument("--eval-prefix-len", type=int, default=1024)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--calib-tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--min-eval-steps", type=int, default=128)
    args = parser.parse_args()

    spec = MODEL_SPECS[args.model_size]
    if not BIN.exists():
        raise SystemExit(f"release binary not found: {BIN}")

    print(f"=== P1 Iso-Byte Key Allocation Study: {args.model_size} ===")
    print(f"Calibrating strictly on disjoint {CALIB_FILE.name} ({args.calib_tokens} tokens)...")
    calib = calibrate_disjoint_128(spec, args.calib_tokens, args.threads)
    ranked = sorted(calib["s_l"], key=lambda i: (-calib["s_l"][i], i))
    print(f"  fast_scale_path={calib['fast_scale_path']} prefill={calib['calib_prefill_ms']:.1f}ms score={calib['calib_score_ms']:.3f}ms")
    print(f"  top-12 layers by disjoint 128-tok S_l: {ranked[:12]}")

    schedules = build_schedules(spec, calib["s_l"], calib["m2_l"])
    segments = load_wiki_segments(args.segments, args.chars_per_segment)
    print(f"Evaluating {len(schedules)} schedules x {len(segments)} WikiText-2 test segments = {len(schedules) * len(segments)} runs...")

    rows: list[dict] = []
    done = 0
    total = len(schedules) * len(segments)
    for seg in segments:
        for sched in schedules:
            res = eval_segment(
                spec=spec,
                sched=sched,
                seg_text=seg["text"],
                eval_prefix_len=args.eval_prefix_len,
                max_context=args.max_context,
                threads=args.threads,
                min_eval_steps=args.min_eval_steps,
            )
            rows.append({
                "segment": seg["segment"],
                "label": sched["label"],
                "budget_tag": sched["budget_tag"],
                "upgrade_kind": sched["upgrade_kind"],
                **res,
            })
            done += 1
            print(
                f"  [{done:3d}/{total}] seg={seg['segment']} {sched['label']:32s} "
                f"B/tok={res['kv_bytes_per_logical_token']:6.0f} steps={res['eval_steps']:4d} "
                f"ppl={res['perplexity']:7.2f}",
                flush=True,
            )

    summary = summarize_results(schedules, rows)
    print("\n=== SUMMARY (Token-Weighted Pooled PPL on WikiText-2 Test) ===")
    print(f"{'Schedule':34s} {'B/tok':>7s} {'Pooled PPL':>11s} {'Arith PPL':>10s} {'Mean NLL':>10s}")
    for lbl, st in summary.items():
        print(
            f"{lbl:34s} {st['kv_bytes_per_logical_token']:7.0f} "
            f"{st['pooled_perplexity']:11.3f} {st['arith_mean_perplexity']:10.3f} "
            f"{st['pooled_mean_nll']:10.5f}"
        )

    slug = args.model_size.replace(".", "_").replace("-", "_")
    out_path = BASELINES / f"j1_key_allocation_wikitext2_{slug}_windows_x86_64.json"
    doc = {
        "experiment": "J1_iso_byte_key_precision_allocation_wikitext2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _tool_version(["git", "rev-parse", "--short", "HEAD"]),
        "rustc_version": _tool_version(["rustc", "--version"]),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "python": platform.python_version(),
        },
        "model_size": args.model_size,
        "model_path": str(spec["model"]),
        "model_sha256": _sha256(spec["model"]),
        "wiki_test_sha256": _sha256(WIKI_TEST),
        "eval_prefix_len": args.eval_prefix_len,
        "max_context": args.max_context,
        "threads": args.threads,
        "n_segments": len(segments),
        "chars_per_segment": args.chars_per_segment,
        "calibration": calib,
        "schedules": schedules,
        "summary": summary,
        "rows": rows,
    }
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
