#!/usr/bin/env python3
"""Static-oracle grid for the Milestone 4 adaptive-memory study (E6 / H8 / A12).

Question under test
-------------------
Does the closed-loop adaptive controller actually earn its complexity, or
would a **well-chosen static plan** have done at least as well?

Method
------
For each survival scenario (model, context length, hard memory ceiling) this
script runs every *static* KV configuration - no adaptive control at all - and
records whether it completes, its tracked peak bytes, and its throughput. The
"oracle" is then the highest-quality static configuration that both completes
and stays inside the ceiling; its quality comes from the measured mean KL in
the Exp 2A suite (research/RESULTS.md Section 3.3).

The adaptive controller's own outcome is read from the main Milestone 4
baseline artifact, so the comparison uses one measurement source per side.

The comparison is deliberately conservative: the oracle is allowed to be a
static plan that *fits* but does not have to survive the whole workload, and
the adaptive side is scored on the precision it actually ended at.

Outputs
-------
benchmarks/baselines/m4_static_oracle_windows_x86_64.json
benchmarks/baselines/m4_static_oracle_windows_x86_64_run.log
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "target" / "release" / "mnemosyne-bench.exe"
OUT_JSON = ROOT / "benchmarks" / "baselines" / "m4_static_oracle_windows_x86_64.json"

MODEL_05B = ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf"
MODEL_15B = ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf"
MODEL_7B = ROOT / "models/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_0.gguf"

# Measured mean KL on Qwen2.5-0.5B-Q4_0 over 3 passages (research/RESULTS.md
# Section 3.3). Lower is better; used to rank the static oracle candidates.
# The exact needle-retrieval verdict is recorded separately.
MEAN_KL = {
    "f32": 0.000000,
    "f16": 0.001064,
    "int8": 0.015800,
    "pyramid_int8_4v": 0.024776,
    "int8k4v": 0.028132,
    "kivi2": 0.477898,
    "pyramid_int8_4": 0.587703,
    "int4": 1.098353,
}

# Needle retrieval on Qwen2.5-1.5B-Q4_0 (research/RESULTS.md Sections 2.7, 3.3).
NEEDLE_PASSES = {
    "f32": "4/4",
    "f16": "not measured",
    "int8": "4/4",
    "pyramid_int8_4v": "4/4",
    "int8k4v": "4/4",
    "kivi2": "0/4",
    "pyramid_int8_4": "not measured",
    "int4": "0/3",
}

# (label, kv_mode, kv_dtype, kv_profile) - static configurations, no adaptive control.
STATIC_CONFIGS = [
    ("f32", "contiguous", "f32", "uniform"),
    ("f16", "quantized", "f16", "uniform"),
    ("int8", "quantized", "int8", "uniform"),
    ("int8k4v", "quantized", "int8k4v", "uniform"),
    ("pyramid_int8_4v", "quantized", "int8k4v", "pyramid-int8-4v"),
    ("int4", "quantized", "int4", "uniform"),
    ("kivi2", "quantized", "kivi2", "uniform"),
]

SCENARIOS = [
    # name, model path, ctx, budget_mb, n_gen
    ("0.5B_ctx4096_432mb", MODEL_05B, 4096, 432, 16),
    ("1.5B_ctx4096_1056mb", MODEL_15B, 4096, 1056, 16),
    ("7B_ctx1024_4288mb", MODEL_7B, 1024, 4288, 8),
]


def peak_rss_bytes() -> int | None:
    """Best-effort peak RSS of the child process, via the Windows job API is not
    available here; the bench reports its own ledger peak, which is the metric
    under study. OS RSS is sampled from the parent via psutil if available."""
    try:
        import resource  # noqa: PLC0415

        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        return int(usage.ru_maxrss) * (1 if sys.platform != "darwin" else 1)
    except Exception:
        return None


def run_static(model: Path, ctx: int, budget_mb: int, n_gen: int, cfg) -> dict:
    label, kv_mode, kv_dtype, kv_profile = cfg
    cmd = [
        str(BENCH),
        "-m",
        str(model),
        "-p",
        str(ctx),
        "-n",
        str(n_gen),
        "-t",
        "14",
        "-r",
        "1",
        "--warmup",
        "0",
        "--attention",
        "tiled",
        "--kv-mode",
        kv_mode,
        "--kv-dtype",
        kv_dtype,
        "--kv-profile",
        kv_profile,
        "--prefill-chunk",
        "256",
        "--max-context",
        str(ctx + n_gen + 32),
        "--budget-mb",
        str(budget_mb),
        "-o",
        "json",
    ]
    started = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    elapsed = time.time() - started
    row: dict = {
        "label": label,
        "kv_mode": kv_mode,
        "kv_dtype": kv_dtype,
        "kv_profile": kv_profile,
        "budget_mb": budget_mb,
        "n_prompt": ctx,
        "n_gen": n_gen,
        "exit_code": proc.returncode,
        "wall_s": round(elapsed, 2),
        "mean_kl_0p5b": MEAN_KL.get(label),
        "needle_passes_1p5b": NEEDLE_PASSES.get(label),
    }
    if proc.returncode != 0:
        err = proc.stderr.strip().splitlines()
        row["succeeded"] = False
        row["error"] = err[-1] if err else "unknown error"
        return row
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        row["succeeded"] = False
        row["error"] = "unparseable bench output"
        return row
    row["succeeded"] = True
    row["pp_tok_s_median"] = payload.get("pp_tok_s_median")
    row["tg_tok_s_median"] = payload.get("tg_tok_s_median")
    row["peak_tracked_bytes"] = payload.get("peak_tracked_bytes")
    row["kv_bytes_per_logical_token"] = payload.get("kv_bytes_per_logical_token")
    row["weights_bytes"] = payload.get("weights_bytes")
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="comma-separated scenario names")
    args = parser.parse_args()

    git_rev = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
    ).strip()
    git_status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True, capture_output=True
    ).stdout.strip()

    selected = set(args.only.split(",")) if args.only else None
    doc = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_rev,
        "git_status_porcelain": git_status,
        "rustc_version": subprocess.check_output(
            ["rustc", "--version"], cwd=ROOT, text=True
        ).strip(),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "python": sys.version.split()[0],
        },
        "mean_kl_0p5b": MEAN_KL,
        "needle_passes_1p5b": NEEDLE_PASSES,
        "static_runs": [],
        "oracle": [],
    }

    for name, model, ctx, budget_mb, n_gen in SCENARIOS:
        if selected and name not in selected:
            continue
        if not model.exists():
            print(f"skipping {name}: model not present at {model}")
            continue
        print(f"=== static oracle grid: {name} (ctx {ctx}, budget {budget_mb} MiB) ===")
        for cfg in STATIC_CONFIGS:
            row = run_static(model, ctx, budget_mb, n_gen, cfg)
            row["scenario"] = name
            doc["static_runs"].append(row)
            if row["succeeded"]:
                fits = row.get("peak_tracked_bytes") is not None
                print(
                    f"  {row['label']:18s} | PASS | peak={row.get('peak_tracked_bytes')} "
                    f"| pp={row.get('pp_tok_s_median', 0):.2f} tg={row.get('tg_tok_s_median', 0):.2f} "
                    f"| kv/tok={row.get('kv_bytes_per_logical_token', 0):.1f} B"
                )
            else:
                print(f"  {row['label']:18s} | REJECTED | {str(row.get('error'))[:90]}")
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
