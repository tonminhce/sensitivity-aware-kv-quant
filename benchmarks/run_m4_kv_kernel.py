#!/usr/bin/env python3
"""Multi-run harness for the isolated KV-kernel benchmark (E1 / H4 / RQ5).

Why a harness is needed
-----------------------
The isolated kernel measurement is a **single-run** measurement by nature: the
Rust binary reports one median per (tier, format, head_dim, kv_len) cell. The
first execution showed that the per-cell numbers carry enough run-to-run noise
to reorder the cells, so a single execution cannot support any claim about
which format is faster.

This harness therefore runs the binary **N times** and records every run in a
separate artifact, sampling the **host-load fraction** over each run so that a
contended run can be identified. The merged artifact keeps the per-run samples
so the spread is auditable rather than hidden behind a single median.

Outputs
-------
benchmarks/baselines/m4_kv_kernel_windows_x86_64.json         (merged)
benchmarks/baselines/m4_kv_kernel_run<N>_windows_x86_64.json  (per run)
benchmarks/baselines/m4_kv_kernel_windows_x86_64_run.log
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from host_load import HostLoadMonitor  # noqa: E402

BIN = ROOT / "target" / "release" / "mnemosyne-kv-bench.exe"
OUT_DIR = ROOT / "benchmarks" / "baselines"


def _tool_version(argv: list[str]) -> str:
    try:
        return subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (tool not found on PATH)"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--trials", type=int, default=11)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    if not BIN.exists():
        raise SystemExit(f"missing {BIN}; run: cargo build --release -p mnemosyne-cli --bin mnemosyne-kv-bench")

    merged = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _tool_version(["git", "rev-parse", "--short", "HEAD"]),
        "rustc_version": _tool_version(["rustc", "--version"]),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "python": sys.version.split()[0],
        },
        "runs": [],
    }

    for run_index in range(1, args.runs + 1):
        run_path = OUT_DIR / f"m4_kv_kernel_run{run_index}_windows_x86_64.json"
        monitor = HostLoadMonitor()
        monitor.measure("pre-run")
        started = time.time()
        proc = subprocess.run(
            [
                str(BIN),
                "--trials",
                str(args.trials),
                "--warmup",
                str(args.warmup),
                "--json",
                str(run_path),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        elapsed = time.time() - started
        load = monitor.measure(f"run{run_index}")
        if proc.returncode != 0:
            err = proc.stderr.strip().splitlines()
            print(f"  run {run_index} FAILED: {err[-1] if err else 'unknown'}")
            continue
        doc = json.loads(run_path.read_text(encoding="utf-8"))
        doc["run_index"] = run_index
        doc["host_busy_fraction"] = load.get("busy_fraction")
        doc["wall_s"] = round(elapsed, 2)
        run_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        merged["runs"].append(doc)
        print(f"  run {run_index}: {len(doc['rows'])} rows, {elapsed:.1f}s, busy={load.get('busy_fraction')}", flush=True)

    merged_path = OUT_DIR / "m4_kv_kernel_windows_x86_64.json"
    merged_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"Saved {merged_path}")


if __name__ == "__main__":
    main()