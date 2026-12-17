#!/usr/bin/env python3
"""P4 — Fair Matched-Workload In-RAM Calibration vs. Offline KL Sweep Benchmark.

Runs `target/release/mnemosyne-calib-bench.exe` on a quiet host with
`benchmarks/host_load.py` recording CPU utilization and Windows PSAPI
`PeakWorkingSetSize`, across `Qwen2.5-0.5B-Q4_0`, `SmolLM2-360M`, and
`Qwen2.5-1.5B-Q4_0` (5 repetitions each for `auto_fast`, `auto_full`, AND
actual complete `offline_kl_sweep` — zero extrapolation!).

Outputs:
  benchmarks/baselines/j4_fair_calibration_bench_windows_x86_64.json
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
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
from run_j1_key_allocation_isobyte import CALIB_FILE, MODEL_SPECS, _sha256, _tool_version  # noqa: E402

CALIB_BIN = ROOT / "target" / "release" / "mnemosyne-calib-bench.exe"
BASELINES = ROOT / "benchmarks" / "baselines"


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def run_with_rss(cmd: list[str]) -> tuple[dict, float | None]:
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout, stderr = proc.communicate()
    rss_mib = None
    if platform.system() == "Windows":
        try:
            psapi = ctypes.windll.psapi
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if psapi.GetProcessMemoryInfo(int(proc._handle), ctypes.byref(pmc), pmc.cb):
                rss_mib = pmc.PeakWorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            rss_mib = None
    if proc.returncode != 0:
        raise RuntimeError(f"calib-bench failed ({proc.returncode}): {stderr[-400:]}")
    return json.loads(stdout), rss_mib


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="0.5b,smollm2-360m,1.5b")
    parser.add_argument("--calib-tokens", type=int, default=128)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--sweep-reps", type=int, default=5)
    parser.add_argument("--threads", type=int, default=14)
    args = parser.parse_args()

    if not CALIB_BIN.exists():
        raise SystemExit(f"missing binary: {CALIB_BIN}")

    results = {}
    monitor = HostLoadMonitor()
    for mkey in [m.strip() for m in args.models.split(",") if m.strip()]:
        spec = MODEL_SPECS[mkey]
        cmd = [
            str(CALIB_BIN),
            "--model",
            str(spec["model"]),
            "--tokenizer-dir",
            str(spec["tokenizer"]),
            "--prompt-file",
            str(CALIB_FILE),
            "--calib-tokens",
            str(args.calib_tokens),
            "--protected",
            "int8k4v",
            "--base",
            "int4",
            "--fraction",
            "0.5",
            "--threads",
            str(args.threads),
            "--reps",
            str(args.reps),
            "--sweep-reps",
            str(args.sweep_reps),
            "--warmup",
            "1",
        ]
        print(f"=== P4 Fair Calibration Bench: {mkey} ({args.reps} reps, {args.sweep_reps} full sweeps) ===", flush=True)
        monitor.measure(f"{mkey}_start")
        t0 = time.perf_counter()
        payload, rss_mib = run_with_rss(cmd)
        wall_s = time.perf_counter() - t0
        rec = monitor.measure(f"{mkey}_end")
        busy = rec.get("busy_fraction")
        payload["os_peak_rss_mib"] = rss_mib
        payload["wall_clock_s"] = wall_s
        payload["host_busy_fraction"] = busy
        payload["model_sha256"] = _sha256(spec["model"])
        results[mkey] = payload
        print(
            f"  [{mkey}] load={payload['load_ms']:.1f}ms "
            f"auto_fast={payload['auto_fast']['total']['median_ms']:.1f}ms "
            f"(score={payload['auto_fast']['score']['median_ms']:.3f}ms vs full={payload['auto_full']['score']['median_ms']:.3f}ms, "
            f"{payload['score_speedup_full_over_fast']:.1f}x) "
            f"actual_sweep({payload['offline_kl_sweep']['passes_per_sweep']} passes)={payload['offline_kl_sweep']['total']['median_ms']:.1f}ms "
            f"-> MATCHED SPEEDUP = {payload['matched_speedup_sweep_over_auto_fast']:.2f}x "
            f"bit_id={payload['bit_identity']['run_logits_bit_identical']} rss={rss_mib:.1f}MiB",
            flush=True,
        )

    out_path = BASELINES / "j4_fair_calibration_bench_windows_x86_64.json"
    doc = {
        "experiment": "J4_fair_matched_workload_in_ram_calibration_bench",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _tool_version(["git", "rev-parse", "--short", "HEAD"]),
        "rustc_version": _tool_version(["rustc", "--version"]),
        "host": {"os": platform.platform(), "arch": platform.machine(), "python": platform.python_version()},
        "calibration_file": str(CALIB_FILE.relative_to(ROOT)),
        "calibration_sha256": _sha256(CALIB_FILE),
        "calib_tokens": args.calib_tokens,
        "threads": args.threads,
        "models": results,
    }
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
