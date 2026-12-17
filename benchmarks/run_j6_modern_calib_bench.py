#!/usr/bin/env python3
"""J6-Systems — Fair Matched-Workload In-RAM Calibration Bench on Modern 2025-2026 Models.

Runs `target/release/mnemosyne-calib-bench.exe` on a quiet host with
`benchmarks/host_load.py` recording CPU utilization and Windows PSAPI
`PeakWorkingSetSize`, comparing:
  - `auto_fast`     (1-pass zero-dequantization P1/M2 scale metadata)
  - `auto_query_p4` (1-pass zero-dequantization GQA-aligned Query-aware P4)
  - `auto_full`     (1-pass full-dequantization diagnostic scan)
  - `offline_kl_sweep` (actual complete L+2-pass KL sweeps — zero extrapolation!)

Requires >=5 repetitions per mode (`AGENTS.md` §3.11) with raw samples preserved.

Outputs:
  benchmarks/baselines/j6_modern_calib_bench_windows_x86_64.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from host_load import HostLoadMonitor  # noqa: E402
from run_j1_key_allocation_isobyte import CALIB_FILE, _sha256, _tool_version  # noqa: E402
from run_j4_fair_calibration_bench import CALIB_BIN, run_with_rss  # noqa: E402
from run_j6_modern_isobyte_and_query import BASELINES, MODEL_SPECS, _tok_args  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="qwen3-1.7b,smollm3-3b,phi4-mini")
    parser.add_argument("--calib-tokens", type=int, default=128)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--sweep-reps", type=int, default=5)
    parser.add_argument("--threads", type=int, default=14)
    args = parser.parse_args()

    if not CALIB_BIN.exists():
        raise SystemExit(f"missing binary: {CALIB_BIN}")

    out_path = BASELINES / "j6_modern_calib_bench_windows_x86_64.json"
    results = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(prev.get("models"), dict):
                results.update(prev["models"])
        except Exception:
            pass
    monitor = HostLoadMonitor()
    for mkey in [m.strip() for m in args.models.split(",") if m.strip()]:
        spec = MODEL_SPECS[mkey]
        if not spec["model"].exists():
            print(f"[SKIP] {mkey}: missing {spec['model']}", flush=True)
            continue
        cmd = [
            str(CALIB_BIN),
            "--model",
            str(spec["model"]),
            *_tok_args(spec),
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
        print(f"=== J6 Modern Fair Calib Bench: {mkey} ({args.reps} reps, {args.sweep_reps} full sweeps) ===", flush=True)
        monitor.measure(f"{mkey}_start")
        t0 = time.perf_counter()
        payload, rss_mib = run_with_rss(cmd)
        wall_s = time.perf_counter() - t0
        rec = monitor.measure(f"{mkey}_end")
        busy = rec.get("busy_fraction")
        payload["hf_id"] = spec["hf_id"]
        payload["os_peak_rss_mib"] = rss_mib
        payload["wall_clock_s"] = wall_s
        payload["host_busy_fraction"] = busy
        payload["model_sha256"] = _sha256(spec["model"])
        results[mkey] = payload
        print(
            f"  [{mkey}] load={payload['load_ms']:.1f}ms "
            f"auto_fast={payload['auto_fast']['total']['median_ms']:.1f}ms "
            f"auto_p4={payload['auto_query_p4']['total']['median_ms']:.1f}ms "
            f"(+{payload['p4_overhead_pct_over_fast']:.2f}%) "
            f"score_fast={payload['auto_fast']['score']['median_ms']:.3f}ms "
            f"vs full={payload['auto_full']['score']['median_ms']:.3f}ms "
            f"({payload['score_speedup_full_over_fast']:.1f}x) "
            f"sweep({payload['offline_kl_sweep']['passes_per_sweep']}p)={payload['offline_kl_sweep']['total']['median_ms']:.1f}ms "
            f"-> SPEEDUP fast={payload['matched_speedup_sweep_over_auto_fast']:.2f}x / p4={payload['matched_speedup_sweep_over_auto_query_p4']:.2f}x "
            f"bit_id={payload['bit_identity']['run_logits_bit_identical']} rss={rss_mib:.1f}MiB",
            flush=True,
        )

    doc = {
        "experiment": "J6_modern_fair_matched_workload_in_ram_calibration_bench",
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
