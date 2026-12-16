#!/usr/bin/env python3
"""Needle-retrieval suite on the 3B model (E3 / Exp 2B replication on a second size).

Why
---
The needle suite has so far only been run on `Qwen2.5-1.5B-Q4_0`. The iso-byte
grid (§3.5) added a 3B *quality* axis, but the 3B contributes **no retrieval
data**, so the retrieval claim in the results document rests on a single model
size. This script runs the identical needle protocol on `Qwen2.5-3B-Q4_0` so
that the retrieval axis has two model sizes.

The protocol is **imported, not reimplemented**: `run_needle_variant` from
`run_m4_adaptive_eval.py` is reused with the model path swapped, so the prompt
construction, the context length, the depth fractions, the pass criterion and
the variant list are byte-identical to the 1.5B run.

Outputs
-------
benchmarks/baselines/m4_needle_3b_windows_x86_64.json
benchmarks/baselines/m4_needle_3b_windows_x86_64_run.log
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import run_m4_adaptive_eval as ev  # noqa: E402

OUT_JSON = ROOT / "benchmarks" / "baselines" / "m4_needle_3b_windows_x86_64.json"

MODEL_3B = ROOT / "models/Qwen2.5-3B-Instruct-GGUF/qwen2.5-3b-instruct-q4_0.gguf"

# The identical variant list from the 1.5B run (Exp 2B).
NEEDLE_VARIANTS = [
    ("f32", "contiguous", "f32", "uniform"),
    ("int8", "quantized", "int8", "uniform"),
    ("pyramid_int8_4v", "quantized", "int8k4v", "pyramid-int8-4v"),
    ("int8k4v", "quantized", "int8k4v", "uniform"),
    ("kivi2", "quantized", "kivi2", "uniform"),
    ("int4", "quantized", "int4", "uniform"),
    ("interleaved_int8_int4", "quantized", "int8", "interleaved-int8-int4"),
]


def _tool_version(argv: list[str]) -> str:
    try:
        return subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (tool not found on PATH)"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depths", default="0.15,0.50,0.85")
    args = parser.parse_args()

    # Swap the model the imported runner uses, so the protocol is identical.
    ev.MODEL_15B = MODEL_3B

    doc = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _tool_version(["git", "rev-parse", "--short", "HEAD"]),
        "rustc_version": _tool_version(["rustc", "--version"]),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "python": sys.version.split()[0],
        },
        "model": str(MODEL_3B),
        "protocol_source": "benchmarks/run_m4_adaptive_eval.py::run_needle_variant",
        "rows": [],
    }

    for depth in [float(x) for x in args.depths.split(",")]:
        for label, kv_mode, kv_dtype, kv_profile in NEEDLE_VARIANTS:
            r = ev.run_needle_variant(
                target_ctx_tokens=512,
                depth_frac=depth,
                kv_mode=kv_mode,
                kv_dtype=kv_dtype,
                kv_profile=kv_profile,
            )
            r["variant"] = label
            r["depth_frac"] = depth
            doc["rows"].append(r)
            print(
                f"  ctx~512 d={depth:.2f} {label:24s} | pass={str(r['passed']):5s} "
                f"| out={r['generated_text']!r}",
                flush=True,
            )
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()