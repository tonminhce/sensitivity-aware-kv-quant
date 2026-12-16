#!/usr/bin/env python3
"""Phase-separated stage profile for the Exp 1 throughput mechanism (E1 / E5).

Question
--------
`research/RESULTS.md` section 4.3 measured that quantized KV raises decode
throughput at ctx 4096 but not at ctx 2048, while prefill is slower at both,
and offered an *interpretation*: decode is bandwidth-bound on the KV cache and
benefits from a smaller cache, while prefill is compute-bound and pays a
dequantization cost per prompt token. The stated decisive test is a
phase-separated profile.

Method
------
Run the bench with `--profile`, which records cumulative per-operator timings
for the prefill phase and the decode phase separately: `sdpa_us` (the
attention stage, which streams the KV cache), `kv_append_us` (which writes the
new entries), and the projection/MLP stages (which stream the *weights* and
are independent of the context length).

The falsifiable predictions:

* **P1** - In decode, the attention stage accounts for a larger share of a step
  than it does of a prefill token, because decode reads the whole KV cache for
  one token while prefill amortises the weight read over many tokens.
* **P2** - The per-generated-token attention cost grows roughly linearly with
  the context length, while the per-token weight cost stays flat. That
  combination is the bandwidth signature: the stage that grows is the one that
  reads the KV cache.
* **P3** - The attention cost per *prompt* token in prefill is much lower than
  the attention cost per *generated* token in decode, at the same context
  length.

These are predictions about the mechanism, not about end-to-end throughput,
which is measured separately in section 4.3.

Outputs
-------
benchmarks/baselines/m4_roofline_profile_windows_x86_64.json
benchmarks/baselines/m4_roofline_profile_windows_x86_64_run.log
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
def _tool_version(argv: list[str]) -> str:
    """Version string for a tool, or "unknown" if it is not on PATH.

    The rustc binary lives in the user cargo bin directory, which is not on
    the default PATH in some shells. A missing tool must not abort a
    measurement run; it must be recorded as missing.
    """
    try:
        return subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (tool not found on PATH)"


BENCH = ROOT / "target" / "release" / "mnemosyne-bench.exe"
OUT_JSON = ROOT / "benchmarks" / "baselines" / "m4_roofline_profile_windows_x86_64.json"

MODEL_15B = ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf"

# (label, kv_mode, kv_dtype, kv_profile) - the same precisions as Exp 1.
VARIANTS = [
    ("f32", "contiguous", "f32", "uniform"),
    ("f16", "quantized", "f16", "uniform"),
    ("int8", "quantized", "int8", "uniform"),
    ("int8k4v", "quantized", "int8k4v", "uniform"),
    ("pyramid_int8_4v", "quantized", "int8k4v", "pyramid-int8-4v"),
    ("int4", "quantized", "int4", "uniform"),
    ("kivi2", "quantized", "kivi2", "uniform"),
]

CONTEXTS = [2048, 4096]
N_GEN = 64


def run_once(label: str, mode: str, dtype: str, profile: str, ctx: int) -> dict:
    cmd = [
        str(BENCH),
        "-m",
        str(MODEL_15B),
        "-p",
        str(ctx),
        "-n",
        str(N_GEN),
        "-t",
        "14",
        "-r",
        "1",
        "--warmup",
        "0",
        "--attention",
        "tiled",
        "--kv-mode",
        mode,
        "--kv-dtype",
        dtype,
        "--kv-profile",
        profile,
        "--prefill-chunk",
        "128",
        "--max-context",
        str(ctx + N_GEN + 32),
        "--profile",
        "-o",
        "json",
    ]
    started = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    elapsed = time.time() - started
    row: dict = {
        "label": label,
        "n_prompt": ctx,
        "n_gen": N_GEN,
        "exit_code": proc.returncode,
        "wall_s": round(elapsed, 2),
    }
    if proc.returncode != 0:
        err = proc.stderr.strip().splitlines()
        row["succeeded"] = False
        row["error"] = err[-1] if err else "unknown error"
        return row
    payload = json.loads(proc.stdout)
    bench_rows = payload.get("benchmarks") or []
    if not bench_rows:
        row["succeeded"] = False
        row["error"] = "bench produced no measurement rows"
        return row
    inner = bench_rows[0]
    row["succeeded"] = True
    row["prefill_profile"] = inner.get("prefill_profile")
    row["decode_profile"] = inner.get("decode_profile")
    row["pp_tok_s_median"] = inner.get("pp_tok_s_median")
    row["tg_tok_s_median"] = inner.get("tg_tok_s_median")
    row["kv_bytes_per_logical_token"] = inner.get("kv_bytes_per_logical_token")
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="comma-separated variant labels")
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
        "rustc_version": _tool_version(["rustc", "--version"]),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "python": sys.version.split()[0],
        },
        "model": str(MODEL_15B),
        "n_gen": N_GEN,
        "contexts": CONTEXTS,
        "benchmarks": [],
    }

    for label, mode, dtype, profile in VARIANTS:
        if selected and label not in selected:
            continue
        for ctx in CONTEXTS:
            row = run_once(label, mode, dtype, profile, ctx)
            doc["benchmarks"].append(row)
            pp = row.get("prefill_profile") or {}
            tg = row.get("decode_profile") or {}
            print(
                f"  {label:18s} ctx={ctx:5d} | pp_steps={pp.get('steps')} "
                f"sdpa_pp={pp.get('sdpa_us')} | tg_steps={tg.get('steps')} "
                f"sdpa_tg={tg.get('sdpa_us')}",
                flush=True,
            )
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()