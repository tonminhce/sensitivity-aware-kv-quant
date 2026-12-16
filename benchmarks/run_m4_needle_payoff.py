#!/usr/bin/env python3
"""Does the predictor-derived schedule help a REAL TASK, not just a divergence metric?

Why
---
The payoff experiment (RESULTS.md 3.6.18) measured the predictor-derived
schedule with **logit divergence**, which is a proxy. A reviewer is entitled to
ask whether a lower divergence changes anything a user would notice. The
needle-retrieval task is the project's existing task-level probe: a passkey
buried in filler text at three depths.

This script runs the **same six arms** at the **same byte budget** through the
**imported** needle protocol (`run_needle_variant` from
`run_m4_adaptive_eval.py` - not reimplemented), and additionally records each
arm's measured bytes per logical token so the iso-byte claim is **verified
rather than asserted**.

The arms:

* `uniform_int8k4v` - the intra-layer key/value asymmetry, the project's
  best schedule on logit divergence;
* `uniform_int8` - the quality ceiling;
* `uniform_int4` - the quality floor;
* `predicted_topk` - int8 on the `k` layers the free statistic says are most
  fragile, int4 on the rest;
* `predicted_bottomk` - the **inverted control**: the same budget, spent on
  the layers the statistic says are *least* fragile;
* `pyramid_edgesk` - the byte-matched edge-protection heuristic.

**What counts as a payoff.** `predicted_topk` must beat `predicted_bottomk`
and `pyramid_edgesk` at an identical byte budget. If every arm passes 3 of 3,
the task is **saturated** at that budget and the result is a **null result**
that is reported as such - a saturated probe cannot distinguish schedules.

Outputs
-------
benchmarks/baselines/m4_needle_payoff_<model>_windows_x86_64.json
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
import run_m4_predicted_schedule as ps  # noqa: E402

EXE = ROOT / "target" / "release" / "mnemosyne.exe"


def _tool_version(argv: list[str]) -> str:
    try:
        return subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (tool not found on PATH)"


def byte_budget(model: Path, tok_dir: Path | None, kv_dtype: str, kv_profile: str) -> float:
    """The measured managed KV bytes per logical token for one arm.

    The needle protocol does not report the byte budget, so it is measured
    separately with the same cache configuration. The byte budget does not
    depend on the needle depth, so one probe per arm is enough.
    """
    cmd = [
        str(EXE),
        "run",
        "--model",
        str(model),
        "--prompt",
        "A short calibration prompt for the managed KV byte accounting.",
        "--no-special-tokens",
        "--max-context",
        "1024",
        "--kv-mode",
        "quantized",
        "--kv-dtype",
        kv_dtype,
        "--kv-profile",
        kv_profile,
        "--attention",
        "tiled",
        "--prefill-chunk",
        "256",
        "--threads",
        "14",
        "--json",
    ]
    if tok_dir is not None:
        cmd += ["--tokenizer-dir", str(tok_dir)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError("byte probe failed: " + proc.stderr.strip()[-200:])
    payload = json.loads(proc.stdout)
    return float(payload["kv_stats"]["kv_bytes_per_logical_token"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", default="1.5b", choices=list(ps.MODELS))
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--depths", default="0.15,0.50,0.85")
    parser.add_argument("--ctx-tokens", type=int, default=4096)
    args = parser.parse_args()

    model, tok_dir, num_layers = ps.MODELS[args.model_size]
    ev.MODEL_15B = model
    k = args.k if args.k is not None else max(1, num_layers // 2)
    depths = [float(d) for d in args.depths.split(",")]

    scales = ps.load_scales(args.model_size)
    ranked = sorted(scales, key=lambda layer: -scales[layer])
    top_k = sorted(ranked[:k])
    bottom_k = sorted(ranked[-k:])

    def layer_list(layers: list[int]) -> str:
        return "layers-" + ",".join("int8" if i in layers else "int4" for i in range(num_layers))

    def edge_list() -> str:
        half = k // 2
        protect = set(range(half)) | set(range(num_layers - (k - half), num_layers))
        return "layers-" + ",".join("int8" if i in protect else "int4" for i in range(num_layers))

    arms = [
        ("uniform_int8k4v", "int8k4v", "uniform"),
        ("uniform_int8", "int8", "uniform"),
        ("uniform_int4", "int4", "uniform"),
        ("predicted_top" + str(k), "int4", layer_list(top_k)),
        ("predicted_bottom" + str(k), "int4", layer_list(bottom_k)),
        ("pyramid_edges" + str(k), "int4", edge_list()),
    ]

    doc = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _tool_version(["git", "rev-parse", "--short", "HEAD"]),
        "rustc_version": _tool_version(["rustc", "--version"]),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "python": sys.version.split()[0],
        },
        "model": str(model),
        "model_size": args.model_size,
        "num_layers": num_layers,
        "k": k,
        "ctx_tokens": args.ctx_tokens,
        "depths": depths,
        "predicted_top_layers": top_k,
        "predicted_bottom_layers": bottom_k,
        "arms": [],
    }

    for label, kv_dtype, kv_profile in arms:
        budget = byte_budget(model, tok_dir, kv_dtype, kv_profile)
        results = []
        for depth in depths:
            r = ev.run_needle_variant(
                target_ctx_tokens=args.ctx_tokens,
                depth_frac=depth,
                kv_mode="quantized",
                kv_dtype=kv_dtype,
                kv_profile=kv_profile,
            )
            results.append(r)
            print(
                "  {label:22s} depth={depth:.2f} bytes/token={budget:.0f} pass={passed}".format(
                    label=label, depth=depth, budget=budget, passed=r["passed"]
                ),
                flush=True,
            )
        doc["arms"].append(
            {
                "label": label,
                "kv_dtype": kv_dtype,
                "kv_profile": kv_profile,
                "bytes_per_logical_token": budget,
                "passed_count": sum(1 for r in results if r["passed"]),
                "n_depths": len(results),
                "results": [
                    {
                        "depth_frac": r["depth_frac"],
                        "passed": r["passed"],
                        "actual_prompt_tokens": r["actual_prompt_tokens"],
                        "generated_text": r["generated_text"],
                    }
                    for r in results
                ],
            }
        )

    suffix = args.model_size.replace("-", "_")
    # The `k` and the context length are part of the artifact name, because the
    # arms differ at different budgets and overwriting one with another would
    # destroy a measurement.
    stem = "m4_needle_payoff_" + suffix + "_k" + str(k) + "_ctx" + str(args.ctx_tokens)
    out = ROOT / "benchmarks" / "baselines" / (stem + "_windows_x86_64.json")
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print("Saved " + str(out))
    print("")
    for arm in doc["arms"]:
        print(
            "  {label:22s} {passed}/{n} at {budget:.0f} bytes/token".format(
                label=arm["label"],
                passed=arm["passed_count"],
                n=arm["n_depths"],
                budget=arm["bytes_per_logical_token"],
            )
        )


if __name__ == "__main__":
    main()