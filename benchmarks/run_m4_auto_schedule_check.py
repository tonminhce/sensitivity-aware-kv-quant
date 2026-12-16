#!/usr/bin/env python3
"""Does the runtime-derived per-layer schedule equal the hand-specified one?

Why
---
The `--kv-profile auto` mode derives the per-layer precision schedule at
runtime from the measured Key dynamic range (see `research/RESULTS.md`
§3.6.15-3.6.23). For that mode to be usable rather than merely plausible, the
schedule it derives must be **exactly** the schedule a user would have written
by hand for the same selection - otherwise the two paths could diverge and the
"auto" mode would be unverifiable.

This script runs both on the same prompt and the same model and compares the
resulting perplexity **bit-for-bit**, together with the byte budget.

Outputs
-------
benchmarks/baselines/m4_auto_schedule_equivalence_windows_x86_64.json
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

MNEMOSYNE_EXE = ROOT / "target" / "release" / "mnemosyne.exe"

MODELS = {
    "0.5b": (
        ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf",
        ROOT / "models/Qwen2.5-0.5B-Instruct",
        24,
    ),
    "1.5b": (
        ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf",
        ROOT / "models/Qwen2.5-0.5B-Instruct",
        28,
    ),
    "smollm2-360m": (
        ROOT / "models/SmolLM2-360M-Instruct",
        ROOT / "models/SmolLM2-360M-Instruct",
        32,
    ),
}

PROMPT = (
    "Memory bandwidth dominates single-sequence decode latency because every "
    "newly generated token must load all linear projection weights plus every "
    "historical key and value vector across every attention layer."
)


def _tool_version(argv: list[str]) -> str:
    try:
        return subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (tool not found on PATH)"


def run(model: Path, tok: Path, profile: str, extra: list[str]) -> list:
    cmd = [
        str(MNEMOSYNE_EXE),
        "run",
        "--model",
        str(model),
        "--tokenizer-dir",
        str(tok),
        "--prompt",
        PROMPT,
        "--no-special-tokens",
        "--max-context",
        "1024",
        "--kv-mode",
        "quantized",
        "--kv-dtype",
        "int8",
        "--kv-profile",
        profile,
        "--attention",
        "tiled",
        "--prefill-chunk",
        "64",
        "--eval-ppl",
        "--eval-prefix-len",
        "128",
        "--threads",
        "14",
        "--json",
    ]
    cmd += extra
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"run failed: {proc.stderr.strip()[-300:]}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="0.5b,1.5b,smollm2-360m")
    parser.add_argument("--fraction", type=float, default=0.5)
    args = parser.parse_args()

    doc = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _tool_version(["git", "rev-parse", "--short", "HEAD"]),
        "rustc_version": _tool_version(["rustc", "--version"]),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "python": sys.version.split()[0],
        },
        "prompt": PROMPT,
        "fraction": args.fraction,
        "checks": [],
    }

    for model_key in args.models.split(","):
        model, tok, num_layers = MODELS[model_key]

        auto_docs = run(
            model,
            tok,
            "auto",
            [
                "--kv-auto-base",
                "int4",
                "--auto-layer-frac",
                str(args.fraction),
                "--auto-layer-calib-tokens",
                "128",
            ],
        )
        auto_info = auto_docs[0]["auto_layer"]
        result = auto_docs[-1]
        protected = auto_info["protected_layers"]

        keep = set(protected)
        layer_list = "layers-" + ",".join(
            "int8" if i in keep else "int4" for i in range(num_layers)
        )
        explicit = run(model, tok, layer_list, [])[-1]

        same_ppl = result["perplexity"] == explicit["perplexity"]
        same_bytes = (
            result["kv_stats"]["kv_bytes_per_logical_token"]
            == explicit["kv_stats"]["kv_bytes_per_logical_token"]
        )
        doc["checks"].append(
            {
                "model": model_key,
                "num_layers": num_layers,
                "protected_layers": protected,
                "explicit_schedule": layer_list,
                "auto_perplexity": result["perplexity"],
                "explicit_perplexity": explicit["perplexity"],
                "auto_bytes_per_token": result["kv_stats"]["kv_bytes_per_logical_token"],
                "explicit_bytes_per_token": explicit["kv_stats"]["kv_bytes_per_logical_token"],
                "perplexity_identical": same_ppl,
                "bytes_identical": same_bytes,
            }
        )
        print(
            "  {:14s} protected={} ppl {:.12f} vs {:.12f} -> {} bytes {} -> {}".format(
                model_key,
                protected,
                result["perplexity"],
                explicit["perplexity"],
                "IDENTICAL" if same_ppl else "DIFFERS",
                result["kv_stats"]["kv_bytes_per_logical_token"],
                "IDENTICAL" if same_bytes else "DIFFERS",
            ),
            flush=True,
        )

    out = (
        ROOT / "benchmarks" / "baselines" / "m4_auto_schedule_equivalence_windows_x86_64.json"
    )
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    all_same = all(c["perplexity_identical"] and c["bytes_identical"] for c in doc["checks"])
    print(f"Saved {out}")
    if not all_same:
        raise SystemExit("FAIL: the derived schedule is not equivalent to the explicit one")
    print("PASS: the runtime-derived schedule is bit-identical to the explicit one")


if __name__ == "__main__":
    main()