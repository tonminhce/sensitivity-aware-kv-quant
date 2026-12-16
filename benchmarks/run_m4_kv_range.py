#!/usr/bin/env python3
"""Does the per-layer KV dynamic range PREDICT per-layer quantization sensitivity?

Why
---
Section 3.6.13 found that the identity of the most sensitive layer is
**model-dependent**: layer 0 on the Qwen models, layer 1 on SmolLM2. That
makes the finding hard to act on, because it would require a per-model
calibration sweep before any schedule could be chosen.

The *massive activation* / *attention sink* literature offers a candidate
mechanism: a layer whose KV carries a few large-magnitude outlier channels
has a wide dynamic range, so a per-token symmetric quantizer crushes every
other channel into the low bits. If that is the mechanism, then the
**quantization scale** - which for a symmetric per-token quantizer is exactly
`max_abs(value) / qmax` - should predict the sensitivity, and it can be read
out of a **single forward pass with no labels**.

This script measures that statistic per layer, per passage, per model, and
joins it with the already-measured per-layer sensitivity.

Inputs
------
benchmarks/baselines/m4_layer_confirm_<model>_windows_x86_64.json
    (the measured sensitivity: `only_L<n>_int4` vs the `uniform_int8` baseline)

Outputs
-------
benchmarks/baselines/m4_kv_range_<model>_windows_x86_64.json
benchmarks/baselines/m4_kv_range_windows_x86_64_run.log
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

from run_m4_layer_confirm import PASSAGES  # noqa: E402

MNEMOSYNE_EXE = ROOT / "target" / "release" / "mnemosyne.exe"

MODELS = {
    "0.5b": {
        "path": ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf",
        "tokenizer": ROOT / "models/Qwen2.5-0.5B-Instruct",
    },
    "1.5b": {
        "path": ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf",
        "tokenizer": ROOT / "models/Qwen2.5-0.5B-Instruct",
    },
    "smollm2-360m": {
        "path": ROOT / "models/SmolLM2-360M-Instruct",
        "tokenizer": None,
    },
    # Qwen2.5-7B: 28 layers, 28 Q heads / 4 KV heads (GQA 7x), head_dim 128.
    # The GGUF is split into two shards and carries its own tokenizer.
    "7b": {
        "path": (
            ROOT
            / "models/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf"
        ),
        "tokenizer": None,
    },
}


def _tool_version(argv: list[str]) -> str:
    try:
        return subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (tool not found on PATH)"


def measure(model_key: str, passage: str, text: str) -> dict:
    """One `kv-stats` call -> the per-layer dynamic range for one passage."""
    spec = MODELS[model_key]
    cmd = [
        str(MNEMOSYNE_EXE),
        "kv-stats",
        "--model",
        str(spec["path"]),
    ]
    if spec["tokenizer"] is not None:
        cmd += ["--tokenizer-dir", str(spec["tokenizer"])]
    cmd += [
        "--prompt",
        text,
        "--max-context",
        "1024",
        "--kv-dtype",
        "int8",
        "--threads",
        "14",
        "--json",
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"kv-stats failed: {proc.stderr.strip()[-300:]}")
    doc = json.loads(proc.stdout)
    return {"passage": passage, "layers": doc["layers"], "prompt_tokens": doc["prompt_tokens"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="0.5b,1.5b,smollm2-360m,7b")
    args = parser.parse_args()

    for model_key in args.models.split(","):
        out = (
            ROOT
            / "benchmarks"
            / "baselines"
            / f"m4_kv_range_{model_key.replace('-', '_')}_windows_x86_64.json"
        )
        doc = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": _tool_version(["git", "rev-parse", "--short", "HEAD"]),
            "rustc_version": _tool_version(["rustc", "--version"]),
            "host": {
                "os": platform.platform(),
                "arch": platform.machine(),
                "python": sys.version.split()[0],
            },
            "model": str(MODELS[model_key]["path"]),
            "model_key": model_key,
            "measurement": "per-layer KV quantization scale (dynamic range) from one forward pass",
            "passages": [],
        }
        for p_name, p_text in PASSAGES.items():
            r = measure(model_key, p_name, p_text)
            doc["passages"].append(r)
            top = max(r["layers"], key=lambda x: x["k_scale_mean"])
            print(
                f"  {model_key:14s} {p_name:28s} top-K-scale layer={top['layer']} "
                f"mean={top['k_scale_mean']:.6f}",
                flush=True,
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()