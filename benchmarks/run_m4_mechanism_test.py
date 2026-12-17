#!/usr/bin/env python3
"""DECISIVE TEST: is layer fragility driven by SIGNAL MAGNITUDE or by OUTLIER STRUCTURE?

Why
---
The project claims that a layer fragility under KV quantization is driven by
its **absolute magnitude** and NOT by the **outlier structure** that the
massive-activation / attention-sink literature would predict. The evidence so
far is correlational: the raw Key dynamic range (max_abs / qmax) predicts well,
and the outlier factor (max_abs / RMS) predicts poorly. But those two statistics
are **not independent** - the raw maximum contains the outlier, so "the max
works and the max/RMS does not" is suggestive but not decisive.

This experiment makes it decisive by measuring **candidate statistics designed
to separate the two explanations**:

* k_scale_mean  - the statistic the project uses: the mean per-token
  max_abs / qmax, dominated by the largest channel in each token.
* k_scale_max   - the largest per-token max_abs / qmax: the purest
  outlier-driven statistic.
* k_p90_max     - the 90th percentile of the per-channel maxima: magnitude
  with a little of the outlier tail.
* k_trimmed_max - the **median** of the per-channel maxima: the outlier
  channels are discarded and what remains is the typical magnitude.
* k_rms         - the RMS of the Keys: pure magnitude with **no maximum in
  it at all**, so it cannot see an outlier.
* k_outlier_factor - max_abs / RMS: the outlier-structure statistic.

Each is correlated against the **measured** per-layer sensitivity (the mean
logit divergence of degrading exactly that layer), which is ground truth.

The decisive readings:

* **Magnitude wins** if k_rms and k_trimmed_max predict about as well as
  k_scale_mean.
* **Outliers win** if k_scale_mean and k_scale_max predict much better than
  k_trimmed_max and k_rms, and k_outlier_factor is informative.

Outputs
-------
benchmarks/baselines/m4_mechanism_test_<model>_windows_x86_64.json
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
        "m4_layer_sensitivity_windows_x86_64.json",
    ),
    # **Weight-precision variants** for the 0.5B (workshop plan W2a). The claim
    # in `research/RESULTS.md` §3.6.25 is about the *architecture*, not the
    # weight format, so the same model is measured at Q8_0 and BF16 before the
    # claim can be separated from a weight-precision confounder.
    "0.5b-q8_0": (
        ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf",
        ROOT / "models/Qwen2.5-0.5B-Instruct",
        "m4_layer_sensitivity_0.5b_q8_0_windows_x86_64.json",
    ),
    "0.5b-bf16": (
        ROOT / "models/Qwen2.5-0.5B-Instruct",
        ROOT / "models/Qwen2.5-0.5B-Instruct",
        "m4_layer_sensitivity_0.5b_bf16_windows_x86_64.json",
    ),
    "1.5b": (
        ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf",
        ROOT / "models/Qwen2.5-0.5B-Instruct",
        "m4_layer_sensitivity_1.5b_windows_x86_64.json",
    ),
    # **TinyLlama** (workshop plan W2b): the first **non-Qwen** model in the
    # corpus, a **Llama-architecture** Q4_0 GGUF. It is what makes the claim
    # "the mechanism is not a Qwen artifact" testable.
    "tinyllama-1.1b": (
        ROOT
        / "models/TinyLlama-1.1B-Chat-v1.0-GGUF/tinyllama-1.1b-chat-v1.0.Q4_0.gguf",
        ROOT / "models/TinyLlama-1.1B-Chat-v1.0",
        "m4_layer_sensitivity_tinyllama_1_1b_windows_x86_64.json",
    ),
    "smollm2-360m": (
        ROOT / "models/SmolLM2-360M-Instruct",
        ROOT / "models/SmolLM2-360M-Instruct",
        "m4_layer_sensitivity_smollm2_360m_windows_x86_64.json",
    ),
    "7b": (
        ROOT
        / "models/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf",
        None,
        "m4_layer_sensitivity_7b_windows_x86_64.json",
    ),
}

# The **same** passages the per-layer sensitivity sweep used, so the
# statistics and the ground truth refer to the same inputs.
PASSAGES = {
    "ml_systems_kv_cache": (
        "In autoregressive Transformer decoding, memory bandwidth dominates "
        "single-sequence latency because every newly generated token must load "
        "all linear projection weights plus every historical key and value "
        "vector across every attention layer. While matrix multiplications "
        "during prefill achieve high arithmetic intensity by sharing weights "
        "across a batch of prompt tokens, single-token decoding executes "
        "matrix-vector products with arithmetic intensity near two FLOPs per "
        "byte on unquantized weights."
    ),
    "astrophysics_observational": (
        "The cosmic microwave background anisotropy map constrains the age of "
        "the universe and the geometry of the inflationary epoch, with the "
        "acoustic peak at roughly 160 megaparsec carrying the imprint of sound "
        "horizons in the primordial plasma."
    ),
    "rust_lockfree_systems": (
        "A lock-free ring buffer written in Rust replaces the mutex with "
        "compare-and-swap operations on atomics, so producers never block "
        "consumers; the hazard pointer scheme prevents a reader from holding a "
        "stale pointer while another thread frees the node."
    ),
}


def _tool_version(argv: list[str]) -> str:
    try:
        return subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (tool not found on PATH)"


def kv_stats(model: Path, tok: Path | None, text: str) -> dict:
    cmd = [str(MNEMOSYNE_EXE), "kv-stats", "--model", str(model)]
    if tok is not None:
        cmd += ["--tokenizer-dir", str(tok)]
    cmd += [
        "--prompt",
        text,
        "--max-context",
        "2048",
        "--kv-dtype",
        "int8",
        "--threads",
        "14",
        "--json",
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError("kv-stats failed: " + proc.stderr.strip()[-300:])
    return json.loads(proc.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", default="0.5b", choices=list(MODELS))
    args = parser.parse_args()

    model, tok, sensitivity_file = MODELS[args.model_size]
    sens_path = ROOT / "benchmarks" / "baselines" / sensitivity_file
    if not sens_path.exists():
        raise SystemExit("missing the sensitivity artifact " + str(sens_path))
    sens = json.loads(sens_path.read_text(encoding="utf-8"))

    # Ground truth: the mean logit divergence of degrading exactly one layer.
    per_layer: dict = {}
    for row in sens["rows"]:
        if row["layer"] < 0:
            continue
        per_layer.setdefault(row["layer"], []).append(row["kl_ref_got"])
    truth = {layer: sum(v) / len(v) for layer, v in per_layer.items()}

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
        "sensitivity_artifact": sensitivity_file,
        "passages": list(PASSAGES),
        "ground_truth": {str(k): v for k, v in truth.items()},
        "runs": [],
    }

    for p_name, text in PASSAGES.items():
        res = kv_stats(model, tok, text)
        doc["runs"].append({"passage": p_name, "layers": res["layers"]})
        print("  passage " + p_name + ": " + str(len(res["layers"])) + " layers", flush=True)

    # The slug must be identical in every runner that names an artifact for
    # this model: the model slug contains a dot ("tinyllama-1.1b"), which is
    # replaced too.
    suffix = args.model_size.replace("-", "_").replace(".", "_")
    out = (
        ROOT / "benchmarks" / "baselines" / ("m4_mechanism_test_" + suffix + "_windows_x86_64.json")
    )
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print("Saved " + str(out))


if __name__ == "__main__":
    main()