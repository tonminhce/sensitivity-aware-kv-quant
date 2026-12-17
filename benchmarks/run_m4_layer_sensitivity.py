#!/usr/bin/env python3
"""Per-layer KV sensitivity sweep (H6 / RQ4 / E4 / A3).

Question
--------
RQ4 asks how consistent quantization sensitivity is across Transformer depth,
and the fixed edge-protected `Pyramid` schedule (Int8 on the first and last
layer, a cheaper precision everywhere else) asserts that the edges are the
sensitive ones - without evidence. The results document recorded H6 as
*inconclusive* for exactly that reason.

Method
------
For each layer `k` of the model, run the model once with **only that layer**
degraded to a cheap precision and every other layer at the baseline precision,
and measure the logit divergence from the F32 reference. The divergence
attributable to layer `k` is then a direct measurement of that layer
contribution to the error budget.

The new `KvPrecisionSchedule::Single { layer, precision }` makes this
possible: exactly one layer uses the override precision and every other layer
keeps the base precision.

The sweep is run with two different degraded precisions (Int4 and Int8KInt4V)
so that the layer ranking can be checked for stability, and over three
passages so that the ranking is not an artefact of one prompt.

Outputs
-------
benchmarks/baselines/m4_layer_sensitivity_windows_x86_64.json
benchmarks/baselines/m4_layer_sensitivity_windows_x86_64_run.log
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


sys.path.insert(0, str(ROOT / "benchmarks"))

from run_m3_long_context_eval import logit_metrics, read_f32_bin  # noqa: E402

EXE = ROOT / "target" / "release" / "mnemosyne.exe"
OUT_JSON = ROOT / "benchmarks" / "baselines" / "m4_layer_sensitivity_windows_x86_64.json"
WORK_DIR = ROOT / "benchmarks" / ".m4_layer_sens_work"

MODEL_05B = ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf"
TOK_05B = ROOT / "models/Qwen2.5-0.5B-Instruct"

# The full per-layer sweep, run on three model families. `SmolLM2-360M` is a
# Llama-architecture model loaded from safetensors, so it exercises a
# different tokenizer path and a different weight precision (bf16, not Q4_0).
MODELS = {
    "0.5b": (MODEL_05B, TOK_05B, 24),
    # **Weight-precision variants** for the 0.5B (workshop plan W2a). The
    # claim in `research/RESULTS.md` §3.6.25 is about the *architecture*, not
    # the weight format, so the same model must be measured at BF16, Q8_0 and
    # Q4_0 before the claim can be separated from a weight-precision
    # confounder.
    "0.5b-q8_0": (
        ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf",
        TOK_05B,
        24,
    ),
    "0.5b-bf16": (
        ROOT / "models/Qwen2.5-0.5B-Instruct",
        TOK_05B,
        24,
    ),
    "1.5b": (
        ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf",
        TOK_05B,
        28,
    ),
    # **TinyLlama** (workshop plan W2b): the first **non-Qwen** model in the
    # corpus, and a **Llama-architecture** Q4_0 GGUF. It is what makes the
    # claim "the mechanism is not a Qwen artifact" testable. Its position
    # embedding is 2048, so its maximum context is 2048 - the context length
    # is a property of the checkpoint, not of the experiment.
    "tinyllama-1.1b": (
        ROOT
        / "models/TinyLlama-1.1B-Chat-v1.0-GGUF/tinyllama-1.1b-chat-v1.0.Q4_0.gguf",
        ROOT / "models/TinyLlama-1.1B-Chat-v1.0",
        22,
    ),
    "smollm2-360m": (
        ROOT / "models/SmolLM2-360M-Instruct",
        ROOT / "models/SmolLM2-360M-Instruct",
        32,
    ),
    # Qwen2.5-7B: 28 layers, GQA 7x, head_dim 128. The GGUF is two shards and
    # carries its own tokenizer, so no `--tokenizer-dir` is needed.
    "7b": (
        ROOT
        / "models/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf",
        None,
        28,
    ),
}

# Qwen2.5-0.5B has 24 decoder layers.
NUM_LAYERS = 24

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

# (label, base kv_dtype, schedule prefix) for the degraded precision.
# The **base** dtype is the baseline precision for every layer except the one
# being degraded; the schedule then overrides exactly that one layer.
DEGRADED = [
    ("int4", "int8", "single-int4"),
    ("int8k4v", "int8", "single-int8k4v"),
]

BASE_PRECISION = "int8"


def run_passage(text: str, dump: Path, kv_dtype: str, profile: str) -> dict:
    cmd = [
        str(EXE),
        "run",
        "--model",
        str(MODEL),
        # Some models (the 7B GGUF) carry an embedded tokenizer and take no
        # `--tokenizer-dir`. The flag and its value must be added together or
        # the flag consumes the next argument.
        *(["--tokenizer-dir", str(TOK)] if TOK is not None else []),
        "--prompt",
        text,
        "--no-special-tokens",
        "--max-context",
        "1024",
        "--kv-mode",
        "quantized",
        "--kv-dtype",
        kv_dtype,
        "--kv-profile",
        profile,
        "--attention",
        "tiled",
        "--prefill-chunk",
        "64",
        "--eval-ppl",
        "--eval-prefix-len",
        "128",
        "--dump-logits",
        str(dump),
        "--threads",
        "14",
        "--json",
    ]
    started = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    elapsed = time.time() - started
    if proc.returncode != 0:
        err = proc.stderr.strip().splitlines()
        return {"ok": False, "error": err[-1] if err else "unknown", "wall_s": round(elapsed, 2)}
    payload = json.loads(proc.stdout)
    return {
        "ok": True,
        "perplexity": payload.get("perplexity"),
        # The number of tokens the perplexity was actually averaged over. This
        # is recorded because a short passage with a long `--eval-prefix-len`
        # silently reduces the window to ONE token, which makes the perplexity
        # a single-sample estimate. The window size must be visible in the
        # artifact, not inferred.
        "eval_steps": payload.get("eval_steps"),
        "kv_bytes_per_logical_token": (payload.get("kv_stats") or {}).get("kv_bytes_per_logical_token"),
        "wall_s": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", default=None, help="comma-separated layer indices")
    parser.add_argument(
        "--model-size",
        default="0.5b",
        choices=list(MODELS),
        help="which model to sweep",
    )
    parser.add_argument("--degraded", default=None, help="comma-separated degraded labels")
    args = parser.parse_args()

    global MODEL, TOK, NUM_LAYERS, OUT_JSON, WORK_DIR
    MODEL, TOK, NUM_LAYERS = MODELS[args.model_size]
    # The slug must be identical in every runner that names an artifact for
    # this model, or a runner looks for a file another runner wrote under a
    # different name. The model slug contains a dot ("tinyllama-1.1b"), which
    # is replaced too.
    suffix = args.model_size.replace("-", "_").replace(".", "_")
    OUT_JSON = (
        ROOT
        / "benchmarks"
        / "baselines"
        / f"m4_layer_sensitivity_{suffix}_windows_x86_64.json"
    )
    WORK_DIR = ROOT / "benchmarks" / f".m4_layer_sens_{suffix}_work"

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    git_rev = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
    ).strip()
    git_status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True, capture_output=True
    ).stdout.strip()

    layers = (
        [int(x) for x in args.layers.split(",")]
        if args.layers
        else list(range(NUM_LAYERS))
    )
    degraded = (
        [d for d in DEGRADED if d[0] in set(args.degraded.split(","))]
        if args.degraded
        else list(DEGRADED)
    )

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
        "model": str(MODEL),
        "model_size": args.model_size,
        "num_layers": NUM_LAYERS,
        "base_precision": BASE_PRECISION,
        "rows": [],
    }

    # Reference: the F32 logits for each passage.
    ref_kl = {}
    for p_name, text in PASSAGES.items():
        ref_dump = WORK_DIR / f"{p_name}_ref.bin"
        res = run_passage(text, ref_dump, "f32", "uniform")
        if not res.get("ok"):
            print(f"  reference failed for {p_name}: {res.get('error')}")
            continue
        ref_kl[p_name] = read_f32_bin(ref_dump)
        print(f"  [{p_name}] f32 reference perplexity={res['perplexity']:.4f}", flush=True)

    # Baseline: every layer at the base precision (no degradation).
    for p_name, text in PASSAGES.items():
        if p_name not in ref_kl:
            continue
        dump = WORK_DIR / f"{p_name}_base.bin"
        res = run_passage(text, dump, BASE_PRECISION, "uniform")
        if not res.get("ok"):
            continue
        div = logit_metrics(ref_kl[p_name], read_f32_bin(dump))
        doc["rows"].append(
            {
                "passage": p_name,
                "degraded": "none",
                "layer": -1,
                "kl_ref_got": div["kl_ref_got"],
                "perplexity": res["perplexity"],
                "eval_steps": res.get("eval_steps"),
                "kv_bytes_per_logical_token": res.get("kv_bytes_per_logical_token"),
            }
        )
        print(f"    base({BASE_PRECISION}) kl={div['kl_ref_got']:.6f}", flush=True)

    for label, base_dtype, prefix in degraded:
        for layer in layers:
            profile = f"{prefix}@{layer}"
            for p_name, text in PASSAGES.items():
                if p_name not in ref_kl:
                    continue
                dump = WORK_DIR / f"{p_name}_{label}_{layer}.bin"
                res = run_passage(text, dump, base_dtype, profile)
                if not res.get("ok"):
                    print(f"  layer {layer} {label} {p_name}: FAILED {res.get('error')}")
                    continue
                div = logit_metrics(ref_kl[p_name], read_f32_bin(dump))
                doc["rows"].append(
                    {
                        "passage": p_name,
                        "degraded": label,
                        "layer": layer,
                        "kl_ref_got": div["kl_ref_got"],
                        "perplexity": res["perplexity"],
                        "eval_steps": res.get("eval_steps"),
                        "kv_bytes_per_logical_token": res.get("kv_bytes_per_logical_token"),
                    }
                )
            row_kls = [
                r["kl_ref_got"]
                for r in doc["rows"]
                if r["degraded"] == label and r["layer"] == layer
            ]
            mean_kl = sum(row_kls) / len(row_kls) if row_kls else float("nan")
            print(f"  layer {layer:2d} {label:8s} mean_kl={mean_kl:.6f}", flush=True)
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()