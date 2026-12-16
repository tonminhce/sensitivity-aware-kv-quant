#!/usr/bin/env python3
"""Is the free predictor STABLE across prompts, contexts and quantizers?

Why
---
The predictor (RESULTS.md 3.6.15-3.6.22) identifies the most KV-sensitive layer
from the Key cache dynamic range, read out of a single forward pass. Its value
depends on a precondition that has never been tested: **the statistic must not
depend on the prompt, the sequence length, or the quantizer used to measure
it.** If the sensitive layer moves with the input, a statistic measured on one
prompt says nothing about a different workload, and the contribution collapses
to "you have to measure per workload" - the very problem it was meant to solve.

The prompt corpus is deliberately heterogeneous - source code, a legal contract,
poetry, a group-theory proof, a shell session, a biology exposition, a JSON
configuration and a history essay - so that agreement across them is
meaningful rather than incidental.

Three axes:

1. **Prompt.** The per-layer statistic is measured on each of the eight prompts
   independently. Does the *ranking* and the *top-1 layer* agree?
2. **Sequence length.** `--max-context` only sizes the cache, so it does not
   change the sequence. To vary the effective context the prompt itself must
   grow, so the ladder concatenates the eight prompts in order and measures
   each rung, spanning roughly 230 to 2500 tokens of natural text.
3. **Quantizer.** The statistic is measured with `int8`, `int4` and `int8k4v`.
   The Key scale is `max_abs / qmax`, a monotone transform of `max_abs` within
   one quantizer, so the *ordering* should be identical across quantizers - but
   the claim is verified rather than assumed.

Outputs
-------
benchmarks/baselines/m4_predictor_robustness_<model>_windows_x86_64.json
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
PROMPT_DIR = ROOT / "benchmarks" / "prompts"

MODELS = {
    "0.5b": (
        ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf",
        ROOT / "models/Qwen2.5-0.5B-Instruct",
    ),
    "1.5b": (
        ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf",
        ROOT / "models/Qwen2.5-0.5B-Instruct",
    ),
    "smollm2-360m": (
        ROOT / "models/SmolLM2-360M-Instruct",
        ROOT / "models/SmolLM2-360M-Instruct",
    ),
    "7b": (
        ROOT
        / "models/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf",
        None,
    ),
}


def _tool_version(argv: list[str]) -> str:
    try:
        return subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (tool not found on PATH)"


def measure(model: Path, tok: Path | None, text: str, ctx: int, dtype: str) -> dict:
    """One `kv-stats` call -> the per-layer statistic for one configuration."""
    cmd = [str(MNEMOSYNE_EXE), "kv-stats", "--model", str(model)]
    if tok is not None:
        cmd += ["--tokenizer-dir", str(tok)]
    cmd += [
        "--prompt",
        text,
        "--max-context",
        str(ctx),
        "--kv-dtype",
        dtype,
        "--threads",
        "14",
        "--json",
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"kv-stats failed: {proc.stderr.strip()[-300:]}")
    doc = json.loads(proc.stdout)
    return {"layers": doc["layers"], "prompt_tokens": doc["prompt_tokens"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", default="0.5b", choices=list(MODELS))
    parser.add_argument("--contexts", default="512,2048,4096")
    args = parser.parse_args()

    model, tok = MODELS[args.model_size]
    contexts = [int(c) for c in args.contexts.split(",")]
    prompts = sorted(PROMPT_DIR.glob("*.txt"))
    if not prompts:
        raise SystemExit(f"no prompts found in {PROMPT_DIR}")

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
        "prompts": [p.name for p in prompts],
        "contexts": contexts,
        "runs": [],
    }

    def record(name: str, ctx: int, dtype: str, r: dict) -> None:
        doc["runs"].append(
            {
                "prompt": name,
                "context": ctx,
                "dtype": dtype,
                "prompt_tokens": r["prompt_tokens"],
                "layers": r["layers"],
            }
        )

    for prompt_path in prompts:
        text = prompt_path.read_text(encoding="utf-8")
        for ctx in contexts:
            r = measure(model, tok, text, ctx, "int8")
            record(prompt_path.name, ctx, "int8", r)
            top = max(r["layers"], key=lambda x: x["k_scale_mean"])
            print(
                f"  {prompt_path.stem:22s} ctx={ctx:5d} tokens={r['prompt_tokens']:5d} "
                f"top={top['layer']:3d} k_scale={top['k_scale_mean']:.6f}",
                flush=True,
            )

    # The **sequence-length ladder**: `--max-context` only sizes the cache, so
    # the prompt itself must grow to vary the effective context. The ladder
    # concatenates the eight prompts in order, giving natural text of
    # increasing length.
    running = ""
    for i, prompt_path in enumerate(prompts):
        running += prompt_path.read_text(encoding="utf-8") + "\n\n"
        r = measure(model, tok, running, 8192, "int8")
        record(f"ladder_{i + 1}", 8192, "int8", r)
        top = max(r["layers"], key=lambda x: x["k_scale_mean"])
        print(
            f"  [ladder {i + 1}/{len(prompts)}] tokens={r['prompt_tokens']:5d} "
            f"top={top['layer']:3d} k_scale={top['k_scale_mean']:.6f}",
            flush=True,
        )

    # The quantizer axis, on the first prompt only: the ordering claim is
    # per-prompt, and the quantizer axis is a separate question.
    first_text = prompts[0].read_text(encoding="utf-8")
    for dtype in ("int4", "int8k4v"):
        r = measure(model, tok, first_text, contexts[0], dtype)
        record(prompts[0].name, contexts[0], dtype, r)
        top = max(r["layers"], key=lambda x: x["k_scale_mean"])
        print(f"  [quantizer] {dtype:9s} top={top['layer']} k_scale={top['k_scale_mean']:.6f}")

    suffix = args.model_size.replace("-", "_")
    out = (
        ROOT
        / "benchmarks"
        / "baselines"
        / f"m4_predictor_robustness_{suffix}_windows_x86_64.json"
    )
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()