#!/usr/bin/env python3
"""Evaluate perplexity & quantization deltas across Mnemosyne models and precisions."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "target" / "release" / "mnemosyne.exe"
OUT_PATH = ROOT / "benchmarks" / "baselines" / "m2_quant_quality_windows_x86_64.json"

# Deterministic ~140-token held-out technical prompt evaluating syntax, numbers, and ML facts.
PASSAGE = (
    "Modern large language models store key and value tensors in a growing cache during "
    "autoregressive decoding so each new token avoids recomputing earlier projections. "
    "When context reaches 2048 tokens across 32 attention layers with head dimension 128, "
    "memory bandwidth becomes the primary bottleneck on commodity processors. Native low-"
    "precision block formats such as Q8_0 (34 bytes per 32 weights) and Q4_0 (18 bytes "
    "per 32 weights) cut weight traffic while accumulating inner products in 32-bit float."
)


def run_eval_ppl(model_path: Path, dtype: str | None = None, tokenizer_dir: Path | None = None) -> dict:
    cmd = [
        str(EXE),
        "run",
        "--model",
        str(model_path),
        "--prompt",
        PASSAGE,
        "--eval-ppl",
        "--max-context",
        "256",
        "--budget-mb",
        "6144",
        "--json",
    ]
    if dtype is not None:
        cmd.extend(["--dtype", dtype])
    if tokenizer_dir is not None:
        cmd.extend(["--tokenizer-dir", str(tokenizer_dir)])
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    if not EXE.exists():
        raise SystemExit(f"Release binary missing: {EXE}. Run cargo build --release -p mnemosyne-cli")

    candidates = [
        ("SmolLM2-135M-Instruct", ROOT / "models" / "SmolLM2-135M-Instruct", ["f32", "bf16", "q8_0", "q4_0"], None),
        ("SmolLM2-360M-Instruct", ROOT / "models" / "SmolLM2-360M-Instruct", ["bf16", "q8_0", "q4_0"], None),
        ("Qwen2.5-0.5B-Instruct", ROOT / "models" / "Qwen2.5-0.5B-Instruct", ["f32", "bf16", "q8_0", "q4_0"], None),
        ("Qwen2.5-0.5B-Instruct-GGUF-q8_0", ROOT / "models" / "Qwen2.5-0.5B-Instruct-GGUF" / "qwen2.5-0.5b-instruct-q8_0.gguf", [None], None),
        ("Qwen2.5-0.5B-Instruct-GGUF-q4_0", ROOT / "models" / "Qwen2.5-0.5B-Instruct-GGUF" / "qwen2.5-0.5b-instruct-q4_0.gguf", [None], None),
        ("Qwen2.5-1.5B-Instruct-GGUF-q8_0", ROOT / "models" / "Qwen2.5-1.5B-Instruct-GGUF" / "qwen2.5-1.5b-instruct-q8_0.gguf", [None], None),
        ("Qwen2.5-1.5B-Instruct-GGUF-q4_0", ROOT / "models" / "Qwen2.5-1.5B-Instruct-GGUF" / "qwen2.5-1.5b-instruct-q4_0.gguf", [None], None),
        ("Qwen2.5-3B-Instruct-GGUF-q4_0", ROOT / "models" / "Qwen2.5-3B-Instruct-GGUF" / "qwen2.5-3b-instruct-q4_0.gguf", [None], None),
        ("Qwen2.5-7B-Instruct-GGUF-q4_0", ROOT / "models" / "Qwen2.5-7B-Instruct-GGUF" / "qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf", [None], None),
    ]

    results = []
    for label, mpath, dtypes, tok_dir in candidates:
        if not mpath.exists():
            print(f"SKIP {label}: {mpath} not present")
            continue
        for dt in dtypes:
            res = run_eval_ppl(mpath, dt, tok_dir)
            res["label"] = label
            res["requested_dtype"] = dt or "native_gguf"
            results.append(res)
            print(
                f"{label:34s} {res['weights_dtype']:6s} "
                f"tokens={res['tokens']:3d} ppl={res['perplexity']:8.4f} "
                f"weights_mib={res['weights_bytes'] / (1024**2):8.2f}"
            )

    payload = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "system": platform.system(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "passage_chars": len(PASSAGE),
        "measurements": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
