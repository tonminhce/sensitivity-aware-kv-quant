#!/usr/bin/env python3
"""Does the Pyramid-vs-predicted perplexity ordering survive a LONGER window?

Why
---
Section 3.6.18 found a systematic disagreement between the two quality metrics:
at an identical byte budget, the Pyramid edge-protection schedule has
**lower perplexity** than the sensitivity-predicted schedule on all three
model families, while being 2.1-5.0x **worse** in logit divergence.

There is an obvious candidate explanation that would make the disagreement an
artifact rather than a finding: **the perplexity in these experiments is
measured over a 128-token evaluation prefix**, while the logit divergence is
measured over the whole passage. A short window is a noisy proxy, and the
passages are only ~100 tokens long.

This experiment removes that explanation. It evaluates the same arms over a
**long window** on **real long documents**, and asks whether the ordering
persists.

- If the ordering **persists**, the metric disagreement is real, the caveat on
  section 3.5 stands, and the project must either justify its metric or report
  both.
- If the ordering **flips**, the disagreement was a short-window artifact and
  the caveat is withdrawn.

The corpus is the project's own documentation, which is long, deterministic
and in two domains (technical prose and Rust source).

Outputs
-------
benchmarks/baselines/m4_longwindow_metric_<model>_windows_x86_64.json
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
sys.path.insert(0, str(ROOT / "benchmarks"))

import run_m4_layer_sensitivity as sens  # noqa: E402

EXE = ROOT / "target" / "release" / "mnemosyne.exe"
WORK_DIR = ROOT / "benchmarks" / ".m4_longwindow_work"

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
    # Qwen2.5-7B: 28 layers, GQA 7x, head_dim 128, two GGUF shards with an
    # embedded tokenizer (so no `--tokenizer-dir`).
    "7b": (
        ROOT
        / "models/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf",
        None,
        28,
    ),
}

# Real long documents, in two domains. The corpus is fixed by path, so the
# experiment is reproducible from the repository alone.
CORPUS = [
    ("docs_learning_tensor", ROOT / "docs/learning/02-scalar-tensor-operators.md"),
    ("docs_learning_kv", ROOT / "docs/learning/04-transformer-architecture-and-kv-cache.md"),
    ("repo_devlog", ROOT / "DEVLOG.md"),
]


def _tool_version(argv: list[str]) -> str:
    try:
        return subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (tool not found on PATH)"


def run_passage(text: str, dump: Path, kv_dtype: str, profile: str, ctx: int) -> dict:
    cmd = [
        str(EXE),
        "run",
        "--model",
        str(sens.MODEL),
        # Some models carry an embedded tokenizer and take no
        # `--tokenizer-dir`; the flag and its value must be added together.
        *(["--tokenizer-dir", str(sens.TOK)] if sens.TOK is not None else []),
        "--prompt",
        text,
        "--no-special-tokens",
        "--max-context",
        str(ctx),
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
        str(ctx),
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
        return {"ok": False, "error": proc.stderr.strip()[-300:], "elapsed_s": elapsed}
    try:
        doc = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"bad json: {exc}", "elapsed_s": elapsed}
    doc["ok"] = True
    doc["elapsed_s"] = elapsed
    return doc


def load_scales(model_key: str) -> dict:
    suffix = model_key.replace("-", "_")
    path = (
        ROOT / "benchmarks" / "baselines" / f"m4_kv_range_{suffix}_windows_x86_64.json"
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    by_layer: dict = {}
    for p in doc["passages"]:
        for row in p["layers"]:
            by_layer.setdefault(row["layer"], []).append(float(row["k_scale_mean"]))
    return {layer: sum(vals) / len(vals) for layer, vals in by_layer.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", default="0.5b", choices=list(MODELS))
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--chars", type=int, default=None, help="corpus characters per document")
    parser.add_argument("--k", type=int, default=None)
    args = parser.parse_args()

    model, tok_dir, num_layers = MODELS[args.model_size]
    sens.MODEL = model
    sens.TOK = tok_dir
    k = args.k if args.k is not None else max(1, num_layers // 2)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    scales = load_scales(args.model_size)
    ranked = sorted(scales, key=lambda layer: -scales[layer])
    top_k = sorted(ranked[:k])
    bottom_k = sorted(ranked[-k:])

    def layer_list(layers: list[int]) -> str:
        return "layers-" + ",".join("int8" if i in layers else "int4" for i in range(num_layers))

    def edge_list() -> str:
        half = k // 2
        protect = set(range(half)) | set(range(num_layers - (k - half), num_layers))
        return "layers-" + ",".join("int8" if i in protect else "int4" for i in range(num_layers))

    variants = [
        ("uniform_int8k4v", "int8k4v", "uniform"),
        (f"predicted_top{k}", "int4", layer_list(top_k)),
        (f"predicted_bottom{k}", "int4", layer_list(bottom_k)),
        (f"pyramid_edges{k}", "int4", edge_list()),
    ]

    # The evaluation loop advances one token at a time, so the corpus must be
    # truncated to a bounded number of tokens or the run takes tens of minutes.
    # ~3.6 characters per token is a conservative estimate for English prose
    # in these models; the resulting token count is recorded in the artifact.
    chars = args.chars if args.chars is not None else int(args.ctx * 3.6)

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
        "context_tokens": args.ctx,
        "corpus": [name for name, _ in CORPUS],
        "corpus_chars": chars,
        "rows": [],
    }

    for corpus_name, corpus_path in CORPUS:
        text = corpus_path.read_text(encoding="utf-8", errors="replace")[:chars]
        for label, kv_dtype, sched in variants:
            dump = WORK_DIR / f"{corpus_name}_{label}.bin"
            res = run_passage(text, dump, kv_dtype, sched, args.ctx)
            if not res.get("ok"):
                print(f"  {corpus_name} {label}: FAILED {res.get('error')}")
                continue
            doc["rows"].append(
                {
                    "corpus": corpus_name,
                    "variant": label,
                    "perplexity": res["perplexity"],
                    "eval_steps": res.get("eval_steps"),
                    # The byte count lives under `kv_stats` in the engine JSON.
                    "kv_bytes_per_logical_token": (res.get("kv_stats") or {}).get("kv_bytes_per_logical_token"),
                    "elapsed_s": res.get("elapsed_s"),
                }
            )
            print(
                f"  {corpus_name:22s} {label:22s} ppl={res['perplexity']:.4f} "
                f"steps={res.get('eval_steps')} B/tok={res.get('kv_bytes_per_logical_token')}",
                flush=True,
            )

    suffix = args.model_size.replace("-", "_")
    out = (
        ROOT / "benchmarks" / "baselines" / f"m4_longwindow_metric_{suffix}_windows_x86_64.json"
    )
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()