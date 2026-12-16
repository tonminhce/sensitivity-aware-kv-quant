#!/usr/bin/env python3
"""Does a schedule built from the FREE predictor actually beat the alternatives?

Why
---
Section 3.6.15-3.6.17 showed that the per-layer Key dynamic range predicts
which layer is most sensitive to KV quantization, from a single forward pass
with no labels. Section 3.6.7-3.6.8 had already concluded that the
sensitivity-aware alternative was *"real but not yet actionable"* because
identifying the sensitive layer required a per-model evaluation sweep that
costs more than the schedule saves.

This experiment closes that loop. The schedule is built **only** from the
free statistic (the measured per-layer K scale), and is then compared at an
**identical byte budget** against:

* `uniform_int8k4v` - the intra-layer key/value asymmetry, the winner of the
  iso-byte grid (section 3.5),
* `pyramid` - the fixed first+last edge-protection schedule,
* `uniform_int4` - the no-schedule baseline,
* `predicted_topk` / `predicted_bottomk` - the predicted and *inverted*
  rankings, the latter being the control arm.

The control arm is the whole point: if the predicted ranking carries real
information, the inverted ranking must be worse. If both are the same, the
predictor is noise and the negative conclusion from section 3.6.5 applies.

Outputs
-------
benchmarks/baselines/m4_predicted_schedule_<model>_windows_x86_64.json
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

import run_m4_layer_sensitivity as sens  # noqa: E402
from run_m4_layer_sensitivity import PASSAGES, run_passage  # noqa: E402
from run_m3_long_context_eval import logit_metrics, read_f32_bin  # noqa: E402

EXE = ROOT / "target" / "release" / "mnemosyne.exe"
WORK_DIR = ROOT / "benchmarks" / ".m4_predicted_schedule_work"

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


def _tool_version(argv: list[str]) -> str:
    try:
        return subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (tool not found on PATH)"


def load_scales(model_key: str) -> dict:
    """The per-layer K dynamic range, from the free one-forward-pass statistic."""
    suffix = model_key.replace("-", "_")
    path = (
        ROOT / "benchmarks" / "baselines" / f"m4_kv_range_{suffix}_windows_x86_64.json"
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    by_layer: dict = {}
    for p in doc["passages"]:
        for row in p["layers"]:
            by_layer.setdefault(row["layer"], []).append(float(row["k_scale_mean"]))
    return {
        layer: sum(vals) / len(vals) for layer, vals in by_layer.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", default="0.5b", choices=list(MODELS))
    parser.add_argument("--k", type=int, default=None, help="layers to protect")
    args = parser.parse_args()

    model, tok_dir, num_layers = MODELS[args.model_size]
    # `run_passage` is imported from the sweep script and reads the model and
    # tokenizer from that module's globals, so they are set here.
    sens.MODEL = model
    sens.TOK = tok_dir
    k = args.k if args.k is not None else max(1, num_layers // 2)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    scales = load_scales(args.model_size)
    # Rank by the free statistic, descending. `predicted_topk` protects the
    # layers the statistic says are most fragile; `predicted_bottomk` protects
    # the least fragile - the control.
    ranked = sorted(scales, key=lambda layer: -scales[layer])
    top_k = sorted(ranked[:k])
    bottom_k = sorted(ranked[-k:])

    def layer_list(layers: list[int]) -> str:
        return "layers-" + ",".join("int8" if i in layers else "int4" for i in range(num_layers))

    def edge_list() -> str:
        """The Pyramid heuristic, **byte-matched** to the predicted arms.

        Mnemosyne's `Pyramid` schedule protects the first and the last layer.
        At a budget that protects `k` layers, the faithful byte-matched
        instantiation of the same heuristic protects the first `k/2` and the
        last `k/2` layers - the same number of layers, therefore exactly the
        same number of bytes, arranged the way the heuristic prescribes.
        """
        half = k // 2
        protect = set(range(half)) | set(range(num_layers - (k - half), num_layers))
        return "layers-" + ",".join("int8" if i in protect else "int4" for i in range(num_layers))

    variants = [
        ("uniform_int8k4v", "int8k4v", "uniform"),
        ("uniform_int8", "int8", "uniform"),
        ("uniform_int4", "int4", "uniform"),
        (f"predicted_top{k}", "int4", layer_list(top_k)),
        (f"predicted_bottom{k}", "int4", layer_list(bottom_k)),
        (f"pyramid_edges{k}", "int4", edge_list()),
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
        "predicted_top_layers": top_k,
        "predicted_bottom_layers": bottom_k,
        "rows": [],
    }

    ref = {}
    for p_name, text in PASSAGES.items():
        dump = WORK_DIR / f"{p_name}_ref.bin"
        res = run_passage(text, dump, "f32", "uniform")
        if not res.get("ok"):
            print(f"  reference failed for {p_name}: {res.get('error')}")
            continue
        ref[p_name] = read_f32_bin(dump)

    for label, kv_dtype, sched in variants:
        for p_name, text in PASSAGES.items():
            if p_name not in ref:
                continue
            dump = WORK_DIR / f"{p_name}_{label}.bin"
            res = run_passage(text, dump, kv_dtype, sched)
            if not res.get("ok"):
                print(f"  {label} {p_name}: FAILED {res.get('error')}")
                continue
            div = logit_metrics(ref[p_name], read_f32_bin(dump))
            doc["rows"].append(
                {
                    "variant": label,
                    "passage": p_name,
                    "kl_ref_got": div["kl_ref_got"],
                    "perplexity": res["perplexity"],
                    "eval_steps": res.get("eval_steps"),
                    "kv_bytes_per_logical_token": res.get("kv_bytes_per_logical_token"),
                }
            )
        kls = [r["kl_ref_got"] for r in doc["rows"] if r["variant"] == label]
        ppls = [r["perplexity"] for r in doc["rows"] if r["variant"] == label]
        bts = {r["kv_bytes_per_logical_token"] for r in doc["rows"] if r["variant"] == label}
        print(
            f"  {label:22s} mean_kl={sum(kls)/len(kls):.6f} "
            f"mean_ppl={sum(ppls)/len(ppls):.4f} kvB/tok={bts}",
            flush=True,
        )

    suffix = args.model_size.replace("-", "_")
    out = (
        ROOT / "benchmarks" / "baselines" / f"m4_predicted_schedule_{suffix}_windows_x86_64.json"
    )
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()