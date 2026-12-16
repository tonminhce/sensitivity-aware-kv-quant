#!/usr/bin/env python3
"""Does a *measured* per-layer sensitivity profile beat the fixed hand-designed
schedules at an equal byte budget? (H6 / RQ4 / E4 / A3)

The question
------------
The `Pyramid` schedule protects layers 0 and L-1 on the assumption that the
edges are the sensitive ones. The per-layer sensitivity sweep
(`benchmarks/run_m4_layer_sensitivity.py`) measures which layers actually
contribute to the error budget. This script asks whether *acting* on that
measurement is worth anything.

The design: a four-arm, exactly iso-byte comparison
-------------------------------------------------
On the 0.5B model (24 layers), one layer at Int8 costs 272 B/token and one
layer at Int4 costs 144 B/token, while the uniform `int8k4v` schedule costs
208 B/token per layer. A mixture of k Int8 layers and (L-k) Int4 layers
therefore matches the `int8k4v` budget exactly when

    k * 272 + (L - k) * 144 == L * 208   ->   k = L / 2 = 12

So all four arms below sit at exactly **4,992 B/token**:

* `uniform_int8k4v` - no layer heterogeneity; Int8 keys + Int4 values
  everywhere. The best configuration in the earlier iso-byte grid.
* `measured_top12` - Int8 on the 12 layers with the highest *measured*
  sensitivity, Int4 on the other 12.
* `measured_bottom12` - the **control**: Int8 on the 12 layers with the
  *lowest* measured sensitivity. If the profile carries information, this
  must be worse than `measured_top12` at the same byte budget.
* `interleaved_int8_int4` - Int8 on even layers, Int4 on odd. Layer
  heterogeneity without any measurement.

The control arm is what makes the result interpretable: without it, a better
score for `measured_top12` could just be noise.

Outputs
-------
benchmarks/baselines/m4_measured_schedule_windows_x86_64.json
benchmarks/baselines/m4_measured_schedule_windows_x86_64_run.log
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

from run_m3_long_context_eval import logit_metrics, read_f32_bin  # noqa: E402

EXE = ROOT / "target" / "release" / "mnemosyne.exe"
OUT_JSON = ROOT / "benchmarks" / "baselines" / "m4_measured_schedule_windows_x86_64.json"
WORK_DIR = ROOT / "benchmarks" / ".m4_measured_sched_work"

MODEL_05B = ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf"
TOK_05B = ROOT / "models/Qwen2.5-0.5B-Instruct"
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


def _tool_version(argv: list[str]) -> str:
    try:
        return subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (tool not found on PATH)"


def run_passage(text: str, dump: Path, kv_dtype: str, profile: str) -> dict:
    cmd = [
        str(EXE),
        "run",
        "--model",
        str(MODEL_05B),
        "--tokenizer-dir",
        str(TOK_05B),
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
        "kv_bytes_per_logical_token": (payload.get("kv_stats") or {}).get("kv_bytes_per_logical_token"),
        "wall_s": round(elapsed, 2),
    }


def sensitivity_profile(path: Path, degraded: str = "int4") -> list[float]:
    """Mean per-layer KL from the sweep, in layer order."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    agg: dict = {}
    for r in doc.get("rows", []):
        if r.get("degraded") != degraded or r.get("layer", -1) < 0:
            continue
        agg.setdefault(r["layer"], []).append(r["kl_ref_got"])
    return [sum(agg[i]) / len(agg[i]) for i in sorted(agg)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--degraded", default="int4", help="which sweep to rank by")
    parser.add_argument("--sweep", default=None)
    args = parser.parse_args()

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    sweep_path = (
        Path(args.sweep)
        if args.sweep
        else ROOT / "benchmarks" / "baselines" / "m4_layer_sensitivity_windows_x86_64.json"
    )
    profile = sensitivity_profile(sweep_path, args.degraded)
    if len(profile) < NUM_LAYERS:
        raise SystemExit(f"sweep has {len(profile)} layers, expected {NUM_LAYERS}")

    ranked = sorted(range(NUM_LAYERS), key=lambda l: profile[l], reverse=True)
    k = NUM_LAYERS // 2
    top_k = sorted(ranked[:k])
    bottom_k = sorted(ranked[-k:])

    def layer_list(layers: list[int]) -> str:
        return "layers-" + ",".join("int8" if i in layers else "int4" for i in range(NUM_LAYERS))

    variants = [
        ("uniform_int8k4v", "int8k4v", "uniform"),
        (f"measured_top{k}", "int4", layer_list(top_k)),
        (f"measured_bottom{k}", "int4", layer_list(bottom_k)),
        ("interleaved_int8_int4", "int4", "interleaved-int8-int4"),
    ]

    # The artifact path carries the ranking source, so two rankings never
    # overwrite one another.
    out_json = (
        ROOT
        / "benchmarks"
        / "baselines"
        / f"m4_measured_schedule_rank_{args.degraded}_windows_x86_64.json"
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
        "model": str(MODEL_05B),
        "num_layers": NUM_LAYERS,
        "ranking_source_degraded_precision": args.degraded,
        "sensitivity_source": str(sweep_path),
        "sensitivity_profile": profile,
        "top_k_layers": top_k,
        "bottom_k_layers": bottom_k,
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
                    "cosine_similarity": div["cosine_similarity"],
                    "rel_l2": div["rel_l2"],
                    "perplexity": res["perplexity"],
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
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()