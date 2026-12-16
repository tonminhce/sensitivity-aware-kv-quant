#!/usr/bin/env python3
"""Is the measured layer-0 sensitivity *actionable* inside the best schedule
family? (H6 / RQ4 / A3, follow-up to the two-model confirmation)

The question
------------
The confirmation experiment showed that, at a fixed byte budget, it is much
better to spend the protected precision on layer 0 than on the last layer. But
all of those arms were built from Int8 + Int4, a family that the iso-byte grid
(`research/RESULTS.md` section 3.5) showed to be **dominated** by the
intra-layer asymmetry `int8k4v` (Int8 keys + Int4 values in every layer).

So the practical question is narrower and more useful:

**Starting from the best known schedule, does moving layer 0 up to a higher
precision buy anything?**

The arms (all on `Qwen2.5-0.5B-Q4_0`, 24 layers; one layer at Int8 costs 272
B/token and one at Int8KInt4V costs 208 B/token):

* `uniform_int8k4v` - the reference, 4992 B/token.
* `base_plus_L0_int8` - Int8 on layer 0, Int8KInt4V on the other 23:
  272 + 23 * 208 = **5056 B/token**, i.e. **+1.3%** over the reference.
* `base_plus_L0_int4` - the control: Int4 on layer 0, Int8KInt4V elsewhere,
  144 + 23 * 208 = **4928 B/token**, i.e. **-1.3%**. If the measurement is
  meaningful, this must be *worse* than the reference despite being cheaper.
* `base_plus_L0_L2_int8` - the measured second-most-sensitive layer,
  2 * 272 + 22 * 208 = **5120 B/token** (+2.6%).

If `base_plus_L0_int8` beats `uniform_int8k4v` at +1.3% bytes, the measured
sensitivity is actionable and the shipped schedule should change. If it does
not, the measurement is real but **not worth acting on**, which is itself the
more useful conclusion.

Outputs
-------
benchmarks/baselines/m4_layer_actionable_windows_x86_64.json
benchmarks/baselines/m4_layer_actionable_windows_x86_64_run.log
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
OUT_JSON = ROOT / "benchmarks" / "baselines" / "m4_layer_actionable_windows_x86_64.json"
WORK_DIR = ROOT / "benchmarks" / ".m4_layer_actionable_work"

MODEL = ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf"
TOK = ROOT / "models/Qwen2.5-0.5B-Instruct"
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
        str(MODEL),
        "--tokenizer-dir",
        str(TOK),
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", default="0.5b", choices=["0.5b", "1.5b"])
    args = parser.parse_args()

    global MODEL, NUM_LAYERS, OUT_JSON, WORK_DIR
    if args.model_size == "0.5b":
        MODEL = ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf"
        NUM_LAYERS = 24
    else:
        MODEL = ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf"
        NUM_LAYERS = 28
    OUT_JSON = (
        ROOT
        / "benchmarks"
        / "baselines"
        / f"m4_layer_actionable_{args.model_size}_windows_x86_64.json"
    )
    WORK_DIR = ROOT / "benchmarks" / f".m4_layer_actionable_{args.model_size}_work"

    WORK_DIR.mkdir(parents=True, exist_ok=True)

    def layer_list(overrides: dict[int, str]) -> str:
        return "layers-" + ",".join(
            overrides.get(i, "int8k4v") for i in range(NUM_LAYERS)
        )

    variants = [
        ("uniform_int8k4v", "int8k4v", "uniform"),
        ("base_plus_L0_int8", "int8k4v", layer_list({0: "int8"})),
        ("base_plus_L0_int4", "int8k4v", layer_list({0: "int4"})),
        ("base_plus_L0_L2_int8", "int8k4v", layer_list({0: "int8", 2: "int8"})),
        ("base_plus_Llast_int8", "int8k4v", layer_list({NUM_LAYERS - 1: "int8"})),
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
        "model": str(MODEL),
        "model_size": args.model_size,
        "num_layers": NUM_LAYERS,
        "rows": [],
    }

    ref = {}
    for p_name, text in PASSAGES.items():
        dump = WORK_DIR / f"{p_name}_ref.bin"
        res = run_passage(text, dump, "f32", "uniform")
        if not res.get("ok"):
            print(f"  reference failed for {p_name}")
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
                    "perplexity": res["perplexity"],
                    "kv_bytes_per_logical_token": res.get("kv_bytes_per_logical_token"),
                }
            )
        kls = [r["kl_ref_got"] for r in doc["rows"] if r["variant"] == label]
        ppls = [r["perplexity"] for r in doc["rows"] if r["variant"] == label]
        bts = {r["kv_bytes_per_logical_token"] for r in doc["rows"] if r["variant"] == label}
        mean_kl = sum(kls) / len(kls) if kls else float("nan")
        print(
            f"  {label:24s} mean_kl={mean_kl:.6f} "
            f"mean_ppl={sum(ppls)/len(ppls):.4f} kvB/tok={bts}",
            flush=True,
        )
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()