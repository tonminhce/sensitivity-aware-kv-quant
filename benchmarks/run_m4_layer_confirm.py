#!/usr/bin/env python3
"""Which layers actually matter? A direct, low-noise confirmation experiment.

The per-layer sweep
------------------
`benchmarks/run_m4_layer_sensitivity.py` degrades one layer at a time and
measures the divergence from F32. Its variance decomposition (in
`research/analyze_layer_sensitivity.py`) shows that the between-layer variance
is comparable to the within-layer (passage-to-passage) variance, so most of
the per-layer ordering is noise. **Layer 0 is the one clear signal**: its
degradation to Int4 produces a mean KL of 0.208 against a baseline of 0.0198,
more than ten times the next layer.

The confirmation
---------------
Rather than ranking 24 noisy numbers, this script asks a small number of
**large** questions, each with a large expected effect, so the answer is not
buried in noise:

* **Q1** - Is layer 0 special? Compare the uniform Int8 baseline against a
  schedule where **only layer 0** is Int4.
* **Q2** - Is layer L-1 special? The `Pyramid` schedule protects *both* ends.
  The same one-layer probe at layer L-1 tests the other half of that
  assumption.
* **Q3** - Does protecting layer 0 buy anything? A one-layer Int8-vs-Int4
  swap at layer 0, measured against the uniform Int8 baseline and against
  interior control layers.

Outputs
-------
benchmarks/baselines/m4_layer_confirm_windows_x86_64.json
benchmarks/baselines/m4_layer_confirm_windows_x86_64_run.log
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
OUT_JSON = ROOT / "benchmarks" / "baselines" / "m4_layer_confirm_windows_x86_64.json"
WORK_DIR = ROOT / "benchmarks" / ".m4_layer_confirm_work"

MODEL_05B = ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf"
MODEL = MODEL_05B
TOK_05B = ROOT / "models/Qwen2.5-0.5B-Instruct"
TOK_DIR = TOK_05B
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
        str(TOK_DIR),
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
        # The number of tokens the perplexity was averaged over. Recorded so the
        # evaluation window is visible in the artifact rather than inferred.
        "eval_steps": payload.get("eval_steps"),
        "kv_bytes_per_logical_token": (payload.get("kv_stats") or {}).get("kv_bytes_per_logical_token"),
        "wall_s": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-layers", default=None)
    parser.add_argument(
        "--model-size",
        default="0.5b",
        choices=["0.5b", "1.5b", "3b", "smollm2-360m"],
    )
    args = parser.parse_args()

    global MODEL, NUM_LAYERS, OUT_JSON, WORK_DIR, TOK_DIR
    if args.model_size == "0.5b":
        MODEL = ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf"
        NUM_LAYERS = 24
    elif args.model_size == "1.5b":
        MODEL = ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf"
        TOK_DIR = ROOT / "models/Qwen2.5-0.5B-Instruct"
        NUM_LAYERS = 28
    elif args.model_size == "3b":
        MODEL = ROOT / "models/Qwen2.5-3B-Instruct-GGUF/qwen2.5-3b-instruct-q4_0.gguf"
        TOK_DIR = ROOT / "models/Qwen2.5-0.5B-Instruct"
        NUM_LAYERS = 36
    else:
        # SmolLM2-360M-Instruct: a **third model family** (Llama architecture,
        # not Qwen), loaded from safetensors rather than GGUF. This is the model
        # that addresses the contradicting result reported for phi-1.5.
        MODEL = ROOT / "models/SmolLM2-360M-Instruct"
        TOK_DIR = MODEL
        NUM_LAYERS = 32
    OUT_JSON = (
        ROOT
        / "benchmarks"
        / "baselines"
        / f"m4_layer_confirm_{args.model_size}_windows_x86_64.json"
    )
    WORK_DIR = ROOT / "benchmarks" / f".m4_layer_confirm_{args.model_size}_work"

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    default_controls = {
        "0.5b": "11,12",
        "1.5b": "13,14",
        "3b": "17,18",
        "smollm2-360m": "15,16",
    }[args.model_size]
    control = (
        [int(x) for x in args.control_layers.split(",")]
        if args.control_layers
        else [int(x) for x in default_controls.split(",")]
    )
    variants = [
        ("uniform_int8", "int8", "uniform"),
        ("uniform_int4", "int4", "uniform"),
        ("uniform_int8k4v", "int8k4v", "uniform"),
    ]
    for l in [0, 1, 2, NUM_LAYERS - 1] + control:
        variants.append((f"only_L{l}_int4", "int8", f"single-int4@{l}"))
    # One layer promoted from Int8 to Int8KInt4V; the others stay Int8.
    for l in [0, 1, 2, NUM_LAYERS - 1] + control:
        variants.append((f"only_L{l}_int8k4v", "int8", f"single-int8k4v@{l}"))

    # The byte-matched protection test. A schedule that puts Int8 on a single
    # layer and Int4 on all the others costs the same number of bytes
    # *whatever layer is protected*, because the per-layer byte cost is a
    # property of the model shape and not of the layer index. Two arms at
    # exactly that budget differ only in *which* layer is protected, which is
    # the sharpest possible test of the Pyramid edge-protection assumption.
    # (The measured `kv_bytes_per_logical_token` confirms the match; it is
    # 3584 B/token on the 0.5B and 11520 B/token on SmolLM2-360M.)
    def layer_list(layers: list[int]) -> str:
        return "layers-" + ",".join("int8" if i in layers else "int4" for i in range(NUM_LAYERS))

    variants += [
        ("protect_L0", "int4", layer_list([0])),
        ("protect_Llast", "int4", layer_list([NUM_LAYERS - 1])),
        ("protect_L1", "int4", layer_list([1])),
        ("protect_Lmid", "int4", layer_list([NUM_LAYERS // 2])),
        ("protect_L0_Llast", "int4", layer_list([0, NUM_LAYERS - 1])),
        ("protect_L0_L2", "int4", layer_list([0, 2])),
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
        "control_layers": control,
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
                    "eval_steps": res.get("eval_steps"),
                    "kv_bytes_per_logical_token": res.get("kv_bytes_per_logical_token"),
                }
            )
        kls = [r["kl_ref_got"] for r in doc["rows"] if r["variant"] == label]
        ppls = [r["perplexity"] for r in doc["rows"] if r["variant"] == label]
        bts = {r["kv_bytes_per_logical_token"] for r in doc["rows"] if r["variant"] == label}
        mean_kl = sum(kls) / len(kls) if kls else float("nan")
        print(
            f"  {label:22s} mean_kl={mean_kl:.6f} "
            f"mean_ppl={sum(ppls)/len(ppls):.4f} kvB/tok={bts}",
            flush=True,
        )
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()