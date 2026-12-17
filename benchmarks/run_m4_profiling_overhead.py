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

from host_load import HostLoadMonitor  # noqa: E402

MNEMOSYNE_EXE = ROOT / "target" / "release" / "mnemosyne.exe"
MODEL_05B = ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf"
TOK_05B = ROOT / "models/Qwen2.5-0.5B-Instruct"

CALIBRATION_TOKEN_COUNTS = [128, 256, 512]
REPETITIONS = 5

# The calibration prompt is long enough that the prefill dominates the
# measurement, so the calibration pass is a visible fraction of the run.
PROMPT = (
    "A quantized key-value cache stores a per-token scale and a per-channel scale "
    "for every layer of every attention head, and the choice of precision is what "
    "decides whether the model can hold a long context in memory. "
    "The per-token scale is computed by the quantizer anyway, so reading it costs "
    "nothing beyond the forward pass that produced it. "
    "The measurement of which layers are fragile must therefore use a statistic "
    "that the runtime already stores, rather than one that requires a backward "
    "pass or the attention probabilities. "
)


def parse_json_stream(text: str) -> list[dict]:
    """Every top-level JSON object in `text`, in order.

    With `--kv-profile auto` the CLI prints the CALIBRATION result and the
    RUN result as two separate JSON objects on stdout, so `json.loads` on the
    whole stream fails with "Extra data". The run payload is the LAST object;
    the calibration payload is the first. Both are needed: the run payload
    carries the timings and the calibration payload carries the schedule.
    """
    decoder = json.JSONDecoder()
    out: list[dict] = []
    index = 0
    length = len(text)
    while index < length:
        while index < length and text[index].isspace():
            index += 1
        if index >= length:
            break
        try:
            obj, end = decoder.raw_decode(text, index)
        except ValueError:
            break
        if isinstance(obj, dict):
            out.append(obj)
        index = end
    return out


def run_once(extra_args: list[str], monitor: HostLoadMonitor, label: str) -> dict:
    cmd = [
        str(MNEMOSYNE_EXE),
        "run",
        "--model",
        str(MODEL_05B),
        "--tokenizer-dir",
        str(TOK_05B),
        "--prompt",
        PROMPT,
        "--no-special-tokens",
        "--max-tokens",
        "16",
        "--temperature",
        "0.0",
        "--max-context",
        "2048",
        "--kv-mode",
        "quantized",
        "--kv-dtype",
        "int8",
        "--attention",
        "tiled",
        "--threads",
        "14",
        "--json",
    ]
    cmd += extra_args
    monitor.measure("pre:" + label)
    started = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    elapsed = time.time() - started
    load = monitor.measure("post:" + label)
    if proc.returncode != 0:
        raise RuntimeError("run failed: " + proc.stderr.strip()[-300:])
    objects = parse_json_stream(proc.stdout)
    if not objects:
        raise RuntimeError("the CLI printed no JSON: " + proc.stdout.strip()[-300:])
    # The run payload is the LAST object; the calibration payload, when the
    # runtime profiled the schedule, is the first.
    payload = objects[-1]
    calibration = objects[0] if len(objects) > 1 else {}
    return {
        "wall_clock_s": elapsed,
        "load_ms": payload.get("load_ms"),
        "ttft_ms": payload.get("ttft_ms"),
        "prefill_tok_per_sec": payload.get("prefill_tok_per_sec"),
        "decode_tok_per_sec": payload.get("decode_tok_per_sec"),
        "prompt_tokens": payload.get("prompt_tokens"),
        "generated_tokens": payload.get("generated_tokens"),
        "peak_tracked_bytes": payload.get("peak_tracked_bytes"),
        "kv_bytes_per_logical_token": (payload.get("kv_stats") or {}).get("kv_bytes_per_logical_token"),
        "host_busy_fraction": load.get("busy_fraction"),
        "host_window_s": load.get("window_s"),
        "auto_layer": payload.get("auto_layer") or calibration.get("auto_layer"),
        "n_json_objects": len(objects),
    }


def summarize(samples: list[dict]) -> dict:
    def stat(key: str) -> dict:
        vals = sorted(s[key] for s in samples if isinstance(s.get(key), (int, float)))
        if not vals:
            return {"n": 0}
        n = len(vals)
        median = vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
        return {
            "n": n,
            "median": median,
            "min": vals[0],
            "max": vals[-1],
            "mean": sum(vals) / n,
        }

    return {
        "repetitions": len(samples),
        "samples": samples,
        "wall_clock_s": stat("wall_clock_s"),
        "ttft_ms": stat("ttft_ms"),
        "prefill_tok_per_sec": stat("prefill_tok_per_sec"),
        "decode_tok_per_sec": stat("decode_tok_per_sec"),
        "peak_tracked_bytes": stat("peak_tracked_bytes"),
        "host_busy_fraction": stat("host_busy_fraction"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    parser.add_argument("--ctx-tokens", type=int, default=1024)
    args = parser.parse_args()

    if not MNEMOSYNE_EXE.exists():
        raise SystemExit("the release binary is missing: " + str(MNEMOSYNE_EXE))

    num_layers = 24
    # A static, hand-written mixed-precision schedule: layer 0 in Int8, the
    # rest in Int4. It is the control for the runtime-derived schedule.
    static_profile = "layers-" + ",".join("int8" if i == 0 else "int4" for i in range(num_layers))

    monitor = HostLoadMonitor()
    cells: list[dict] = []

    def cell(name: str, description: str, args_for_cell: list[str]) -> None:
        samples = []
        for rep in range(args.repetitions):
            samples.append(run_once(args_for_cell, monitor, name + "_r" + str(rep)))
            print(
                "  {0:28s} rep {1}/{2}  wall {3:.2f}s  prefill {4:.1f} tok/s".format(
                    name,
                    rep + 1,
                    args.repetitions,
                    samples[-1]["wall_clock_s"],
                    samples[-1]["prefill_tok_per_sec"] or 0.0,
                ),
                flush=True,
            )
        cells.append(
            {
                "cell": name,
                "description": description,
                "command_suffix": args_for_cell,
                **summarize(samples),
            }
        )

    # 1. The baseline: a static schedule, no profiling at all.
    cell(
        "static_layers",
        "A hand-written mixed-precision schedule (layer 0 in Int8, the rest in Int4). No profiling pass.",
        ["--kv-profile", static_profile],
    )

    # 2. The runtime-derived schedule, at three calibration lengths.
    for n in CALIBRATION_TOKEN_COUNTS:
        cell(
            "auto_calib_" + str(n),
            "The runtime-derived schedule, calibrated on " + str(n) + " tokens.",
            ["--kv-profile", "auto", "--auto-layer-calib-tokens", str(n)],
        )

    # 3. The cost of ONE layer-degradation evaluation, which is what an
    #    offline per-layer sensitivity sweep is made of.
    degraded_profile = "layers-" + ",".join("int8" if i == 5 else "int4" for i in range(num_layers))
    cell(
        "one_layer_degradation_eval",
        "One layer-degradation evaluation: the unit the offline per-layer sensitivity sweep is made of.",
        ["--kv-profile", degraded_profile],
    )

    doc = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {"os": platform.platform(), "arch": platform.machine(), "python": sys.version.split()[0]},
        "model": str(MODEL_05B),
        "num_layers": num_layers,
        "repetitions": args.repetitions,
        "calibration_token_counts": CALIBRATION_TOKEN_COUNTS,
        "ctx_tokens": args.ctx_tokens,
        "cells": cells,
        "host_load_summary": monitor.summary(),
    }

    out = ROOT / "benchmarks" / "baselines" / "m4_profiling_overhead_windows_x86_64.json"
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print("Saved " + str(out))

    # The headline comparison, printed for the record.
    by_name = {c["cell"]: c for c in cells}
    static = by_name.get("static_layers")
    print("")
    print("| cell | median wall clock (s) | median prefill (tok/s) | median decode (tok/s) | peak tracked bytes |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for c in cells:
        print(
            "| {0} | {1:.2f} | {2:.1f} | {3:.1f} | {4:.0f} |".format(
                c["cell"],
                c["wall_clock_s"]["median"],
                c["prefill_tok_per_sec"]["median"],
                c["decode_tok_per_sec"]["median"],
                c["peak_tracked_bytes"]["median"],
            )
        )
    print("")
    if static:
        for n in CALIBRATION_TOKEN_COUNTS:
            auto = by_name.get("auto_calib_" + str(n))
            if auto is None:
                continue
            overhead = auto["wall_clock_s"]["median"] - static["wall_clock_s"]["median"]
            print(
                "auto_calib_{0}: profiling overhead {1:+.2f}s over the static schedule "
                "({2:+.1f}% of the static wall clock)".format(
                    n, overhead, 100.0 * overhead / static["wall_clock_s"]["median"]
                )
            )


if __name__ == "__main__":
    main()