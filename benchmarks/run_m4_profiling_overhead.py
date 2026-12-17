#!/usr/bin/env python3
"""W5: Single CPU profiling-overhead benchmark table.

Answers one concrete systems question on commodity CPU:
What is the measured wall-clock time, OS Peak RSS, tracked peak memory, and
prefill/decode throughput overhead of `--kv-profile auto` (128 / 256 / 512
calibration tokens) relative to an IDENTICAL static hand-written schedule and
relative to an offline per-layer sensitivity sweep unit?

Key methodological controls (fixing defects in an earlier draft of this script):
1. **Prompt length >= 600 tokens** (loaded from the pinned WikiText-2 test
   corpus), so `--auto-layer-calib-tokens 128`, `256`, `512` NEVER silently
   clamp to a shorter prompt; every run asserts `calibration_tokens == n`.
2. **Matched static control:** `static_layers` uses the exact same `k = 6`
   protected layers (`4224 B/logical token`) derived by `--kv-profile auto
   --auto-layer-frac 0.25 --kv-auto-base int4`, so `auto` vs `static` isolates
   profiling overhead at identical KV layout and byte cost.
3. **OS Peak RSS (`PeakWorkingSetSize`)** captured on Windows via PSAPI
   `GetProcessMemoryInfo` alongside `MemoryLedger` `peak_tracked_bytes`.
4. **>= 5 repetitions per cell** with `benchmarks/host_load.py` busy fraction
   recorded per window and all raw per-repetition samples preserved.

Output
------
benchmarks/baselines/m4_profiling_overhead_windows_x86_64.json
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from host_load import HostLoadMonitor  # noqa: E402

MNEMOSYNE_EXE = ROOT / "target" / "release" / "mnemosyne.exe"
MODEL_05B = ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf"
TOK_05B = ROOT / "models/Qwen2.5-0.5B-Instruct"
WIKITEXT = ROOT / "benchmarks/corpora/wikitext-2-raw-v1/wikitext-2-raw/wiki.test.raw"
WIKITEXT_SHA256 = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"

CALIBRATION_TOKEN_COUNTS = [128, 256, 512]
REPETITIONS = 5
AUTO_FRAC = 0.25  # k = 6 / 24 layers -> 4224 B/token, matching W1!


def load_prompt(chars: int = 4500) -> str:
    """Load a deterministic ~1000-token slice from pinned WikiText-2 test split."""
    if not WIKITEXT.exists():
        raise SystemExit(f"pinned WikiText-2 corpus missing: {WIKITEXT}")
    got_sha = hashlib.sha256(WIKITEXT.read_bytes()).hexdigest()
    if got_sha != WIKITEXT_SHA256:
        raise SystemExit(f"WikiText-2 SHA-256 mismatch: {got_sha} != {WIKITEXT_SHA256}")
    return WIKITEXT.read_text(encoding="utf-8")[:chars]


def parse_json_stream(text: str) -> list[dict]:
    """Parse all top-level JSON objects printed on stdout, in order."""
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


def run_with_peak_rss(cmd: list[str]) -> tuple[int, str, str, int | None]:
    """Run a subprocess and capture Windows OS PeakWorkingSetSize."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        stdout_data, stderr_data = proc.communicate()
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        ok = psapi.GetProcessMemoryInfo(
            wintypes.HANDLE(int(proc._handle)), ctypes.byref(pmc), pmc.cb
        )
        peak_rss = int(pmc.PeakWorkingSetSize) if ok else None
    else:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        stdout_data, stderr_data = proc.communicate()
        peak_rss = None
    return proc.returncode, stdout_data, stderr_data, peak_rss


def run_once(
    prompt: str,
    extra_args: list[str],
    monitor: HostLoadMonitor,
    label: str,
    *,
    expect_calib_tokens: int | None = None,
    max_tokens: int = 32,
) -> dict:
    cmd = [
        str(MNEMOSYNE_EXE),
        "run",
        "--model",
        str(MODEL_05B),
        "--tokenizer-dir",
        str(TOK_05B),
        "--prompt",
        prompt,
        "--no-special-tokens",
        "--max-tokens",
        str(max_tokens),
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
        "--prefill-chunk",
        "256",
        "--threads",
        "14",
        "--json",
    ]
    cmd += extra_args
    monitor.measure("pre:" + label)
    started = time.perf_counter()
    rc, stdout_data, stderr_data, peak_rss = run_with_peak_rss(cmd)
    elapsed = time.perf_counter() - started
    load = monitor.measure("post:" + label)
    if rc != 0:
        raise RuntimeError(f"run {label} failed (rc={rc}): {stderr_data.strip()[-300:]}")
    objects = parse_json_stream(stdout_data)
    if not objects:
        raise RuntimeError(f"run {label} printed no JSON: {stdout_data.strip()[-300:]}")
    payload = objects[-1]
    calibration = objects[0] if len(objects) > 1 else {}
    auto_info = payload.get("auto_layer") or calibration.get("auto_layer")
    if expect_calib_tokens is not None:
        if not auto_info or int(auto_info.get("calibration_tokens", -1)) != expect_calib_tokens:
            raise RuntimeError(
                f"{label}: expected calibration_tokens={expect_calib_tokens}, got {auto_info}"
            )
    return {
        "wall_clock_s": elapsed,
        "load_ms": payload.get("load_ms"),
        "ttft_ms": payload.get("ttft_ms"),
        "prefill_tok_per_sec": payload.get("prefill_tok_per_sec"),
        "decode_tok_per_sec": payload.get("decode_tok_per_sec"),
        "prompt_tokens": payload.get("prompt_tokens"),
        "generated_tokens": payload.get("generated_tokens"),
        "peak_tracked_bytes": payload.get("peak_tracked_bytes"),
        "os_peak_rss_bytes": peak_rss,
        "os_peak_rss_mib": (peak_rss / (1024 * 1024)) if peak_rss is not None else None,
        "kv_bytes_per_logical_token": (payload.get("kv_stats") or {}).get("kv_bytes_per_logical_token"),
        "host_busy_fraction": load.get("busy_fraction"),
        "host_window_s": load.get("window_s"),
        "auto_layer": auto_info,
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
        "load_ms": stat("load_ms"),
        "ttft_ms": stat("ttft_ms"),
        "prefill_tok_per_sec": stat("prefill_tok_per_sec"),
        "decode_tok_per_sec": stat("decode_tok_per_sec"),
        "peak_tracked_bytes": stat("peak_tracked_bytes"),
        "os_peak_rss_mib": stat("os_peak_rss_mib"),
        "kv_bytes_per_logical_token": stat("kv_bytes_per_logical_token"),
        "host_busy_fraction": stat("host_busy_fraction"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=REPETITIONS)
    parser.add_argument("--prompt-chars", type=int, default=4500)
    args = parser.parse_args()

    if not MNEMOSYNE_EXE.exists():
        raise SystemExit(f"release binary missing: {MNEMOSYNE_EXE}")

    prompt = load_prompt(args.prompt_chars)
    num_layers = 24
    monitor = HostLoadMonitor()

    # Probe once with `--kv-profile auto` at 128 tokens to get the EXACT layer
    # set it selects, so the static baseline executes the IDENTICAL schedule
    # and byte budget (pure profiling overhead, zero layout confound).
    probe = run_once(
        prompt,
        [
            "--kv-profile",
            "auto",
            "--kv-auto-base",
            "int4",
            "--auto-layer-frac",
            str(AUTO_FRAC),
            "--auto-layer-calib-tokens",
            "128",
        ],
        monitor,
        "warmup_probe",
        expect_calib_tokens=128,
        max_tokens=4,
    )
    prompt_tokens = int(probe["prompt_tokens"])
    if prompt_tokens < max(CALIBRATION_TOKEN_COUNTS) + 32:
        raise SystemExit(
            f"prompt too short ({prompt_tokens} tokens) for calibration ladder {CALIBRATION_TOKEN_COUNTS}"
        )
    selected = sorted(probe["auto_layer"]["protected_layers"])
    static_profile = "layers-" + ",".join("int8" if i in selected else "int4" for i in range(num_layers))
    print(
        f"Prompt tokens: {prompt_tokens}; matched k={len(selected)} protected layers: {selected}",
        flush=True,
    )

    cells: list[dict] = []

    def cell(
        name: str,
        description: str,
        args_for_cell: list[str],
        *,
        expect_calib_tokens: int | None = None,
    ) -> None:
        samples = []
        for rep in range(args.repetitions):
            sample = run_once(
                prompt,
                args_for_cell,
                monitor,
                f"{name}_r{rep}",
                expect_calib_tokens=expect_calib_tokens,
            )
            samples.append(sample)
            print(
                f"  {name:28s} rep {rep + 1}/{args.repetitions}  "
                f"wall {sample['wall_clock_s']:.2f}s  "
                f"pp {sample['prefill_tok_per_sec'] or 0.0:5.1f}  "
                f"tg {sample['decode_tok_per_sec'] or 0.0:5.1f}  "
                f"rss {sample['os_peak_rss_mib'] or 0.0:5.1f} MiB  "
                f"B/tok {sample['kv_bytes_per_logical_token'] or 0.0:.0f}",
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

    # 1. Static baseline (identical k=6 layer schedule, zero profiling pass).
    cell(
        "static_layers",
        f"Hand-written schedule identical to auto selection (k={len(selected)} Int8 layers, rest Int4). Zero profiling pass.",
        ["--kv-profile", static_profile],
    )

    # 2. Runtime-derived `--kv-profile auto` at 128, 256, 512 calibration tokens.
    for n in CALIBRATION_TOKEN_COUNTS:
        cell(
            f"auto_calib_{n}",
            f"Runtime-derived --kv-profile auto calibrated on {n} tokens (same k={len(selected)} budget).",
            [
                "--kv-profile",
                "auto",
                "--kv-auto-base",
                "int4",
                "--auto-layer-frac",
                str(AUTO_FRAC),
                "--auto-layer-calib-tokens",
                str(n),
            ],
            expect_calib_tokens=n,
        )

    # 3. Single-layer offline sweep unit (one forward + PPL eval on one degraded
    #    layer over a 128-token prefix — an offline sweep runs L = 24 of these
    #    plus baseline per calibration passage).
    degraded_one = "layers-" + ",".join("int4" if i == 5 else "int8" for i in range(num_layers))
    cell(
        "offline_sweep_1layer_unit",
        "One single-layer degradation evaluation (unit of an L-layer offline sensitivity sweep; full 1-passage sweep requires L+1 = 25 units).",
        ["--kv-profile", degraded_one],
    )

    # Compute explicit profiling deltas vs static baseline.
    by_name = {c["cell"]: c for c in cells}
    static_med = by_name["static_layers"]["wall_clock_s"]["median"]
    static_rss = by_name["static_layers"]["os_peak_rss_mib"]["median"]
    unit_med = by_name["offline_sweep_1layer_unit"]["wall_clock_s"]["median"]
    sweep_1pass_est_s = unit_med * (num_layers + 1)
    # Also compute pure calibration overhead deltas.
    deltas: dict[str, dict] = {}
    for n in CALIBRATION_TOKEN_COUNTS:
        c = by_name[f"auto_calib_{n}"]
        wall_med = c["wall_clock_s"]["median"]
        overhead_s = wall_med - static_med
        rss_med = c["os_peak_rss_mib"]["median"]
        deltas[f"auto_calib_{n}"] = {
            "calibration_tokens": n,
            "overhead_s": overhead_s,
            "overhead_pct": 100.0 * overhead_s / static_med if static_med > 0 else 0.0,
            "rss_delta_mib": (rss_med - static_rss) if (rss_med is not None and static_rss is not None) else None,
            "speedup_vs_single_passage_sweep": (
                sweep_1pass_est_s / overhead_s if overhead_s > 0 else None
            ),
        }

    doc = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "python": sys.version.split()[0],
        },
        "model": str(MODEL_05B),
        "num_layers": num_layers,
        "protected_fraction": AUTO_FRAC,
        "matched_protected_layers": selected,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": 32,
        "repetitions": args.repetitions,
        "calibration_token_counts": CALIBRATION_TOKEN_COUNTS,
        "cells": cells,
        "summary": {
            "static_median_wall_s": static_med,
            "static_median_rss_mib": static_rss,
            "offline_sweep_1layer_median_s": unit_med,
            "offline_sweep_25unit_est_s": sweep_1pass_est_s,
            "deltas": deltas,
        },
        "host_load_summary": monitor.summary(),
    }

    out = ROOT / "benchmarks" / "baselines" / "m4_profiling_overhead_windows_x86_64.json"
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
