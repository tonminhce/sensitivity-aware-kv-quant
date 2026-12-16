#!/usr/bin/env python3
"""Minimum-viable-budget probe for the adaptive-vs-static question (RQ3 / H8).

Why this probe exists
---------------------
The static-oracle grid answers "does *some* static configuration survive this
budget?". That is not the question RQ3 actually asks, and it is also not
answerable from a pass/fail grid: when every static configuration fails, the
grid cannot say whether the adaptive controller won because of its *policy* or
because of some difference in how the two code paths allocate.

What this probe measures
------------------------
For each scenario, each static KV configuration, and the adaptive controller,
the **smallest memory ceiling at which the run survives**, found by scanning a
geometric ladder of budgets around the target budget.

* A configuration that survives at the target budget is then probed at
  successively *smaller* budgets to find its floor.
* A configuration that fails at the target budget is probed at successively
  *larger* budgets to find its floor.

The comparison that answers RQ3 is then:

    adaptive_floor  vs  min over static configurations of static_floor

* If the adaptive floor is **lower** than every static floor, the closed-loop
  controller buys survival that no static plan can buy at the same budget.
* If the floors are **equal**, the adaptive controller is not buying survival;
  it is only reordering decisions it could have made in advance.
* If the adaptive floor is **higher**, the adaptive controller is a net negative
  on survival and the honest conclusion is a null result.

This is a *decision* comparison, not a throughput comparison. Throughput is
recorded but never used to decide the winner, because the throughput ordering
is not resolvable at the available sample size (research/RESULTS.md Section
4.1-4.3).

Outputs
-------
benchmarks/baselines/m4_budget_probe_windows_x86_64.json
benchmarks/baselines/m4_budget_probe_windows_x86_64_run.log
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


BENCH = ROOT / "target" / "release" / "mnemosyne-bench.exe"
OUT_JSON = ROOT / "benchmarks" / "baselines" / "m4_budget_probe_windows_x86_64.json"

MODEL_05B = ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf"
MODEL_15B = ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf"
# The 7B GGUF is distributed as two shards; the loader reads shard 1 and
# resolves shard 2 from the same directory.
MODEL_7B = ROOT / "models/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf"

# Static configurations: no adaptive control.
STATIC_CONFIGS = [
    {"label": "f32", "kv_mode": "contiguous", "kv_dtype": "f32", "kv_profile": "uniform"},
    {"label": "f16", "kv_mode": "quantized", "kv_dtype": "f16", "kv_profile": "uniform"},
    {"label": "int8", "kv_mode": "quantized", "kv_dtype": "int8", "kv_profile": "uniform"},
    {"label": "int8k4v", "kv_mode": "quantized", "kv_dtype": "int8k4v", "kv_profile": "uniform"},
    {
        "label": "pyramid_int8_4v",
        "kv_mode": "quantized",
        "kv_dtype": "int8k4v",
        "kv_profile": "pyramid-int8-4v",
    },
    {"label": "int4", "kv_mode": "quantized", "kv_dtype": "int4", "kv_profile": "uniform"},
    {"label": "kivi2", "kv_mode": "quantized", "kv_dtype": "kivi2", "kv_profile": "uniform"},
]

# The adaptive mode under test: exactly the Exp 3 `adaptive_lossy` row, which is
# the configuration that decides the survival outcomes in the Exp 3 grid.
# `pressure_metric` must match, or the comparison is against a different
# controller than the one the grid measured.
ADAPTIVE = {
    "label": "adaptive_lossy",
    "kv_mode": "quantized",
    "kv_dtype": "int8k4v",
    "kv_profile": "pyramid-int8-4v",
    "adaptive": True,
    "allow_lossy": True,
    "ladder_ordering": "compression",
    "pressure_metric": "total",
}

# Budget ladder as multipliers of the target budget. Upward probes are tried
# first for a configuration that failed at the target, and downward probes are
# tried first for one that survived.
LADDER_UP = [1.0, 1.15, 1.35, 1.6, 2.0]
LADDER_DOWN = [1.0, 0.85, 0.7, 0.55, 0.4]

SCENARIOS = [
    # name, model path, ctx, budget_mb, n_gen
    ("0.5B_ctx4096_432mb", MODEL_05B, 4096, 432, 16),
    ("1.5B_ctx4096_1056mb", MODEL_15B, 4096, 1056, 16),
    ("7B_ctx1024_4288mb", MODEL_7B, 1024, 4288, 8),
]

# Prefill chunk sizes to try for a static configuration; the largest chunk at
# which it survives is the static plan it would use.
PREFILL_CHUNKS = [256, 128, 64, 32]


def run_once(model: Path, ctx: int, budget_mb: int, n_gen: int, cfg: dict, chunk: int) -> dict:
    cmd = [
        str(BENCH),
        "-m",
        str(model),
        "-p",
        str(ctx),
        "-n",
        str(n_gen),
        "-t",
        "14",
        "-r",
        "1",
        "--warmup",
        "0",
        "--attention",
        "tiled",
        "--kv-mode",
        cfg["kv_mode"],
        "--kv-dtype",
        cfg["kv_dtype"],
        "--kv-profile",
        cfg["kv_profile"],
        "--prefill-chunk",
        str(chunk),
        "--max-context",
        str(ctx + n_gen + 32),
        "--budget-mb",
        str(budget_mb),
        "-o",
        "json",
    ]
    if cfg.get("adaptive"):
        cmd.append("--adaptive")
    if cfg.get("allow_lossy"):
        cmd.append("--allow-lossy-kv")
    cmd.extend(["--pressure-metric", cfg.get("pressure_metric", "total")])
    cmd.extend(["--ladder-ordering", cfg.get("ladder_ordering", "compression")])

    started = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    elapsed = time.time() - started
    row: dict = {
        "label": cfg["label"],
        "budget_mb": budget_mb,
        "prefill_chunk": chunk,
        "exit_code": proc.returncode,
        "wall_s": round(elapsed, 2),
    }
    if proc.returncode != 0:
        err = proc.stderr.strip().splitlines()
        row["succeeded"] = False
        row["error"] = err[-1] if err else "unknown error"
        return row
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        row["succeeded"] = False
        row["error"] = "unparseable bench output"
        return row
    rows = payload.get("benchmarks") or []
    if not rows:
        row["succeeded"] = False
        row["error"] = "bench produced no measurement rows"
        return row
    payload = rows[0]
    row["succeeded"] = True
    row["peak_tracked_bytes"] = payload.get("peak_tracked_bytes")
    row["kv_cache_bytes"] = payload.get("kv_cache_bytes")
    row["weights_bytes"] = payload.get("weights_bytes")
    row["kv_bytes_per_logical_token"] = payload.get("kv_bytes_per_logical_token")
    row["pp_tok_s_median"] = payload.get("pp_tok_s_median")
    row["tg_tok_s_median"] = payload.get("tg_tok_s_median")
    row["final_kv"] = payload.get("kv_dtype")
    return row


def probe(model: Path, ctx: int, n_gen: int, cfg: dict, target_budget: int) -> dict:
    """Find the smallest budget at which `cfg` survives, within the ladder."""
    target_runs = []
    survived_at_target = None
    for chunk in PREFILL_CHUNKS:
        row = run_once(model, ctx, target_budget, n_gen, cfg, chunk)
        row["scenario_budget_mb"] = target_budget
        target_runs.append(row)
        if row["succeeded"]:
            survived_at_target = row
            break

    ladder = LADDER_DOWN if survived_at_target is not None else LADDER_UP
    best = survived_at_target
    probes = []
    for mult in ladder[1:]:
        budget = max(64, int(round(target_budget * mult)))
        # A configuration that survived at the target is probed with a smaller
        # chunk sweep first, because a smaller chunk frees activation memory.
        chunks = PREFILL_CHUNKS if survived_at_target is None else list(reversed(PREFILL_CHUNKS))
        hit = None
        for chunk in chunks:
            row = run_once(model, ctx, budget, n_gen, cfg, chunk)
            row["scenario_budget_mb"] = target_budget
            probes.append(row)
            if row["succeeded"]:
                hit = row
                break
        if hit is not None:
            best = hit
            break

    return {
        "label": cfg["label"],
        "adaptive": bool(cfg.get("adaptive")),
        "target_budget_mb": target_budget,
        "survived_at_target": survived_at_target is not None,
        "floor_budget_mb": best["budget_mb"] if best is not None else None,
        "floor_prefill_chunk": best["prefill_chunk"] if best is not None else None,
        "floor_peak_tracked_bytes": best.get("peak_tracked_bytes") if best else None,
        "floor_kv_bytes_per_token": best.get("kv_bytes_per_logical_token") if best else None,
        "target_runs": target_runs,
        "probes": probes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="comma-separated scenario names")
    parser.add_argument(
        "--adaptive-only",
        action="store_true",
        help="probe only the adaptive configuration (for re-running it alone)",
    )
    parser.add_argument(
        "--static-only",
        action="store_true",
        help="probe only the static configurations (for re-running them alone)",
    )
    args = parser.parse_args()

    git_rev = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
    ).strip()
    git_status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True, capture_output=True
    ).stdout.strip()

    selected = set(args.only.split(",")) if args.only else None
    # Merge into an existing artifact rather than overwriting it, so a partial
    # re-run (for example `--adaptive-only` to correct one configuration) does
    # not destroy the other measurements.
    existing: dict = {}
    if OUT_JSON.exists():
        try:
            existing = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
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
        "ladder_up": LADDER_UP,
        "ladder_down": LADDER_DOWN,
        "prefill_chunks": PREFILL_CHUNKS,
        "probes": [],
        "verdicts": [],
    }
    # Carry over any previously recorded probes for configurations that this
    # invocation is not re-measuring.
    if args.adaptive_only:
        doc["probes"] = [p for p in existing.get("probes", []) if not p.get("adaptive")]
    elif args.static_only:
        doc["probes"] = [p for p in existing.get("probes", []) if p.get("adaptive")]
    else:
        doc["probes"] = list(existing.get("probes", []))
    for key in ("timestamp_utc_first_run", "ladder_up", "ladder_down", "prefill_chunks"):
        if key in existing:
            doc.setdefault(key, existing[key])

    for name, model, ctx, budget_mb, n_gen in SCENARIOS:
        if selected and name not in selected:
            continue
        if not model.exists():
            print(f"skipping {name}: model not present at {model}")
            continue
        print(f"=== budget probe: {name} (ctx {ctx}, target budget {budget_mb} MiB) ===", flush=True)
        results = []
        if args.adaptive_only:
            configs = [ADAPTIVE]
        elif args.static_only:
            configs = list(STATIC_CONFIGS)
        else:
            configs = [*STATIC_CONFIGS, ADAPTIVE]
        for cfg in configs:
            res = probe(model, ctx, n_gen, cfg, budget_mb)
            res["scenario"] = name
            res["n_prompt"] = ctx
            results.append(res)
            # Replace any previous measurement of the same configuration in the
            # same scenario rather than appending a duplicate.
            doc["probes"] = [
                p
                for p in doc["probes"]
                if not (p.get("scenario") == name and p.get("label") == res["label"])
            ]
            doc["probes"].append(res)
            floor = res["floor_budget_mb"]
            print(
                f"  {res['label']:18s} | target {'SURVIVED' if res['survived_at_target'] else 'FAILED '} "
                f"| floor={floor} MiB (chunk {res['floor_prefill_chunk']})",
                flush=True,
            )
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(doc, indent=2), encoding="utf-8")

        static_floors = [
            r["floor_budget_mb"] for r in results if not r["adaptive"] and r["floor_budget_mb"]
        ]
        adaptive_floor = next(
            (r["floor_budget_mb"] for r in results if r["adaptive"]), None
        )
        best_static = min(static_floors) if static_floors else None
        if adaptive_floor is None or best_static is None:
            verdict = "inconclusive"
        elif adaptive_floor < best_static:
            verdict = "adaptive buys survival"
        elif adaptive_floor == best_static:
            verdict = "no survival advantage"
        else:
            verdict = "adaptive is worse on survival"
        doc["verdicts"].append(
            {
                "scenario": name,
                "target_budget_mb": budget_mb,
                "adaptive_floor_mb": adaptive_floor,
                "best_static_floor_mb": best_static,
                "verdict": verdict,
            }
        )
        print(f"  -> {verdict}", flush=True)

    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()