#!/usr/bin/env python3
"""Does the predictor-derived schedule help a REAL TASK, not just a divergence metric?

Why
---
The payoff experiment (RESULTS.md 3.6.18) measured the predictor-derived
schedule with **logit divergence**, which is a proxy. A reviewer is entitled to
ask whether a lower divergence changes anything a user would notice. The
needle-retrieval task is the project's existing task-level probe: a passkey
buried in filler text at three depths.

This script runs the **same six arms** at the **same byte budget** through the
**imported** needle protocol (`run_needle_variant` from
`run_m4_adaptive_eval.py` - not reimplemented), and additionally records each
arm's measured bytes per logical token so the iso-byte claim is **verified
rather than asserted**.

The arms:

* `uniform_int8k4v` - the intra-layer key/value asymmetry, the project's
  best schedule on logit divergence;
* `uniform_int8` - the quality ceiling;
* `uniform_int4` - the quality floor;
* `predicted_topk` - int8 on the `k` layers the free statistic says are most
  fragile, int4 on the rest;
* `predicted_bottomk` - the **inverted control**: the same budget, spent on
  the layers the statistic says are *least* fragile;
* `pyramid_edgesk` - the byte-matched edge-protection heuristic.

**What counts as a payoff.** `predicted_topk` must beat `predicted_bottomk`
and `pyramid_edgesk` at an identical byte budget. If every arm passes 3 of 3,
the task is **saturated** at that budget and the result is a **null result**
that is reported as such - a saturated probe cannot distinguish schedules.

Outputs
-------
benchmarks/baselines/m4_needle_payoff_<model>_windows_x86_64.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import run_m4_adaptive_eval as ev  # noqa: E402
import run_m4_predicted_schedule as ps  # noqa: E402

EXE = ROOT / "target" / "release" / "mnemosyne.exe"


def _tool_version(argv: list[str]) -> str:
    try:
        return subprocess.check_output(argv, cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown (tool not found on PATH)"


def byte_budget(model: Path, tok_dir: Path | None, kv_dtype: str, kv_profile: str) -> float:
    """The measured managed KV bytes per logical token for one arm.

    The needle protocol does not report the byte budget, so it is measured
    separately with the same cache configuration. The byte budget does not
    depend on the needle depth, so one probe per arm is enough.
    """
    cmd = [
        str(EXE),
        "run",
        "--model",
        str(model),
        "--prompt",
        "A short calibration prompt for the managed KV byte accounting.",
        "--no-special-tokens",
        "--max-context",
        "1024",
        "--kv-mode",
        "quantized",
        "--kv-dtype",
        kv_dtype,
        "--kv-profile",
        kv_profile,
        "--attention",
        "tiled",
        "--prefill-chunk",
        "256",
        "--threads",
        "14",
        "--json",
    ]
    if tok_dir is not None:
        cmd += ["--tokenizer-dir", str(tok_dir)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError("byte probe failed: " + proc.stderr.strip()[-200:])
    payload = json.loads(proc.stdout)
    return float(payload["kv_stats"]["kv_bytes_per_logical_token"])


def load_oracle_sensitivity(model_size: str, num_layers: int) -> dict[int, float]:
    """The measured per-layer sensitivity, read from the KL sweep artifact.

    The oracle arm is the **upper bound** for layer selection: it uses the
    measured sensitivity of every layer, which is exactly the information the
    free predictor is trying to estimate without paying for it. It is
    therefore an upper bound and not a competitor.

    The sensitivity of a layer is the geometric mean over passages of the
    ratio of the KL divergence with that layer degraded to `int4` to the KL
    divergence with no layer degraded. A geometric mean rather than an
    arithmetic mean is deliberate: the ratio is a scale factor on a
    divergence, and the arithmetic mean is dominated by the single largest
    ratio.
    """
    slug = model_size.replace("-", "_")
    root = Path(__file__).resolve().parents[1]
    path = (
        root
        / "benchmarks"
        / "baselines"
        / f"m4_layer_sensitivity_{slug}_windows_x86_64.json"
    )
    if not path.exists() and model_size == "0.5b":
        # The 0.5B artifact predates the per-model naming convention.
        path = root / "benchmarks" / "baselines" / "m4_layer_sensitivity_windows_x86_64.json"
    if not path.exists():
        raise SystemExit(f"no layer-sensitivity artifact for {model_size}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    base: dict[str, float] = {}
    cells: dict[int, dict[str, float]] = {}
    for row in doc["rows"]:
        passage = row["passage"]
        if row["degraded"] == "none":
            base[passage] = float(row["kl_ref_got"])
        elif row["degraded"] == "int4":
            cells.setdefault(int(row["layer"]), {})[passage] = float(row["kl_ref_got"])
    out: dict[int, float] = {}
    for layer, cell in cells.items():
        ratios = [
            cell[p] / base[p]
            for p in base
            if base[p] > 0.0 and cell.get(p, 0.0) > 0.0
        ]
        if len(ratios) == len(base) and ratios:
            out[layer] = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
    if not out:
        raise SystemExit(f"the layer-sensitivity artifact for {model_size} has no usable rows")
    return out


def random_layer_sets(num_layers: int, k: int, seeds: list[int]) -> list[tuple[int, list[int]]]:
    """Deterministic random `k`-layer draws, as a null baseline.

    The seed is fixed so the draw is **reproducible**: the null baseline must
    be the same baseline every time the experiment is re-run, otherwise the
    comparison against it is not reproducible. A draw that happens to equal the
    oracle set or the predicted set is allowed and is recorded, because
    silently redrawing would bias the null towards the method under test.
    """
    import random

    out: list[tuple[int, list[int]]] = []
    for seed in seeds:
        rng = random.Random(seed)
        out.append((seed, sorted(rng.sample(range(num_layers), k))))
    return out

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", default="1.5b", choices=list(ps.MODELS))
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--depths", default="0.15,0.50,0.85")
    parser.add_argument("--ctx-tokens", type=int, default=4096)
    parser.add_argument(
        "--passkeys",
        default="ALPHA-7492-MNEMO",
        help="comma-separated distinct passkeys; each is run at every depth",
    )
    parser.add_argument(
        "--arms",
        default="",
        help="comma-separated subset of arms to run (default: all)",
    )
    parser.add_argument(
        "--random-seeds",
        default="1,2,3",
        help="comma-separated seeds for the random null baseline",
    )
    parser.add_argument(
        "--anchor-passkeys",
        type=int,
        default=1,
        help=(
            "how many passkeys the uniform_* anchor arms are run at. The anchors "
            "establish the budget envelope and are saturated or broken by "
            "construction, so they do not need the full power of the compared "
            "arms."
        ),
    )
    parser.add_argument(
        "--label",
        default="",
        help="run label embedded in the artifact name (default: p<passkeys>d<depths>)",
    )
    parser.add_argument(
        "--full-key", action="store_true",
        help="Score the whole case-sensitive key and save to a new *_fullkey file.",
    )
    args = parser.parse_args()

    model, tok_dir, num_layers = ps.MODELS[args.model_size]
    ev.MODEL_15B = model
    k = args.k if args.k is not None else max(1, num_layers // 2)
    depths = [float(d) for d in args.depths.split(",")]
    passkeys = [p.strip() for p in args.passkeys.split(",") if p.strip()]

    if not passkeys or len(set(passkeys)) != len(passkeys):
        parser.error("expected distinct nonempty passkeys")
    if len(set(depths)) != len(depths) or not all(0 < d < 1 for d in depths):
        parser.error("expected distinct depths strictly between 0 and 1")
    scales = ps.load_scales(args.model_size)
    ranked = sorted(scales, key=lambda layer: -scales[layer])
    top_k = sorted(ranked[:k])
    bottom_k = sorted(ranked[-k:])

    def layer_list(layers: list[int]) -> str:
        return "layers-" + ",".join("int8" if i in layers else "int4" for i in range(num_layers))

    def edge_list() -> str:
        half = k // 2
        protect = set(range(half)) | set(range(num_layers - (k - half), num_layers))
        return "layers-" + ",".join("int8" if i in protect else "int4" for i in range(num_layers))

    # The oracle arm: the layers the MEASURED per-layer sensitivity says are
    # the most fragile. It is an upper bound for layer selection rather than a
    # competitor, and it is included so the free predictor can be placed
    # between the oracle and the random null.
    oracle_sens = load_oracle_sensitivity(args.model_size, num_layers)
    oracle_ranked = sorted(oracle_sens, key=lambda layer: -oracle_sens[layer])
    oracle_top_k = sorted(oracle_ranked[:k])

    # The null baseline: deterministic random k-layer draws. The seeds are
    # fixed so the baseline is reproducible.
    seeds = [int(s.strip()) for s in args.random_seeds.split(",") if s.strip()]
    random_sets = random_layer_sets(num_layers, k, seeds)

    arms = [
        ("uniform_int8k4v", "int8k4v", "uniform"),
        ("uniform_int8", "int8", "uniform"),
        ("uniform_int4", "int4", "uniform"),
        ("predicted_top" + str(k), "int4", layer_list(top_k)),
        ("predicted_bottom" + str(k), "int4", layer_list(bottom_k)),
        ("pyramid_edges" + str(k), "int4", edge_list()),
        ("kl_oracle_top" + str(k), "int4", layer_list(oracle_top_k)),
    ]
    for seed, layers in random_sets:
        arms.append(
            ("random_top" + str(k) + "_s" + str(seed), "int4", layer_list(layers))
        )
    if args.arms:
        wanted = {a.strip() for a in args.arms.split(",") if a.strip()}
        # The per-layer arm labels carry the `k` suffix (for example
        # `predicted_top6`), so a requested name matches by **prefix**.
        arms = [
            a
            for a in arms
            if any(a[0] == w or a[0].startswith(w) for w in wanted)
        ]
        if not arms:
            raise SystemExit(f"no arm matched --arms {sorted(wanted)}")

    # The run label is part of the artifact name: two runs at the same
    # (model, k, ctx) with different trial designs are different experiments
    # and must not overwrite each other.
    run_label = args.label or ("p" + str(len(passkeys)) + "d" + str(len(depths)))

    if args.full_key:
        run_label += "_fullkey"
    suffix = args.model_size.replace("-", "_")
    stem = f"m4_needle_payoff_{suffix}_k{k}_ctx{args.ctx_tokens}_{run_label}"
    out = ROOT / "benchmarks" / "baselines" / (stem + "_windows_x86_64.json")
    if args.full_key and out.exists():
        parser.error(f"{out} exists. Use a fresh --label.")

    doc = {
        "scoring_rule": "full_key_v1" if args.full_key else "legacy_parts",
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
        "ctx_tokens": args.ctx_tokens,
        "depths": depths,
        "passkeys": passkeys,
        "predicted_top_layers": top_k,
        "predicted_bottom_layers": bottom_k,
        "kl_oracle_top_layers": oracle_top_k,
        "oracle_sensitivity": {str(layer): oracle_sens[layer] for layer in sorted(oracle_sens)},
        "random_layer_sets": {str(seed): layers for seed, layers in random_sets},
        "run_label": run_label,
        "arms": [],
    }

    for label, kv_dtype, kv_profile in arms:
        budget = byte_budget(model, tok_dir, kv_dtype, kv_profile)
        results = []
        # The uniform anchors establish the budget envelope and are saturated
        # or broken by construction, so they are run at fewer passkeys than
        # the arms that are actually compared.
        arm_passkeys = (
            passkeys[: max(1, args.anchor_passkeys)]
            if label.startswith("uniform_")
            else passkeys
        )
        for passkey in arm_passkeys:
            for depth in depths:
                r = ev.run_needle_variant(
                    target_ctx_tokens=args.ctx_tokens,
                    depth_frac=depth,
                    kv_mode="quantized",
                    kv_dtype=kv_dtype,
                    kv_profile=kv_profile,
                    passkey=passkey,
                )
                r["passed_legacy"] = r["passed"]
                if args.full_key:
                    r["passed"] = r["passed_full_key"]
                results.append(r)
                print(
                    "  {label:22s} key={key:18s} depth={depth:.2f} bytes/token={budget:.0f} pass={passed}".format(
                        label=label,
                        key=passkey,
                        depth=depth,
                        budget=budget,
                        passed=r["passed"],
                    ),
                    flush=True,
                )
        doc["arms"].append(
            {
                "label": label,
                "kv_dtype": kv_dtype,
                "kv_profile": kv_profile,
                "bytes_per_logical_token": budget,
                "passed_count": sum(1 for r in results if r["passed"]),
                "n_depths": len(results),
                "results": [
                    {
                        "passkey": r.get("passkey", ""),
                        "depth_frac": r["depth_frac"],
                        "passed": r["passed"],
                        "passed_legacy": r["passed_legacy"],
                        "passed_full_key": r["passed_full_key"],
                        "actual_prompt_tokens": r["actual_prompt_tokens"],
                        "generated_text": r["generated_text"],
                    }
                    for r in results
                ],
            }
        )

    with out.open("x" if args.full_key else "w", encoding="utf-8") as fp:
        json.dump(doc, fp, indent=2)
    print("Saved " + str(out))
    print("")
    for arm in doc["arms"]:
        print(
            "  {label:22s} {passed}/{n} at {budget:.0f} bytes/token".format(
                label=arm["label"],
                passed=arm["passed_count"],
                n=arm["n_depths"],
                budget=arm["bytes_per_logical_token"],
            )
        )


if __name__ == "__main__":
    main()