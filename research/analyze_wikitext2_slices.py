#!/usr/bin/env python3
"""Summarize the multi-slice WikiText-2 evaluation (W2c).

Every iso-byte arm (`uniform_int8k4v`, `predicted_top12`, `predicted_bottom12`,
`pyramid_edges12`) uses the **exact same managed byte budget** (`4992 B/tok` on
Qwen2.5-0.5B). `uniform_int8k4v` spends its budget along the **intra-layer K/V
axis** (Int8 keys, Int4 values across all 24 layers), whereas the three
layer-allocation arms (`predicted_top12`, `predicted_bottom12`,
`pyramid_edges12`) spend the same bytes along the **inter-layer axis** (Int8
K+V on 12 layers, Int4 K+V on 12 layers). `uniform_int8` (`6528 B/tok`) and
`uniform_int4` (`3456 B/tok`) are the upper and lower reference anchors.

Run: python research/analyze_wikitext2_slices.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks" / "baselines"

sys.path.insert(0, str(ROOT / "research"))
from analyze_needle_payoff import sign_test  # noqa: E402

ARM_ORDER = [
    "uniform_int8k4v",
    "uniform_int8",
    "uniform_int4",
    "predicted_top12",
    "predicted_bottom12",
    "pyramid_edges12",
]


def _artifact() -> Path:
    for name in (
        "m4_wikitext2_slices_0.5b_windows_x86_64.json",
        "m4_wikitext2_slices_1_5b_windows_x86_64.json",
    ):
        candidate = BASELINES / name
        if candidate.exists():
            return candidate
    return BASELINES / "m4_wikitext2_slices_0.5b_windows_x86_64.json"


def main() -> int:
    path = _artifact()
    if not path.exists():
        print("the artifact is missing: " + str(path))
        return 1
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = doc["rows"]

    by_segment: dict[int, dict[str, dict]] = {}
    for row in rows:
        by_segment.setdefault(int(row["segment"]), {})[row["variant"]] = row

    segments = sorted(by_segment)
    arms = [a for a in ARM_ORDER if any(a in by_segment[s] for s in segments)]
    for arm in arms:
        if arm not in by_segment[segments[0]]:
            continue

    steps_all = [int(r["eval_steps"]) for r in rows if r.get("eval_steps") is not None]
    pooled_ppl: dict[str, float] = {}
    pooled_nll: dict[str, float] = {}
    total_steps_by_arm: dict[str, int] = {}
    for arm in arms:
        n_sum = 0
        nll_tot = 0.0
        for segment in segments:
            row = by_segment[segment].get(arm)
            if row is None or not row.get("eval_steps") or not row.get("perplexity"):
                continue
            n_i = int(row["eval_steps"])
            n_sum += n_i
            nll_tot += n_i * math.log(float(row["perplexity"]))
        if n_sum > 0:
            total_steps_by_arm[arm] = n_sum
            pooled_nll[arm] = nll_tot / n_sum
            pooled_ppl[arm] = math.exp(pooled_nll[arm])

    out: dict = {
        "artifact": path.name,
        "n_segments": len(segments),
        "min_eval_steps": min(steps_all) if steps_all else None,
        "max_eval_steps": max(steps_all) if steps_all else None,
        "total_eval_steps_by_arm": total_steps_by_arm,
        "pooled_perplexity": pooled_ppl,
        "pooled_mean_nll": pooled_nll,
        "bytes_per_logical_token": {
            arm: float(by_segment[segments[0]][arm]["kv_bytes_per_logical_token"])
            for arm in arms
            if arm in by_segment[segments[0]]
            and by_segment[segments[0]][arm].get("kv_bytes_per_logical_token") is not None
        },
        "segments": [],
        "comparisons": [],
    }

    print("## WikiText-2, independent non-overlapping segments")
    print("")
    print("| segment | " + " | ".join(arms) + " |")
    print("| :--- | " + " | ".join("--:" for _ in arms) + " |")
    for segment in segments:
        cells = []
        for arm in arms:
            row = by_segment[segment].get(arm)
            cells.append("%.2f" % row["perplexity"] if row else "--")
        print("| %d | %s |" % (segment, " | ".join(cells)))
        out["segments"].append({
            "segment": segment,
            "perplexity": {
                arm: by_segment[segment][arm]["perplexity"]
                for arm in arms
                if arm in by_segment[segment]
            },
        })
    print("")

    # The paired comparison, per arm, over the segments.
    predicted = next((a for a in arms if a.startswith("predicted_top")), None)
    if predicted:
        print("### The paired comparison at identical bytes and identical dtypes")
        print("")
        print("| control | wins - losses | ties | two-sided p | mean ppl, predicted | mean ppl, control |")
        print("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for arm in arms:
            if arm == predicted:
                continue
            wins = losses = ties = 0
            pred_vals: list[float] = []
            other_vals: list[float] = []
            for segment in segments:
                a = by_segment[segment].get(predicted)
                b = by_segment[segment].get(arm)
                if a is None or b is None:
                    continue
                pred_vals.append(float(a["perplexity"]))
                other_vals.append(float(b["perplexity"]))
                if a["perplexity"] < b["perplexity"]:
                    wins += 1
                elif a["perplexity"] > b["perplexity"]:
                    losses += 1
                else:
                    ties += 1
            if not pred_vals:
                continue
            one, two = sign_test(wins, losses)
            ratios = [o / p for p, o in zip(pred_vals, other_vals) if p > 0 and o > 0]
            geo_ratio = (
                math.exp(sum(math.log(x) for x in ratios) / len(ratios))
                if ratios
                else None
            )
            print(
                "| %s | %d - %d | %d | %.3f | %.2f | %.2f |"
                % (
                    arm,
                    wins,
                    losses,
                    ties,
                    two,
                    sum(pred_vals) / len(pred_vals),
                    sum(other_vals) / len(other_vals),
                )
            )
            out["comparisons"].append({
                "predicted": predicted,
                "other": arm,
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "n_paired_segments": len(pred_vals),
                "sign_test_p_one_sided": one,
                "sign_test_p_two_sided": two,
                "mean_ppl_predicted": sum(pred_vals) / len(pred_vals),
                "mean_ppl_other": sum(other_vals) / len(other_vals),
                "pooled_ppl_predicted": pooled_ppl.get(predicted),
                "pooled_ppl_other": pooled_ppl.get(arm),
                "pooled_nll_delta_predicted_minus_other": (
                    pooled_nll[predicted] - pooled_nll[arm]
                    if predicted in pooled_nll and arm in pooled_nll
                    else None
                ),
                "geo_mean_ppl_ratio_other_over_predicted": geo_ratio,
            })
        print("")

    stem = path.stem.replace("_windows_x86_64", "").replace(".", "_")
    out_path = BASELINES / (stem + "_analysis_windows_x86_64.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote " + str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())