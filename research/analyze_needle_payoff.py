"""The task-level payoff of the predictor: the paired needle-retrieval comparison.

Why
---
The needle probe is small, so the analysis must be **paired** and the discordance
counted explicitly rather than quoting raw pass counts. Two comparisons matter:

* `predicted_topk` against the **inverted control** `predicted_bottomk`, at an
  identical byte budget. This asks whether the free statistic carries
  task-relevant information at all.
* `predicted_topk` against the **byte-matched Pyramid heuristic**. This asks
  whether the statistic beats the heuristic on a task.

A **sign test** is applied to the discordant pairs only: a depth where both arms
pass (or both fail) carries no information about which is better and is
excluded. With few pairs the exact two-sided p-value is reported rather than a
normal approximation.

The artifacts are discovered rather than hard-coded, so a run at a new budget or
context length is picked up automatically. Each artifact records the **measured**
bytes per logical token of every arm, and the analysis checks that the
comparisons really are at identical bytes before reporting them.

Outputs
-------
benchmarks/baselines/m4_needle_payoff_analysis_windows_x86_64.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks" / "baselines"


def sign_test(wins: int, losses: int) -> tuple[float, float]:
    """Exact (one-sided, two-sided) sign test on the discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0, 1.0
    k = min(wins, losses)
    two = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0**n))
    return (0.5**n if wins == n else 0.0), two


def _pair_analysis(top: dict, other: dict) -> dict:
    wins = losses = ties = 0
    details = []
    for a, b in zip(top["results"], other["results"]):
        if a["passed"] and not b["passed"]:
            wins += 1
            verdict = "predicted wins"
        elif b["passed"] and not a["passed"]:
            losses += 1
            verdict = "other wins"
        else:
            ties += 1
            verdict = "tie"
        details.append(
            {
                "depth_frac": a["depth_frac"],
                "predicted": a["passed"],
                "other": b["passed"],
                "verdict": verdict,
            }
        )
    one, two = sign_test(wins, losses)
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_test_p_one_sided": one,
        "sign_test_p_two_sided": two,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default="")
    args = parser.parse_args()

    if args.artifacts:
        paths = [Path(p) for p in args.artifacts.split(",")]
    else:
        # Two naming conventions are in use: the first runs predate the
        # `k`/`ctx` suffix, and the later ones carry it. Both are matched.
        paths = sorted(
            set(BASELINES.glob("m4_needle_payoff_*_k*_ctx*_windows_x86_64.json"))
            | set(BASELINES.glob("m4_needle_payoff_*_windows_x86_64.json"))
        )
        paths = [p for p in paths if "analysis" not in p.name]

    out_doc = {"comparisons": [], "pooled": []}
    print("## The task-level payoff, as a paired comparison")
    print("")
    for path in paths:
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        arms = {a["label"]: a for a in doc["arms"]}
        k = doc["k"]
        top = arms.get("predicted_top" + str(k))
        if top is None:
            continue
        print(
            "### {model}  k={k}  ctx={ctx}  ({n} depths)".format(
                model=doc["model_size"],
                k=k,
                ctx=doc["ctx_tokens"],
                n=len(top["results"]),
            )
        )
        print("")
        print("| arm | bytes / token | pass |")
        print("| :--- | ---: | :---: |")
        for label, arm in arms.items():
            print(
                "| `{0}` | {1:.0f} | {2} / {3} |".format(
                    label,
                    arm["bytes_per_logical_token"],
                    arm["passed_count"],
                    arm["n_depths"],
                )
            )
        print("")
        for other_label in ("predicted_bottom" + str(k), "pyramid_edges" + str(k)):
            other = arms.get(other_label)
            if other is None:
                continue
            same_bytes = (
                top["bytes_per_logical_token"] == other["bytes_per_logical_token"]
            )
            res = _pair_analysis(top, other)
            print(
                "**`predicted_top{0}` vs `{1}`** - identical bytes: **{2}**; "
                "discordant **{3}** for predicted, **{4}** against, {5} tied; "
                "one-sided **p = {6:.3f}**, two-sided **p = {7:.3f}**".format(
                    k,
                    other_label,
                    "yes" if same_bytes else "**NO**",
                    res["wins"],
                    res["losses"],
                    res["ties"],
                    res["sign_test_p_one_sided"],
                    res["sign_test_p_two_sided"],
                )
            )
            print("")
            out_doc["comparisons"].append(
                {
                    "artifact": path.name,
                    "model": doc["model_size"],
                    "k": k,
                    "ctx_tokens": doc["ctx_tokens"],
                    "n_depths": len(top["results"]),
                    "predicted": top["label"],
                    "other": other_label,
                    "identical_bytes": same_bytes,
                    "predicted_bytes": top["bytes_per_logical_token"],
                    "other_bytes": other["bytes_per_logical_token"],
                    "predicted_passes": top["passed_count"],
                    "other_passes": other["passed_count"],
                    **res,
                }
            )

    # Pooled over every configuration, per comparison family.
    print("### Pooled over all configurations")
    print("")
    for family in ("predicted_bottom", "pyramid_edges"):
        wins = losses = ties = 0
        n_cfg = 0
        for c in out_doc["comparisons"]:
            if c["other"].startswith(family):
                wins += c["wins"]
                losses += c["losses"]
                ties += c["ties"]
                n_cfg += 1
        one, two = sign_test(wins, losses)
        print(
            "- `predicted_topk` vs `{0}k`: **{1}** discordant pairs favour predicted, "
            "**{2}** against, {3} tied across {4} configurations; one-sided **p = {5:.3f}**, "
            "two-sided **p = {6:.3f}**".format(
                family, wins, losses, ties, n_cfg, one, two
            )
        )
        out_doc["pooled"].append(
            {
                "family": family,
                "configurations": n_cfg,
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "sign_test_p_one_sided": one,
                "sign_test_p_two_sided": two,
            }
        )
    print("")

    out = BASELINES / "m4_needle_payoff_analysis_windows_x86_64.json"
    out.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print("Saved " + str(out))


if __name__ == "__main__":
    main()