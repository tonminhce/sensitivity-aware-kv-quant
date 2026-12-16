"""The task-level payoff of the predictor: the paired needle-retrieval comparison.

The needle probe is small, so the analysis must be **paired** and the discordance
counted explicitly rather than quoting raw pass counts. Two comparisons matter:

* `predicted_topk` against the **inverted control** `predicted_bottomk`, at an
  identical byte budget. This asks whether the free statistic carries
  task-relevant information at all.
* `predicted_topk` against the **byte-matched Pyramid heuristic**. This asks
  whether the statistic beats the heuristic on a task.

A **sign test** is applied to the discordant pairs only: a depth where both arms
pass (or both fail) carries no information about which is better and is
excluded. With so few pairs the exact two-sided p-value is reported rather
than a normal approximation.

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

MODELS = [
    ("0.5b", "m4_needle_payoff_0.5b_windows_x86_64.json"),
    ("1.5b", "m4_needle_payoff_1.5b_windows_x86_64.json"),
]


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test on the discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="0.5b,1.5b")
    args = parser.parse_args()

    out_doc = {"comparisons": []}
    print("## The task-level payoff, as a paired comparison")
    print("")
    for model_key, filename in MODELS:
        path = BASELINES / filename
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        arms = {a["label"]: a for a in doc["arms"]}
        k = doc["k"]
        top = arms["predicted_top" + str(k)]
        print("### " + model_key + "  (k = " + str(k) + ", " + str(doc["ctx_tokens"]) + " tokens)")
        print("")
        for other_label in ("predicted_bottom" + str(k), "pyramid_edges" + str(k)):
            other = arms[other_label]
            same_bytes = (
                top["bytes_per_logical_token"] == other["bytes_per_logical_token"]
            )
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
            p = sign_test(wins, losses)
            print(
                "**`predicted_top{0}` vs `{1}`** - identical bytes: **{2}**".format(
                    k, other_label, "yes" if same_bytes else "**NO**"
                )
            )
            print("")
            for d in details:
                print(
                    "  - depth {depth:.2f}: predicted {p}, other {o} -> {v}".format(
                        depth=d["depth_frac"],
                        p="pass" if d["predicted"] else "fail",
                        o="pass" if d["other"] else "fail",
                        v=d["verdict"],
                    )
                )
            print(
                "  - discordant pairs: **{0}** for predicted, **{1}** against, {2} tied".format(
                    wins, losses, ties
                )
            )
            print("  - exact two-sided sign test: **p = {:.3f}**".format(p))
            print("")
            out_doc["comparisons"].append(
                {
                    "model": model_key,
                    "k": k,
                    "ctx_tokens": doc["ctx_tokens"],
                    "predicted": top["label"],
                    "other": other_label,
                    "identical_bytes": same_bytes,
                    "predicted_bytes": top["bytes_per_logical_token"],
                    "other_bytes": other["bytes_per_logical_token"],
                    "predicted_passes": top["passed_count"],
                    "other_passes": other["passed_count"],
                    "wins": wins,
                    "losses": losses,
                    "ties": ties,
                    "sign_test_p": p,
                    "details": details,
                }
            )

    # The **pooled** comparison across models. The per-model tests are far
    # from significant with three depths each, so the pooled discordant-pair
    # count is the honest summary, and both the one-sided and the two-sided
    # exact sign test are reported.
    print("### Pooled across models")
    print("")
    for other_label in ("predicted_bottom", "pyramid_edges"):
        wins = losses = ties = 0
        for c in out_doc["comparisons"]:
            if c["other"].startswith(other_label):
                wins += c["wins"]
                losses += c["losses"]
                ties += c["ties"]
        n = wins + losses
        one_sided = (0.5 ** n) if n > 0 else 1.0
        two_sided = sign_test(wins, losses)
        print(
            "- `predicted_topk` vs `{0}k`: **{1}** discordant pairs favour predicted, "
            "**{2}** against, {3} tied; one-sided **p = {4:.3f}**, two-sided **p = {5:.3f}**".format(
                other_label, wins, losses, ties, one_sided, two_sided
            )
        )
        out_doc["pooled"] = out_doc.get("pooled", [])
        out_doc["pooled"].append(
            {
                "other": other_label,
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "sign_test_p_one_sided": one_sided,
                "sign_test_p_two_sided": two_sided,
            }
        )
    print("")

    out = BASELINES / "m4_needle_payoff_analysis_windows_x86_64.json"
    out.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print("Saved " + str(out))


if __name__ == "__main__":
    main()