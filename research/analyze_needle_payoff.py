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
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks" / "baselines"


def sign_test(wins: int, losses: int) -> tuple[float, float]:
    """Exact (one-sided, two-sided) sign test on the discordant pairs.

    The one-sided p-value is P(X >= wins) for X ~ Binomial(n, 1/2): the
    probability that a coin as lopsided as the observed one comes up by
    chance. It is NOT zero for a non-unanimous result --- an earlier version
    of this function returned 0.0 whenever the outcome was not unanimous,
    which printed as "p = 0.000" for comparisons that were nowhere near
    significant (5 wins against 3 losses is p = 0.363 one-sided). The
    two-sided p-value doubles the smaller tail, which is the standard exact
    sign test.
    """
    n = wins + losses
    if n == 0:
        return 1.0, 1.0
    k = min(wins, losses)
    one = sum(math.comb(n, i) for i in range(wins, n + 1)) / (2.0**n)
    two = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0**n))
    return one, two


def contains_full_key(passkey: str, generated: str) -> bool:
    """Case-sensitive complete passkey match (boundaries not touching ASCII alnum/hyphen)."""
    if not passkey:
        return False
    pattern = r"(?<![A-Za-z0-9-])" + re.escape(passkey) + r"(?![A-Za-z0-9-])"
    return re.search(pattern, generated) is not None


def _by_trial(arm: dict, *, full_key: bool = False) -> dict:
    """Index one arm's results by the pair (passkey, depth).

    A trial is identified by the passkey **and** the insertion depth, never by
    its position in the list: the powered runs vary the passkey as well as the
    depth, so positional pairing would silently compare different needles.
    """
    out = {}
    for r in arm["results"]:
        key = (r.get("passkey", ""), round(float(r["depth_frac"]), 6))
        if full_key:
            if "passed_full_key" in r:
                out[key] = bool(r["passed_full_key"])
            else:
                out[key] = contains_full_key(str(r.get("passkey", "")), str(r.get("generated_text", "")))
        else:
            out[key] = bool(r["passed"])
    return out


def _pair_analysis(top: dict, other: dict, *, full_key: bool = False) -> dict:
    top_idx = _by_trial(top, full_key=full_key)
    other_idx = _by_trial(other, full_key=full_key)
    shared = sorted(set(top_idx) & set(other_idx))
    wins = losses = ties = 0
    details = []
    for key in shared:
        a = top_idx[key]
        b = other_idx[key]
        if a and not b:
            wins += 1
            verdict = "predicted wins"
        elif b and not a:
            losses += 1
            verdict = "other wins"
        else:
            ties += 1
            verdict = "tie"
        details.append(
            {
                "passkey": key[0],
                "depth_frac": key[1],
                "predicted": a,
                "other": b,
                "verdict": verdict,
            }
        )
    one, two = sign_test(wins, losses)
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "n_paired_trials": len(shared),
        "n_predicted_trials": len(top_idx),
        "n_other_trials": len(other_idx),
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

    # The analysis is bucketed BY RUN DESIGN. Two different designs (the
    # 9-depth single-passkey pilot and the powered 30-trial design) produce
    # different comparisons, and writing them into one artifact - or into a
    # name shared with another design - would overwrite a prior baseline.
    buckets: dict = {}
    seen: list = []
    print("## The task-level payoff, as a paired comparison")
    print("")
    for path in paths:
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        arms = {a["label"]: a for a in doc["arms"]}
        seen.append(doc)
        # Bucket by RUN DESIGN, so that two designs never share an artifact.
        label = doc.get("run_label") or "pilot"
        out_doc = buckets.setdefault(label, {"comparisons": [], "pooled": []})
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
        # The controls of the powered design are all of them: the inverted
        # control, the byte-matched depth heuristic, the ORACLE (the layers the
        # measured KL sweep says are most fragile - an upper bound for layer
        # selection, not a competitor) and every seed of the RANDOM null.
        control_labels = [
            "predicted_bottom" + str(k),
            "pyramid_edges" + str(k),
            "kl_oracle_top" + str(k),
        ] + sorted(
            label for label in arms if label.startswith("random_top" + str(k) + "_s")
        )
        for other_label in control_labels:
            other = arms.get(other_label)
            if other is None:
                continue
            same_bytes = (
                top["bytes_per_logical_token"] == other["bytes_per_logical_token"]
            )
            res = _pair_analysis(top, other, full_key=False)
            res_fk = _pair_analysis(top, other, full_key=True)
            top_fk_passes = sum(_by_trial(top, full_key=True).values())
            other_fk_passes = sum(_by_trial(other, full_key=True).values())
            complete = (
                res["n_paired_trials"]
                == res["n_predicted_trials"]
                == res["n_other_trials"]
            )
            print(
                "**`predicted_top{0}` vs `{1}`** - identical bytes: **{2}**; "
                "paired trials **{3}**; legacy {4}-{5} (p={8:.3f}); "
                "full-key **{10}-{11}** ({12}/{3} vs {13}/{3}, two-sided **p = {14:.6f}**){9}".format(
                    k,
                    other_label,
                    "yes" if same_bytes else "**NO**",
                    res["n_paired_trials"],
                    res["wins"],
                    res["losses"],
                    res["ties"],
                    res["sign_test_p_one_sided"],
                    res["sign_test_p_two_sided"],
                    "" if complete else "  **(INCOMPLETE PAIRING)**",
                    res_fk["wins"],
                    res_fk["losses"],
                    top_fk_passes,
                    other_fk_passes,
                    res_fk["sign_test_p_two_sided"],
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
                    "complete_pairing": complete,
                    "predicted_bytes": top["bytes_per_logical_token"],
                    "other_bytes": other["bytes_per_logical_token"],
                    "predicted_passes": top["passed_count"],
                    "other_passes": other["passed_count"],
                    "predicted_passes_full_key": top_fk_passes,
                    "other_passes_full_key": other_fk_passes,
                    "full_key": {
                        "wins": res_fk["wins"],
                        "losses": res_fk["losses"],
                        "ties": res_fk["ties"],
                        "sign_test_p_one_sided": res_fk["sign_test_p_one_sided"],
                        "sign_test_p_two_sided": res_fk["sign_test_p_two_sided"],
                    },
                    **res,
                }
            )

    # Pooled over every configuration, per comparison family.
    for label, out_doc in buckets.items():
        print("### Pooled over all configurations of the run design `" + label + "`")
        print("")
        for family in ("predicted_bottom", "pyramid_edges", "kl_oracle_top", "random_top"):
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
                "two-sided **p = {6:.3f}".format(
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

    # One analysis artifact per RUN DESIGN. Two designs (the 9-depth
    # single-passkey pilot and the powered 30-trial design) produce
    # different comparisons, and writing them into one artifact - or into a
    # name shared with the other design - would overwrite a prior baseline.
    for label, out_doc in buckets.items():
        out = BASELINES / ("m4_needle_payoff_analysis_" + label + "_windows_x86_64.json")
        out.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
        print("Saved " + str(out))


if __name__ == "__main__":
    main()
