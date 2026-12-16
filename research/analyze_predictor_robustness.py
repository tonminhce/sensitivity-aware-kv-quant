"""Is the free predictor stable across prompts, sequence lengths and quantizers?

The predictor (RESULTS.md 3.6.15-3.6.22) identifies the most KV-sensitive layer
from the Key cache dynamic range, read out of a single forward pass. Its value
depends on a precondition that this analyzer checks: **the statistic must not
depend on the prompt, the sequence length, or the quantizer used to measure
it.**

Reported per model:

* the **top-1 layer** on every prompt, and whether it is the same every time;
* the **rank correlation** of the per-layer statistic vectors across prompts,
  which says how much of the ordering survives;
* the **spread** of the statistic on the layer that is always on top;
* the **quantizer invariance**. The scale is `max_abs / qmax`, a monotone
  transform of `max_abs` within one quantizer, so the *top of the ordering*
  must be unchanged. The full 24-element order is deliberately NOT compared
  for equality, because the tail layers have statistically tied values and
  shuffle under any tie-break; the report therefore gives the rank
  correlation and the agreement of the top-k **sets**, which is the
  decision-relevant property.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks" / "baselines"

MODELS = [
    ("0.5b", "m4_predictor_robustness_0.5b_windows_x86_64.json"),
    ("1.5b", "m4_predictor_robustness_1.5b_windows_x86_64.json"),
    ("smollm2-360m", "m4_predictor_robustness_smollm2_360m_windows_x86_64.json"),
    ("7b", "m4_predictor_robustness_7b_windows_x86_64.json"),
]


def _ranks(values: list[float]) -> list[float]:
    """Average ranks, ascending. Ties share the mean of their positions."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = mean_rank
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3:
        return float("nan")
    rx = _ranks(xs)
    ry = _ranks(ys)
    n = len(rx)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else float("nan")


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def _top_of(vec: dict) -> int:
    return max(vec, key=lambda layer: vec[layer])


def _vec(run: dict) -> dict:
    return {row["layer"]: float(row["k_scale_mean"]) for row in run["layers"]}


def _order(run: dict) -> list:
    return [row["layer"] for row in sorted(run["layers"], key=lambda x: -x["k_scale_mean"])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="0.5b,1.5b,smollm2-360m,7b")
    args = parser.parse_args()

    print("## Is the free predictor stable?")
    print("")
    # The analysis is an artifact: the paper quotes the minimum pairwise rank
    # correlation, and without a committed value for it the number exists only
    # in a transcript.
    analysis: dict = {"models": {}}
    summary = []
    for model_key, filename in MODELS:
        path = BASELINES / filename
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))

        runs = doc["runs"]
        prompt_runs = [r for r in runs if not r["prompt"].startswith("ladder_")]
        ladder_runs = [r for r in runs if r["prompt"].startswith("ladder_")]
        quant_runs = [r for r in runs if r["dtype"] != "int8"]

        seen_prompts: dict = {}
        for r in prompt_runs:
            if r["dtype"] == "int8":
                seen_prompts.setdefault(r["prompt"], r)
        prompt_vecs = {name: _vec(r) for name, r in seen_prompts.items()}
        tops = {name: _top_of(v) for name, v in prompt_vecs.items()}
        top_counts: dict = {}
        for t in tops.values():
            top_counts[t] = top_counts.get(t, 0) + 1
        unanimous = len(top_counts) == 1

        names = sorted(prompt_vecs)
        layers = sorted(prompt_vecs[names[0]])
        rhos = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a = [prompt_vecs[names[i]][layer] for layer in layers]
                b = [prompt_vecs[names[j]][layer] for layer in layers]
                r = _spearman(a, b)
                if not math.isnan(r):
                    rhos.append(r)
        min_rho = min(rhos) if rhos else float("nan")
        mean_rho = sum(rhos) / len(rhos) if rhos else float("nan")
        analysis["models"][model_key] = {
            "n_prompts": len(names),
            "min_pairwise_rho": None if math.isnan(min_rho) else min_rho,
            "mean_pairwise_rho": None if math.isnan(mean_rho) else mean_rho,
            "top1_unanimous": unanimous,
        }

        top_layer = tops[names[0]] if names else None
        spreads = []
        if top_layer is not None:
            vals = [v[top_layer] for v in prompt_vecs.values()]
            spreads.append(max(vals) - min(vals))
            ladder_vals = [_vec(r)[top_layer] for r in ladder_runs]
            if ladder_vals:
                spreads.append(max(ladder_vals) - min(ladder_vals))

        base_run = None
        for r in prompt_runs:
            if r["dtype"] == "int8" and r["prompt"] == names[0]:
                base_run = r
                break
        quant_rows = []
        quant_same = True
        if base_run is not None:
            base_order = _order(base_run)
            base_vec = _vec(base_run)
            for r in quant_runs:
                order = _order(r)
                r_vec = _vec(r)
                rho_q = _spearman(
                    [base_vec[x] for x in base_order],
                    [r_vec[x] for x in base_order],
                )
                sets = []
                for kk in (3, 5, 10):
                    same_set = set(order[:kk]) == set(base_order[:kk])
                    sets.append("top{}:{}".format(kk, "ok" if same_set else "x"))
                top_same = order[0] == base_order[0]
                quant_same = quant_same and top_same
                quant_rows.append(
                    [
                        r["dtype"],
                        str(order[0]),
                        "**yes**" if top_same else "**no**",
                        "{:.4f}".format(rho_q),
                        " ".join(sets),
                    ]
                )

        print("### {}".format(model_key))
        print("")
        print(_table(
            ["prompt", "tokens", "top layer by K scale", "K scale of the top layer"],
            [
                [
                    name,
                    str(seen_prompts[name]["prompt_tokens"]),
                    str(tops[name]),
                    "{:.6f}".format(prompt_vecs[name][tops[name]]),
                ]
                for name in names
            ],
        ))
        print("")
        ladder_rows = []
        for r in ladder_runs:
            v = _vec(r)
            ladder_rows.append(
                [
                    r["prompt"],
                    str(r["prompt_tokens"]),
                    str(_top_of(v)),
                    "{:.6f}".format(v[_top_of(v)]),
                ]
            )
        if ladder_rows:
            print("**Sequence-length ladder** (the prompt itself grows, since `--max-context` only sizes the cache):")
            print("")
            print(_table(["rung", "tokens", "top layer by K scale", "K scale of the top layer"], ladder_rows))
            print("")
        if quant_rows:
            print("**Quantizer axis** (the scale is `max_abs / qmax`, so the top of the ordering must not move):")
            print("")
            print(
                _table(
                    ["dtype", "top layer", "same top layer", "rho vs int8", "top-k sets vs int8"],
                    quant_rows,
                )
            )
            print("")

        verdict_top = "yes" if unanimous else "**no** - " + str(top_counts)
        verdict_quant = "yes" if quant_same else "**no**"
        print("- **Top-1 layer unanimous across {} heterogeneous prompts**: {}".format(len(names), verdict_top))
        print("- Rank correlation of the per-layer statistic across prompt pairs: min **{:+.3f}**, mean **{:+.3f}**".format(min_rho, mean_rho))
        if spreads:
            print("- Spread of the top layer K scale across prompts and lengths: **{:.6f}** absolute".format(max(spreads)))
        print("- Top layer unchanged under int4 and int8k4v: {}".format(verdict_quant))
        print("")

        summary.append(
            [
                model_key,
                str(len(names)),
                "**yes**" if unanimous else "**no**",
                "{:+.3f}".format(min_rho),
                "**yes**" if quant_same else "**no**",
            ]
        )

    if summary:
        print("### Summary")
        print("")
        print(_table(
            ["model", "prompts", "top-1 unanimous", "min pairwise rho", "quantizer-invariant"],
            summary,
        ))

    out_path = BASELINES / "m4_predictor_robustness_analysis_windows_x86_64.json"
    out_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print("")
    print("Wrote " + str(out_path))


if __name__ == "__main__":
    main()