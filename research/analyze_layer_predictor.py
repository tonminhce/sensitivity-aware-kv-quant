"""Which per-layer statistic predicts per-layer KV quantization sensitivity?

Two competing explanations for a layer being fragile under KV quantization,
predicting different statistics:

1. **Outlier structure.** A few channels ride far above the typical magnitude,
   so a per-token symmetric quantizer crushes every other channel into the low
   bits. The signature is a large **outlier factor** `max_abs / RMS`. This is
   what the massive-activation / attention-sink literature would predict.
2. **Signal magnitude.** The layer simply carries large values, so the same
   *relative* quantization error becomes a large *absolute* perturbation of the
   residual stream. The signature is a large **scale** `max_abs`.

Both statistics are read out of one forward pass, with no labels and no model
evaluation, so this experiment is cheap and the two explanations are separable.

Inputs
------
benchmarks/baselines/m4_layer_sensitivity[_<model>]_windows_x86_64.json
    the measured sensitivity: every layer degraded from the `int8` baseline to
    `int4` in isolation, with the KL divergence from the F32 reference.
benchmarks/baselines/m4_kv_range_<model>_windows_x86_64.json
    the per-layer statistics (scale and outlier factor), one entry per passage.

Output
------
The Spearman rank correlation of each candidate statistic with the measured
sensitivity, **within each model** (the scales are not comparable across models,
so a pooled correlation would be meaningless), plus the layer that each
statistic picks out and the layer that is actually most sensitive.

The statistic is the **paired** KL ratio against the baseline of the same
passage, combined as a geometric mean over the three passages.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks" / "baselines"

# The candidate statistics and the hypothesis each one represents.
CANDIDATES = [
    ("k", "K scale (max_abs)", "signal magnitude"),
    ("ko", "K outlier factor (max_abs/RMS)", "outlier structure"),
    ("v", "V scale (max_abs)", "signal magnitude"),
    ("vo", "V outlier factor (max_abs/RMS)", "outlier structure"),
]

# The full per-layer sweep and the per-layer statistics, per model.
MODELS = [
    ("0.5b", "m4_layer_sensitivity_windows_x86_64.json", "m4_kv_range_0.5b_windows_x86_64.json"),
    ("1.5b", "m4_layer_sensitivity_1.5b_windows_x86_64.json", "m4_kv_range_1.5b_windows_x86_64.json"),
    (
        "smollm2-360m",
        "m4_layer_sensitivity_smollm2_360m_windows_x86_64.json",
        "m4_kv_range_smollm2_360m_windows_x86_64.json",
    ),
    ("7b", "m4_layer_sensitivity_7b_windows_x86_64.json", "m4_kv_range_7b_windows_x86_64.json"),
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


def load(sens_file: str, range_file: str) -> tuple[list, dict]:
    """Returns [(layer, sensitivity, stats)] and the per-layer statistic table."""
    sw = json.loads((BASELINES / sens_file).read_text(encoding="utf-8"))
    rg = json.loads((BASELINES / range_file).read_text(encoding="utf-8"))

    cell: dict = {}
    base: dict = {}
    for r in sw["rows"]:
        if r["degraded"] == "none":
            base[r["passage"]] = r["kl_ref_got"]
        elif r["degraded"] == "int4":
            cell.setdefault(r["layer"], {})[r["passage"]] = r["kl_ref_got"]

    by_layer: dict = {}
    for p in rg["passages"]:
        for row in p["layers"]:
            by_layer.setdefault(row["layer"], []).append(row)
    stats = {}
    for layer, rows in by_layer.items():
        stats[layer] = {
            "k": sum(float(x["k_scale_mean"]) for x in rows) / len(rows),
            "ko": sum(float(x["k_outlier_factor"]) for x in rows) / len(rows),
            "v": sum(float(x["v_scale_mean"]) for x in rows) / len(rows),
            "vo": sum(float(x["v_outlier_factor"]) for x in rows) / len(rows),
        }

    passages = sorted(base)
    rows_out = []
    for layer in sorted(cell):
        ratios = [
            cell[layer][p] / base[p]
            for p in passages
            if base.get(p, 0.0) > 0 and cell[layer].get(p, 0.0) > 0
        ]
        if len(ratios) != len(passages) or layer not in stats:
            continue
        geo = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        rows_out.append((layer, geo, stats[layer]))
    return rows_out, {"num_layers": sw.get("num_layers"), "model": sw.get("model")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--detail", action="store_true", help="print the per-layer table")
    args = parser.parse_args()

    print("## Which per-layer statistic predicts per-layer KV quantization sensitivity?")
    print("")
    summary = []
    for model_key, sens_file, range_file in MODELS:
        if not (BASELINES / sens_file).exists() or not (BASELINES / range_file).exists():
            continue
        rows, meta = load(sens_file, range_file)
        if len(rows) < 3:
            continue
        ys = [r[1] for r in rows]
        rhos = {k: _spearman([r[2][k] for r in rows], ys) for k, _, _ in CANDIDATES}
        top_by = {k: max(rows, key=lambda r: r[2][k])[0] for k, _, _ in CANDIDATES}
        top_sens = max(rows, key=lambda r: r[1])[0]

        # How many of the top-k layers by the statistic are also in the top-k by
        # the measured sensitivity? The top-1 hit is the decisive statistic for a
        # scheduling decision; the top-3 overlap shows how much of the useful
        # ordering is recovered.
        by_scale = sorted(rows, key=lambda r: -r[2]["k"])
        by_sens = sorted(rows, key=lambda r: -r[1])
        overlap = {}
        for kk in (1, 2, 3, 5):
            if kk > len(rows):
                continue
            a_set = {r[0] for r in by_scale[:kk]}
            b_set = {r[0] for r in by_sens[:kk]}
            overlap[kk] = len(a_set & b_set)

        print(f"### {model_key} ({len(rows)} of {meta['num_layers']} layers)")
        print("")
        if args.detail:
            print(_table(
                ["layer", "K scale", "K outlier", "V scale", "V outlier", "sensitivity"],
                [
                    [
                        str(layer),
                        "{:.6f}".format(s["k"]),
                        "{:.2f}".format(s["ko"]),
                        "{:.6f}".format(s["v"]),
                        "{:.2f}".format(s["vo"]),
                        "{:.2f}x".format(sens),
                    ]
                    for layer, sens, s in rows
                ],
            ))
            print("")
        print(_table(
            ["candidate statistic", "hypothesis", "Spearman rho", "top layer by statistic"],
            [
                [
                    f"`{key}`",
                    label,
                    "{:+.3f}".format(rhos[key]),
                    str(top_by[key]),
                ]
                for key, label, _ in CANDIDATES
            ],
        ))
        print("")
        print(f"Most sensitive layer = **{top_sens}**.")
        print("")
        summary.append((model_key, rhos, top_by, top_sens, len(rows), overlap))

    print("### Summary")
    print("")
    print(_table(
        [
            "model",
            "n layers",
            *[f"{label} (rho)" for _, label, _ in CANDIDATES],
            "most sensitive",
            "top-1 hit",
            "top-3 overlap",
        ],
        [
            [
                m,
                str(n),
                *["{:+.3f}".format(rhos[k]) for k, _, _ in CANDIDATES],
                str(top_sens),
                "**yes**" if top_by["k"] == top_sens else "no",
                "{}/{}".format(overlap.get(3, 0), min(3, n)),
            ]
            for m, rhos, top_by, top_sens, n, overlap in summary
        ],
    ))