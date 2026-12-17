"""Is layer fragility driven by SIGNAL MAGNITUDE or by OUTLIER STRUCTURE?

The project claims the mechanism is **absolute magnitude**, not the outlier
structure the massive-activation / attention-sink literature would predict.
The raw Key dynamic range (max_abs / qmax) predicts well and the outlier
factor (max_abs / RMS) predicts poorly, but the two are **not independent**:
the raw maximum contains the outlier. So "the max works and max/RMS does not"
is suggestive but not decisive.

This analyzer correlates a set of **separating** candidate statistics against
the **measured** per-layer sensitivity for each model:

* `k_scale_mean` - the statistic the project uses (mean per-token max_abs/qmax).
* `k_scale_max` - the largest per-token max_abs/qmax (purest outlier statistic).
* `k_p90_max` - 90th percentile of the per-channel maxima.
* `k_trimmed_max` - **median** of the per-channel maxima: the outlier channels
  are discarded and the typical magnitude is kept.
* `k_rms` - the RMS of the Keys: pure magnitude with **no maximum in it**.
* `k_outlier_factor` - max_abs / RMS: the outlier-structure statistic.
* `v_*` - the same set on the Value side.

The **decisive comparison** is `k_trimmed_max` and `k_rms` against
`k_scale_mean` and `k_scale_max`: if the outlier-free magnitude statistics
predict as well as the raw maximum, the mechanism is magnitude.

The ground truth is computed **exactly** as in `analyze_layer_predictor.py`, so
the numbers are directly comparable with RESULTS.md 3.6.15: the **paired**
per-passage KL ratio of degrading one layer against the baseline of the same
passage, aggregated with the **geometric mean** over passages, using the
`int4` degradation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks" / "baselines"

MODELS = [
    ("0.5b", "m4_mechanism_test_0.5b_windows_x86_64.json", "m4_layer_sensitivity_windows_x86_64.json", "models"),
    ("1.5b", "m4_mechanism_test_1.5b_windows_x86_64.json", "m4_layer_sensitivity_1.5b_windows_x86_64.json", "models"),
    (
        "smollm2-360m",
        "m4_mechanism_test_smollm2_360m_windows_x86_64.json",
        "m4_layer_sensitivity_smollm2_360m_windows_x86_64.json",
        "models",
    ),
    ("7b", "m4_mechanism_test_7b_windows_x86_64.json", "m4_layer_sensitivity_7b_windows_x86_64.json", "models"),
    # **Weight-format controls** (workshop plan W2a): the SAME architecture
    # at three weight precisions. The claim in section 3.6.25 is about the
    # architecture, so it has to be separated from a weight-quantization
    # confounder.
    (
        "0.5b-q8_0",
        "m4_mechanism_test_0_5b_q8_0_windows_x86_64.json",
        "m4_layer_sensitivity_0_5b_q8_0_windows_x86_64.json",
        "weight-format",
    ),
    (
        "0.5b-bf16",
        "m4_mechanism_test_0_5b_bf16_windows_x86_64.json",
        "m4_layer_sensitivity_0_5b_bf16_windows_x86_64.json",
        "weight-format",
    ),
    # **TinyLlama** (workshop plan W2b): the first non-Qwen,
    # Llama-architecture model, which is what makes "the mechanism is not
    # a Qwen artifact" testable.
    (
        "tinyllama-1.1b",
        "m4_mechanism_test_tinyllama_1_1b_windows_x86_64.json",
        "m4_layer_sensitivity_tinyllama_1_1b_windows_x86_64.json",
        "cross-family",
    ),
]

CANDIDATES = [
    ("k_scale_mean", "outlier + magnitude (the project statistic)"),
    ("k_scale_sq_mean", "**squared scale** (mean of s^2, proportional to the MSE)"),
    ("k_scale_max", "outlier (purest maximum)"),
    ("k_p90_max", "outlier + magnitude (90th pct of channel maxima)"),
    ("k_trimmed_max", "**magnitude only** (median of channel maxima)"),
    ("k_rms", "**magnitude only** (RMS, no maximum)"),
    ("k_outlier_factor", "**outlier structure** (max_abs / RMS)"),
    ("v_scale_mean", "outlier + magnitude (Value side)"),
    ("v_trimmed_max", "magnitude only (Value side)"),
    ("v_rms", "magnitude only (Value side)"),
]


def _ranks(values: list[float]) -> list[float]:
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


def _paired_sensitivity(sens_file: str) -> dict:
    """The paired per-passage KL ratio of degrading one layer, as a
    geometric mean over passages. Identical to `analyze_layer_predictor.py`."""
    sw = json.loads((BASELINES / sens_file).read_text(encoding="utf-8"))
    base: dict = {}
    cell: dict = {}
    for r in sw["rows"]:
        if r["degraded"] == "none":
            base[r["passage"]] = r["kl_ref_got"]
        elif r["degraded"] == "int4":
            cell.setdefault(r["layer"], {})[r["passage"]] = r["kl_ref_got"]
    passages = sorted(base)
    out: dict = {}
    for layer in sorted(cell):
        ratios = [
            cell[layer][p] / base[p]
            for p in passages
            if base.get(p, 0.0) > 0 and cell[layer].get(p, 0.0) > 0
        ]
        if len(ratios) != len(passages):
            continue
        out[layer] = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="0.5b,1.5b,smollm2-360m,7b")
    args = parser.parse_args()

    print("## Is layer fragility driven by magnitude or by outlier structure?")
    print("")
    summary_rows = []
    # The analysis itself is an artifact. Without it, the paper's central
    # rank correlations exist only in a transcript: nothing checks them, and
    # regenerating the mechanism artifacts would silently change the numbers
    # the paper quotes.
    analysis: dict = {"models": {}, "statistics": {}, "statistics_by_group": {}}
    for model_key, filename, sens_file, group in MODELS:
        path = BASELINES / filename
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        truth = _paired_sensitivity(sens_file)

        acc: dict = {}
        for run in doc["runs"]:
            for row in run["layers"]:
                layer = int(row["layer"])
                if layer not in truth:
                    continue
                cell = acc.setdefault(layer, {"__n__": 0})
                cell["__n__"] += 1
                # Only the fields the artifact ACTUALLY carries are
                # accumulated. A candidate that the artifact does not
                # contain is skipped entirely below, rather than being
                # zero-filled: a zero column is indistinguishable from a
                # measurement of zero, and it would report a spurious
                # top-1 hit.
                for key, value in row.items():
                    if key == "layer" or not isinstance(value, (int, float)):
                        continue
                    cell[key] = cell.get(key, 0.0) + float(value)
        layers = sorted(acc)
        # The candidates that this artifact actually carries.
        present = [f for f, _d in CANDIDATES if all(f in acc[l] for l in layers)]
        means = {}
        for field in present:
            means[field] = [acc[l][field] / acc[l]["__n__"] for l in layers]
        y = [truth[l] for l in layers]

        print("### " + model_key)
        print("")
        print("Ground truth: the **paired** per-passage KL ratio of degrading exactly one layer")
        print("to `int4`, as a geometric mean over " + str(len(doc["passages"])) + " passages.")
        print("")
        rows = []
        for field, desc in [(f, d) for f, d in CANDIDATES if f in means]:
            rho = _spearman(means[field], y)
            rows.append(["`" + field + "`", desc, "{:+.3f}".format(rho)])
        print(_table(["candidate statistic", "what it measures", "Spearman rho vs measured sensitivity"], rows))
        print("")

        rho_scale = _spearman(means["k_scale_mean"], y)
        rho_trim = _spearman(means["k_trimmed_max"], y)
        rho_rms = _spearman(means["k_rms"], y)
        rho_out = _spearman(means["k_outlier_factor"], y)
        rho_max = _spearman(means["k_scale_max"], y)
        rho_p90 = _spearman(means["k_p90_max"], y)
        print(
            "- Raw maximum (outlier-driven) rho **{:+.3f}**; 90th pct **{:+.3f}**; "
            "**trimmed magnitude {:+.3f}**; **RMS magnitude {:+.3f}**; "
            "**outlier factor {:+.3f}**".format(rho_scale, rho_p90, rho_trim, rho_rms, rho_out)
        )
        print("")

        # Which statistic identifies the MOST SENSITIVE layer? That is the
        # decision-relevant question, and it is not the same as the rank
        # correlation.
        true_top_layer = layers[y.index(max(y))]
        top_row = []
        for field, _desc in [(f, d) for f, d in CANDIDATES if f in means]:
            if field.startswith("v_"):
                continue
            pick = layers[max(range(len(layers)), key=lambda i: means[field][i])]
            top_row.append([
                "`" + field + "`",
                str(pick),
                "**yes**" if pick == true_top_layer else "no",
            ])
        print("Most sensitive layer by measurement: **" + str(true_top_layer) + "**")
        print("")
        print(_table(["statistic", "layer it picks", "identifies the most sensitive layer"], top_row))
        print("")

        summary_rows.append([
            model_key,
            "{:+.3f}".format(rho_scale),
            "{:+.3f}".format(rho_p90),
            "{:+.3f}".format(rho_trim),
            "{:+.3f}".format(rho_rms),
            "{:+.3f}".format(rho_out),
        ])
        analysis["models"][model_key] = {
            "n_layers": len(layers),
            "true_top_layer": true_top_layer,
            "mechanism_artifact": filename,
            "sensitivity_artifact": sens_file,
            "group": group,
            "rhos": {field: _spearman(means[field], y) for field in means},
            "top1_picks": {
                field: layers[max(range(len(layers)), key=lambda i: means[field][i])]
                for field in means
                if not field.startswith("v_")
            },
            # The raw per-layer statistics, so that a number quoted from the
            # paper (the per-channel-maximum median of layer 0, its 90th
            # percentile, its maximum) is an artifact value and not a number
            # recomputed by hand in the prose.
            "layer_means": {
                str(layer): {field: means[field][index] for field in means}
                for index, layer in enumerate(layers)
            },
            # The largest single channel magnitude: the RMS and the outlier
            # factor together determine it (max_abs = RMS * max_abs/RMS).
            "layer_max_abs": {
                str(layer): means["k_rms"][index] * means["k_outlier_factor"][index]
                for index, layer in enumerate(layers)
            },
            # The RAW statistics of layer 0 of the first run, because the paper
            # quotes the tail of the channel-maximum distribution of that
            # specific layer ("median 11.29, 90th percentile 72.74, maximum
            # 130.45"). The averaged values above are close but not equal.
            "raw_layer0": {
                **{
                    key: value
                    for key, value in doc["runs"][0]["layers"][0].items()
                    if isinstance(value, (int, float))
                },
                "max_abs": (
                    float(doc["runs"][0]["layers"][0]["k_rms"])
                    * float(doc["runs"][0]["layers"][0]["k_outlier_factor"])
                ),
            },
        }

    # The hit counts and the per-statistic summary, so that a table generator
    # never has to recompute them (and never disagrees with this file).
    #
    # The statistics are computed **PER GROUP**. The four primary models are
    # one group; the weight-format controls (the same architecture at another
    # precision) and the cross-family model are separate groups, because
    # pooling them would conflate three different claims and would make the
    # paper's "4 of 4" a statement about something it is not.
    groups: dict = {}
    for model in analysis["models"].values():
        groups.setdefault(model.get("group", "models"), []).append(model)

    for group, members in groups.items():
        for field, _desc in CANDIDATES:
            rhos = [m["rhos"][field] for m in members if field in m["rhos"]]
            if not rhos:
                continue
            hits = sum(
                1
                for m in members
                if field in m.get("top1_picks", {})
                and m["top1_picks"][field] == m["true_top_layer"]
            )
            entry = {
                "rhos": rhos,
                "mean_rho": sum(rhos) / len(rhos),
                "n_models": len(rhos),
                "top1_hits": hits,
                "top1_models": len(
                    [m for m in members if field in m.get("top1_picks", {})]
                ),
            }
            if group == "models":
                analysis["statistics"][field] = entry
            else:
                analysis["statistics_by_group"].setdefault(group, {})[field] = entry
    out_path = BASELINES / "m4_mechanism_analysis_windows_x86_64.json"
    out_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    print("")
    print("Wrote " + str(out_path))

    if summary_rows:
        print("### Summary: the raw maximum against the outlier-free magnitudes")
        print("")
        print(_table(
            [
                "model",
                "k_scale_mean (raw max)",
                "k_p90_max",
                "k_trimmed_max (magnitude)",
                "k_rms (magnitude)",
                "k_outlier_factor (structure)",
            ],
            summary_rows,
        ))


if __name__ == "__main__":
    main()