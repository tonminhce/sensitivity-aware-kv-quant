"""Which per-layer statistic predicts per-layer KV quantization sensitivity?

The hypothesis (from the massive-activation / attention-sink literature): a
layer whose KV carries large outlier channels has a wide dynamic range, so a
per-token symmetric quantizer crushes every other channel into the low bits,
and the layer is therefore *sensitive* to KV quantization.

There are **two competing explanations** for a layer being fragile, and they
predict different statistics:

1. **Outlier structure.** A few channels ride far above the typical magnitude.
   The signature is a large **outlier factor** `max_abs / RMS`. This is the
   prediction the massive-activation literature makes.
2. **Signal magnitude.** The layer simply carries large values, so the same
   *relative* quantization error becomes a large *absolute* perturbation of
   the residual stream. The signature is a large **scale** `max_abs`.

These are different claims about the world, and the project can tell them
apart. The measurement is cheap either way: both statistics are read out of
one forward pass, with no labels and no model evaluation.

This analyzer joins the measured per-layer sensitivity
(`m4_layer_confirm_<model>_windows_x86_64.json`: the `only_L<n>_int4` arms
against the `uniform_int8` baseline, geometric mean of the paired ratios)
with the measured per-layer statistics (`m4_kv_range_<model>_windows_x86_64.json`)
and reports the **Spearman rank correlation** of each candidate statistic
with the sensitivity, **within each model** (the scales are not comparable
across models, so a pooled correlation would be meaningless).

The honest caveat, stated up front: the layers whose sensitivity was measured
are a **subset** chosen by the experiment (layers 0, 1, 2, the last, and two
controls), not a full sweep on every model. The correlation is therefore over
that subset, and a high correlation over a subset is weaker evidence than a
correlation over a full sweep.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The candidate statistics and the hypothesis each one represents.
CANDIDATES = [
    ("k_scale_mean", "K scale (max_abs)", "signal magnitude"),
    ("k_outlier_factor", "K outlier factor (max_abs/RMS)", "outlier structure"),
    ("v_scale_mean", "V scale (max_abs)", "signal magnitude"),
    ("v_outlier_factor", "V outlier factor (max_abs/RMS)", "outlier structure"),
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


def _find(prefix: str, model_key: str) -> Path | None:
    """Locate an artifact, tolerating the hyphen/underscore spelling difference."""
    for spelling in (model_key, model_key.replace("_", "-"), model_key.replace("-", "_")):
        candidate = (
            ROOT / "benchmarks" / "baselines" / f"{prefix}_{spelling}_windows_x86_64.json"
        )
        if candidate.exists():
            return candidate
    return None


def analyse(model_key: str, sens_path: Path, range_path: Path) -> tuple[str, dict]:
    sens = json.loads(sens_path.read_text(encoding="utf-8"))
    rng = json.loads(range_path.read_text(encoding="utf-8"))

    # Per-layer statistics, averaged over the passages.
    by_layer: dict = {}
    for p in rng["passages"]:
        for row in p["layers"]:
            by_layer.setdefault(row["layer"], []).append(row)
    stats = {}
    for layer, rows in by_layer.items():
        stats[layer] = {
            key: sum(float(r.get(key, 0.0)) for r in rows) / len(rows)
            for key, _, _ in CANDIDATES
        }

    # Per-layer sensitivity: the paired KL ratio of the `only_L<n>_int4` arm
    # against the `uniform_int8` baseline, geometric mean over passages.
    cell: dict = {}
    for r in sens["rows"]:
        cell.setdefault(r["variant"], {})[r["passage"]] = r["kl_ref_got"]
    passages = sorted({r["passage"] for r in sens["rows"]})
    base = "uniform_int8"

    layers = []
    for variant in sorted(cell):
        if not variant.startswith("only_L") or not variant.endswith("_int4"):
            continue
        layer = int(variant[len("only_L") : -len("_int4")])
        ratios = []
        for p in passages:
            a = cell[variant][p]
            b = cell.get(base, {}).get(p)
            if b is None or b <= 0 or a <= 0:
                continue
            ratios.append(a / b)
        if not ratios or layer not in stats:
            continue
        geo = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        layers.append((layer, geo, stats[layer]))
    layers.sort()

    ys = [row[1] for row in layers]
    rhos = {}
    for key, _, _ in CANDIDATES:
        rhos[key] = _spearman([float(row[2].get(key, 0.0)) for row in layers], ys)

    top_by = {key: max(layers, key=lambda row: float(row[2].get(key, 0.0)))[0] for key, _, _ in CANDIDATES}
    top_sensitive = max(layers, key=lambda row: row[1])[0]

    out = [f"### {model_key}", ""]
    out.append(_table(
        [
            "layer",
            "K scale",
            "K outlier factor",
            "V scale",
            "V outlier factor",
            "sensitivity (KL ratio vs uniform int8)",
        ],
        [
            [
                str(layer),
                "{:.6f}".format(s["k_scale_mean"]),
                "{:.3f}".format(s["k_outlier_factor"]),
                "{:.6f}".format(s["v_scale_mean"]),
                "{:.3f}".format(s["v_outlier_factor"]),
                "{:.2f}x".format(sens_ratio),
            ]
            for layer, sens_ratio, s in layers
        ],
    ))
    out.append("")
    out.append(_table(
        ["candidate statistic", "hypothesis", "Spearman rho vs sensitivity", "top layer by statistic"],
        [
            [
                f"`{key}`",
                label,
                "{:.3f}".format(rhos[key]),
                str(top_by[key]),
            ]
            for key, label, _ in CANDIDATES
        ],
    ))
    out.append("")
    out.append(f"Most sensitive layer = **{top_sensitive}**.")
    out.append("")
    stats_out = {
        "model": model_key,
        "rhos": rhos,
        "top_by": top_by,
        "top_sensitive_layer": top_sensitive,
        "layers": [(layer, sens_ratio) for layer, sens_ratio, _ in layers],
    }
    return "\n".join(out), stats_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="0.5b,1.5b,smollm2-360m")
    args = parser.parse_args()

    print("## Which per-layer statistic predicts per-layer KV quantization sensitivity?")
    print("")
    all_stats = []
    for model_key in args.models.split(","):
        sens_path = _find("m4_layer_confirm", model_key)
        range_path = _find("m4_kv_range", model_key)
        if sens_path is None or range_path is None:
            print(f"### {model_key}")
            print("")
            print("_missing artifact_")
            print("")
            continue
        block, st = analyse(model_key, sens_path, range_path)
        print(block)
        all_stats.append(st)

    print("### Summary")
    print("")
    print(_table(
        ["model", *[label for _, label, _ in CANDIDATES], "most sensitive layer"],
        [
            [
                st["model"],
                *["{:.3f}".format(st["rhos"][key]) for key, _, _ in CANDIDATES],
                str(st["top_sensitive_layer"]),
            ]
            for st in all_stats
        ],
    ))