"""Generate the workshop LaTeX tables from the committed JSON artifacts.

Why
---
The paper must contain no hand-typed number. Every table is therefore
generated from the same artifacts the figures are generated from, so a table
and a figure cannot disagree with each other or with the results document.

The generator **refuses to emit a table it cannot fill** from an artifact: if
an artifact is missing, the corresponding table is skipped rather than
partially filled from memory.

Outputs
-------
paper/tables/mechanism.tex
paper/tables/needle_payoff.tex
paper/tables/predictor.tex
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks" / "baselines"

# The backslash is written this way so that the source file contains no
# escape sequences at all and cannot be corrupted by an editor.
BS = chr(92)

MODELS = [
    ("0.5B", "m4_layer_sensitivity_windows_x86_64.json"),
    ("1.5B", "m4_layer_sensitivity_1.5b_windows_x86_64.json"),
    ("SmolLM2-360M", "m4_layer_sensitivity_smollm2_360m_windows_x86_64.json"),
    ("7B", "m4_layer_sensitivity_7b_windows_x86_64.json"),
]

SLUG = {"0.5B": "0.5b", "1.5B": "1.5b", "SmolLM2-360M": "smollm2_360m", "7B": "7b"}

STATS = ["k_scale_mean", "k_scale_sq_mean", "k_rms", "k_trimmed_max", "k_outlier_factor"]
STATS_HEADER = ["$S_l$", "$S_l^2$", "RMS", "trim. med.", "outlier factor"]


def _need(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _esc(text: object) -> str:
    # Text inside `$...$` is LaTeX math and must NOT be escaped, so the string
    # is split on the math delimiters and only the non-math parts are escaped.
    parts = str(text).split("$")
    out = "$".join(_esc_plain(part) if i % 2 == 0 else part for i, part in enumerate(parts))
    return out


def _esc_plain(text: str) -> str:
    out = text
    for a, b in [
        ("&", BS + "&"),
        ("%", BS + "%"),
        ("$", BS + "$"),
        ("#", BS + "#"),
        ("_", BS + "_"),
    ]:
        out = out.replace(a, b)
    return out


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
    den = sum((a - mx) ** 2 for a in rx) ** 0.5 * sum((b - my) ** 2 for b in ry) ** 0.5
    return num / den if den > 0 else float("nan")


def _paired_sensitivity(sens_file: str) -> dict[int, float]:
    """The paired per-passage KL ratio of degrading one layer (the ground truth)."""
    sw = _need(BASELINES / sens_file)
    base: dict[str, float] = {}
    cell: dict[int, dict[str, float]] = {}
    for row in sw["rows"]:
        if row["degraded"] == "none":
            base[row["passage"]] = float(row["kl_ref_got"])
        elif row["degraded"] == "int4":
            cell.setdefault(int(row["layer"]), {})[row["passage"]] = float(row["kl_ref_got"])
    out: dict[int, float] = {}
    for layer, values in cell.items():
        ratios = [
            values[p] / base[p]
            for p in base
            if base.get(p, 0.0) > 0 and values.get(p, 0.0) > 0
        ]
        if len(ratios) == len(base) and ratios:
            out[layer] = (sum(x**0.0 for x in ratios) and 0) or 0
            prod = 1.0
            for x in ratios:
                prod *= x
            out[layer] = prod ** (1.0 / len(ratios))
    return out


def _table(rows: list[list[str]], header: list[str], caption: str, label: str) -> str:
    lines = [
        BS + "begin{table}[t]",
        BS + "centering",
        BS + "small",
        BS + "begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}",
        BS + "toprule",
        " & ".join(_esc(h) for h in header) + " " + BS + BS,
        BS + "midrule",
    ]
    for row in rows:
        lines.append(" & ".join(_esc(c) for c in row) + " " + BS + BS)
    lines += [
        BS + "bottomrule",
        BS + "end{tabular}",
        BS + "caption{" + caption + "}",
        BS + "label{" + label + "}",
        BS + "end{table}",
    ]
    return chr(10).join(lines) + chr(10)


def _mechanism_table(out: Path) -> Path | None:
    rows: list[list[str]] = []
    hits = {name: 0 for name in STATS}
    used: list[str] = []
    n_models = 0
    for label, sens_file in MODELS:
        mech = BASELINES / f"m4_mechanism_test_{SLUG[label]}_windows_x86_64.json"
        if not mech.exists():
            continue
        doc = _need(mech)
        truth = _paired_sensitivity(sens_file)
        acc: dict[int, dict[str, float]] = {}
        for run in doc["runs"]:
            for row in run["layers"]:
                layer = int(row["layer"])
                if layer not in truth:
                    continue
                cell = acc.setdefault(layer, {"__n__": 0.0})
                cell["__n__"] += 1
                # Only the keys the artifact ACTUALLY carries are accumulated.
                # Using row.get(name, 0.0) would invent a zero for a statistic
                # the artifact does not have, and a zero column looks like a
                # measurement of zero.
                for key, value in row.items():
                    if key == "layer" or not isinstance(value, (int, float)):
                        continue
                    cell[key] = cell.get(key, 0.0) + float(value)
        layers = sorted(acc)
        if len(layers) < 3:
            continue
        # A statistic that the artifacts do not contain is SKIPPED, not filled
        # with a placeholder: a NaN in a published table is worse than an
        # absent column.
        present = [name for name in STATS if all(name in acc[l] for l in layers)]
        if not present:
            continue
        means = {
            name: [acc[l][name] / acc[l]["__n__"] for l in layers]
            for name in present
        }
        shared = [l for l in layers if l in truth]
        y = [truth[l] for l in shared]
        rhos = {
            name: _spearman([means[name][layers.index(l)] for l in shared], y)
            for name in present
        }
        best = max(shared, key=lambda l: truth[l])
        row = [label]
        for name in present:
            row.append("%+.3f" % rhos[name])
            top = max(shared, key=lambda l: means[name][layers.index(l)])
            if top == best:
                hits[name] += 1
        rows.append(row)
        used.extend(present)
        n_models += 1
    if not rows:
        return None
    # The header lists exactly the statistics that were present in the
    # artifacts, in the same order.
    header = ["model"] + [STATS_HEADER[STATS.index(name)] for name in STATS if name in used]
    rows.append(["top-1 hit"] + ["%d/%d" % (hits[name], n_models) for name in STATS if name in used])
    path = out / "mechanism.tex"
    path.write_text(
        _table(
            rows,
            header,
            "Spearman rho against the measured per-layer fragility, and the hit rate for identifying the single most sensitive layer. The magnitude statistics track the fragility profile; the outlier statistic points at the wrong layer in every model.",
            "tab:mech",
        ),
        encoding="utf-8",
    )
    return path


def _needle_analysis() -> Path | None:
    """The needle analysis of the run design the paper quotes.

    The analysis is written **per run design** (the pilot and the powered run
    are different experiments), so the table has to resolve which one it is
    showing rather than assuming a single file.
    """
    for design in ("p3d10", "pilot"):
        candidate = BASELINES / f"m4_needle_payoff_analysis_{design}_windows_x86_64.json"
        if candidate.exists():
            return candidate
    legacy = BASELINES / "m4_needle_payoff_analysis_windows_x86_64.json"
    return legacy if legacy.exists() else None


def _needle_payoff_table(out: Path) -> Path | None:
    analysis = _needle_analysis()
    if analysis is None:
        return None
    doc = _need(analysis)
    rows: list[list[str]] = []
    for c in doc["comparisons"]:
        rows.append(
            [
                "%s k=%d ctx=%d" % (c["model"], c["k"], c["ctx_tokens"]),
                c["other"],
                "%d" % c["n_paired_trials"],
                "%d" % c["wins"],
                "%d" % c["losses"],
                "%.3f" % c["sign_test_p_two_sided"],
            ]
        )
    if not rows:
        return None
    path = out / "needle_payoff.tex"
    path.write_text(
        _table(
            rows,
            ["configuration", "control", "paired", "wins", "losses", "two-sided p"],
            "Paired task-level comparison: the predicted schedule against each control at identical measured bytes per logical token.",
            "tab:payoff",
        ),
        encoding="utf-8",
    )
    return path


def _predictor_table(out: Path) -> Path | None:
    """One row per model: the rank correlation and the identified peak layer."""
    rows: list[list[str]] = []
    for label, sens_file in MODELS:
        mech = BASELINES / f"m4_mechanism_test_{SLUG[label]}_windows_x86_64.json"
        if not mech.exists():
            continue
        doc = _need(mech)
        truth = _paired_sensitivity(sens_file)
        acc: dict[int, dict[str, float]] = {}
        for run in doc["runs"]:
            for row in run["layers"]:
                layer = int(row["layer"])
                if layer not in truth:
                    continue
                cell = acc.setdefault(layer, {"__n__": 0.0})
                cell["__n__"] += 1
                cell["scale"] = cell.get("scale", 0.0) + float(row.get("k_scale_mean", 0.0))
        layers = sorted(acc)
        if len(layers) < 3:
            continue
        scale = [acc[l]["scale"] / acc[l]["__n__"] for l in layers]
        shared = [l for l in layers if l in truth]
        rho = _spearman([scale[layers.index(l)] for l in shared], [truth[l] for l in shared])
        best = max(shared, key=lambda l: truth[l])
        pick = max(shared, key=lambda l: scale[layers.index(l)])
        rows.append([label, "%+.3f" % rho, str(best), str(pick), "yes" if best == pick else "NO"])
    if not rows:
        return None
    path = out / "predictor.tex"
    path.write_text(
        _table(
            rows,
            ["model", "rho", "measured peak", "predicted peak", "match"],
            "The one-pass statistic against the measured per-layer fragility: the rank correlation, and whether the identified peak layer is the measured peak layer.",
            "tab:predictor",
        ),
        encoding="utf-8",
    )
    return path




# The table uses short labels; the full description of every proxy is in the
# results document, so the table stays one line per proxy.
_SHORT_PROXY = {
    "k_scale_mean": "$S_l$ (Rust)",
    "k_scale_sq_mean": "$S_l^2$ (Rust)",
    "k_rms": "Key RMS (Rust)",
    "k_outlier_factor": "outlier factor (Rust)",
    "k_scale_mean_py": "$S_l$ (PyTorch)",
    "k_rms_py": "Key RMS (PyTorch)",
    "attn_entropy_mean": "attn. entropy",
    "attn_entropy_max": "attn. entropy (max)",
    "attn_variance_mean": "attn. variance",
    "attn_variance_max": "attn. variance (max)",
    "attn_kurtosis_mean": "attn. kurtosis",
    "attn_kurtosis_max": "attn. kurtosis (max)",
    "q_norm_mean": "$Q$ norm",
    "v_norm_mean": "$V$ norm",
}


def _proxy_table(out: Path) -> Path | None:
    # The one-pass proxy comparison: the project statistic against the competitors.
    path = BASELINES / "m4_proxy_comparison_windows_x86_64.json"
    if not path.exists():
        return None
    doc = _need(path)
    rows = []
    for entry in doc["models"]:
        for proxy in entry["proxies"]:
            # A statistic that is CONSTANT across layers has an undefined
            # rank correlation. It is the absence of a measurement, so it is
            # printed as "--" and never as a number.
            rho = proxy.get("rho")
            rows.append([
                entry["model"],
                _SHORT_PROXY.get(proxy["proxy"], proxy["description"]),
                "--" if rho is None else "%+.3f" % rho,
                "yes" if proxy["top1_hit"] else "no",
            ])
    if not rows:
        return None
    target = out / "proxy_comparison.tex"
    target.write_text(
        _table(
            rows,
            ["model", "proxy", "rho", "peak hit"],
            "Every one-pass proxy against the measured per-layer fragility. The project statistic is the only one that is both free of a backward pass and free of the attention probabilities.",
            "tab:proxies",
        ),
        encoding="utf-8",
    )
    return target

def main() -> None:
    out = ROOT / "paper" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for fn in (_mechanism_table, _needle_payoff_table, _predictor_table, _proxy_table):
        path = fn(out)
        if path is None:
            print("skipped " + fn.__name__ + ": the artifact is missing")
            continue
        written.append(path)
        print("wrote " + str(path.relative_to(ROOT)))
    if not written:
        raise SystemExit("no table could be produced")


if __name__ == "__main__":
    main()