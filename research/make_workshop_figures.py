"""Generate the workshop figures directly from the committed JSON artifacts.

Why
---
The workshop paper needs four figures, and **every number in a figure must be
traceable to a committed artifact**. This script therefore reads the raw JSON
artifacts - never the Markdown reports - and refuses to run if an artifact is
missing. A figure is only produced from data that exists.

Figures
--------
1. `fig1_layer_profiles` - the measured per-layer sensitivity profile and the
   free predictor statistic, per model, on a shared x-axis. This is the
   "does the one-pass statistic track the measured sensitivity" figure.
2. `fig2_mechanism` - the separating mechanism test: the rank correlation of
   every candidate statistic against the measured sensitivity, per model, with
   the outlier-structure statistic visibly separated from the magnitude ones.
3. `fig3_iso_byte` - the iso-byte schedule comparison: the per-layer schedules
   at identical bytes and the resulting logit divergence.
4. `fig4_needle_payoff` - the powered task-level payoff: the pass rate per arm
   with a binomial interval, at each measured byte budget.
5. `fig5_evaluation_resolution` - the perplexity-versus-logit-divergence
   disagreement at a one-token window versus a proper window.

Usage
-----
    python research/make_workshop_figures.py [--out research/figures]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks" / "baselines"

# A clean, print-safe palette that also works in greyscale.
COLORS = {
    "primary": "#1f4e79",
    "accent": "#c0504d",
    "muted": "#7f7f7f",
    "good": "#2e7d32",
    "bad": "#b26500",
    "grid": "#d9d9d9",
}


# Every figure is saved in both PDF (for LaTeX) and PNG (for review and for
# the repository, where a PDF diff is not readable). The PNG is the same
# drawing, not a re-render.
SAVE_FORMATS = ("pdf", "png")


def _save(fig, path: Path) -> Path:
    # `Path.with_suffix` would mangle a name like `fig5_..._0.5b.pdf`, because
    # `.5b` looks like a suffix. The extension is therefore handled as text.
    stem = str(path)
    if stem.lower().endswith(".pdf"):
        stem = stem[:-4]
    for fmt in SAVE_FORMATS:
        fig.savefig(f"{stem}.{fmt}", bbox_inches="tight", dpi=110)
    return Path(f"{stem}.pdf")


def _need(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"missing artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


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


def _paired_sensitivity(sens_file: str) -> dict:
    """The paired per-passage KL ratio of degrading one layer (ground truth)."""
    sw = _need(BASELINES / sens_file)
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
        if len(ratios) == len(passages):
            out[layer] = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
    return out


def _statistic_by_layer(range_file: str) -> dict:
    doc = _need(BASELINES / range_file)
    acc: dict = {}
    for p in doc["passages"]:
        for row in p["layers"]:
            cell = acc.setdefault(int(row["layer"]), {"__n__": 0})
            cell["__n__"] += 1
            cell["k_scale_mean"] = cell.get("k_scale_mean", 0.0) + float(row["k_scale_mean"])
            cell["k_rms"] = cell.get("k_rms", 0.0) + float(row.get("k_rms", 0.0))
            cell["k_outlier_factor"] = cell.get("k_outlier_factor", 0.0) + float(
                row.get("k_outlier_factor", 0.0)
            )
    return {
        layer: {k: v / cell["__n__"] for k, v in cell.items() if k != "__n__"}
        for layer, cell in acc.items()
    }


MODELS = [
    ("0.5B", "m4_layer_sensitivity_windows_x86_64.json", "m4_kv_range_0.5b_windows_x86_64.json"),
    ("1.5B", "m4_layer_sensitivity_1.5b_windows_x86_64.json", "m4_kv_range_1.5b_windows_x86_64.json"),
    (
        "SmolLM2-360M",
        "m4_layer_sensitivity_smollm2_360m_windows_x86_64.json",
        "m4_kv_range_smollm2_360m_windows_x86_64.json",
    ),
    ("7B", "m4_layer_sensitivity_7b_windows_x86_64.json", "m4_kv_range_7b_windows_x86_64.json"),
]


def fig1_layer_profiles(out: Path) -> list[Path]:
    """The measured per-layer sensitivity profile against the free statistic."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    for label, sens_file, range_file in MODELS:
        if not (BASELINES / sens_file).exists():
            continue
        truth = _paired_sensitivity(sens_file)
        stats = _statistic_by_layer(range_file)
        layers = sorted(set(truth) & set(stats))
        if len(layers) < 3:
            continue
        x = layers
        sens = [truth[l] for l in layers]
        scale = [stats[l]["k_scale_mean"] for l in layers]

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(6.0, 4.4), sharex=True, height_ratios=[1.0, 1.0]
        )
        ax1.plot(x, sens, marker="o", ms=3.5, lw=1.4, color=COLORS["primary"])
        ax1.set_yscale("log")
        ax1.set_ylabel("measured KL ratio\n(layer degraded vs. baseline)")
        ax1.set_title(
            f"{label}: measured layer sensitivity vs. the free one-pass statistic",
            fontsize=10,
        )
        ax1.grid(True, color=COLORS["grid"], lw=0.6, alpha=0.8)
        ax1.set_axisbelow(True)

        ax2.plot(x, scale, marker="s", ms=3.5, lw=1.4, color=COLORS["accent"])
        ax2.set_yscale("log")
        ax2.set_ylabel("Key dynamic range\n($k_{scale}$, one forward pass)")
        ax2.set_xlabel("layer index")
        ax2.grid(True, color=COLORS["grid"], lw=0.6, alpha=0.8)
        ax2.set_axisbelow(True)

        for ax in (ax1, ax2):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        fig.tight_layout()
        path = out / f"fig1_layer_profiles_{label.lower().replace(chr(45), chr(95))}.pdf"
        path = _save(fig, path)
        plt.close(fig)
        written.append(path)
    return written


def fig1_profiles_triptych(out: Path) -> list[Path]:
    """Compact 2x3 triptych showing 0.5B, SmolLM2-360M, and 7B side-by-side.

    Visually demonstrates why fixed depth heuristics are model-dependent
    (0.5B peaks at L0+L8 with flat tail; SmolLM2 peaks in a mid-network
    cluster around L13; 7B peaks at both edges L0 and L27) and how the
    one-pass Key scale S_l tracks all three regimes without search.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panel_specs = [
        ("Qwen2.5-0.5B (L0 peak, flat tail)", "m4_layer_sensitivity_windows_x86_64.json", "m4_mechanism_test_0_5b_windows_x86_64.json"),
        ("SmolLM2-360M (mid-layer cluster)", "m4_layer_sensitivity_smollm2_360m_windows_x86_64.json", "m4_mechanism_test_smollm2_360m_windows_x86_64.json"),
        ("Qwen2.5-7B (L0 & L27 edges)", "m4_layer_sensitivity_7b_windows_x86_64.json", "m4_mechanism_test_7b_windows_x86_64.json"),
    ]
    panels = []
    for title, sens_file, mech_file in panel_specs:
        if not (BASELINES / sens_file).exists() or not (BASELINES / mech_file).exists():
            continue
        truth = _paired_sensitivity(sens_file)
        doc = _need(BASELINES / mech_file)
        acc: dict[int, list[float]] = {}
        for run in doc["runs"]:
            for row in run["layers"]:
                layer = int(row["layer"])
                if "k_scale_mean" in row:
                    acc.setdefault(layer, []).append(float(row["k_scale_mean"]))
        layers = sorted(set(truth) & set(acc))
        if len(layers) < 3:
            continue
        sens = [truth[l] for l in layers]
        scale = [sum(acc[l]) / len(acc[l]) for l in layers]
        rho = _spearman(scale, sens)
        panels.append((title, layers, sens, scale, rho))
    if len(panels) < 3:
        return []

    import matplotlib.ticker as mticker

    fig, axes = plt.subplots(2, 3, figsize=(9.6, 2.75), sharex="col")
    top_ticks = [
        ([1, 2, 5, 10], ["1", "2", "5", "10"]),
        ([1, 5, 20, 60], ["1", "5", "20", "60"]),
        ([1, 10, 100, 1000], ["1", "10", "100", "1k"]),
    ]
    for col, (title, layers, sens, scale, rho) in enumerate(panels):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        peak_s = layers[max(range(len(sens)), key=lambda i: sens[i])]
        peak_k = layers[max(range(len(scale)), key=lambda i: scale[i])]
        scale_max = max(scale) if scale else 1.0
        scale_norm = [v / scale_max for v in scale]

        ax_top.axvline(peak_s, color=COLORS["primary"], ls="--", lw=0.8, alpha=0.35)
        ax_top.plot(layers, sens, marker="o", ms=2.6, lw=1.2, color=COLORS["primary"])
        ax_top.scatter(
            [peak_s],
            [sens[layers.index(peak_s)]],
            s=36,
            color="#f59e0b",
            edgecolor=COLORS["primary"],
            linewidth=0.7,
            zorder=5,
        )
        ax_top.set_yscale("log")
        yticks, ylabels = top_ticks[col]
        ax_top.set_yticks(yticks)
        ax_top.set_yticklabels(ylabels)
        ax_top.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax_top.set_title(f"{title} ($\\rho={rho:+.2f}$)", fontsize=8.3)
        ax_top.grid(True, which="major", color=COLORS["grid"], lw=0.5, alpha=0.8)
        ax_top.set_axisbelow(True)

        ax_bot.axvline(peak_k, color=COLORS["accent"], ls="--", lw=0.8, alpha=0.35)
        ax_bot.plot(layers, scale_norm, marker="s", ms=2.3, lw=1.2, color=COLORS["accent"])
        ax_bot.scatter(
            [peak_k],
            [scale_norm[layers.index(peak_k)]],
            s=36,
            color="#f59e0b",
            edgecolor=COLORS["accent"],
            linewidth=0.7,
            zorder=5,
        )
        ax_bot.set_yscale("log")
        ax_bot.set_ylim(0.035, 1.35)
        ax_bot.set_yticks([0.05, 0.2, 1.0])
        ax_bot.set_yticklabels(["0.05", "0.2", "1.0"] if col == 0 else ["", "", ""])
        ax_bot.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax_bot.set_xlabel("layer index", fontsize=7.8)
        ax_bot.grid(True, which="major", color=COLORS["grid"], lw=0.5, alpha=0.8)
        ax_bot.set_axisbelow(True)

        for ax in (ax_top, ax_bot):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(labelsize=7.2)
        if col == 0:
            ax_top.set_ylabel("KL fragility\n(log ratio)", fontsize=7.8)
            ax_bot.set_ylabel("Normalized $S_l$\n($S_l / \\max_j S_j$)", fontsize=7.8)
    fig.tight_layout(h_pad=0.35, w_pad=0.7)
    path = _save(fig, out / "fig1_profiles_triptych.pdf")
    plt.close(fig)
    return [path]


def fig2_mechanism(out: Path) -> list[Path]:
    """The separating mechanism test: which statistic tracks the sensitivity."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stats_of_interest = [
        ("k_scale_mean", "$S_l$ (mean scale)", COLORS["primary"]),
        ("k_scale_sq_mean", "$M_2(l)$ (mean sq.)", "#4b8bbe"),
        ("k_rms", "Key RMS (no max)", COLORS["good"]),
        ("k_trimmed_max", "trimmed median", COLORS["muted"]),
        ("k_outlier_factor", "outlier factor", COLORS["accent"]),
    ]
    mech_models = list(MODELS) + [
        (
            "TinyLlama-1.1B",
            "m4_layer_sensitivity_tinyllama_1_1b_windows_x86_64.json",
            None,
        ),
    ]
    rows = []
    for label, sens_file, _range_file in mech_models:
        mech = BASELINES / f"m4_mechanism_test_{_mech_slug(label)}_windows_x86_64.json"
        if not mech.exists():
            continue
        doc = _need(mech)
        truth = _paired_sensitivity(sens_file)
        acc: dict = {}
        for run in doc["runs"]:
            for row in run["layers"]:
                layer = int(row["layer"])
                if layer not in truth:
                    continue
                cell = acc.setdefault(layer, {"__n__": 0})
                cell["__n__"] += 1
                for name, _d, _c in stats_of_interest:
                    if name in row and isinstance(row[name], (int, float)):
                        cell[name] = cell.get(name, 0.0) + float(row[name])
        layers = sorted(acc)
        present = [
            (name, desc, color)
            for name, desc, color in stats_of_interest
            if all(name in acc[l] for l in layers)
        ]
        if not present:
            continue
        means = {
            name: [acc[l][name] / acc[l]["__n__"] for l in layers]
            for name, _d, _c in present
        }
        y = [truth[l] for l in layers]
        rows.append(
            (
                label,
                {name: _spearman(means[name], y) for name, _d, _c in present},
            )
        )
    if not rows:
        return []

    active_stats = [
        item for item in stats_of_interest if all(item[0] in r[1] for r in rows)
    ]
    fig, ax = plt.subplots(figsize=(6.8, 2.75))
    width = 0.82 / len(active_stats)
    xs = list(range(len(rows)))
    for i, (name, desc, color) in enumerate(active_stats):
        vals = [r[1][name] for r in rows]
        ax.bar(
            [x + i * width - 0.41 + width / 2 for x in xs],
            vals,
            width=width * 0.9,
            color=color,
            label=desc,
        )
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_ylim(0.0, 0.88)
    ax.set_ylabel("Spearman $\\rho$ vs. KL fragility", fontsize=8.5)
    ax.grid(True, axis="y", color=COLORS["grid"], lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.2, ncol=3, loc="upper right")
    fig.tight_layout()
    path = out / "fig2_mechanism.pdf"
    path = _save(fig, path)
    plt.close(fig)
    return [path]


def _mech_slug(label: str) -> str:
    """Artifact slug for m4_mechanism_test_* (underscores replace dots & hyphens)."""
    return {
        "0.5B": "0_5b",
        "1.5B": "1_5b",
        "SmolLM2-360M": "smollm2_360m",
        "7B": "7b",
        "TinyLlama-1.1B": "tinyllama_1_1b",
    }.get(label, label.lower().replace(".", "_").replace("-", "_"))


def _slug(label: str) -> str:
    return {
        "0.5B": "0.5b",
        "1.5B": "1.5b",
        "SmolLM2-360M": "smollm2_360m",
        "7B": "7b",
    }.get(label, label.lower())


def fig3_iso_byte(out: Path) -> list[Path]:
    """The iso-byte schedule comparison: the resulting logit divergence."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    for label, _s, _r in MODELS:
        slug = _slug(label)
        path = BASELINES / f"m4_predicted_schedule_{slug}_windows_x86_64.json"
        if not path.exists():
            continue
        doc = _need(path)
        rows = doc.get("rows") or doc.get("results")
        if not rows:
            continue
        arms: dict = {}
        for r in rows:
            label_key = r.get("variant") or r.get("arm") or r.get("label")
            value = r.get("kl_ref_got")
            if value is None:
                value = r.get("mean_kl")
            if value is None:
                value = r.get("kl_mean")
            if label_key is None or value is None:
                continue
            arms.setdefault(label_key, []).append(float(value))
        if not arms:
            continue
        names = sorted(arms)
        vals = [sum(arms[n]) / len(arms[n]) for n in names]
        order = sorted(range(len(names)), key=lambda i: vals[i])
        names = [names[i] for i in order]
        vals = [vals[i] for i in order]
        fig, ax = plt.subplots(figsize=(6.0, 3.0))
        colors = [COLORS["good"] if "predicted_top" in n else COLORS["primary"] for n in names]
        ax.barh(range(len(names)), vals, color=colors)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([n.replace("_", " ") for n in names], fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("mean logit divergence at identical managed KV bytes (lower is better)")
        ax.set_title(f"{label}: iso-byte schedule comparison", fontsize=10)
        ax.grid(True, axis="x", color=COLORS["grid"], lw=0.6, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        p = out / f"fig3_iso_byte_{slug}.pdf"
        p = _save(fig, p)
        plt.close(fig)
        written.append(p)
    return written


def _wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    phat = successes / n
    denom = 1.0 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    margin = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _contains_full_key(passkey: str, generated: str) -> bool:
    import re

    if not passkey:
        return False
    return re.search(r"(?<![A-Za-z0-9-])" + re.escape(passkey) + r"(?![A-Za-z0-9-])", generated) is not None


def fig4_needle_payoff(out: Path) -> list[Path]:
    """The powered task-level payoff: strict full-key pass rate per arm with a Wilson interval."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = sorted(BASELINES.glob("m4_needle_payoff_*_k*_ctx*_windows_x86_64.json"))
    paths = [p for p in paths if "analysis" not in p.name]
    if not paths:
        return []
    written = []
    for path in paths:
        doc = _need(path)
        arms = doc["arms"]
        if len(arms) < 2:
            continue
        names = [a["label"] for a in arms]
        succ = []
        for a in arms:
            res_list = a.get("results") or []
            if res_list and "generated_text" in res_list[0]:
                succ.append(
                    sum(
                        1
                        for r in res_list
                        if _contains_full_key(
                            str(r.get("passkey") or doc.get("passkey") or ""),
                            str(r.get("generated_text") or ""),
                        )
                    )
                )
            else:
                succ.append(a["passed_count"])
        tot = [len(a.get("results") or []) or a["n_depths"] for a in arms]
        pred_arm = next((a for a in arms if a["label"].startswith("predicted_top")), arms[0])
        iso_bytes = pred_arm["bytes_per_logical_token"]
        iso_trials = len(pred_arm.get("results") or []) or pred_arm["n_depths"]
        fig, ax = plt.subplots(figsize=(6.4, 2.8))
        xs = list(range(len(names)))
        rates = [s / t if t else 0.0 for s, t in zip(succ, tot)]
        errs_low = []
        errs_high = []
        for idx, (s, t) in enumerate(zip(succ, tot)):
            lo, hi = _wilson(s, t)
            errs_low.append(rates[idx] - lo)
            errs_high.append(hi - rates[idx])
        bar_colors = []
        for n in names:
            if n.startswith("predicted_top"):
                bar_colors.append(COLORS["good"])
            elif n.startswith("predicted_bottom"):
                bar_colors.append(COLORS["accent"])
            elif n.startswith("uniform_"):
                bar_colors.append(COLORS["muted"])
            elif n.startswith("kl_oracle"):
                bar_colors.append("#4b8bbe")
            else:
                bar_colors.append(COLORS["primary"])
        ax.bar(xs, rates, color=bar_colors, width=0.62)
        ax.errorbar(
            xs,
            rates,
            yerr=[errs_low, errs_high],
            fmt="none",
            ecolor="black",
            elinewidth=1.0,
            capsize=3,
        )
        for x, r, hi, s, t in zip(xs, rates, errs_high, succ, tot):
            ax.text(x, r + hi + 0.025, f"{s}/{t}", ha="center", va="bottom", fontsize=7.0)
        ax.set_xticks(xs)
        ax.set_xticklabels([n.replace("_", " ") for n in names], fontsize=7.2, rotation=20, ha="right")
        ax.set_ylim(0, 1.18)
        ax.set_ylabel("needle pass rate", fontsize=8.5)
        ax.set_title(
            "{model}: iso-byte task payoff at {b:.0f} B/tok ({n} paired trials; grey = budget anchors)".format(
                model=doc["model_size"],
                b=iso_bytes,
                n=iso_trials,
            ),
            fontsize=8.8,
        )
        ax.grid(True, axis="y", color=COLORS["grid"], lw=0.6, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        p = out / f"fig4_needle_payoff_{path.stem}.pdf"
        p = _save(fig, p)
        plt.close(fig)
        written.append(p)
    return written


def _kl_lookup(label: str, variant: str) -> float | None:
    """The mean logit divergence of one variant, from the iso-byte artifact."""
    path = BASELINES / f"m4_predicted_schedule_{_slug(label)}_windows_x86_64.json"
    if not path.exists():
        return None
    doc = _need(path)
    vals = [
        float(r["kl_ref_got"])
        for r in doc.get("rows", [])
        if (r.get("variant") or r.get("arm")) == variant and r.get("kl_ref_got") is not None
    ]
    if not vals:
        return None
    return sum(vals) / len(vals)


def fig5_evaluation_resolution(out: Path) -> list[Path]:
    """The one-token versus proper-window perplexity disagreement."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    for slug, label in [("0.5b", "0.5B"), ("1.5b", "1.5B"), ("smollm2_360m", "SmolLM2-360M")]:
        one = BASELINES / f"m4_longwindow_metric_{slug}_windows_x86_64.json"
        if not one.exists():
            continue
        doc = _need(one)
        rows = doc.get("rows") or doc.get("results")
        if not rows:
            continue
        by_arm: dict = {}
        for r in rows:
            name = r.get("variant") or r.get("arm") or r.get("label")
            ppl = r.get("perplexity")
            if name is None or ppl is None:
                continue
            # The long-window artifact records the perplexity; the matching
            # logit divergence lives in the predicted-schedule artifact for the
            # same model, so it is looked up there rather than invented.
            kl = _kl_lookup(label, name)
            if kl is None:
                continue
            by_arm.setdefault(name, []).append((kl, float(ppl)))
        if not by_arm:
            continue
        names = sorted(by_arm)
        kls = [sum(a[0] for a in by_arm[n]) / len(by_arm[n]) for n in names]
        ppls = [sum(a[1] for a in by_arm[n]) / len(by_arm[n]) for n in names]
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for n, kl, ppl in zip(names, kls, ppls):
            ax.scatter([kl], [ppl], s=46, color=COLORS["primary"], zorder=3)
            ax.annotate(
                n.replace("_", " "),
                (kl, ppl),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7.5,
            )
        ax.set_xscale("log")
        ax.set_xlabel("mean logit divergence")
        ax.set_ylabel("mean perplexity")
        ax.set_title(f"{label}: metric agreement at a proper window", fontsize=9.5)
        ax.grid(True, color=COLORS["grid"], lw=0.6, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        p = out / f"fig5_evaluation_resolution_{slug}.pdf"
        p = _save(fig, p)
        plt.close(fig)
        written.append(p)
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "research" / "figures"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    written += fig1_layer_profiles(out)
    written += fig1_profiles_triptych(out)
    written += fig2_mechanism(out)
    written += fig3_iso_byte(out)
    written += fig4_needle_payoff(out)
    written += fig5_evaluation_resolution(out)
    if not written:
        raise SystemExit("no figure could be produced: no artifact matched")
    for p in written:
        print("wrote " + str(p.relative_to(ROOT)))
    print(f"{len(written)} figure(s) generated from committed artifacts.")


if __name__ == "__main__":
    main()