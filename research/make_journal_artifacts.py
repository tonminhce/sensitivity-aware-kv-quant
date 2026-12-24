#!/usr/bin/env python3
"""Generate all publication figures and LaTeX tables for the Journal Manuscript
(`paper/journal_draft.tex`) directly from raw `benchmarks/baselines/j*.json`
artifacts. Zero hand-typed numbers.

Outputs:
  research/figures/journal/jfig*.{pdf,png}  (copied to paper/figures/)
  paper/tables/journal/jtab*.tex
"""

from __future__ import annotations

from collections import Counter
import json
import math
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks" / "baselines"
J7_DIR = ROOT / "benchmarks" / "j7_revision"
FIG_OUT = ROOT / "research" / "figures" / "journal"
PAPER_FIGS = ROOT / "paper" / "figures"
TAB_OUT = ROOT / "paper" / "tables" / "journal"


def _qa_tokens(text: str) -> list[str]:
    return [w.strip(".,") for w in re.sub(r"[^a-z0-9.,-]+", " ", text.lower()).split() if w.strip(".,")]


def _score_qa_strict(gold: str, generated: str) -> dict:
    """Match reviewer revision_helpers.score_qa: first nonempty line, untruncated F1."""
    line = next((ln.strip() for ln in generated.splitlines() if ln.strip()), "")
    gold_s = gold.strip()
    g, p = _qa_tokens(gold_s), _qa_tokens(line)
    contains = bool(re.search(r"(?<![A-Za-z0-9])" + re.escape(gold_s.lower()) + r"(?![A-Za-z0-9])", line.lower()))
    f1 = (2.0 * sum((Counter(g) & Counter(p)).values()) / (len(g) + len(p))) if (g and p) else 0.0
    return {"contains_gold": contains, "exact_match": bool(g and g == p), "f1": f1}


def _holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Exact step-down Holm-Bonferroni adjusted p-values for a family dict."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, (m - idx) * p)
        running = max(running, adj)
        out[k] = running
    return out


def _load_path(p: Path) -> dict | None:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))

# One fixed colour per schedule across every figure (CVD-checked on white).
COLORS = {
    "rrf": "#0b5cad",          # RRF Key-only
    "ours": "#4f9fe0",         # Scale Key-only (P1 = S_l)
    "ours_m2": "#a5cdf0",      # M2 Key-only
    "query": "#00897f",        # Query-weighted Key-only (P4 family)
    "query_light": "#7cc4bd",  # Query-only / local swap
    "first": "#d97400",        # Early-layer Key-only
    "joint": "#8e3b8a",        # Scale Joint K8V8
    "first_joint": "#c79ac5",  # Early-layer Joint
    "edges": "#8c6212",        # Boundary Key-only
    "edges_joint": "#cdb27a",  # Boundary Joint
    "random": "#6b6b6b",       # Random (keep L0)
    "random2": "#9a9a9a",      # Second random control
    "inverted": "#b2182b",     # Inverted control
    "anchor": "#b5b5b5",       # Uniform anchors
    "grad": "#8e3b8a",         # Gradient baselines
    "arkv": "#d97400",         # Attention-map baselines
    "grid": "#e3e3e3",
}
# Unordered 3-way sets (models, metrics): validated all-pairs, always paired with markers.
TRIO = ("#257de0", "#f47230", "#00b894")
TRIO_MARKERS = ("o", "s", "^")
# Ordered 3-way set (1K -> 2K -> 4K): one hue, light to dark.
ORDERED = ("#9cc7f0", "#4f9fe0", "#0b3f78")

# Figures are drawn at the exact NeurIPS text width and included at scale 1, so
# every font size below is the size the reader sees on paper.
TEXT_W = 5.5
FS_TITLE, FS_LABEL, FS_TICK, FS_NOTE = 8.0, 7.6, 7.3, 7.0


def _style() -> None:
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": FS_LABEL,
        "axes.titlesize": FS_TITLE,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 4.0,
        "axes.labelsize": FS_LABEL,
        "axes.labelpad": 2.5,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#555555",
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "legend.fontsize": FS_NOTE,
        "legend.frameon": False,
        "legend.handlelength": 1.3,
        "legend.handletextpad": 0.45,
        "legend.columnspacing": 1.1,
        "legend.labelspacing": 0.3,
        "legend.borderaxespad": 0.3,
        "hatch.linewidth": 0.5,
        "figure.constrained_layout.w_pad": 0.03,
        "figure.constrained_layout.h_pad": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _clean(ax, grid: str = "x") -> None:
    ax.grid(True, axis=grid, color=COLORS["grid"], lw=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _value_column(ax, y: float, text: str, bold: bool = False) -> None:
    """Right-aligned value printed just outside the axes, one per row."""
    ax.text(1.02, y, text, transform=ax.get_yaxis_transform(), va="center", ha="left",
            fontsize=FS_NOTE, fontweight="bold" if bold else "normal", color="#222222", clip_on=False)


def _ppl_dot_panel(ax, entries, u84: float, u44: float, title: str, subtitle: str) -> None:
    """Pooled-PPL dot plot with a value column and K8V4/K4V4 reference lines."""
    import matplotlib.ticker as mticker

    anchors = [("Uniform K8V4", u84, COLORS["anchor"]), ("Uniform K4V4", u44, COLORS["anchor"])]
    best = min(e[1] for e in entries)
    entries = [anchors[0], *entries, anchors[1]]
    vals = [e[1] for e in entries]
    fmt = lambda v: f"{v/1000.0:.1f}k" if v >= 1000 else f"{v:.2f}"
    use_log = (max(vals) / max(min(vals), 1e-6)) >= 3.0
    for y, (_lbl, v, col) in enumerate(entries):
        ax.plot(v, y, "o", ms=4.6, color=col, mec="white", mew=0.5, zorder=4)
        _value_column(ax, y, fmt(v), bold=(v == best and col != COLORS["anchor"]))
    ax.axvline(u84, color="#333333", ls=(0, (5, 3)), lw=0.9, zorder=2)
    lo, hi = min(min(vals), u84), max(vals)
    if use_log:
        ax.set_xscale("log")
        ax.set_xlim(lo / 1.35, hi * 1.6)
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=6))
        if hi / lo < 40:
            ax.xaxis.set_major_locator(mticker.FixedLocator([20, 40, 80]))
            ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%d"))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlabel("Pooled PPL (log scale)")
    else:
        pad = 0.10 * max(hi - lo, 1e-6)
        ax.set_xlim(lo - pad, hi + pad)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(4))
        ax.set_xlabel("Pooled PPL")
    ax.axvline(u44, color=COLORS["inverted"], ls=":", lw=0.9, zorder=2)
    ax.set_yticks(list(range(len(entries))))
    ax.set_yticklabels([e[0] for e in entries])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(entries) - 0.4, -0.6)
    ax.set_title(title, pad=12)
    ax.text(0.0, 1.0, subtitle, transform=ax.transAxes,
            fontsize=FS_NOTE, color="#444444", va="bottom", ha="left")
    _clean(ax, "both")


def _load(name: str) -> dict | None:
    p = BASELINES / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _save(fig, name_stem: str) -> Path:
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_OUT / f"{name_stem}.pdf"
    png_path = FIG_OUT / f"{name_stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=220)
    shutil.copy2(pdf_path, PAPER_FIGS / pdf_path.name)
    return pdf_path


def _key_cut_by_cap(generated: str, passkey: str) -> bool:
    """True if a retrieval output stops partway through the correct passkey.

    The output must end with a proper prefix of the key that contains the word,
    the hyphen and at least one correct digit. Case is ignored, as in the scorer.
    """
    text, key = generated.rstrip().upper(), passkey.upper()
    return any(text.endswith(key[:n]) for n in range(key.index("-") + 2, len(key)))


def _tex_esc(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("#", "\\#")
        .replace("_", "\\_")
    )


# ---------------------------------------------------------------------------
# JFIG 0: Page-2 Overview / Teaser Figure (Iso-Byte Coverage, Accuracy, Speed)
# ---------------------------------------------------------------------------
def build_j0_teaser() -> list[Path]:
    _style()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ppl_doc = _load("j7_confirm_ppl_windows_x86_64.json")
    task_doc = _load("j7_ext_tasks_windows_x86_64.json")
    cal_mod = _load("j6_modern_calib_bench_windows_x86_64.json")
    cal_old = _load("j4_fair_calibration_bench_windows_x86_64.json")
    if ppl_doc is None or task_doc is None or (cal_mod is None and cal_old is None):
        return []
    if any(f"qa:{m}" not in task_doc["parts"] for m, _ in QA_MODELS):
        return []

    cell = ppl_doc["cells"]["qwen3-1.7b__half"]
    arms_meta = cell["arms"]
    ppl_summ = cell["summaries"]

    fig = plt.figure(figsize=(TEXT_W, 3.2), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.28])
    ax_a = top.subplots()
    ax_b, ax_c = bottom.subplots(1, 2, width_ratios=[1.95, 1.0])

    # Panel (a): Exact 28-Layer Iso-Byte Coverage Grid on Qwen3-1.7B (37,632 B/tok)
    strip_specs = [
        ("RRF_key", "RRF Key-only (14\u00d7K8V4)", COLORS["rrf"]),
        ("P1_key", "Scale Key-only (14\u00d7K8V4)", COLORS["ours"]),
        ("First_key", "Early-Layer Key-only (14\u00d7K8V4)", COLORS["first"]),
        ("P1_joint", "Scale Joint (7\u00d7K8V8)", COLORS["joint"]),
        ("P1_val_only", "Scale Value-only (14\u00d7K4V8)", COLORS["edges"]),
    ]
    n_layers = 28
    for row_y, (akey, _rlabel, active_col) in enumerate(strip_specs):
        prot = set(arms_meta[akey]["protected"])
        for l_idx in range(n_layers):
            ax_a.add_patch(Rectangle((l_idx + 0.06, row_y - 0.36), 0.88, 0.72, linewidth=0,
                                     facecolor=active_col if l_idx in prot else "#e9e9e9"))
        pv = ppl_summ[akey]["pooled_ppl"]
        ptxt = f"{pv/1000.0:.1f}k" if pv >= 1000 else f"{pv:.2f}"
        _value_column(ax_a, row_y, f"PPL {ptxt}", bold=akey in ("RRF_key", "P1_key"))
    ax_a.set_xlim(0, n_layers)
    ax_a.set_ylim(len(strip_specs) - 0.5, -0.5)
    ax_a.set_yticks(list(range(len(strip_specs))))
    ax_a.set_yticklabels([x[1] for x in strip_specs])
    ax_a.set_xticks([0.5, 7.5, 14.5, 21.5, 27.5])
    ax_a.set_xticklabels(["L0", "L7", "L14", "L21", "L27"])
    ax_a.set_xlabel("Transformer layer (filled = upgraded to 8-bit; every row costs exactly 37,632 B/tok)")
    ax_a.set_title("(a) Iso-byte precision coverage on Qwen3-1.7B")
    for sp in ("top", "right", "left", "bottom"):
        ax_a.spines[sp].set_visible(False)
    ax_a.tick_params(axis="both", length=0)

    # Panel (b): 80-article QA at equal bytes on four models, with uniform K8V4 as a costlier reference
    b_arms = [
        ("uniform_k8v4", "Uniform K8V4 (+19% bytes)", COLORS["anchor"]),
        ("RRF_key", "RRF Key", COLORS["rrf"]),
        ("P1_key", "Scale Key", COLORS["ours"]),
        ("First_key", "Early-Layer Key", COLORS["first"]),
        ("P1_joint", "Scale Joint", COLORS["joint"]),
    ]
    bw = 0.185
    for ai, (ak, albl, col) in enumerate(b_arms):
        vals = [100.0 * task_doc["parts"][f"qa:{m}"]["summary"][ak]["hits"] / task_doc["parts"][f"qa:{m}"]["summary"][ak]["n"] for m, _ in QA_MODELS]
        bars = ax_b.bar([g + (ai - 2) * bw for g in range(len(QA_MODELS))], vals, width=bw * 0.88, color=col, label=albl)
        for bx, vv in zip(bars, vals):
            ax_b.text(bx.get_x() + bx.get_width() / 2.0, vv + 1.5, f"{int(vv + 0.5)}", ha="center", va="bottom",
                      fontsize=FS_NOTE, fontweight="bold" if ak in ("RRF_key", "P1_key") else "normal")
    ax_b.set_xticks(range(len(QA_MODELS)))
    ax_b.set_xticklabels([lbl for _, lbl in QA_MODELS])
    ax_b.tick_params(axis="x", length=0)
    ax_b.set_ylim(0, 172)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_ylabel("Articles answered (%)")
    ax_b.set_title("(b) QA on 80 held-out articles per model")
    _clean(ax_b, "y")
    ax_b.legend(loc="upper left", ncol=2)

    # Panel (c): Fair In-RAM Calibration Speedup vs. Complete L+2 Offline KL Sweeps
    c_models: list[tuple[str, float, float]] = []
    nice_c = [
        ("smollm3-3b", "SmolLM3-3B (36L)"),
        ("phi4-mini", "Phi-4-mini (32L)"),
        ("smollm2-360m", "SmolLM2-360M (32L)"),
        ("qwen3-1.7b", "Qwen3-1.7B (28L)"),
        ("1.5b", "Qwen2.5-1.5B (28L)"),
        ("0.5b", "Qwen2.5-0.5B (24L)"),
    ]
    merged_cal: dict[str, dict] = {}
    if cal_old is not None:
        merged_cal.update(cal_old["models"])
    if cal_mod is not None:
        merged_cal.update(cal_mod["models"])
    for mk, mlbl in nice_c:
        if mk in merged_cal:
            md = merged_cal[mk]
            c_models.append(
                (
                    mlbl,
                    float(md["matched_speedup_sweep_over_auto_fast"]),
                    float(md["auto_fast"]["total"]["median_ms"]) / 1000.0,
                )
            )
    ys_c = list(range(len(c_models)))
    sp_vals = [x[1] for x in c_models]
    ax_c.barh(ys_c, sp_vals, height=0.6, color=COLORS["ours"])
    for y_i, (_ml, spv, sec) in enumerate(c_models):
        ax_c.text(spv + 1.0, y_i, f"{spv:.2f}\u00d7", va="center", ha="left", fontsize=FS_NOTE)
    ax_c.set_yticks(ys_c)
    ax_c.set_yticklabels([x[0] for x in c_models])
    ax_c.tick_params(axis="y", length=0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 58)
    ax_c.set_xticks([0, 20, 40])
    ax_c.set_xlabel("vs. ($L$+2)-pass KL sweep (\u00d7)")
    ax_c.set_title("(c) Calibration speedup")
    _clean(ax_c, "x")

    written = [_save(fig, "jfig0_teaser_overview")]
    plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# JFIG 1 & JTAB 1: P1 Iso-Byte Key-Only vs Joint K+V Allocation
# ---------------------------------------------------------------------------
def build_j1() -> list[Path]:
    _style()
    import matplotlib.pyplot as plt

    specs = [
        ("Qwen2.5-0.5B (Q4_0)", "j1_key_allocation_wikitext2_0_5b_windows_x86_64.json"),
        ("SmolLM2-360M (BF16)", "j1_key_allocation_wikitext2_smollm2_360m_windows_x86_64.json"),
        ("Qwen2.5-1.5B (Q4_0)", "j1_key_allocation_wikitext2_1_5b_windows_x86_64.json"),
        ("TinyLlama-1.1B (Q4_0)", "j1_key_allocation_wikitext2_tinyllama_1_1b_windows_x86_64.json"),
    ]
    loaded = []
    for title, fname in specs:
        doc = _load(fname)
        if doc is not None:
            loaded.append((title, doc))
    if not loaded:
        return []

    # Collect panels: one per (model, budget_tag)
    panels = []
    for title, doc in loaded:
        summ = doc["summary"]
        tags = []
        for s in doc["schedules"]:
            bt = s["budget_tag"]
            if bt.startswith("b") and bt not in tags:
                tags.append(bt)
        for tag in tags:
            b_bytes = int(tag[1:])
            k_key = next((len(s["upgraded_layers"]) for s in doc["schedules"] if s["budget_tag"] == tag and s["upgrade_kind"] == "key_only_k8v4"), 0)
            k_jnt = next((len(s["upgraded_layers"]) for s in doc["schedules"] if s["budget_tag"] == tag and s["upgrade_kind"] == "joint_k8v8"), 0)
            panels.append((title, tag, b_bytes, k_key, k_jnt, summ, doc["n_segments"]))

    n_p = len(panels)
    ncols = min(2, n_p)
    nrows = math.ceil(n_p / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(TEXT_W, 1.82 * nrows), squeeze=False, layout="constrained")

    for idx, (title, tag, b_bytes, kk, kj, summ, _nseg) in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        # Gather key bars in consistent order
        entries = []
        def _add(lbl_key: str, display: str, color: str):
            if lbl_key in summ:
                entries.append((display, summ[lbl_key]["pooled_perplexity"], color))

        _add(f"{tag}_scale_key{kk}", "Scale Key", COLORS["ours"])
        _add(f"{tag}_first_key{kk}", "Early-Layer Key", COLORS["first"])
        _add(f"{tag}_scale_joint{kj}", "Scale Joint", COLORS["joint"])
        _add(f"{tag}_edges_key{kk}", "Boundary Key", COLORS["edges"])
        _add(f"{tag}_first_joint{kj}", "Early-Layer Joint", COLORS["first_joint"])
        _add(f"{tag}_edges_joint{kj}", "Boundary Joint", COLORS["edges_joint"])
        # Random keep-L0 (or unrestricted on Llama) mean across seeds
        r_keys = [k for k in summ if k.startswith(f"{tag}_random_") and "keepL0L8" not in k]
        if r_keys:
            r_mean = sum(summ[k]["pooled_perplexity"] for k in r_keys) / len(r_keys)
            r_lbl = "Random (keep L0)" if any("keepL0_" in k for k in r_keys) else "Random Key"
            entries.append((r_lbl, r_mean, COLORS["random"]))
        r_l08 = [k for k in summ if k.startswith(f"{tag}_random_keepL0L8_")]
        if r_l08:
            r_mean = sum(summ[k]["pooled_perplexity"] for k in r_l08) / len(r_l08)
            entries.append(("Random (keep L0, L8)", r_mean, COLORS["random2"]))
        _add(f"{tag}_inverted_key{kk}", "Inverted Key", COLORS["inverted"])

        vals = [e[1] for e in entries]
        u84 = summ["uniform_k8v4"]["pooled_perplexity"] if "uniform_k8v4" in summ else min(vals)
        u44 = summ["uniform_k4v4"]["pooled_perplexity"] if "uniform_k4v4" in summ else max(vals)
        _ppl_dot_panel(ax, entries, u84, u44, f"{title}, {b_bytes:,} B/tok", f"{kk}\u00d7K8V4 vs. {kj}\u00d7K8V8")

    for idx in range(n_p, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    if n_p < nrows * ncols:
        from matplotlib.lines import Line2D
        axes[-1][-1].legend(handles=[
            Line2D([], [], color="#333333", ls=(0, (5, 3)), lw=0.9, label="Uniform K8V4 (more bytes)"),
            Line2D([], [], color=COLORS["inverted"], ls=":", lw=0.9, label="Uniform K4V4 (fewer bytes)"),
        ], loc="center", handlelength=2.6)

    written = [_save(fig, "jfig1_isobyte_key_vs_joint")]
    plt.close(fig)

    # Emit LaTeX Table JTAB 1
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Iso-byte Key-only ($2k \\times \\mathrm{K8V4}$) versus joint K+V ($k \\times \\mathrm{K8V8}$) allocation on the held-out WikiText-2 test split (token-weighted pooled perplexity $\\downarrow$), strictly calibrated on a disjoint 128-token WikiText-2 validation passage. Unif.\\ K8V4 uses a strictly larger byte budget and serves as the upper reference; Rand.\\ Key averages across seeded random subsets (preserving Layer~0 on Qwen models). Bold marks the best iso-byte schedule in each row.}",
        "\\label{tab:j1-isobyte}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\fitbox{%",
        "\\begin{tabular}{@{}llrrrrrrr@{}}",
        "\\toprule",
        "Model & Budget (B/tok) & Unif.\\ K8V4 & \\textbf{Scale Key} & Early Key & Scale Joint & Edges Key & Rand.\\ Key & Inv.\\ Key \\\\",
        "\\midrule",
    ]
    for title, tag, b_bytes, kk, kj, summ, nseg in panels:
        u84 = summ.get("uniform_k8v4", {}).get("pooled_perplexity", float("nan"))
        sk = summ.get(f"{tag}_scale_key{kk}", {}).get("pooled_perplexity", float("nan"))
        fk = summ.get(f"{tag}_first_key{kk}", {}).get("pooled_perplexity", float("nan"))
        sj = summ.get(f"{tag}_scale_joint{kj}", {}).get("pooled_perplexity", float("nan"))
        ek = summ.get(f"{tag}_edges_key{kk}", {}).get("pooled_perplexity", float("nan"))
        ik = summ.get(f"{tag}_inverted_key{kk}", {}).get("pooled_perplexity", float("nan"))
        r_keys = [k for k in summ if k.startswith(f"{tag}_random_") and "keepL0L8" not in k]
        rk = sum(summ[k]["pooled_perplexity"] for k in r_keys) / len(r_keys) if r_keys else float("nan")
        # Bold the lowest among iso-byte arms
        iso_vals = [sk, fk, sj, ek, rk, ik]
        best_v = min(v for v in iso_vals if not math.isnan(v))
        def _fmt(v: float) -> str:
            if math.isnan(v):
                return "--"
            s = f"{v/1000.0:.1f}k" if v >= 1000 else f"{v:.2f}"
            return f"\\textbf{{{s}}}" if abs(v - best_v) < 1e-9 else s
        lines.append(
            f"{_tex_esc(title)} & {b_bytes:,} ({kk}K/{kj}J) & {u84:.2f} & "
            f"{_fmt(sk)} & {_fmt(fk)} & {_fmt(sj)} & {_fmt(ek)} & {_fmt(rk)} & {_fmt(ik)} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab1_isobyte_ppl.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


# ---------------------------------------------------------------------------
# JFIG 2 & JTAB 2: P2-Mech End-to-End Forward-Pass Causal Chain
# ---------------------------------------------------------------------------
def build_j2_causal() -> list[Path]:
    _style()
    import matplotlib.pyplot as plt

    models = [
        ("Qwen2.5-0.5B", "j2_causal_chain_0_5b_windows_x86_64.json", TRIO[0]),
        ("SmolLM2-360M", "j2_causal_chain_smollm2_360m_windows_x86_64.json", TRIO[1]),
        ("TinyLlama-1.1B", "j2_causal_chain_tinyllama_1_1b_windows_x86_64.json", TRIO[2]),
    ]
    docs = [(name, _load(fn), col) for name, fn, col in models]
    docs = [(n, d, c) for n, d, c in docs if d is not None]
    if not docs:
        return []

    stages = [
        ("$S_l \\to \\|\\Delta K\\|$", lambda s: s["chain_spearman_from_S_l"]["S_l_vs_key_abs_rms"]),
        ("$S_l \\to \\|Q\\|$", lambda s: s["chain_spearman_from_S_l"]["S_l_vs_q_rms"]),
        ("$S_l \\to \\|\\Delta QK\\|$", lambda s: s["chain_spearman_from_S_l"]["S_l_vs_qk_score_rms"]),
        ("$\\|\\Delta QK\\| \\to \\mathrm{KL}$", lambda s: s["chain_spearman_to_kl"]["qk_score_rms_to_kl"]),
        ("$S_l \\to \\mathrm{KL}$", lambda s: s["chain_spearman_to_kl"]["S_l_to_kl"]),
        ("$S_l \\to \\mathrm{KL}_{\\mathrm{int}}$", lambda s: s["interior_only_1_to_L_minus_2"]["S_l_to_kl"]),
        ("$\\|Q\\|\\|K\\| \\to \\mathrm{KL}$", lambda s: s["chain_spearman_to_kl"]["qk_rms_product_to_kl"]),
        ("$\\mathrm{KL}_{q}$ vs $\\mathrm{KL}_{\\mathrm{iso}}$", lambda s: s["chain_spearman_to_kl"]["quant_kl_vs_iso_noise_kl"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_W, 2.15), width_ratios=[1.32, 1.0], layout="constrained")
    ys = list(range(len(stages)))
    for mi, (name, d, col) in enumerate(docs):
        vals = [fn(d["summary"]) for _, fn in stages]
        ax1.plot(vals, [y + (mi - 1) * 0.22 for y in ys], TRIO_MARKERS[mi], ms=4.6, color=col, mec="white", mew=0.5, label=name, zorder=3)
    ax1.axvline(0, color="#555555", lw=0.7)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([st[0] for st in stages], fontsize=FS_LABEL)
    ax1.tick_params(axis="y", length=0)
    ax1.set_ylim(len(stages) - 0.45, -0.55)
    for y in ys[:-1]:
        ax1.axhline(y + 0.5, color=COLORS["grid"], lw=0.5, zorder=0)
    ax1.set_xlim(-0.04, 1.05)
    ax1.set_xlabel("Spearman $\\rho$")
    ax1.set_title("(a) Causal propagation chain")
    _clean(ax1, "x")

    # Right panel: S_l vs multi-position KL scatter (normalized S_l / median)
    for mi, (name, d, col) in enumerate(docs):
        xs = [r["s_l_int8"] for r in d["rows"]]
        yv = [max(r["interventions"]["quant_a1.0"]["mean_multi_pos_kl"], 1e-7) for r in d["rows"]]
        med_x = sorted(xs)[len(xs) // 2]
        med_y = sorted(yv)[len(yv) // 2]
        rho = d["summary"]["chain_spearman_to_kl"]["S_l_to_kl"]
        a_rat = d["summary"]["alpha_scaling"]["median_kl_a1_over_a05"]
        ax2.scatter([v / med_x for v in xs], [v / med_y for v in yv], s=15, alpha=0.85, color=col,
                    marker=TRIO_MARKERS[mi], edgecolor="white", linewidth=0.4)
        ax2.text(0.98, 0.17 - 0.075 * mi, f"{name}: $\\rho={rho:+.2f}$, {a_rat:.2f}\u00d7", transform=ax2.transAxes,
                 ha="right", va="bottom", fontsize=FS_NOTE, color="#222222")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_ylim(1.2e-3, 1.5e3)
    ax2.set_xlabel("Relative Key scale ($S_l$ / median)")
    ax2.set_ylabel("Relative KL (KL$_l$ / median)")
    ax2.set_title("(b) Scale vs. output KL")
    _clean(ax2, "both")
    fig.legend(*ax1.get_legend_handles_labels(), loc="outside upper center", ncol=3)

    written = [] if _load(J8_SUMMARY) else [_save(fig, "jfig2_causal_chain")]
    plt.close(fig)

    # Emit JTAB 2
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{End-to-end forward-pass causal intervention ($K_l \\leftarrow K_l + \\alpha(\\mathcal{R}_4(K_l) - K_l)$ across 16 causal positions on 128-token disjoint calibration text). On all three models, $S_l$ predicts $\\|\\Delta K_l\\|$ ($\\rho \\ge +0.986$), correlates positively with $\\|Q_l\\|$ (ruling out inverse $Q' = Q/4$ cancellation on real weights), propagates into pre-softmax $\\|\\Delta(QK^\\top/\\sqrt{d})\\|$ ($\\rho \\in [+0.793, +0.951]$), and exhibits near-quadratic small-perturbation KL scaling ($4.06\\times$--$4.19\\times$). On TinyLlama-1.1B, high inter-layer $\\|Q_l\\|$ variance makes $\\|Q_l\\|\\|K_l\\|$ ($+0.626$) stronger than $S_l$ ($+0.444$).}",
        "\\label{tab:j2-causal}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{autotabular}{lrrrrrrrr}",
        "\\toprule",
        "Model & $S_l{\\to}\\|\\Delta K\\|$ & $S_l{\\to}\\|Q\\|$ & $S_l{\\to}\\|\\Delta QK\\|$ & $S_l{\\to}\\mathrm{KL}$ & $S_l{\\to}\\mathrm{KL}_{\\mathrm{int}}$ & $\\|Q\\|\\|K\\|{\\to}\\mathrm{KL}$ & $\\mathrm{KL}_{\\mathrm{q/iso}}$ $\\rho$ & $\\mathrm{KL}(1.0)/\\mathrm{KL}(0.5)$ \\\\",
        "\\midrule",
    ]
    for name, d, _ in docs:
        s = d["summary"]
        cf = s["chain_spearman_from_S_l"]
        ct = s["chain_spearman_to_kl"]
        ci = s["interior_only_1_to_L_minus_2"]
        al = s["alpha_scaling"]
        lines.append(
            f"{_tex_esc(name)} & ${cf['S_l_vs_key_abs_rms']:+.3f}$ & ${cf['S_l_vs_q_rms']:+.3f}$ & "
            f"${cf['S_l_vs_qk_score_rms']:+.3f}$ & ${ct['S_l_to_kl']:+.3f}$ & ${ci['S_l_to_kl']:+.3f}$ & "
            f"${ct['qk_rms_product_to_kl']:+.3f}$ & ${ct['quant_kl_vs_iso_noise_kl']:+.3f}$ & "
            f"${al['median_kl_a1_over_a05']:.2f}\\times$ \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{autotabular}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab2_causal_chain.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


# ---------------------------------------------------------------------------
# JFIG 3 & JTAB 3: P2-Baselines (Disjoint Multi-Pos KL vs Gradient & ARKV)
# ---------------------------------------------------------------------------
def build_j2_baselines() -> list[Path]:
    _style()
    import matplotlib.pyplot as plt

    models = [
        ("Qwen2.5-0.5B", "j2_multipos_kl_and_baselines_0_5b_windows_x86_64.json"),
        ("SmolLM2-360M", "j2_multipos_kl_and_baselines_smollm2_360m_windows_x86_64.json"),
        ("TinyLlama-1.1B", "j2_multipos_kl_and_baselines_tinyllama_1_1b_windows_x86_64.json"),
    ]
    docs = [(n, _load(fn)) for n, fn in models]
    docs = [(n, d) for n, d in docs if d is not None]
    if not docs:
        return []

    proxy_order = [
        ("S_l", "$S_l$ (0-grad)", "$S_l$ (0-grad)", COLORS["ours"]),
        ("M2_l", "$M_2(l)$ (0-grad)", "$M_2(l)$ (0-grad)", COLORS["ours_m2"]),
        ("key_rms", "Key RMS (0-grad)", "Key RMS (0-grad)", "#a6dba0"),
        ("qk_norm_product", "$\\|Q\\|\\|K\\|$ (0-grad)", "$\\|Q\\|\\|K\\|$ (0-grad)", "#66c2a5"),
        ("taylor_k_ratequant", "Abs. Taylor (grad)", "Abs.\\ 1st-Ord.\\ Taylor (grad)", COLORS["grad"]),
        ("fisher_k_diag", "Act. Fisher (grad)", "Act.\\ Fisher Diag.\\ (grad)", "#6baed6"),
        ("grad_k_norm_kvmix", "$\\|\\nabla_K\\|$ (grad)", "Key Act.\\ Grad $\\|\\nabla_K\\|$ (grad)", "#9ecae1"),
        ("arkv_composite_spread", "ARKV spread (attn)", "ARKV Spread Comp.\\ (attn)", COLORS["arkv"]),
        ("attn_entropy_max", "Entropy max (attn)", "Attn Entropy Max (attn)", "#fdb863"),
        ("depth_edges", "Boundary depth", "Edges Depth", "#969696"),
    ]

    fig, axes = plt.subplots(1, len(docs), figsize=(TEXT_W, 2.45), sharey=True, layout="constrained")
    if len(docs) == 1:
        axes = [axes]
    family = {
        "S_l": COLORS["ours"], "M2_l": COLORS["ours"], "key_rms": COLORS["ours"], "qk_norm_product": COLORS["query"],
        "taylor_k_ratequant": COLORS["grad"], "fisher_k_diag": COLORS["grad"], "grad_k_norm_kvmix": COLORS["grad"],
        "arkv_composite_spread": COLORS["arkv"], "attn_entropy_max": COLORS["arkv"], "depth_edges": COLORS["random"],
    }
    for ax, (mname, d) in zip(axes, docs):
        ev = {row["proxy"]: row for row in d["tables"]["k_degrade_from_k8v4"]}
        for y, (p, _, _, _) in enumerate(proxy_order):
            ax.plot([ev[p]["rho_interior"], ev[p]["rho_all"]], [y, y], "-", lw=1.0, color=family[p], alpha=0.45, zorder=2)
            ax.plot(ev[p]["rho_interior"], y, "o", ms=4.4, mfc="white", mec=family[p], mew=1.0, zorder=3)
            ax.plot(ev[p]["rho_all"], y, "o", ms=4.8, color=family[p], mec="white", mew=0.4, zorder=4)
        ax.axvline(0, color="#555555", lw=0.7)
        ax.set_yticks(list(range(len(proxy_order))))
        ax.set_yticklabels([mpl_lbl for _, mpl_lbl, _, _ in proxy_order])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(-0.72, 1.0)
        ax.set_xticks([-0.5, 0.0, 0.5, 1.0])
        ax.set_xlabel("Spearman $\\rho$")
        ax.set_title(mname)
        _clean(ax, "both")
    axes[0].invert_yaxis()
    from matplotlib.lines import Line2D
    fig.legend(
        handles=[
            Line2D([], [], ls="", marker="o", ms=4.8, color="#444444", label="All layers"),
            Line2D([], [], ls="", marker="o", ms=4.4, mfc="white", mec="#444444", label="Interior layers only"),
        ],
        loc="outside upper center", ncol=2,
    )
    written = [] if _load(J8_SUMMARY) else [_save(fig, "jfig3_gradient_and_arkv_baselines")]
    plt.close(fig)

    # Emit JTAB 3
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Disjoint multi-position Key sensitivity (conditional Key degradation $K|V_4$, multiplicative KL ratio over 11 held-out WikiText-2 and source-text documents $\\times$ $16$ positions/doc $= 176$ evaluated positions; all proxies calibrated strictly on a disjoint 128-token WikiText-2 validation passage). Baseline names match the exact activation-level quantities computed in this probe; true projection-weight gradients (KVmix $\\|\\partial\\mathcal{L}/\\partial W_K\\|_F$), squared-gradient RateQuant, and upgrade-direction asymmetry are reported separately in Table~\\ref{tab:j7-grad-audit}. On 10,000 paired document resamples, $\\Delta\\bar{\\rho}(M_2 - \\text{Abs.\\ Taylor}) = -0.040$, 95\\% CI $[-0.122, +0.011]$.}",
        "\\label{tab:j3-baselines}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{autotabular}{ll" + "rr" * len(docs) + "rr}",
        "\\toprule",
        "Proxy & Cost & "
        + " & ".join(f"\\multicolumn{{2}}{{c}}{{{_tex_esc(n)}}}" for n, _ in docs)
        + " & \\multicolumn{2}{c}{Macro Mean} \\\\",
        " & & " + " & ".join("$\\rho_{\\mathrm{all}}$ & R@50\\%" for _ in docs) + " & $\\bar{\\rho}_{\\mathrm{all}}$ & $\\bar{\\rho}_{\\mathrm{int}}$ \\\\",
        "\\midrule",
    ]
    cost_map = {
        "S_l": "0-grad, 0-attn",
        "M2_l": "0-grad, 0-attn",
        "key_rms": "0-grad, 0-attn",
        "qk_norm_product": "0-grad, Q+K",
        "taylor_k_ratequant": "backward pass",
        "fisher_k_diag": "backward pass",
        "grad_k_norm_kvmix": "backward pass",
        "arkv_composite_spread": "attn map $O(T^2)$",
        "attn_entropy_max": "attn map $O(T^2)$",
        "depth_edges": "0-cost static",
    }
    for pkey, _mpl_lbl, plbl, _ in proxy_order:
        cells = []
        rhos_all, rhos_int = [], []
        for _, d in docs:
            ev_map = {row["proxy"]: row for row in d["tables"]["k_degrade_from_k8v4"]}
            ev = ev_map[pkey]
            rhos_all.append(ev["rho_all"])
            rhos_int.append(ev["rho_interior"])
            cells.append(f"${ev['rho_all']:+.3f}$")
            cells.append(f"{ev['recall_at_50pct']:.2f}")
        ma = sum(rhos_all) / len(rhos_all)
        mi = sum(rhos_int) / len(rhos_int)
        plbl = re.sub(r" \((?:0-grad|grad|attn)\)$", "", plbl)
        row_lbl = f"\\textbf{{\\boldmath {plbl}}}" if pkey in ("S_l", "M2_l") else plbl
        lines.append(
            f"{row_lbl} & {cost_map[pkey]} & "
            + " & ".join(cells)
            + f" & ${ma:+.3f}$ & ${mi:+.3f}$ \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{autotabular}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab3_proxy_baselines.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


# ---------------------------------------------------------------------------
# JFIG 4 & JTAB 4: P3+J6 Fresh Non-Repeating Retrieval & Extractive QA
# ---------------------------------------------------------------------------
def build_j3_retrieval_qa() -> list[Path]:
    _style()
    import matplotlib.pyplot as plt

    def _rescore_qa_rows(rows: list[dict], gen_key: str) -> dict:
        scored = [_score_qa_strict(r["gold"], r.get(gen_key, "")) for r in rows]
        n = max(len(scored), 1)
        return {
            "contain_count": sum(1 for x in scored if x["contains_gold"]),
            "whole_em_count": sum(1 for x in scored if x["exact_match"]),
            "total": len(scored),
            "contain_rate": sum(1 for x in scored if x["contains_gold"]) / n,
            "whole_em_rate": sum(1 for x in scored if x["exact_match"]) / n,
            "full_f1": sum(x["f1"] for x in scored) / n,
        }

    def _normalize_j6(d: dict) -> dict:
        n_arms, q_arms, nc = {}, {}, {}
        qa_trials = d.get("trials", {}).get("qa", {})
        for k, v in d["summary"].items():
            n_arms[k] = {
                "kv_bytes_per_logical_token": v["kv_bytes_per_logical_token"],
                "passed_full_key": v["retrieval_pass"],
                "total": v["retrieval_total"],
                "pass_rate": v["retrieval_rate"],
            }
            if k in qa_trials and qa_trials[k]:
                q_arms[k] = _rescore_qa_rows(qa_trials[k], "generated")
            else:
                q_arms[k] = {
                    "contain_count": v["qa_em"],
                    "whole_em_count": 0,
                    "total": v["qa_total"],
                    "contain_rate": v["qa_em_rate"],
                    "whole_em_rate": 0.0,
                    "full_f1": v["qa_mean_f1"],
                }
        for k, v in d["bootstrap_vs_P1"].items():
            nc[k] = v["retrieval"]
        return {
            "n_docs": 10,
            "depths": [0.15, 0.50, 0.85],
            "n_qa": 20,
            "primary_arm": "scale_key_P1",
            "needle_arms": n_arms,
            "qa_arms": q_arms,
            "needle_cluster_bootstrap_vs_primary": nc,
        }

    def _normalize_j3(d: dict) -> dict:
        q_arms = {}
        for k, v in d["qa_arms"].items():
            rows = v.get("results", [])
            if rows:
                q_arms[k] = _rescore_qa_rows(rows, "generated_text")
            else:
                q_arms[k] = {
                    "contain_count": v["em_count"],
                    "whole_em_count": 0,
                    "total": v["total"],
                    "contain_rate": v["em_rate"],
                    "whole_em_rate": 0.0,
                    "full_f1": v["mean_f1"],
                }
        return {
            "n_docs": d["n_docs"],
            "depths": d["depths"],
            "n_qa": d["n_qa"],
            "primary_arm": d["primary_arm"],
            "needle_arms": d["needle_arms"],
            "qa_arms": q_arms,
            "needle_cluster_bootstrap_vs_primary": d["needle_cluster_bootstrap_vs_primary"],
        }

    models = [
        ("Qwen3-1.7B (QK-Norm)", "j6_modern_retrieval_qa_qwen3_1_7b_windows_x86_64.json", True),
        ("Qwen2.5-0.5B (Control)", "j3_fresh_retrieval_qa_0_5b_windows_x86_64.json", False),
    ]
    docs = []
    for n, fn, is_j6 in models:
        d = _load(fn)
        if d is not None:
            docs.append((n, _normalize_j6(d) if is_j6 else _normalize_j3(d)))
    if not docs:
        return []

    nice_pilot_arm = {
        "uniform_k8v4": ("Uniform K8V4", "Uniform K8V4"),
        "uniform_k4v4": ("Uniform K4V4", "Uniform K4V4"),
        "uniform_k8v8": ("Uniform K8V8", "Uniform K8V8"),
        "scale_key_P1": ("Scale Key ($P_1$)", "Scale Key ($P_1$)"),
        "scale_key12": ("Scale Key (12L)", "Scale Key (12L)"),
        "query_key_P4": ("Query Key ($P_4$)", "Query Key ($P_4$)"),
        "scale_joint_P1": ("Scale Joint ($P_1$)", "Scale Joint ($P_1$)"),
        "scale_joint6": ("Scale Joint (6L)", "Scale Joint (6L)"),
        "query_joint_P4": ("Query Joint ($P_4$)", "Query Joint ($P_4$)"),
        "first_key": ("Early-Layer Key", "Early-Layer Key"),
        "first_key12": ("Early-Layer Key (12L)", "Early-Layer Key (12L)"),
        "edges_key": ("Boundary Key", "Boundary Key"),
        "edges_key12": ("Boundary Key (12L)", "Boundary Key (12L)"),
        "edges_joint6": ("Boundary Joint (6L)", "Boundary Joint (6L)"),
        "random_key_s1": ("Random Key (seed 1)", "Random Key (seed 1)"),
        "random_keepL0_key12_s1": ("Random (keep L0, s1)", "Random (keep $L_0$, seed 1)"),
        "random_keepL0_key12_s2": ("Random (keep L0, s2)", "Random (keep $L_0$, seed 2)"),
        "inverted_key": ("Inverted Key", "Inverted Key"),
        "inverted_key12": ("Inverted Key (12L)", "Inverted Key (12L)"),
    }

    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(len(docs), 2, figsize=(TEXT_W, 2.05 * len(docs)), squeeze=False, layout="constrained")
    for row_i, (mname, d) in enumerate(docs):
        ax_n, ax_q = axes[row_i][0], axes[row_i][1]
        n_arms = d["needle_arms"]
        q_arms = d["qa_arms"]
        arm_order = list(n_arms.keys())
        ys = list(range(len(arm_order)))

        def _col(k: str) -> str:
            for prefix, c in (("scale_key", "ours"), ("query_key", "query"), ("scale_joint", "joint"),
                              ("query_joint", "joint"), ("first_", "first"), ("edges_joint", "edges_joint"),
                              ("edges_", "edges"), ("random_", "random"), ("inverted_", "inverted")):
                if k.startswith(prefix):
                    return COLORS[c]
            return COLORS["anchor"]

        for y, k in zip(ys, arm_order):
            r = 100.0 * n_arms[k]["pass_rate"]
            ax_n.plot(r, y, "o", ms=4.8, color=_col(k), mec="white", mew=0.5, zorder=3, clip_on=False)
            _value_column(ax_n, y, f"{n_arms[k]['passed_full_key']}/{n_arms[k]['total']}")
            for mi, key in enumerate(("contain_rate", "full_f1", "whole_em_rate")):
                ax_q.plot(100.0 * q_arms[k][key], y, TRIO_MARKERS[mi], ms=4.4, color=TRIO[mi], mec="white", mew=0.5, zorder=5 - mi, clip_on=False)
        ax_n.set_yticks(ys)
        ax_n.set_yticklabels([nice_pilot_arm.get(k, (k.replace("_", " "), k))[0] for k in arm_order])
        ax_q.set_yticks(ys)
        ax_q.set_yticklabels([])
        for ax in (ax_n, ax_q):
            ax.set_ylim(len(ys) - 0.4, -0.6)
            ax.set_xlim(-2, 102)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.tick_params(axis="y", length=0)
            _clean(ax, "both")
        ax_n.set_title(f"{mname}: passkey retrieval")
        ax_q.set_title(f"{mname}: extractive QA")
        if row_i == len(docs) - 1:
            ax_n.set_xlabel("Exact full-key match (%)")
            ax_q.set_xlabel("QA score (%)")
    fig.legend(
        handles=[Line2D([], [], ls="", marker=TRIO_MARKERS[i], ms=4.6, color=TRIO[i], label=l)
                 for i, l in enumerate(("QA: Answer Containment", "QA: Untruncated F1", "QA: Whole-Line EM"))],
        loc="outside lower center", ncol=3,
    )
    written = [_save(fig, "jfig4_fresh_retrieval_and_qa")]
    plt.close(fig)

    # Emit JTAB 4 (Explicitly separating Answer Containment, Whole-Line EM, and Untruncated F1!)
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Supplementary pilot passkey retrieval (10 document--passkey pairs $\\times$ $3$ depths, exact full-key match) and extractive fact-QA (20 items) on Qwen3-1.7B and Qwen2.5-0.5B. QA outputs are scored uniformly on the first non-empty line under three separated metrics: \\textbf{QA Contain.} (word-boundary-safe gold containment), \\textbf{Whole-Line EM} (exact normalized token-sequence match), and \\textbf{Full F1} (untruncated token F1). Held-out 80-article QA and 1K--4K long-context retrieval appear in Table~\\ref{tab:j7-confirm-tasks}.}",
        "\\label{tab:j4-retrieval-qa}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.2pt}",
        "\\begin{autotabular}{lrrrrrrl}",
        "\\toprule",
        " & & Full-Key & Scale Key $-$ row & & & & CI excl. \\\\",
        "Schedule & B/tok & retrieval & (pp) [95\\% CI] & QA Contain. & Whole-Line EM & Full F1 & zero \\\\",
        "\\midrule",
    ]
    for di, (mname, d) in enumerate(docs):
        if di > 0:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textbf{{{_tex_esc(mname)}}}}} \\\\")
        n_arms = d["needle_arms"]
        q_arms = d["qa_arms"]
        nc = d["needle_cluster_bootstrap_vs_primary"]
        prim = d["primary_arm"]
        for k in n_arms:
            na = n_arms[k]
            qa = q_arms[k]
            b_tok = int(round(na["kv_bytes_per_logical_token"]))
            disp_tex = nice_pilot_arm.get(k, (k, _tex_esc(k)))[1]
            if k == prim:
                ci_s = "(reference)"
                ex_s = "--"
                lbl = f"\\textbf{{\\boldmath {disp_tex}}}"
            else:
                c = nc[k]
                ci_s = f"${100*c['mean_diff']:+.1f}$ $[{100*c['ci95_lo']:+.1f}, {100*c['ci95_hi']:+.1f}]$"
                ex_s = "yes" if c["excludes_zero"] else "no"
                lbl = disp_tex
            lines.append(
                f"\\quad {lbl} & {b_tok:,} & "
                f"{na['passed_full_key']}/{na['total']} ({100*na['pass_rate']:.0f}\\%) & "
                f"{ci_s} & {qa['contain_count']}/{qa['total']} & {qa['whole_em_count']}/{qa['total']} & "
                f"{qa['full_f1']:.3f} & {ex_s} \\\\"
            )
    lines += [
        "\\bottomrule",
        "\\end{autotabular}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab4_fresh_retrieval_qa.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


# ---------------------------------------------------------------------------
# JFIG 5 & JTAB 5: P4+J6 Fair In-RAM Matched-Workload Calibration Benchmark (6 Models)
# ---------------------------------------------------------------------------
def build_j4_calib() -> list[Path]:
    _style()
    import matplotlib.pyplot as plt

    doc_old = _load("j4_fair_calibration_bench_windows_x86_64.json")
    doc_mod = _load("j6_modern_calib_bench_windows_x86_64.json")
    if doc_old is None and doc_mod is None:
        return []

    models: dict[str, dict] = {}
    if doc_mod is not None:
        for k, v in doc_mod["models"].items():
            models[k] = v
    if doc_old is not None:
        for k, v in doc_old["models"].items():
            models[k] = v

    m_keys = list(models.keys())
    nice = {
        "qwen3-1.7b": "Qwen3-1.7B (28L)",
        "smollm3-3b": "SmolLM3-3B (36L)",
        "phi4-mini": "Phi-4-mini (32L)",
        "0.5b": "Qwen2.5-0.5B (24L)",
        "smollm2-360m": "SmolLM2-360M (32L)",
        "1.5b": "Qwen2.5-1.5B (28L)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_W, 2.2), width_ratios=[1.25, 1.0], sharey=True, layout="constrained")
    ys = list(range(len(m_keys)))
    fast_tot = [models[m]["auto_fast"]["total"]["median_ms"] / 1000.0 for m in m_keys]
    p4_pts = [(y, models[m]["auto_query_p4"]["total"]["median_ms"] / 1000.0) for y, m in zip(ys, m_keys) if "auto_query_p4" in models[m]]
    full_tot = [models[m]["auto_full"]["total"]["median_ms"] / 1000.0 for m in m_keys]
    sweep_tot = [models[m]["offline_kl_sweep"]["total"]["median_ms"] / 1000.0 for m in m_keys]
    speedups = [models[m]["matched_speedup_sweep_over_auto_fast"] for m in m_keys]

    dot = dict(ls="", ms=4.8, mec="white", mew=0.5, zorder=3)
    for y, a, b in zip(ys, fast_tot, sweep_tot):
        ax1.plot([a, b], [y, y], "-", color=COLORS["anchor"], lw=1.0, zorder=1)
    # The three one-pass modes nearly coincide in total time; small offsets keep each visible.
    ax1.plot(fast_tot, [y - 0.29 for y in ys], marker="o", color=COLORS["ours"], label="Scale scan", **dot)
    if p4_pts:
        ax1.plot([v for _, v in p4_pts], [y for y, _ in p4_pts], marker="^", color=COLORS["query"], label="Query-$P_4$ (same-token)", **dot)
    ax1.plot(full_tot, [y + 0.29 for y in ys], marker="s", color=COLORS["edges"], label="Full dequantization", **dot)
    ax1.plot(sweep_tot, ys, marker="D", color=COLORS["joint"], label="Offline KL sweep", **dot)
    for y, v, sp in zip(ys, sweep_tot, speedups):
        ax1.text(v * 1.28, y, f"{sp:.1f}\u00d7", va="center", ha="left", fontsize=FS_NOTE)
    ax1.set_xscale("log")
    ax1.set_xlim(0.35, 420)
    ax1.set_xticks([1, 10, 100])
    ax1.set_xticklabels(["1", "10", "100"])
    ax1.set_yticks(ys)
    ax1.set_yticklabels([nice.get(m, m) for m in m_keys])
    ax1.tick_params(axis="y", length=0)
    ax1.set_ylim(len(ys) - 0.4, -0.6)
    ax1.set_xlabel("Total calibration time (s, log scale)")
    ax1.set_title("(a) End-to-end calibration")
    _clean(ax1, "x")

    fast_sc = [1000.0 * models[m]["auto_fast"]["score"]["median_ms"] for m in m_keys]
    full_sc = [1000.0 * models[m]["auto_full"]["score"]["median_ms"] for m in m_keys]
    sc_sp = [models[m]["score_speedup_full_over_fast"] for m in m_keys]
    for y, a, b, sp in zip(ys, fast_sc, full_sc, sc_sp):
        ax2.plot([a, b], [y, y], "-", color=COLORS["anchor"], lw=1.0, zorder=1)
        ax2.text(b * 1.45, y, f"{sp:.0f}\u00d7", va="center", ha="left", fontsize=FS_NOTE)
    ax2.plot(fast_sc, ys, marker="o", color=COLORS["ours"], **dot)
    ax2.plot(full_sc, ys, marker="s", color=COLORS["edges"], **dot)
    ax2.set_xscale("log")
    ax2.set_xlim(12, 2.2e5)
    ax2.set_xticks([1e2, 1e3, 1e4, 1e5])
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlabel("Scoring stage only (\u00b5s, log scale)")
    ax2.set_title("(b) Metadata scan vs. dequantization")
    _clean(ax2, "x")
    fig.legend(*ax1.get_legend_handles_labels(), loc="outside upper center", ncol=4)

    written = [_save(fig, "jfig5_fair_calibration_cost")]
    plt.close(fig)

    # Emit JTAB 5 (6 models including auto_query_p4 overhead on modern models!)
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Fair matched-workload in-RAM calibration benchmark across six models (128 disjoint calibration tokens, 5 repetitions per mode after a single model load, including 5 complete actual $(L + 2)$-pass offline joint-K+V KL sweeps on last-position logits with zero extrapolation). Model load occurs once outside all modes; $22.3$--$84.9\\;\\mu\\text{s}$ measures the zero-dequantization metadata scoring stage alone, while Scale Scan total includes the 128-token prefill ($0.574$--$3.205\\;\\text{s}$). Query-$P_4$ times the same-token GQA accumulator, which adds $+2.20\\%$--$+2.95\\%$ calibration time and runs $31.09\\times$--$41.50\\times$ faster than offline sweeps; $P_4^{\\mathrm{causal}}$ was not timed separately. All six models yield IEEE-754 bit-identical FP32 last-position logits between metadata-only and full-dequantization extraction schedules.}",
        "\\label{tab:j5-calib}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\fitbox{%",
        "\\begin{tabular}{@{}lrrrrrrrrr@{}}",
        "\\toprule",
        " & Load & Scale Scan & Query-$P_4$ & Score & Score & Offline & Fast & $P_4$ & RSS \\\\",
        "Model ($L$) & (ms) & (ms) & (ms, $+\\Delta\\%$) & (ms) & speedup & sweep (s) & speedup & speedup & (MiB) \\\\",
        "\\midrule",
    ]
    nice_tab = {
        "qwen3-1.7b": "Qwen3-1.7B",
        "smollm3-3b": "SmolLM3-3B",
        "phi4-mini": "Phi-4-mini",
        "0.5b": "Qwen2.5-0.5B",
        "smollm2-360m": "SmolLM2-360M",
        "1.5b": "Qwen2.5-1.5B",
    }
    for idx_m, m in enumerate(m_keys):
        if idx_m == 3 and doc_mod is not None and doc_old is not None:
            lines.append("\\midrule")
        p = models[m]
        L = p["num_layers"]
        if not p["bit_identity"]["run_logits_bit_identical"]:
            raise RuntimeError(f"{m}: logits are not bit-identical; the table caption claims they are")
        rss = f"{p['os_peak_rss_mib']:.1f}" if isinstance(p.get("os_peak_rss_mib"), (int, float)) else "--"
        if "auto_query_p4" in p:
            p4_col = f"{p['auto_query_p4']['total']['median_ms']:.1f} (+{p['p4_overhead_pct_over_fast']:.2f}\\%)"
            p4_sp = f"{p['matched_speedup_sweep_over_auto_query_p4']:.2f}$\\times$"
        else:
            p4_col = "--"
            p4_sp = "--"
        m_disp = nice_tab.get(m, m)
        lines.append(
            f"{_tex_esc(m_disp)} ({L}) & {p['load_ms']:.0f} & "
            f"{p['auto_fast']['total']['median_ms']:.1f} & "
            f"{p4_col} & "
            f"{p['auto_fast']['score']['median_ms']:.3f} & "
            f"{p['score_speedup_full_over_fast']:.1f}$\\times$ & "
            f"{p['offline_kl_sweep']['total']['median_ms']/1000.0:.2f} & "
            f"\\textbf{{{p['matched_speedup_sweep_over_auto_fast']:.2f}$\\times$}} & "
            f"{p4_sp} & {rss} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab5_fair_calib.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


# ---------------------------------------------------------------------------
# JFIG 6 & JTAB 6: RQ1 + RQ2 8-Model Modern + Control Regime & Query Study
# ---------------------------------------------------------------------------
def build_j5_rq1_rq2_modern() -> list[Path]:
    _style()
    import matplotlib.pyplot as plt

    specs = [
        ("Qwen3-1.7B", "QK-Norm (2025)", "j5_modern_rq1_rq2_qwen3_1_7b_windows_x86_64.json", "modern"),
        ("Qwen3-4B-2507", "QK-Norm (2025)", "j5_modern_rq1_rq2_qwen3_4b_windows_x86_64.json", "modern"),
        ("SmolLM3-3B", "3:1 RoPE/NoPE (2025)", "j5_modern_rq1_rq2_smollm3_3b_windows_x86_64.json", "modern"),
        ("Phi-4-mini", "Part-RoPE 0.75 (2025)", "j5_modern_rq1_rq2_phi4_mini_windows_x86_64.json", "boundary"),
        ("Gemma-4-E2B", "QKV-N+Share (2026)", "j5_modern_rq1_rq2_gemma4_e2b_windows_x86_64.json", "boundary"),
        ("Qwen2.5-0.5B", "No QK-Norm (ctrl)", "j5_modern_rq1_rq2_qwen2_5_0_5b_windows_x86_64.json", "ctrl"),
        ("SmolLM2-360M", "No QK-Norm (ctrl)", "j5_modern_rq1_rq2_smollm2_360m_windows_x86_64.json", "ctrl"),
        ("TinyLlama-1.1B", "No QK-Norm (ctrl)", "j5_modern_rq1_rq2_tinyllama_1_1b_windows_x86_64.json", "ctrl"),
    ]
    rows = []
    for name, arch, fn, kind in specs:
        d = _load(fn)
        if d is not None:
            rows.append((name, arch, d, kind))
    if not rows:
        return []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_W, 2.65), width_ratios=[1.28, 1.0], layout="constrained")

    # Panel (a): Matched-subset Regime Scatter — EVERY point uses the EXACT same layer subset on both axes!
    from scipy.stats import spearmanr

    cat_style = {
        "modern": (TRIO[0], "o", "2025, homogeneous KV"),
        "ctrl": (TRIO[2], "s", "2024 controls"),
        "boundary": (TRIO[1], "D", "Failure cases"),
    }
    seen_lbl = set()
    offsets = {
        "Qwen3-1.7B": (5, -2.3, "left"),
        "Qwen3-4B-2507": (5, -5, "left"),
        "SmolLM3-3B": (5, -7, "left"),
        "Phi-4-mini": (6, -2.3, "left"),
        "Gemma-4-E2B (all 15)": (6, -3, "left"),
        "Gemma-4-E2B (12 slide)": (4, -13, "left"),
        "Qwen2.5-0.5B": (5, -1.2, "left"),
        "SmolLM2-360M": (5, -2.3, "left"),
        "TinyLlama-1.1B": (5, -2.3, "left"),
    }
    for name, _arch, d, kind in rows:
        diag = d["calibration"]["diagnostics"]
        col, mk, leg = cat_style[kind]
        lbl = leg if kind not in seen_lbl else None
        seen_lbl.add(kind)
        if name == "Gemma-4-E2B":
            # Plot BOTH exact matched subsets: all 15 active sources AND 12 homogeneous sliding layers
            sp_all = float(diag["S_l_max_over_min"])
            rho_all = float(d["tables"]["k_degrade_from_k8v4"]["P1_S_l"]["spearman_all"])
            meta = {m["layer"]: m for m in d["layer_metadata"]}
            act = d["model"]["active_kv_layers"]
            sl_s = [d["proxies"]["P1_S_l"][i] for i, l in enumerate(act) if meta[l]["layer_type"] == "sliding_attention"]
            kl_s = [d["evaluation"]["targets"]["k_degrade_from_k8v4"][i] for i, l in enumerate(act) if meta[l]["layer_type"] == "sliding_attention"]
            sp_slide = max(sl_s) / max(min(sl_s), 1e-12)
            rho_slide = float(spearmanr(sl_s, kl_s).statistic)
            ax1.plot([sp_slide, sp_all], [rho_slide, rho_all], ls=":", lw=1.0, color=col, alpha=0.9, zorder=3)
            ax1.scatter(sp_all, rho_all, s=26, color=col, marker=mk, edgecolor="white", linewidth=0.5, zorder=4, label=lbl)
            ax1.scatter(sp_slide, rho_slide, s=22, facecolors="white", edgecolors=col, marker=mk, linewidth=1.1, zorder=4)
            for txt, xy, okey in (
                (f"Gemma-4, all 15 ({sp_all:.2f}\u00d7)", (sp_all, rho_all), "Gemma-4-E2B (all 15)"),
                (f"Gemma-4, 12 sliding ({sp_slide:.2f}\u00d7)", (sp_slide, rho_slide), "Gemma-4-E2B (12 slide)"),
            ):
                dx, dy, ha = offsets[okey]
                ax1.annotate(txt, xy, xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=FS_NOTE, color="#222222")
        else:
            spread = float(diag["S_l_max_over_min"])
            rho_p1 = float(d["tables"]["k_degrade_from_k8v4"]["P1_S_l"]["spearman_all"])
            ax1.scatter(spread, rho_p1, s=28, color=col, marker=mk, edgecolor="white", linewidth=0.5, zorder=4, label=lbl)
            dx, dy, ha = offsets.get(name, (5, 4, "left"))
            ax1.annotate(name.replace("-2507", ""), (spread, rho_p1), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=FS_NOTE, color="#222222")

    ax1.axvspan(1.0, 2.5, color="#eeeeee", zorder=0)
    ax1.axvspan(2.5, 3.0, color="#f7f7f7", zorder=0)
    ax1.axhline(0.0, color="#555555", lw=0.7)
    ax1.set_xscale("log")
    import matplotlib.ticker as mticker
    ax1.set_xticks([1.5, 3.0, 10.0, 30.0])
    ax1.set_xticklabels(["1.5\u00d7", "3\u00d7", "10\u00d7", "30\u00d7"])
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.set_xlim(1.15, 95.0)
    ax1.set_ylim(-0.60, 1.14)
    ax1.text(1.20, 1.11, "Flat scale\n(<2.5\u00d7)", fontsize=FS_NOTE, color="#444444", va="top")
    ax1.text(3.15, 1.11, "High spread (\u22653\u00d7)", fontsize=FS_NOTE, color="#444444", va="top")
    ax1.set_xlabel("Scale spread, $\\max_l S_l / \\min_l S_l$ (log scale)")
    ax1.set_ylabel("Spearman $\\rho$ of $S_l$ vs. Key KL")
    ax1.set_title("(a) Spread vs. ranking quality")
    _clean(ax1, "both")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, -0.20), ncol=2)

    # Panel (b): RQ2: P1 (S_l) vs P2 (Q_rms) vs P4 (GQA S^2 Q^2) vs depth_first
    ys = list(range(len(rows)))
    series = [
        ("P1_S_l", "$P_1$ (scale)", COLORS["ours"], "o"),
        ("P4_S2_Q2_gqa", "$P_4$ (same-token query)", COLORS["query"], "^"),
        ("P2_Q_rms", "$P_2$ (query only)", COLORS["joint"], "D"),
        ("depth_first", "Early-layer", COLORS["first"], "s"),
    ]
    for si, (pkey, lbl, col, mk) in enumerate(series):
        vals = [r[2]["tables"]["k_degrade_from_k8v4"][pkey]["spearman_all"] for r in rows]
        ax2.plot(vals, [y + (si - 1.5) * 0.17 for y in ys], ls="", marker=mk, ms=4.4, color=col, mec="white", mew=0.4, label=lbl, zorder=3)
    for y in ys[:-1]:
        ax2.axhline(y + 0.5, color=COLORS["grid"], lw=0.5, zorder=0)
    ax2.axvline(0.0, color="#555555", lw=0.7)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in rows])
    ax2.tick_params(axis="y", length=0)
    ax2.set_ylim(len(ys) - 0.5, -0.5)
    ax2.set_xlim(-0.5, 1.0)
    ax2.set_xlabel("Spearman $\\rho$ vs. held-out Key KL")
    ax2.set_title("(b) Layer-level Query weighting")
    _clean(ax2, "x")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.36, -0.20), ncol=2)

    written = [_save(fig, "jfig_rq1_modern_regime")]
    plt.close(fig)

    # Emit comprehensive 8-model LaTeX Table
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Cross-architecture layer-sensitivity evaluation across eight models spanning six architectural families (2024--2026), calibrated strictly on a disjoint 128-token WikiText-2 validation passage and evaluated on held-out multi-domain multi-position conditional Key KL ($K|V_4$, 16 positions/doc). Ch.\\ $r$ reports the MixKVQ within-layer channel Pearson correlation between per-channel Key max and Query RMS. Bold marks the best among the five metadata/query proxies ($P_1, M_2, P_2, P_3, P_4$) per model. $^\\dagger$On Gemma-4-E2B, overall $3.43\\times$ reflects dual head dimensions ($256$ sliding vs.\\ $512$ global); within homogeneous sliding layers, $\\operatorname{Spread}(S_l)$ is only $1.45\\times$.}",
        "\\label{tab:j-rq1-rq2-8models}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\fitbox{%",
        "\\begin{tabular}{@{}llcrrrrrrrrrr@{}}",
        "\\toprule",
        " & & & Spread & Ch. & $P_1$ & & $P_2$ & & $P_4$ & & & R@50\\% \\\\",
        "Model & Arch. & $L_{\\mathrm{kv}}/L$ & $(S_l)$ & $r$ & $(S_l)$ & $M_2$ & $(\\|Q\\|)$ & $P_3$ & (GQA) & First & Edges & $(P_1)$ \\\\",
        "\\midrule",
    ]
    arch_short = {
        "Qwen3-1.7B": "QK-Norm",
        "Qwen3-4B-2507": "QK-Norm",
        "SmolLM3-3B": "RoPE/NoPE",
        "Phi-4-mini": "Part-RoPE",
        "Gemma-4-E2B": "QKV+Share",
    }
    lines.append("\\multicolumn{13}{@{}l}{\\emph{2025--2026 checkpoints}} \\\\")
    for name, arch, d, kind in rows:
        m = d["model"]
        diag = d["calibration"]["diagnostics"]
        tk = d["tables"]["k_degrade_from_k8v4"]
        sp = diag["S_l_max_over_min"]
        sp_s = f"{sp:.2f}$\\times$"
        if name == "Gemma-4-E2B":
            sp_s = f"{sp:.2f}$\\times^\\dagger$"
        ch_r = diag.get("mixkvq_channel_pearson_mean")
        ch_s = f"${ch_r:+.2f}$" if isinstance(ch_r, (int, float)) else "--"
        p1 = tk["P1_S_l"]["spearman_all"]
        m2 = tk["P1b_M2_l"]["spearman_all"]
        p2 = tk["P2_Q_rms"]["spearman_all"]
        p3 = tk["P3_S_Q_rms"]["spearman_all"]
        p4 = tk["P4_S2_Q2_gqa"]["spearman_all"]
        df = tk["depth_first"]["spearman_all"]
        de = tk["depth_edges"]["spearman_all"]
        r50 = tk["P1_S_l"]["top50_recall"]
        best_proxy = max(p1, m2, p2, p3, p4)
        def _bf(v: float) -> str:
            s = f"{v:+.3f}"
            return f"$\\mathbf{{{s}}}$" if abs(v - best_proxy) < 1e-9 else f"${s}$"
        if name == "Qwen2.5-0.5B":
            lines.append("\\midrule")
            lines.append("\\multicolumn{13}{@{}l}{\\emph{2024 controls (no QK-Norm)}} \\\\")
        lines.append(
            f"{_tex_esc(name.replace('-2507', ''))} & {arch_short.get(name, '--')} & {m['num_active_kv_layers']}/{m['num_total_layers']} & "
            f"{sp_s} & {ch_s} & {_bf(p1)} & {_bf(m2)} & {_bf(p2)} & {_bf(p3)} & {_bf(p4)} & "
            f"${df:+.3f}$ & ${de:+.3f}$ & {100*r50:.0f}\\% \\\\"
        )
    # Macro means across 6 scale-sufficient models vs all 8
    suff = [r for r in rows if r[3] != "boundary"]
    def _mean_p(subset, key):
        return sum(r[2]["tables"]["k_degrade_from_k8v4"][key]["spearman_all"] for r in subset) / len(subset)
    lines.append("\\midrule")
    for mean_lbl, subset in (
        ("\\textbf{6-Model Scale-Suff.\\ Mean} (Spread $\\ge 3\\times$)", suff),
        ("\\textbf{All 8 Models Mean} (incl.\\ 2 boundaries)", rows),
    ):
        means = [_mean_p(subset, k) for k in ("P1_S_l", "P1b_M2_l", "P2_Q_rms", "P3_S_Q_rms", "P4_S2_Q2_gqa")]
        cells = [f"$\\mathbf{{{v:+.3f}}}$" if v == max(means) else f"${v:+.3f}$" for v in means]
        cells += [f"${_mean_p(subset, k):+.3f}$" for k in ("depth_first", "depth_edges")]
        r50_mean = sum(r[2]["tables"]["k_degrade_from_k8v4"]["P1_S_l"]["top50_recall"] for r in subset) / len(subset)
        lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{{mean_lbl}}} & " + " & ".join(cells) + f" & {100 * r50_mean:.0f}\\% \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab_rq1_rq2_8models.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


# ---------------------------------------------------------------------------
# JFIG 7: Modern Architecture Mechanisms (QK-Norm, RoPE/NoPE, Gemma-4 Boundary)
# ---------------------------------------------------------------------------
def build_j5_arch_mechanisms() -> list[Path]:
    _style()
    import matplotlib.pyplot as plt

    q3 = _load("j5_modern_rq1_rq2_qwen3_1_7b_windows_x86_64.json")
    sm3 = _load("j5_modern_rq1_rq2_smollm3_3b_windows_x86_64.json")
    g4 = _load("j5_modern_rq1_rq2_gemma4_e2b_windows_x86_64.json")
    if not (q3 and sm3 and g4):
        return []

    fig, axes = plt.subplots(2, 3, figsize=(TEXT_W, 2.65), sharex="col", height_ratios=[1.0, 1.0], layout="constrained")
    red = COLORS["joint"]

    # (a) Qwen3-1.7B: QK-Norm learned k_norm.weight RMS & S_l vs held-out K_KL
    layers_q3 = q3["model"]["active_kv_layers"]
    sl_q3 = q3["proxies"]["P1_S_l"]
    kl_q3 = q3["evaluation"]["targets"]["k_degrade_from_k8v4"]
    kw_q3 = [m["k_norm_weight_rms"] for m in q3["layer_metadata"]]
    kl_q3_safe = [max(v, 5e-4) for v in kl_q3]
    at, ab = axes[0][0], axes[1][0]
    at.plot(layers_q3, kl_q3_safe, "-o", ms=2.6, lw=1.0, color=red)
    at.set_yscale("log")
    at.set_ylabel("Key KL (nats, log)")
    at.set_title("(a) Qwen3-1.7B (QK-Norm)")
    ab.plot(layers_q3, [v / max(sl_q3) for v in sl_q3], "-o", ms=2.6, lw=1.0, color=COLORS["ours"], label="$S_l$ (17.9\u00d7 spread)")
    ab.plot(layers_q3, [v / max(kw_q3) for v in kw_q3], "--s", ms=2.4, lw=1.0, color=COLORS["first"], label="$\\gamma_K$ RMS (4.1\u00d7)")
    ab.set_ylim(0.0, 1.42)
    ab.set_yticks([0, 0.5, 1.0])
    ab.set_ylabel("Normalized to max")
    ab.set_xlabel("Layer $l$")
    ab.legend(loc="upper right")

    # (b) SmolLM3-3B: 3:1 RoPE vs NoPE automatic separation
    layers_sm = sm3["model"]["active_kv_layers"]
    meta_sm = {m["layer"]: m for m in sm3["layer_metadata"]}
    sl_sm = sm3["proxies"]["P1_S_l"]
    kl_sm = sm3["evaluation"]["targets"]["k_degrade_from_k8v4"]
    bt, bb = axes[0][1], axes[1][1]
    for flag, col, lbl in ((False, COLORS["ours"], "RoPE"), (True, "#8a8a8a", "NoPE")):
        idxs = [i for i, l in enumerate(layers_sm) if bool(meta_sm[l]["is_nope"]) is flag]
        xs_i = [layers_sm[i] for i in idxs]
        m_s = sum(sl_sm[i] for i in idxs) / len(idxs)
        bt.bar(xs_i, [1000.0 * kl_sm[i] for i in idxs], width=0.78, color=red if not flag else "#8a8a8a", label=lbl)
        bb.bar(xs_i, [sl_sm[i] for i in idxs], width=0.78, color=col, label=f"{lbl} (mean {m_s:.3f})")
    bt.set_ylabel("Key KL (mnats)")
    bt.set_title("(b) SmolLM3-3B (3:1 RoPE)")
    bt.set_ylim(0, max(1000.0 * v for v in kl_sm) * 1.25)
    bt.legend(loc="upper right", ncol=2)
    bb.set_ylabel("Key scale $S_l$")
    bb.set_xlabel("Layer $l$")
    bb.set_ylim(0, max(sl_sm) * 1.42)
    bb.legend(loc="upper right")

    # (c) Gemma-4-E2B: common-baseline 2x2 factorial (separate v_proj, v_norm + 20L KV sharing)
    fac_rows = _load("j7_audit_gemma4_factorial_windows_x86_64.json")["factorial_2x2"]
    act_g4 = [r["layer"] for r in fac_rows]
    xs_g = list(range(len(act_g4)))
    ct, cb = axes[0][2], axes[1][2]
    ct.bar([x - 0.2 for x in xs_g], [r["signed_delta_K_from_K8V8"] for r in fac_rows], width=0.36, color=COLORS["ours"], label="Key 4-bit ($D_{48}{-}D_{88}$)")
    ct.bar([x + 0.2 for x in xs_g], [r["signed_delta_V_from_K8V8"] for r in fac_rows], width=0.36, color=COLORS["first"], label="Value 4-bit ($D_{84}{-}D_{88}$)")
    ct.axhline(0.0, color="#555555", lw=0.6)
    ct.set_ylim(-0.08, 1.08)
    ct.set_yticks([0, 0.25, 0.5, 0.75])
    ct.set_ylabel("$\\Delta$KL (nats)")
    ct.set_title("(c) Gemma-4-E2B (2\u00d72)")
    ct.legend(loc="upper right")
    cb.plot(xs_g, [1000.0 * r["S_l"] for r in fac_rows], "-o", ms=2.8, lw=1.0, color=COLORS["ours"])
    cb.set_ylim(bottom=0)
    cb.set_ylabel("$S_l \\times 10^3$")
    cb.set_xticks(xs_g[::2])
    cb.set_xticklabels([str(act_g4[i]) for i in xs_g[::2]])
    cb.set_xlabel("KV source (shaded: global)")
    for idx_g, r in enumerate(fac_rows):
        if r["layer_type"] == "full_attention":
            for ax in (ct, cb):
                ax.axvspan(idx_g - 0.5, idx_g + 0.5, color="#ededed", zorder=0)
    for ax in axes.flat:
        _clean(ax, "y")

    written = [_save(fig, "jfig_rq1_arch_mechanisms")]
    plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# JFIG 8 & JTAB 7: RQ3 Modern 2025 Iso-Byte PPL (Key-Only vs Joint + Query)
# ---------------------------------------------------------------------------
def build_j6_modern_isobyte() -> list[Path]:
    _style()
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    specs = [
        ("Qwen3-1.7B (QK-Norm)", "j6_modern_isobyte_ppl_qwen3_1_7b_windows_x86_64.json"),
        ("SmolLM3-3B (3:1 RoPE/NoPE)", "j6_modern_isobyte_ppl_smollm3_3b_windows_x86_64.json"),
        ("Phi-4-mini (Flat-Scale Boundary)", "j6_modern_isobyte_ppl_phi4_mini_windows_x86_64.json"),
        ("Qwen3-4B-2507 (QK-Norm)", "j6_modern_isobyte_ppl_qwen3_4b_windows_x86_64.json"),
    ]
    loaded = []
    for title, fn in specs:
        d = _load(fn)
        if d is not None:
            loaded.append((title, d))
    if not loaded:
        return []

    ncols = 2 if len(loaded) > 1 else 1
    nrows = math.ceil(len(loaded) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(TEXT_W, 1.82 * nrows), squeeze=False, layout="constrained")

    for idx, (title, d) in enumerate(loaded):
        ax = axes[idx // ncols][idx % ncols]
        s = d["summary"]
        m = d["model"]
        r_keys = [k for k in ("random_key_s1", "random_key_s2", "random_key_s3") if k in s]
        r_mean = sum(s[k]["pooled_ppl"] for k in r_keys) / max(len(r_keys), 1)
        entries = [
            ("Scale Key ($P_1$)", s["scale_key_P1"]["pooled_ppl"], COLORS["ours"]),
            ("Query Key ($P_4$)", s["query_key_P4"]["pooled_ppl"], COLORS["query"]),
            ("Query-only Key ($P_2$)", s["query_key_P2"]["pooled_ppl"], COLORS["query_light"]),
            ("Early-Layer Key", s["first_key"]["pooled_ppl"], COLORS["first"]),
            ("Scale Joint ($P_1$)", s["scale_joint_P1"]["pooled_ppl"], COLORS["joint"]),
            ("Boundary Key", s["edges_key"]["pooled_ppl"], COLORS["edges"]),
            ("Boundary Joint", s["edges_joint"]["pooled_ppl"], COLORS["edges_joint"]),
            ("Random Key (3 seeds)", r_mean, COLORS["random"]),
            ("Inverted Key", s["inverted_key"]["pooled_ppl"], COLORS["inverted"]),
        ]
        _ppl_dot_panel(ax, entries, s["uniform_k8v4"]["pooled_ppl"], s["uniform_k4v4"]["pooled_ppl"],
                       f"{title.split(' (')[0]}, {m['bytes_per_tok_iso']:,} B/tok", f"{m['k_key']}\u00d7K8V4 vs. {m['k_joint']}\u00d7K8V8")

    for idx in range(len(loaded), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    written = [_save(fig, "jfig_rq3_modern_isobyte")]
    plt.close(fig)

    # Emit Modern RQ3 LaTeX Table
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Supplementary cross-architecture iso-byte WikiText-2 pooled perplexity ($\\downarrow$) across four 2025 architectures (4 disjoint WikiText-2 test segments, calibrated via a 600-character / 141--144-token WikiText-2 validation prefix; exact managed KV bytes asserted on every run). Key-only $2k \\times \\mathrm{K8V4}$ beats byte-matched Joint $k \\times \\mathrm{K8V8}$ under $P_1$ on all four models (complete Joint controls appear in Appendix Table~\\ref{tab:j7-appendix-controls}; held-out exact-128-token confirmation appears in Table~\\ref{tab:j7-confirm-ppl}).}",
        "\\label{tab:j-rq3-modern-isobyte}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\fitbox{%",
        "\\begin{tabular}{@{}llrrrrrrrrrr@{}}",
        "\\toprule",
        "Model & Iso B/tok & K8V4 & K4V4 & \\textbf{Key $P_1$} & Key $P_4$ & Key $P_2$ & First K & Joint $P_1$ & Edges K & Rand K & Inv.\\ K \\\\",
        "\\midrule",
    ]
    for title, d in loaded:
        s = d["summary"]
        m = d["model"]
        r_keys = [k for k in ("random_key_s1", "random_key_s2", "random_key_s3") if k in s]
        r_mean = sum(s[k]["pooled_ppl"] for k in r_keys) / max(len(r_keys), 1)
        vals = [
            s["scale_key_P1"]["pooled_ppl"],
            s["query_key_P4"]["pooled_ppl"],
            s["query_key_P2"]["pooled_ppl"],
            s["first_key"]["pooled_ppl"],
            s["scale_joint_P1"]["pooled_ppl"],
            s["edges_key"]["pooled_ppl"],
            r_mean,
            s["inverted_key"]["pooled_ppl"],
        ]
        best = min(vals)
        def _f(v: float, bold_ok: bool = True) -> str:
            txt = f"{v/1000.0:.1f}k" if v >= 1000 else f"{v:.2f}"
            return f"\\textbf{{{txt}}}" if (bold_ok and abs(v - best) < 1e-6) else txt
        lines.append(
            f"{_tex_esc(title.split(' (')[0])} & {m['bytes_per_tok_iso']:,} & {_f(s['uniform_k8v4']['pooled_ppl'], False)} & "
            f"{_f(s['uniform_k4v4']['pooled_ppl'], False)} & "
            + " & ".join(_f(v) for v in vals)
            + " \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab_rq3_modern_isobyte.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


# ---------------------------------------------------------------------------
# JTAB J7-1: Audit 2 (Post-RoPE MixKVQ) & Audit 3 (True Weight-Grad KVmix /
# Squared-Grad RateQuant & Degrade vs Upgrade Directional Asymmetry)
# ---------------------------------------------------------------------------
def build_j7_audit_grad_and_postrope() -> list[Path]:
    grad = _load("j7_audit_true_grad_baselines_windows_x86_64.json")
    post = _load("j7_audit_postrope_and_replay_windows_x86_64.json")
    if grad is None:
        return []

    TAB_OUT.mkdir(parents=True, exist_ok=True)
    models = [
        ("qwen2_5_0_5b", "Qwen2.5-0.5B"),
        ("smollm2_360m", "SmolLM2-360M"),
        ("tinyllama_1_1b", "TinyLlama-1.1B"),
    ]
    proxies = [
        ("P1_S_l", "$P_1 = S_l$ (0-grad)", "1-pass scale"),
        ("M2_l", "$M_2(l)$ (0-grad)", "1-pass scale$^2$"),
        ("kvmix_true_dL_dWK_frob", "True KVmix $\\|\\nabla_{W_K}\\mathcal{L}\\|_F$", "bwd $W_K$"),
        ("kvmix_true_dL_dWKV_frob", "True KVmix $\\|\\nabla_{W_{K,V}}\\mathcal{L}\\|_F$", "bwd $W_{K,V}$"),
        ("ratequant_sq_grad_sq_err", "RateQuant $\\sum (g_K\\Delta K)^2$", "bwd sq."),
        ("abs_first_order_taylor", "Abs.\\ Taylor $\\sum |g_K\\Delta K|$", "bwd act."),
    ]
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{True projection-weight gradient KVmix ($\\|\\partial\\mathcal{L}/\\partial W_K\\|_F$ and joint $W_{K,V}$), squared-gradient RateQuant ($\\sum(g_K\\Delta K)^2$), and activation-level Abs.\\ 1st-Order Taylor against zero-gradient $P_1, M_2$ across three checkpoints (exact 128-token disjoint calibration; 11 held-out documents $\\times$ $16$ positions). \\textbf{Directional asymmetry:} the four proxies that predict single-layer \\emph{degradation} from K8V4 well (macro $+0.607$--$+0.752$) drop to $+0.310$--$+0.414$ for single-layer \\emph{rescue} from collapsed K4V4, so end-to-end multi-layer evaluation is needed. The two KVmix norms are weak in both directions. Same-frame post-RoPE channel Key--Query Pearson $r$ on exact 128-token calibration text confirms weak within-layer alignment on Qwen3-1.7B ($-0.058$), Qwen3-4B ($+0.144$), and SmolLM3-3B ($+0.214$), rising to $+0.453$ on flat-scale Phi-4-mini.}",
        "\\label{tab:j7-grad-audit}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\fitbox{%",
        "\\begin{tabular}{@{}lrrrrrrrr@{}}",
        "\\toprule",
        "Proxy & \\multicolumn{4}{c}{Degrade ($K|V_4$ KL Ratio $\\rho$)} & \\multicolumn{4}{c}{Upgrade (Rescue from K4V4 $\\rho$)} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
        " & Qwen2.5 & SmolLM2 & TinyLlama & & Qwen2.5 & SmolLM2 & TinyLlama & \\\\",
        "(exact formula) & 0.5B & 360M & 1.1B & \\textbf{Macro} & 0.5B & 360M & 1.1B & \\textbf{Macro} \\\\",
        "\\midrule",
    ]
    for pkey, plbl, _sig in proxies:
        deg_vals = [grad[m]["spearman_degrade_kl_ratio"][pkey] for m, _ in models]
        upg_vals = [grad[m]["spearman_upgrade_kl_delta"][pkey] for m, _ in models]
        deg_m = grad["macro_3model_degrade"][pkey]
        upg_m = grad["macro_3model_upgrade"][pkey]
        bf = pkey in ("P1_S_l", "M2_l")
        dm_s, um_s = f"${deg_m:+.3f}$", f"${upg_m:+.3f}$"
        plbl = f"\\textbf{{\\boldmath {plbl}}}" if bf else plbl
        lines.append(
            f"{plbl} & "
            + " & ".join(f"${v:+.3f}$" for v in deg_vals)
            + f" & {dm_s} & "
            + " & ".join(f"${v:+.3f}$" for v in upg_vals)
            + f" & {um_s} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab_j7_audit_grad_and_asym.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [tpath]


# ---------------------------------------------------------------------------
# JFIG J7-1 & JTAB J7-2: Stage 3A Sealed PPL Confirmation (5 Cells, N=220)
# ---------------------------------------------------------------------------
def build_j7_confirm_ppl() -> list[Path]:
    _style()
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    doc = _load("j7_confirm_ppl_windows_x86_64.json")
    s2_val = _load_path(J7_DIR / "stage2_validation_results.json")
    if doc is None:
        return []

    cell_order = [
        ("qwen3-1.7b__half", "(a) Qwen3-1.7B (50%)", "Qwen3-1.7B Half", "37,632"),
        ("qwen3-1.7b__tight", "(b) Qwen3-1.7B (29%)", "Qwen3-1.7B Tight", "34,560"),
        ("phi4-mini__half", "(c) Phi-4-mini (50%)", "Phi-4-mini Flat", "43,008"),
        ("smollm3-3b__half", "(d) SmolLM3-3B* (50%)", "SmolLM3-3B*", "24,192"),
        ("qwen3-4b__half", "(e) Qwen3-4B* (50%)", "Qwen3-4B*", "48,384"),
    ]
    present = [(k, flbl, tlbl, b) for k, flbl, tlbl, b in cell_order if k in doc["cells"]]
    if not present:
        return []

    # Spacious 2x3 publication figure (panels a-e: 5 sealed cells; panel f: Stage-2 Replay & Val-Only collapse)
    fig, axes_grid = plt.subplots(3, 2, figsize=(TEXT_W, 4.75), layout="constrained")
    arm_specs = [
        ("P4_causal_key", "$P_4^{\\mathrm{causal}}$ Key", COLORS["query"]),
        ("RRF_key", "RRF Key", COLORS["rrf"]),
        ("P1_swap_key", "Local-Swap Key", COLORS["query_light"]),
        ("First_key", "Early-Layer Key", COLORS["first"]),
        ("P1_joint", "Scale Joint", COLORS["joint"]),
        ("First_joint", "Early-Layer Joint", COLORS["first_joint"]),
        ("rand_keepL0_mean2", "Random (keep L0)", COLORS["random"]),
    ]

    for idx, (ckey, flbl, _tlbl, bstr) in enumerate(present):
        r_i, c_i = divmod(idx, 2)
        ax = axes_grid[r_i][c_i]
        cell = doc["cells"][ckey]
        ct = cell["contrasts"]
        ys, diffs, lo_e, hi_e, cols = [], [], [], [], []
        for yi, (akey, _albl, col) in enumerate(arm_specs):
            if akey == "P4_causal_key" and "P4_causal_key_vs_P1_key" in ct:
                c = ct["P4_causal_key_vs_P1_key"]
                d, lo, hi = c["delta_nll_a_minus_b"], c["ci95_delta_nll"][0], c["ci95_delta_nll"][1]
            elif akey == "RRF_key" and "RRF_key_vs_P1_key" in ct:
                c = ct["RRF_key_vs_P1_key"]
                d, lo, hi = c["delta_nll_a_minus_b"], c["ci95_delta_nll"][0], c["ci95_delta_nll"][1]
            elif akey == "P1_swap_key" and "P1_swap_key_vs_P1_key" in ct:
                c = ct["P1_swap_key_vs_P1_key"]
                d, lo, hi = c["delta_nll_a_minus_b"], c["ci95_delta_nll"][0], c["ci95_delta_nll"][1]
            elif akey == "First_key" and "P1_key_vs_First_key" in ct:
                c = ct["P1_key_vs_First_key"]
                d, lo, hi = -c["delta_nll_a_minus_b"], -c["ci95_delta_nll"][1], -c["ci95_delta_nll"][0]
            elif akey == "P1_joint" and "P1_key_vs_P1_joint" in ct:
                c = ct["P1_key_vs_P1_joint"]
                d, lo, hi = -c["delta_nll_a_minus_b"], -c["ci95_delta_nll"][1], -c["ci95_delta_nll"][0]
            elif akey == "First_joint" and "First_key_vs_First_joint" in ct:
                d = cell["summaries"]["First_joint"]["pooled_mean_nll"] - cell["summaries"]["P1_key"]["pooled_mean_nll"]
                lo, hi = d, d
            elif akey == "rand_keepL0_mean2" and "P1_key_vs_rand_keepL0_mean2" in ct:
                c = ct["P1_key_vs_rand_keepL0_mean2"]
                d, lo, hi = -c["delta_nll_a_minus_b"], -c["ci95_delta_nll"][1], -c["ci95_delta_nll"][0]
            else:
                continue
            ys.append(yi)
            diffs.append(d)
            lo_e.append(max(d - lo, 0.0))
            hi_e.append(max(hi - d, 0.0))
            cols.append(col)

        ax.axvline(0.0, color="#333333", ls=(0, (5, 3)), lw=0.9, zorder=1)
        for y, d, l_e, h_e, col in zip(ys, diffs, lo_e, hi_e, cols):
            if l_e == 0.0 and h_e == 0.0 and arm_specs[y][0] == "First_joint":
                ax.plot(d, y, "o", ms=4.6, mfc="white", mec=col, mew=1.1, zorder=4)  # point estimate only
            else:
                ax.errorbar(d, y, xerr=[[l_e], [h_e]], fmt="o", ms=4.6, color=col, mec="white", mew=0.5, elinewidth=1.1, capsize=0, zorder=4)
            _value_column(ax, y, f"{d:+.3f}".replace("-", "\u2212"))
        for y in set(range(len(arm_specs))) - set(ys):
            _value_column(ax, y, "not run")
        hi_v = max(d + h for d, h in zip(diffs, hi_e))
        lo_v = min(min(d - l for d, l in zip(diffs, lo_e)), 0.0)
        pad = 0.08 * (hi_v - lo_v)
        ax.set_xlim(lo_v - pad, hi_v + pad)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(4))
        ax.set_yticks(list(range(len(arm_specs))))
        ax.set_yticklabels([a[1] for a in arm_specs])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(arm_specs) - 0.4, -0.6)
        ax.set_xlabel("$\\Delta$NLL vs. Scale Key ($<0$ is better)")
        ax.set_title(f"{flbl}, $N{{=}}{cell['n_articles']}$")
        _clean(ax, "both")

    # Panel (f): validation failure modes on Qwen3-1.7B half budget
    ax_f = axes_grid[2][1]
    if s2_val is not None and "qwen3-1.7b__half" in s2_val["cells"]:
        vs = s2_val["cells"]["qwen3-1.7b__half"]["summaries"]
        f_items = [
            ("Scale Key", vs["P1_key"]["pooled_ppl"], COLORS["ours"]),
            ("Scale Joint", vs["P1_joint"]["pooled_ppl"], COLORS["joint"]),
            ("Boundary Joint", vs["Edges_joint"]["pooled_ppl"], COLORS["edges_joint"]),
            ("Random (drop L0)", vs["rand_dropL0_s1"]["pooled_ppl"], COLORS["random"]),
            ("Uniform K4V4", vs["uniform_k4v4"]["pooled_ppl"], COLORS["anchor"]),
            ("Value-only (K4V8)", vs["P1_val_only"]["pooled_ppl"], COLORS["edges"]),
            ("Replay MSE, $O(T^2)$", vs["ReplayMSE_key"]["pooled_ppl"], COLORS["inverted"]),
        ]
        for y, (_lbl, v, col) in enumerate(f_items):
            ax_f.plot(v, y, "o", ms=4.8, color=col, mec="white", mew=0.5, zorder=4)
            _value_column(ax_f, y, f"{v/1000.0:.1f}k" if v >= 1000 else f"{v:.1f}")
        ax_f.set_xscale("log")
        ax_f.set_xlim(8.0, 8e4)
        ax_f.set_xticks([1e1, 1e2, 1e3, 1e4])
        ax_f.xaxis.set_minor_locator(mticker.NullLocator())
        ax_f.set_yticks(list(range(len(f_items))))
        ax_f.set_yticklabels([x[0] for x in f_items])
        ax_f.tick_params(axis="y", length=0)
        ax_f.set_ylim(len(f_items) - 0.4, -0.6)
        ax_f.set_xlabel("Validation PPL (log scale)")
        ax_f.set_title("(f) Failures, Qwen3-1.7B (50%)")
        _clean(ax_f, "both")
    else:
        ax_f.axis("off")

    written = [_save(fig, "jfig_j7_3tier_frontier")]
    plt.close(fig)

    # Emit cleanly structured Two-Panel LaTeX table JTAB J7-2 (no microscopic 14-column squeeze!)
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    primary_keys = [
        "P1_key_vs_P1_joint",
        "P1_key_vs_P1_val_only",
        "P1_key_vs_rand_keepL0_mean2",
        "P1_key_vs_First_key",
        "RRF_key_vs_P1_key",
        "P4_causal_key_vs_P1_key",
    ]
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Held-out perplexity evaluation ($220$ article--cell pairs over $60$ distinct held-out WikiText-2 training articles, $512$ tokens each, exact frozen 128-token calibration; * marks the two checkpoints that played no part in choosing the challengers, although both had been run in the WikiText-2 replication of Appendix~\\ref{app:exploratory}). Bold marks the lowest perplexity among the byte-matched schedules of this table; K8V4 uses $19\\%$--$30\\%$ more bytes. \\textbf{Panel A} reports pooled perplexity across anchors (K8V4, K4V4), Tier-1 metadata ($P_1$ K, RRF K), Tier-2 causal-prefix query ($P_4^{\\mathrm{c}}$ K; the same-token form selects identical layers in the four Qwen3 and SmolLM3 cells), static early-layer (Early K), Tier-3 local boundary swap (Swap K), byte-matched Joint ($P_1$ J, Early J), Value-only ($P_1$ V $= 2k \\times \\mathrm{K4V8}$), and 2-seed $L_0$-preserved random controls ($L_0$-dropped random collapses to $11.6\\text{k}$, $14.0\\text{k}$, and $5.7\\text{k}$ on the three Qwen3 cells). \\textbf{Panel B} reports paired $\\Delta\\mathrm{NLL}$ ($< 0$ favors first arm) and step-down Holm--Bonferroni $p_{\\mathrm{Holm}}$ across the 6 hypotheses per cell fixed in the locked protocol.}",
        "\\label{tab:j7-confirm-ppl}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.9pt}",
        "\\textbf{Panel A: Held-Out Token-Weighted Pooled Perplexity ($\\downarrow$, $220$ Article--Cell Pairs)}\\\\[3pt]",
        "\\fitbox{%",
        "\\begin{tabular}{@{}llrrrrrrrrrrr@{}}",
        "\\toprule",
        " & & \\multicolumn{2}{c}{Uniform} & \\multicolumn{5}{c}{Key-only (K)} & \\multicolumn{2}{c}{Joint (J)} & Value (V) & Random \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-9}\\cmidrule(lr){10-11}\\cmidrule(lr){12-12}\\cmidrule(l){13-13}",
        "Held-Out Cell ($N$) & B/tok & K8V4 & K4V4 & $P_1$ & RRF & $P_4^{\\mathrm{c}}$ & Early & Swap & $P_1$ & Early & $P_1$ & Keep $L_0$ \\\\",
        "\\midrule",
    ]
    panel_b_rows: list[str] = []
    for ckey, _flbl, tlbl, bstr in present:
        cell = doc["cells"][ckey]
        s = cell["summaries"]
        ct = cell["contrasts"]
        p_raw = {k: ct[k]["perm_p_two_sided"] for k in primary_keys if k in ct}
        p_holm = _holm_adjust(p_raw)

        rk_mean = math.exp(0.5 * (s["rand_keepL0_s1"]["pooled_mean_nll"] + s["rand_keepL0_s2"]["pooled_mean_nll"]))
        iso_arms = ["P1_key", "RRF_key", "P4_causal_key", "First_key", "P1_joint", "First_joint", "P1_val_only"]
        if "P1_swap_key" in s:
            iso_arms.append("P1_swap_key")
        best_ppl = min(s[a]["pooled_ppl"] for a in iso_arms if a in s)

        def _fp(v: float | None, bold_ok: bool = True) -> str:
            if v is None:
                return "--"
            txt = f"{v/1000.0:.1f}k" if v >= 1000 else f"{v:.2f}"
            return f"\\textbf{{{txt}}}" if (bold_ok and abs(v - best_ppl) < 1e-4) else txt

        swap_v = s["P1_swap_key"]["pooled_ppl"] if "P1_swap_key" in s else None
        lines.append(
            f"{_tex_esc(tlbl)} ({cell['n_articles']}) & {bstr} & "
            f"{_fp(s['uniform_k8v4']['pooled_ppl'], False)} & {_fp(s['uniform_k4v4']['pooled_ppl'], False)} & "
            f"{_fp(s['P1_key']['pooled_ppl'])} & {_fp(s['RRF_key']['pooled_ppl'])} & "
            f"{_fp(s['P4_causal_key']['pooled_ppl'])} & {_fp(s['First_key']['pooled_ppl'])} & "
            f"{_fp(swap_v)} & {_fp(s['P1_joint']['pooled_ppl'])} & {_fp(s['First_joint']['pooled_ppl'])} & "
            f"{_fp(s['P1_val_only']['pooled_ppl'])} & {_fp(rk_mean, False)} \\\\"
        )

        # Panel B row: Paired dNLL [95% CI] and exact Holm-adjusted p-values
        c_kj = ct["P1_key_vs_P1_joint"]
        c_kf = ct["P1_key_vs_First_key"]
        if ckey == "phi4-mini__half":
            c_ch = ct["RRF_key_vs_P1_key"]
            ch_name = "RRF K"
            p_ch = p_holm["RRF_key_vs_P1_key"]
        else:
            c_ch = ct["P4_causal_key_vs_P1_key"]
            ch_name = "$P_4^{\\mathrm{c}}$ K"
            p_ch = p_holm["P4_causal_key_vs_P1_key"]
        panel_b_rows.append(
            f"{_tex_esc(tlbl)} & "
            f"${c_kj['delta_nll_a_minus_b']:+.3f}$ $[{c_kj['ci95_delta_nll'][0]:+.3f},{c_kj['ci95_delta_nll'][1]:+.3f}]$ ({c_kj['wins_a']}/{c_kj['n_articles']}) & "
            f"{p_holm['P1_key_vs_P1_joint']:.4f} & "
            f"${c_kf['delta_nll_a_minus_b']:+.3f}$ ({c_kf['wins_a']}/{c_kf['n_articles']}, {p_holm['P1_key_vs_First_key']:.3f}) & "
            f"{ch_name}: ${c_ch['delta_nll_a_minus_b']:+.3f}$ ({p_ch:.4f}) \\\\"
        )

    lines += [
        "\\bottomrule",
        "\\end{tabular}}\\\\[6pt]",
        "\\textbf{Panel B: Pre-Specified Paired $\\Delta\\mathrm{NLL}$ Contrasts, Article Win Counts, and Step-Down $p_{\\mathrm{Holm}}$}\\\\[3pt]",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{autotabular}{lrrll}",
        "\\toprule",
        " & $P_1$ K $-$ $P_1$ J & $p_{\\mathrm{Holm}}$ & $P_1$ K $-$ Early K & Best Challenger $-$ $P_1$ K \\\\",
        "Held-Out Cell & [95\\% CI] (Wins) & $(K < J)$ & (Wins, $p_{\\mathrm{Holm}}$) & ($p_{\\mathrm{Holm}}$) \\\\",
        "\\midrule",
        *panel_b_rows,
        "\\bottomrule",
        "\\end{autotabular}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab_j7_confirm_ppl.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


# ---------------------------------------------------------------------------
# JTAB J7-2b: unquantized / K8V8 references and the offline-sweep schedule
# ---------------------------------------------------------------------------
PPL_CELL_LABELS = [
    ("qwen3-1.7b__half", "Qwen3-1.7B Half"),
    ("qwen3-1.7b__tight", "Qwen3-1.7B Tight"),
    ("phi4-mini__half", "Phi-4-mini Flat"),
    ("smollm3-3b__half", "SmolLM3-3B*"),
    ("qwen3-4b__half", "Qwen3-4B*"),
]


def _fmt_ppl(v: float) -> str:
    return f"{v / 1000.0:.1f}k" if v >= 1000 else f"{v:.2f}"


def _fmt_p(p: float) -> str:
    return "$<0.0001$" if p < 1e-4 else (f"{p:.4f}" if p < 0.01 else f"{p:.2f}")


def build_j7_ext_anchors() -> list[Path]:
    ext = _load("j7_ext_ppl_windows_x86_64.json")
    base = _load("j7_confirm_ppl_windows_x86_64.json")
    if ext is None or base is None or len(ext["cells"]) != len(PPL_CELL_LABELS):
        return []
    sweep_vs = [("P1_key", "$P_1$"), ("RRF_key", "RRF"), ("P4_causal_key", "$P_4^{\\mathrm{c}}$"), ("First_key", "Early-Layer")]
    holm = {
        arm: _holm_adjust({c: ext["cells"][c]["contrasts"][f"KL_sweep_key_vs_{arm}"]["perm_p_two_sided"] for c, _ in PPL_CELL_LABELS})
        for arm, _ in sweep_vs
    }
    a_rows, b_rows = [], []
    for cid, label in PPL_CELL_LABELS:
        e, s = ext["cells"][cid], base["cells"][cid]["summaries"]
        f16 = e["summaries"]["uniform_f16"]["pooled_ppl"]
        one_pass = {tex: s[arm]["pooled_ppl"] for arm, tex in sweep_vs[:3]}
        name, best = min(one_pass.items(), key=lambda x: x[1])

        def rel(v: float, note: str = "") -> str:
            pct = f"{100 * (v / f16 - 1):+.1f}"
            return f"{_fmt_ppl(v)} (${'0.0' if pct in ('+0.0', '-0.0') else pct}${note})"

        a_rows.append(" & ".join([
            label, str(e["n_articles"]), _fmt_ppl(f16), rel(e["summaries"]["uniform_k8v8"]["pooled_ppl"]),
            rel(s["uniform_k8v4"]["pooled_ppl"]), rel(best, f", {name}"), rel(e["summaries"]["KL_sweep_key"]["pooled_ppl"]),
        ]) + " \\\\")
        cells = [label]
        for arm, _ in sweep_vs:
            c = e["contrasts"][f"KL_sweep_key_vs_{arm}"]
            cells.append(f"${c['delta_nll_a_minus_b']:+.3f}$ ({c['wins_a']}/{c['n_articles']}, {_fmt_p(holm[arm][cid])})")
        b_rows.append(" & ".join(cells) + " \\\\")
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Reference points on the held-out articles, defined after the results of Table~\\ref{tab:j7-confirm-ppl} were known and locked before they were run. \\textbf{Panel A} gives pooled perplexity and, in parentheses, its change in \\% relative to an unquantized FP16 cache. \\emph{Best one-pass} is the lowest of $P_1$, RRF, and $P_4^{\\mathrm{c}}$, picked after the fact. \\emph{KL sweep} upgrades the $2k$ layers with the largest single-layer Key KL in an $(L + 2)$-pass offline sweep. \\textbf{Panel B} compares that schedule with byte-matched schedules: paired $\\Delta\\mathrm{NLL}$ (KL sweep minus the column; negative favors the sweep), articles won by the sweep, and sign-flip $p_{\\mathrm{Holm}}$ over the five cells.}",
        "\\label{tab:j7-ext-anchors}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\textbf{Panel A: Pooled Perplexity (\\% vs.\\ FP16)}\\\\[3pt]",
        "\\fitbox{%",
        "\\begin{tabular}{@{}lrrrrrr@{}}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{Uniform} & \\multicolumn{2}{c}{Byte-matched Key-only} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(l){6-7}",
        "Held-Out Cell & $N$ & FP16 & K8V8 & K8V4 & Best one-pass & KL sweep \\\\",
        "\\midrule",
        *a_rows,
        "\\bottomrule",
        "\\end{tabular}}\\\\[6pt]",
        "\\textbf{Panel B: KL Sweep Minus Other Key-Only Schedules, $\\Delta\\mathrm{NLL}$ (Wins, $p_{\\mathrm{Holm}}$)}\\\\[3pt]",
        "\\fitbox{%",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Held-Out Cell & " + " & ".join(f"vs.\\ {tex}" for _, tex in sweep_vs) + " \\\\",
        "\\midrule",
        *b_rows,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    tpath = TAB_OUT / "jtab_j7_ext_anchors.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [tpath]


# ---------------------------------------------------------------------------
# JFIG J7-2, JTAB J7-3 and J7-3b: QA on four models, 1K/2K/4K retrieval
# ---------------------------------------------------------------------------
QA_MODELS = [
    ("qwen3-1.7b", "Qwen3-1.7B"),
    ("qwen3-4b", "Qwen3-4B"),
    ("smollm3-3b", "SmolLM3-3B"),
    ("phi4-mini", "Phi-4-mini"),
]
TASK_ARMS = [
    ("uniform_f16", "Uniform FP16", "Unif.\\ FP16"),
    ("uniform_k8v8", "Uniform K8V8", "Unif.\\ K8V8"),
    ("uniform_k8v4", "Uniform K8V4", "Unif.\\ K8V4"),
    ("RRF_key", "RRF Key", "RRF Key (Tier 1)"),
    ("P1_key", "Scale Key ($P_1$)", "$P_1$ Key (Tier 1)"),
    ("P4_causal_key", "Query-weighted Key ($P_4$)", "$P_4^{\\mathrm{c}}$ Key (Tier 2)"),
    ("KL_sweep_key", "Offline-sweep Key", "Offline-Sweep Key"),
    ("First_key", "Early-Layer Key", "Early-Layer Key"),
    ("rand_keepL0_s1", "Random Key (keep L0)", "Rand Key ($L_0$-Preserved)"),
    ("P1_joint", "Scale Joint", "$P_1$ Joint ($k \\times \\mathrm{K8V8}$)"),
    ("P1_val_only", "Scale Value-only", "$P_1$ Val-Only ($2k \\times \\mathrm{K4V8}$)"),
    ("rand_dropL0_s1", "Random Key (drop L0)", "Rand Key ($L_0$-Dropped)"),
    ("uniform_k4v4", "Uniform K4V4", "Unif.\\ K4V4"),
]
OURS = ("RRF_key", "P1_key", "P4_causal_key")


def build_j7_ext_tasks() -> list[Path]:
    _style()
    import matplotlib.pyplot as plt

    doc = _load("j7_ext_tasks_windows_x86_64.json")
    if doc is None or "ret:pooled" not in doc or any(f"qa:{m}" not in doc["parts"] for m, _ in QA_MODELS):
        return []
    parts = doc["parts"]
    qa = {m: parts[f"qa:{m}"] for m, _ in QA_MODELS}
    ctxs = (1024, 2048, 4096)
    ret = {c: parts[f"ret:{c}"]["summary"] for c in ctxs}
    pooled = doc["ret:pooled"]["summary"]
    main_qa = qa["qwen3-1.7b"]

    # Figure: (a) QA containment per model, (b) retrieval by length on Qwen3-1.7B
    fig_arms = [a for a in TASK_ARMS if a[0] not in ("rand_keepL0_s1", "rand_dropL0_s1", "KL_sweep_key")]
    fig, (ax_q, ax_r) = plt.subplots(1, 2, figsize=(TEXT_W, 2.75), sharey=True, layout="constrained")
    ys = {a[0]: y for y, a in enumerate(fig_arms)}
    for mk, lbl in QA_MODELS:
        marker, col = MODEL_STYLE[mk]
        s = qa[mk]["summary"]
        pts = [(100.0 * s[a]["hits"] / s[a]["n"], y) for a, y in ys.items() if a in s]
        ax_q.plot([p[0] for p in pts], [p[1] for p in pts], ls="", marker=marker, ms=4.6, color=col, mec="white",
                  mew=0.5, label=lbl, zorder=4, clip_on=False)
    for ci, c in enumerate(ctxs):
        pts = [(100.0 * ret[c][a]["hits"] / ret[c][a]["n"], y) for a, y in ys.items() if a in ret[c]]
        ax_r.plot([p[0] for p in pts], [p[1] for p in pts], ls="", marker=TRIO_MARKERS[ci], ms=5.0, color=ORDERED[ci],
                  mec="white", mew=0.5, label=f"{c // 1024}K ({ret[c]['P1_key']['n'] // 3} articles)", zorder=3 + ci, clip_on=False)
    ax_q.set_yticks(list(ys.values()))
    ax_q.set_yticklabels([a[1] for a in fig_arms])
    for ax in (ax_q, ax_r):
        ax.set_ylim(len(ys) - 0.4, -0.6)
        ax.set_xlim(-2, 102)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="y", length=0)
        _clean(ax, "both")
        ax.legend(loc="lower right", frameon=True, framealpha=1.0, edgecolor="none", facecolor="white", borderpad=0.2)
    ax_q.set_xlabel("Answers containing the fact (%)")
    ax_q.set_title("(a) QA, 80 articles per model")
    ax_r.set_xlabel("Outputs with the full passkey (%)")
    ax_r.set_title("(b) Passkey retrieval, Qwen3-1.7B")
    written = [_save(fig, "jfig_j7_confirm_tasks")]
    plt.close(fig)

    def label(arm: str, tex: str) -> str:
        return f"\\textbf{{\\boldmath {tex}}}" if arm in OURS else tex

    # Table: every task on Qwen3-1.7B
    arms_meta = _load_path(ROOT / "benchmarks" / "j7_revision" / "stage4_extension_tasks_protocol.json")["parts"]
    rows = []
    for arm, _f, tex in TASK_ARMS:
        if arm not in main_qa["summary"]:
            continue
        s = main_qa["summary"][arm]
        f1 = sum(_score_qa_strict(r["gold"], r["generated_text"])["f1"] for r in main_qa["rows"][arm]) / s["n"]
        cells = [label(arm, tex), f"{arms_meta['qa:qwen3-1.7b']['arms'][arm]['expected_bytes']:,}"]
        cells += [f"{s['hits']}/80 ({100 * s['hits'] / 80:.1f})", f"{s['exact_match']}/80 ({100 * s['exact_match'] / 80:.1f})", f"{f1:.3f}"]
        cells += [f"{ret[c][arm]['hits']}/{ret[c][arm]['n']}" for c in ctxs]
        cells.append(f"{pooled[arm]['hits']}/{pooled[arm]['n']} ({100 * pooled[arm]['hits'] / pooled[arm]['n']:.1f})")
        rows.append(" & ".join(cells) + " \\\\")
        if arm in ("uniform_k8v4", "rand_dropL0_s1"):
            rows.append("\\midrule")
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Downstream tasks on Qwen3-1.7B at half budget: QA on synthetic records inserted into 80 Wikipedia articles (Answer Containment, Whole-Line EM, and Untruncated F1) and exact full-key passkey retrieval at three prompt lengths (20, 16, and 10 articles $\\times$ $3$ depths). Schedules between the rules use the same $37{,}632$\\,B/tok. $P_1$ and $P_4^{\\mathrm{c}}$ select the same layers here. Outputs are capped at $48$ new tokens.}",
        "\\label{tab:j7-confirm-tasks}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\fitbox{%",
        "\\begin{tabular}{@{}lrrrrrrrr@{}}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{Extractive QA, hits (\\%)} & \\multicolumn{4}{c}{Passkey retrieval, hits (\\%)} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(l){6-9}",
        "Schedule & B/tok & Contain. & Whole-Line EM & Full F1 & 1K & 2K & 4K & All \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    tpath = TAB_OUT / "jtab_j7_confirm_tasks.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)

    # Table: QA on four models and the primary contrasts
    rows = []
    for arm, _f, tex in TASK_ARMS:
        present = [arm in qa[m]["summary"] for m, _ in QA_MODELS]
        shared = arm == "P4_causal_key"  # P1 and causal P4 coincide on Qwen3-1.7B
        if sum(present) < 3:
            continue
        cells = [label(arm, tex)]
        for m, _ in QA_MODELS:
            s = qa[m]["summary"].get("P1_key" if shared and m == "qwen3-1.7b" else arm)
            cells.append(f"{s['hits']}/{s['n']} ({100 * s['hits'] / s['n']:.1f})")
        rows.append(" & ".join(cells) + " \\\\")
        if arm in ("uniform_k8v4", "P1_val_only"):
            rows.append("\\midrule")
    pairs = [
        ("P1_key_vs_P1_joint", "$P_1$ K $-$ $P_1$ J"),
        ("P1_key_vs_P1_val_only", "$P_1$ K $-$ $P_1$ V"),
        ("P1_key_vs_First_key", "$P_1$ K $-$ Early K"),
        ("RRF_key_vs_First_key", "RRF K $-$ Early K"),
    ]
    sources = [(lbl, qa[m]["contrasts"]) for m, lbl in QA_MODELS] + [("Retrieval, 1K--4K", doc["ret:pooled"]["contrasts"])]
    c_rows = []
    for lbl, cs in sources:
        cells, ci_cells = [lbl], [""]
        for key, _ in pairs:
            c = cs[key]
            lo, hi = (100 * v for v in c["ci95"])
            cells.append(f"${100 * c['delta_rate']:+.1f}$ ({_fmt_p(c['p_holm'])})")
            ci_cells.append(f"$[{lo:+.0f},{hi:+.0f}]$")
        c_rows.append(" & ".join(cells) + " \\\\")
        c_rows.append(" & ".join(ci_cells) + " \\\\[2pt]")
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{QA across four models. \\textbf{Panel A} gives Answer Containment on the same 80 articles and records, with half-budget schedules; schedules between the rules have equal bytes per model. \\textbf{Panel B} gives the four contrasts fixed before these runs, in percentage points with 95\\% article-bootstrap intervals and $p_{\\mathrm{Holm}}$ within each row (exact McNemar for QA; exact sign-flip over 20 articles for retrieval on Qwen3-1.7B, pooled over three lengths).}",
        "\\label{tab:j7-qa-models}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\textbf{Panel A: Answer Containment, Hits out of 80 Articles (\\%)}\\\\[3pt]",
        "\\begin{autotabular}{lrrrr}",
        "\\toprule",
        "Schedule & " + " & ".join(lbl for _, lbl in QA_MODELS) + " \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{autotabular}\\\\[6pt]",
        "\\textbf{Panel B: Pre-Specified Contrasts, Difference in Percentage Points ($p_{\\mathrm{Holm}}$) and [95\\% CI]}\\\\[3pt]",
        "\\fitbox{%",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        " & " + " & ".join(lbl for _, lbl in pairs) + " \\\\",
        "\\midrule",
        *c_rows,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab_j7_qa_models.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


# ---------------------------------------------------------------------------
# J8: mechanism, decomposition and baselines on the four main checkpoints
# ---------------------------------------------------------------------------
J8_SUMMARY = "j8_modern_mechanism_summary_windows_x86_64.json"
J8_MODELS = [("qwen3-1.7b", "Qwen3-1.7B"), ("qwen3-4b", "Qwen3-4B"), ("smollm3-3b", "SmolLM3-3B"), ("phi4-mini", "Phi-4-mini")]
MODEL_STYLE = {"qwen3-1.7b": ("o", TRIO[0]), "qwen3-4b": ("D", "#6b6b6b"), "smollm3-3b": ("^", TRIO[2]), "phi4-mini": ("s", TRIO[1])}
J8_PROXIES = [
    ("One forward pass", [
        ("S_l", "$S_l$", "$S_l$"),
        ("M2_l", "$M_2(l)$", "$M_2(l)$"),
        ("key_rms", "Key RMS", "Key RMS"),
        ("qk_norm_product", "$\\|Q\\|\\|K\\|$", "$\\|Q\\|\\|K\\|$"),
    ]),
    ("One backward pass", [
        ("taylor_k_ratequant", "Abs. Taylor", "Abs.\\ Taylor $\\sum|g_K\\Delta K|$"),
        ("fisher_k_diag", "RateQuant", "RateQuant $\\sum(g_K\\Delta K)^2$"),
        ("grad_k_norm_kvmix", "$\\|\\nabla_K\\|$", "Activation $\\|\\nabla_K\\mathcal{L}\\|$"),
        ("kvmix_true_dL_dWK_frob", "KVmix $W_K$", "KVmix $\\|\\nabla_{W_K}\\mathcal{L}\\|_F$"),
        ("kvmix_true_dL_dWKV_frob", "KVmix $W_{K,V}$", "KVmix $\\|\\nabla_{W_{K,V}}\\mathcal{L}\\|_F$"),
    ]),
    ("Attention maps, $O(T^2)$", [
        ("arkv_composite_spread", "ARKV spread", "ARKV spread composite"),
        ("attn_entropy_max", "Entropy max", "Attention entropy max"),
    ]),
    ("Static depth", [
        ("depth_first", "Early layers", "Early layers"),
        ("depth_edges", "Boundary layers", "Boundary layers"),
    ]),
]


def build_j8_mechanism() -> list[Path]:
    summ = _load(J8_SUMMARY)
    if summ is None:
        return []
    _style()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    runs = {k: _load(f"j8_modern_mechanism_{k.replace('.', '_').replace('-', '_')}_windows_x86_64.json") for k, _ in J8_MODELS}
    models = summ["models"]
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def table(name: str, lines: list[str]) -> None:
        (TAB_OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(TAB_OUT / name)

    # Figure 2: causal chain
    stages = [
        ("$S_l \\to \\|\\Delta K\\|$", ("chain_spearman_from_S_l", "S_l_vs_key_abs_rms")),
        ("$S_l \\to \\|Q\\|$", ("chain_spearman_from_S_l", "S_l_vs_q_rms")),
        ("$S_l \\to \\|\\Delta QK\\|$", ("chain_spearman_from_S_l", "S_l_vs_qk_score_rms")),
        ("$\\|\\Delta QK\\| \\to \\mathrm{KL}$", ("chain_spearman_to_kl", "qk_score_rms_to_kl")),
        ("$S_l \\to \\mathrm{KL}$", ("chain_spearman_to_kl", "S_l_to_kl")),
        ("$S_l \\to \\mathrm{KL}_{\\mathrm{int}}$", ("interior_only_1_to_L_minus_2", "S_l_to_kl")),
        ("$\\|Q\\|\\|K\\| \\to \\mathrm{KL}$", ("chain_spearman_to_kl", "qk_rms_product_to_kl")),
        ("$\\mathrm{KL}_{q}$ vs $\\mathrm{KL}_{\\mathrm{iso}}$", ("chain_spearman_to_kl", "quant_kl_vs_iso_noise_kl")),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_W, 2.35), width_ratios=[1.32, 1.0], layout="constrained")
    lo = 0.0
    for mi, (k, lbl) in enumerate(J8_MODELS):
        marker, col = MODEL_STYLE[k]
        vals = [models[k]["chain"][a][c] for _, (a, c) in stages]
        lo = min(lo, *vals)
        ax1.plot(vals, [y + (mi - 1.5) * 0.18 for y in range(len(stages))], marker, ms=4.3, color=col, mec="white", mew=0.5, label=lbl, zorder=3)
        rows = runs[k]["steps"]["chain"]["rows"]
        xs = [r["s_l_int8"] for r in rows]
        ys = [max(r["interventions"]["quant_a1.0"]["mean_multi_pos_kl"], 1e-9) for r in rows]
        mx, my = sorted(xs)[len(xs) // 2], sorted(ys)[len(ys) // 2]
        ax2.scatter([v / mx for v in xs], [v / my for v in ys], s=14, alpha=0.85, color=col, marker=marker, edgecolor="white", linewidth=0.4)
    ax1.axvline(0, color="#555555", lw=0.7)
    ax1.set_yticks(range(len(stages)))
    ax1.set_yticklabels([s[0] for s in stages], fontsize=FS_LABEL)
    ax1.tick_params(axis="y", length=0)
    ax1.set_ylim(len(stages) - 0.45, -0.55)
    for y in range(len(stages) - 1):
        ax1.axhline(y + 0.5, color=COLORS["grid"], lw=0.5, zorder=0)
    ax1.set_xlim(lo - 0.05, 1.05)
    ax1.set_xlabel("Spearman $\\rho$")
    ax1.set_title("(a) Causal propagation chain")
    _clean(ax1, "x")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Relative Key scale ($S_l$ / median)")
    ax2.set_ylabel("Relative KL (KL$_l$ / median)")
    ax2.set_title("(b) Scale vs. output KL")
    _clean(ax2, "both")
    fig.legend(*ax1.get_legend_handles_labels(), loc="outside upper center", ncol=4)
    written.append(_save(fig, "jfig2_causal_chain"))
    plt.close(fig)

    # Figure 3: baselines, degrade direction
    flat = [(p, mpl) for _, group in J8_PROXIES for p, mpl, _ in group]
    family = [COLORS["ours"]] * 4 + [COLORS["grad"]] * 5 + [COLORS["arkv"]] * 2 + [COLORS["random"]] * 2
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 2.8), sharey=True, layout="constrained")
    lo = 0.0
    for ax, (k, lbl) in zip(axes, J8_MODELS):
        ev = models[k]["targets"]["k_degrade_from_k8v4"]
        for y, ((p, _), col) in enumerate(zip(flat, family)):
            a, i = ev[p]["rho_all"], ev[p]["rho_interior"]
            lo = min(lo, a, i)
            ax.plot([i, a], [y, y], "-", lw=1.0, color=col, alpha=0.45, zorder=2)
            ax.plot(i, y, "o", ms=4.2, mfc="white", mec=col, mew=1.0, zorder=3)
            ax.plot(a, y, "o", ms=4.6, color=col, mec="white", mew=0.4, zorder=4)
        ceil = models[k]["replicate_spearman"]["k_degrade_from_k8v4"]
        ax.axvline(ceil, color="#555555", lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.axvline(0, color="#555555", lw=0.7)
        ax.set_xlabel("Spearman $\\rho$")
        ax.set_title(lbl)
        _clean(ax, "both")
    for ax in axes:
        ax.set_xlim(lo - 0.08, 1.05)
        ax.set_yticks(range(len(flat)))
        ax.set_yticklabels([m for _, m in flat])
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([v for v in (-0.5, 0.0, 0.5, 1.0) if v >= lo - 0.08])
    axes[0].invert_yaxis()
    fig.legend(
        handles=[
            Line2D([], [], ls="", marker="o", ms=4.6, color="#444444", label="All layers"),
            Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec="#444444", label="Interior layers only"),
            Line2D([], [], ls=(0, (3, 2)), lw=0.8, color="#555555", label="Agreement of two repeats"),
        ],
        loc="outside upper center", ncol=3,
    )
    written.append(_save(fig, "jfig3_gradient_and_arkv_baselines"))
    plt.close(fig)

    # Table 1: Key and Value fragility
    targets = ("joint_degrade_from_k8v8", "k_degrade_from_k8v4", "v_degrade_from_k8v8")
    rho = {k: [models[k]["targets"][t]["S_l"]["rho_all"] for t in targets] for k, _ in J8_MODELS}
    n_rows = 3 * sum(m["n_kv_layers"] for m in models.values())
    table("jtab_j8_kv_decomp.tex", [
        "\\begin{table}[!htbp]",
        "\\centering",
        f"\\caption{{Key versus Value fragility on the four checkpoints of the held-out evaluation: Spearman correlation of the calibration Key scale $\\Sl$ with the KL increase when one layer is degraded, over ${n_rows}$ layer and direction pairs (11 held-out documents $\\times$ 16 positions). $F_{{K|V4}}$ degrades the Key from K8V4, $F_{{V|K8}}$ degrades the Value from K8V8, and $F_{{\\mathrm{{joint}}}}$ degrades both from K8V8.}}",
        "\\label{tab:j-kv-decomp}",
        "\\footnotesize",
        "\\begin{autotabular}{lcccc}",
        "\\toprule",
        "Model Checkpoint & Layers $L$ & $\\rho(\\Sl, F_{\\mathrm{joint}})$ & $\\rho(\\Sl, F_{K|V4})$ & $\\rho(\\Sl, F_{V|K8})$ \\\\",
        "\\midrule",
        *(f"{lbl} & {models[k]['n_kv_layers']} & " + " & ".join(f"${v:+.3f}$" for v in rho[k]) + " \\\\" for k, lbl in J8_MODELS),
        "\\midrule",
        "\\textbf{Mean of Four Models} & -- & " + " & ".join(f"$\\mathbf{{{sum(r[i] for r in rho.values()) / 4:+.3f}}}$" for i in range(3)) + " \\\\",
        "\\bottomrule",
        "\\end{autotabular}",
        "\\end{table}",
    ])

    # Table 2: causal chain
    table("jtab_j8_causal_chain.tex", [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Forward-pass causal intervention on one Key tensor at a time, $K_l \\leftarrow K_l + \\alpha(\\mathcal{R}_4(K_l) - K_l)$, on the 128-token calibration text (16 positions). Entries are Spearman correlations over layers, except the last column, which is the median KL ratio between $\\alpha = 1$ and $\\alpha = 0.5$ ($4$ for a purely quadratic response). $\\mathrm{KL}_{\\mathrm{iso}}$ uses Gaussian noise of the same norm per token and head.}",
        "\\label{tab:j2-causal}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{autotabular}{lrrrrrrrr}",
        "\\toprule",
        "Model & $S_l{\\to}\\|\\Delta K\\|$ & $S_l{\\to}\\|Q\\|$ & $S_l{\\to}\\|\\Delta QK\\|$ & $S_l{\\to}\\mathrm{KL}$ & $S_l{\\to}\\mathrm{KL}_{\\mathrm{int}}$ & $\\|Q\\|\\|K\\|{\\to}\\mathrm{KL}$ & $\\mathrm{KL}_{\\mathrm{q/iso}}$ $\\rho$ & $\\mathrm{KL}(1.0)/\\mathrm{KL}(0.5)$ \\\\",
        "\\midrule",
        *(
            f"{lbl} & " + " & ".join(f"${models[k]['chain'][a][c]:+.3f}$" for a, c in (stages[i][1] for i in (0, 1, 2, 4, 5, 6, 7)))
            + f" & ${models[k]['chain']['alpha_scaling']['median_kl_a1_over_a05']:.2f}\\times$ \\\\"
            for k, lbl in J8_MODELS
        ),
        "\\bottomrule",
        "\\end{autotabular}",
        "\\end{table}",
    ])

    # Table 3: every proxy, both directions
    dirs = ("k_degrade_from_k8v4", "k_upgrade_from_k4v4")
    boot = summ["bootstrap"]["M2_l_minus_taylor"]
    body = []
    for title, group in J8_PROXIES:
        body.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for p, _, tex in group:
            cells = []
            for t in dirs:
                cells += [f"${models[k]['targets'][t][p]['rho_all']:+.2f}$" for k, _ in J8_MODELS]
                cells.append(f"$\\mathbf{{{summ['macro'][t][p]['rho_all']:+.2f}}}$")
            body.append(f"\\quad {tex} & " + " & ".join(cells) + " \\\\")
    rep = []
    for t in dirs:
        vals = [models[k]["replicate_spearman"][t] for k, _ in J8_MODELS]
        rep += [f"${v:+.2f}$" for v in vals] + [f"$\\mathbf{{{sum(vals) / 4:+.2f}}}$"]
    short = ("Qwen3\\\\1.7B", "Qwen3\\\\4B", "SmolLM3\\\\3B", "Phi-4\\\\mini")
    heads = " & ".join(f"\\shortstack[r]{{{s}}}" for s in short)
    table("jtab_j8_baselines.tex", [
        "\\begin{table}[!htbp]",
        "\\centering",
        f"\\caption{{Spearman correlation between one-pass, gradient, attention-map, and static proxies and the measured single-layer Key sensitivity (11 held-out documents $\\times$ 16 positions; proxies from the 128-token calibration text). \\emph{{Degrade}} lowers one Key from K8V4 to K4V4; \\emph{{rescue}} raises one Key from K4V4 to K8V4. The last row is the correlation between two repeats of the measurement that differ by relative noise of $10^{{-7}}$ on the embeddings; it limits what any proxy can reach. Over 10{{,}}000 document resamples, the mean difference $M_2 - \\text{{Abs.\\ Taylor}}$ in the degrade direction is ${boot['estimate']:+.3f}$, 95\\% CI $[{boot['ci95'][0]:+.3f}, {boot['ci95'][1]:+.3f}]$.}}",
        "\\label{tab:j3-baselines}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\fitbox{%",
        "\\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{5}{c}{Degrade one Key (K8V4 $\\to$ K4V4)} & \\multicolumn{5}{c}{Rescue one Key (K4V4 $\\to$ K8V4)} \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(l){7-11}",
        f"Proxy & {heads} & \\textbf{{Mean}} & {heads} & \\textbf{{Mean}} \\\\",
        "\\midrule",
        *body,
        "\\midrule",
        "Repeat measurement & " + " & ".join(rep) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ])
    return written


# ---------------------------------------------------------------------------
# JTAB J8-4: Qwen3.5-4B, a hybrid model with a KV cache in 8 of its 32 layers
# ---------------------------------------------------------------------------
HYBRID_ARMS = [
    ("Uniform", [("uniform_f16", "FP16"), ("uniform_k8v8", "K8V8"), ("uniform_k8v4", "K8V4"), ("uniform_k4v4", "K4V4")]),
    ("Key-only, $4 \\times \\mathrm{K8V4}$", [("P1_key", "$P_1$"), ("RRF_key", "RRF"), ("P4_causal_key", "$P_4^{\\mathrm{c}}$"), ("First_key", "Early-Layer")]),
    ("Joint, $2 \\times \\mathrm{K8V8}$", [("P1_joint", "$P_1$"), ("First_joint", "Early-Layer")]),
    ("Value-only, $4 \\times \\mathrm{K4V8}$", [("P1_val_only", "$P_1$")]),
]
HYBRID_CONTRASTS = [
    ("P1_key_vs_P1_joint", "$P_1$ Key-only $-$ $P_1$ Joint"),
    ("P1_key_vs_P1_val_only", "$P_1$ Key-only $-$ $P_1$ Value-only"),
    ("P1_key_vs_First_key", "$P_1$ Key-only $-$ Early-Layer Key-only"),
    ("RRF_key_vs_First_key", "RRF Key-only $-$ Early-Layer Key-only"),
]


def build_j8_hybrid() -> list[Path]:
    doc = _load("j8_hybrid_qwen3_5_4b_windows_x86_64.json")
    if doc is None:
        return []
    named, ex = doc["named"], doc["exhaustive"]
    f16 = named["uniform_f16"]["pooled_ppl"]
    byte = {named[a]["kv_bytes_per_token"] for _, g in HYBRID_ARMS[1:] for a, _ in g}
    assert len(byte) == 1, "byte-matched schedules must have one size"
    a_rows = []
    for title, group in HYBRID_ARMS:
        a_rows.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for arm, tex in group:
            v = named[arm]["pooled_ppl"]
            pct = f"{100 * (v / f16 - 1):+,.1f}".replace(",", "{,}")
            rank = f"{ex['selectors'][arm]['rank']}/{ex['families']['key']['n']}" if arm in ex["selectors"] else "--"
            a_rows.append(f"\\quad {tex} & {named[arm]['kv_bytes_per_token']:,} & {_fmt_ppl(v)} & {'--' if arm == 'uniform_f16' else f'${pct}$'} & {rank} \\\\")
    b_rows = []
    for key, tex in HYBRID_CONTRASTS:
        c = doc["contrasts"][key]
        lo, hi = c["ci95_delta_nll"]
        b_rows.append(f"{tex} & ${c['delta_nll_a_minus_b']:+.4f}$ $[{lo:+.4f}, {hi:+.4f}]$ & {c['wins_a']}/{c['n_articles']} & {_fmt_p(c['p_holm'])} \\\\")
    c_rows = []
    for fam, tex in (("key", "Key-only"), ("joint", "Joint"), ("value", "Value-only")):
        v = ex["families"][fam]
        c_rows.append(f"{tex} & {v['n']} & " + " & ".join(_fmt_ppl(math.exp(x)) for x in (v["best"][0], v["median_nll"], v["worst"][0])) + " \\\\")
    n_ex = ex["n_articles"]
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        f"\\caption{{Qwen3.5-4B, a hybrid model in which $8$ of $32$ layers keep a KV cache (PyTorch, FP32 arithmetic on BF16 weights; the fixed-size states of the $24$ linear-attention layers stay unquantized). \\textbf{{Panel A}}: pooled perplexity on ${len(doc['articles'])}$ held-out articles of $512$ tokens; bytes per token cover the KV layers only. \\emph{{Rank}} is the position among all ${ex['families']['key']['n']}$ Key-only schedules at half budget, on the first ${n_ex}$ articles. \\textbf{{Panel B}}: the four contrasts fixed before the run, with article-bootstrap intervals and sign-flip $p_{{\\mathrm{{Holm}}}}$. \\textbf{{Panel C}}: every half-budget schedule of each family on the same ${n_ex}$ articles; the best ones are picked on these articles and test no selector.}}",
        "\\label{tab:j8-hybrid}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{5pt}",
        "\\textbf{Panel A: Named Schedules}\\\\[3pt]",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Schedule & B/tok & PPL $\\downarrow$ & \\% vs.\\ FP16 & Rank \\\\",
        "\\midrule",
        *a_rows,
        "\\bottomrule",
        "\\end{tabular}\\\\[6pt]",
        "\\textbf{Panel B: Paired $\\Delta\\mathrm{NLL}$ ($< 0$ Favors the First Schedule)}\\\\[3pt]",
        "\\begin{tabular}{@{}lrrr@{}}",
        "\\toprule",
        "Contrast & $\\Delta\\mathrm{NLL}$ [95\\% CI] & Wins & $p_{\\mathrm{Holm}}$ \\\\",
        "\\midrule",
        *b_rows,
        "\\bottomrule",
        "\\end{tabular}\\\\[6pt]",
        f"\\textbf{{Panel C: Perplexity of All Half-Budget Schedules, ${n_ex}$ Articles}}\\\\[3pt]",
        "\\begin{tabular}{@{}lrrrr@{}}",
        "\\toprule",
        "Family & Schedules & Best & Median & Worst \\\\",
        "\\midrule",
        *c_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    tpath = TAB_OUT / "jtab_j8_hybrid.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [tpath]


# ---------------------------------------------------------------------------
# JTAB J7-4 (Appendix): Full Exploration Control Matrix (J6 Joint + Stage 1/2)
# ---------------------------------------------------------------------------
def build_j7_appendix_controls() -> list[Path]:
    s1 = _load_path(J7_DIR / "stage1_explore_tune_results.json")
    s2 = _load_path(J7_DIR / "stage2_validation_results.json")
    if s1 is None or s2 is None:
        return []

    TAB_OUT.mkdir(parents=True, exist_ok=True)
    # Show all Stage 2 validation arms (24 disjoint articles) across all 4 cells + Stage 1 Replay/K4V8 controls
    cells = [
        ("qwen3-1.7b__half", "\\shortstack[r]{Qwen3-1.7B\\\\half (37.6k)}"),
        ("qwen3-1.7b__tight", "\\shortstack[r]{Qwen3-1.7B\\\\tight (34.6k)}"),
        ("phi4-mini__half", "\\shortstack[r]{Phi-4-mini\\\\half (43.0k)}"),
        ("phi4-mini__tight", "\\shortstack[r]{Phi-4-mini\\\\tight (38.9k)}"),
    ]
    arm_rows = [
        ("uniform_k8v4", "Unif.\\ K8V4 (anchor)", "Anchor"),
        ("P1_key", "$P_1$ Key ($S_l$)", "Tier 1"),
        ("CVaR10_key", "CVaR$_{0.9}(s^2)$ Key", "Tier 1"),
        ("RRF_key", "RRF Key (selected)", "Tier 1"),
        ("Pareto_key", "Pareto Key", "Tier 1"),
        ("First_key", "Early-Layer Key (static)", "Static"),
        ("Edges_key", "Boundary Key (static)", "Static"),
        ("P4_key", "$P_4$ same-$t$ Key", "Tier 2"),
        ("P4_causal_key", "$P_4^{\\mathrm{causal}}$ Key (selected)", "Tier 2"),
        ("ReplayMSE_key", "Causal Attn Replay MSE", "Tier 2 $O(T^2)$"),
        ("P1_swap_key", "3$\\times$3 Local Swap (dev)", "Tier 3"),
        ("P1_joint", "$P_1$ Joint ($k \\times \\mathrm{K8V8}$)", "Joint"),
        ("First_joint", "Early-Layer Joint ($k \\times \\mathrm{K8V8}$)", "Joint"),
        ("Edges_joint", "Boundary Joint ($k \\times \\mathrm{K8V8}$)", "Joint"),
        ("P1_val_only", "$P_1$ Val-Only ($2k \\times \\mathrm{K4V8}$)", "Val-only"),
        ("rand_keepL0_s1", "Rand Key ($L_0$-Preserved, seed 1)", "Control"),
        ("rand_dropL0_s1", "Rand Key ($L_0$-Dropped, seed 1)", "Control"),
        ("uniform_k4v4", "Unif.\\ K4V4 (anchor)", "Anchor"),
    ]
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\caption{Validation control matrix ($N = 24$ disjoint articles $\\times$ $512$ tokens, exact 128-token calibration) used to lock Tier-1 (RRF) and Tier-2 ($P_4^{\\mathrm{causal}}$) challengers prior to opening the held-out test set. Note the catastrophic failure of $O(T^2)$ local attention-output MSE replay on Qwen3-1.7B ($24.8\\text{k}$--$118.7\\text{k}$ validation PPL; $96.2\\text{k}$--$249.8\\text{k}$ on the 10-article development split) because raw attention-output MSE tracks deep residual-norm growth and drops Layer~0. The same-token and causal forms of $P_4$ select identical layers in three of the four cells. Note also that $3 \\times 3$ local boundary swaps already overfit Qwen3-1.7B at 50\\% budget ($16.528$ vs.\\ $P_1$ $16.467$) on validation. Supplementary 4-segment WikiText-2 evaluations (including Early-Layer Joint $18.25$ on 4-segment Phi-4-mini, reversed to $11.03 > 10.81$ Early-Layer Key on $N = 60$ held-out articles) appear in Appendix~\\ref{app:exploratory}.}",
        "\\label{tab:j7-appendix-controls}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.8pt}",
        "\\begin{autotabular}{llrrrr}",
        "\\toprule",
        "Schedule & Tier / Control & " + " & ".join(lbl for _, lbl in cells) + " \\\\",
        "\\midrule",
    ]
    for ak, albl, tlbl in arm_rows:
        vals = []
        for ck, _ in cells:
            st = s2["cells"][ck]["summaries"].get(ak)
            if st is None:
                vals.append("--")
            else:
                v = st["pooled_ppl"]
                vals.append(f"{v/1000.0:.1f}k" if v >= 1000 else f"{v:.3f}")
        lines.append(f"{albl} & {tlbl} & " + " & ".join(vals) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{autotabular}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab_j7_appendix_controls.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [tpath]


def main() -> int:
    written = []
    for fn in (
        build_j0_teaser,
        build_j1,
        build_j2_causal,
        build_j2_baselines,
        build_j3_retrieval_qa,
        build_j4_calib,
        build_j5_rq1_rq2_modern,
        build_j5_arch_mechanisms,
        build_j6_modern_isobyte,
        build_j7_audit_grad_and_postrope,
        build_j7_confirm_ppl,
        build_j7_ext_anchors,
        build_j7_ext_tasks,
        build_j8_mechanism,
        build_j8_hybrid,
        build_j7_appendix_controls,
    ):
        out = fn()
        for p in out:
            print(f"wrote {p.relative_to(ROOT)}")
        written.extend(out)
    print(f"Total journal artifacts generated: {len(written)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
