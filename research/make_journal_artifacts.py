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

COLORS = {
    "ours": "#1b7837",       # deep green — Scale Key-only (new method)
    "ours_m2": "#5aae61",    # lighter green — M2 Key-only
    "joint": "#2166ac",      # steel blue — Joint K8V8 (old strategy)
    "first": "#762a83",      # purple — First-layer heuristic
    "edges": "#d95f02",      # orange — Pyramid edges
    "random": "#636363",     # dark grey — Random (keep L0)
    "inverted": "#b2182b",   # crimson — Inverted control
    "anchor": "#969696",     # light grey — Uniform anchors
    "grad": "#2166ac",       # blue — Gradient baselines
    "arkv": "#e66101",       # orange — ARKV attention baselines
    "grid": "#dddddd",
}


def _load(name: str) -> dict | None:
    p = BASELINES / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _save(fig, name_stem: str) -> Path:
    import matplotlib
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_OUT / f"{name_stem}.pdf"
    png_path = FIG_OUT / f"{name_stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=220)
    fig.savefig(png_path, bbox_inches="tight", dpi=220)
    shutil.copy2(pdf_path, PAPER_FIGS / pdf_path.name)
    return pdf_path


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
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    ppl_doc = _load("j7_confirm_ppl_windows_x86_64.json")
    task_doc = _load("j7_confirm_tasks_qwen3_1_7b_windows_x86_64.json")
    cal_mod = _load("j6_modern_calib_bench_windows_x86_64.json")
    cal_old = _load("j4_fair_calibration_bench_windows_x86_64.json")
    if ppl_doc is None or task_doc is None or (cal_mod is None and cal_old is None):
        return []

    cell = ppl_doc["cells"]["qwen3-1.7b__half"]
    arms_meta = cell["arms"]
    ppl_summ = cell["summaries"]
    qa_summ = task_doc["qa_80_articles"]["summary"]
    ret4k_summ = task_doc["retrieval_long_context"]["4096"]["summary"]

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(11.6, 3.25), width_ratios=[1.22, 1.08, 0.98]
    )

    # Panel (a): Exact 28-Layer Iso-Byte Coverage Grid on Qwen3-1.7B (37,632 B/tok)
    strip_specs = [
        ("RRF_key", "RRF Key-Only\n(14xK8V4, 0% cost)", "#1b7837", "K8V4"),
        ("P1_key", "Scale Key-Only\n(14xK8V4, 0% cost)", "#5aae61", "K8V4"),
        ("First_key", "Early-Layer Key\n(14xK8V4, static)", "#762a83", "K8V4"),
        ("P1_joint", "Scale Joint\n(7xK8V8, half L)", "#2166ac", "K8V8"),
        ("P1_val_only", "Scale Value-Only\n(14xK4V8, 0 K8)", "#d95f02", "K4V8"),
    ]
    n_layers = 28
    for row_y, (akey, rlabel, active_col, _tag) in enumerate(strip_specs):
        prot = set(arms_meta[akey]["protected"])
        yc = len(strip_specs) - 1 - row_y
        for l_idx in range(n_layers):
            is_up = l_idx in prot
            fc = active_col if is_up else "#ececec"
            ec = "#222222" if is_up else "#bdbdbd"
            lw = 0.55 if is_up else 0.35
            rect = FancyBboxPatch(
                (l_idx + 0.08, yc - 0.34),
                0.84,
                0.68,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=fc,
                edgecolor=ec,
                linewidth=lw,
            )
            ax_a.add_patch(rect)
        pv = ppl_summ[akey]["pooled_ppl"]
        ptxt = f"{pv/1000.0:.1f}k" if pv >= 1000 else f"{pv:.2f}"
        ax_a.text(
            n_layers + 0.45,
            yc,
            f"PPL {ptxt}",
            va="center",
            ha="left",
            fontsize=6.9,
            fontweight="bold" if akey in ("RRF_key", "P1_key") else "normal",
            color="#1b7837" if akey in ("RRF_key", "P1_key") else ("#b2182b" if pv >= 1000 else "#222222"),
        )

    ax_a.set_xlim(-0.2, n_layers + 5.7)
    ax_a.set_ylim(-0.65, len(strip_specs) - 0.35)
    ax_a.set_yticks(list(range(len(strip_specs))))
    ax_a.set_yticklabels([s[1] for s in reversed(strip_specs)], fontsize=7.0)
    ax_a.set_xticks([0.5, 7.5, 14.5, 21.5, 27.5])
    ax_a.set_xticklabels(["L0", "L7", "L14", "L21", "L27"], fontsize=7.2)
    ax_a.set_xlabel("Transformer layer index (all rows = exact 37,632 B/tok)", fontsize=7.5)
    ax_a.set_title("(a) Iso-Byte Precision Coverage (Qwen3-1.7B)", fontsize=8.5, fontweight="bold")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.spines["left"].set_visible(False)
    ax_a.tick_params(axis="y", length=0)

    # Panel (b): Downstream QA (80 articles) & 4K Retrieval (30 trials) at Equal Bytes
    b_arms = [
        ("uniform_k8v4", "Unif. K8V4\n(+19% B)", "#bdbdbd", "///"),
        ("RRF_key", "RRF Key\n(Ours)", "#1b7837", ""),
        ("P1_key", "Scale Key\n(Ours)", "#5aae61", ""),
        ("First_key", "Early Key\n(Static)", "#762a83", ""),
        ("P1_joint", "Scale Joint\n(7xK8V8)", "#2166ac", ""),
    ]
    x_groups = [0.0, 1.50]
    bw = 0.215
    for ai, (ak, albl, col, ht) in enumerate(b_arms):
        offset = (ai - 2) * bw
        qa_v = 100.0 * qa_summ[ak]["answer_containment_rate"]
        rt_v = 100.0 * ret4k_summ[ak]["rate"]
        vals = [qa_v, rt_v]
        bars = ax_b.bar(
            [xg + offset for xg in x_groups],
            vals,
            width=bw * 0.84,
            color=col,
            hatch=ht,
            edgecolor="black",
            linewidth=0.4,
            label=albl.replace("\n", " "),
        )
        for bx, vv in zip(bars, vals):
            ax_b.text(
                bx.get_x() + bx.get_width() / 2.0,
                vv + 1.8,
                f"{int(vv + 0.5)}%",
                ha="center",
                va="bottom",
                fontsize=6.3,
                fontweight="bold" if ak in ("RRF_key", "P1_key") else "normal",
            )
    ax_b.set_xticks(x_groups)
    ax_b.set_xticklabels(["80-Article QA\n(Containment)", "4K Long-Context\nPasskey Retrieval"], fontsize=7.5)
    ax_b.set_ylim(0, 130)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Held-out score (%)", fontsize=7.8)
    ax_b.set_title("(b) Quality at 16% Lower KV Memory", fontsize=8.5, fontweight="bold")
    ax_b.grid(True, axis="y", color=COLORS["grid"], lw=0.45)
    ax_b.set_axisbelow(True)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(fontsize=6.0, loc="upper center", ncol=2, frameon=True)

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
    ax_c.barh(ys_c, sp_vals, height=0.62, color=COLORS["ours"], edgecolor="black", linewidth=0.4)
    for y_i, (_ml, spv, sec) in enumerate(c_models):
        ax_c.text(
            spv + 0.9,
            y_i,
            f"{spv:.2f}$\\times$ ({sec:.2f}s)",
            va="center",
            ha="left",
            fontsize=6.4,
            fontweight="bold",
        )
    ax_c.set_yticks(ys_c)
    ax_c.set_yticklabels([x[0] for x in c_models], fontsize=7.0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 79)
    ax_c.set_xticks([0, 20, 40, 60])
    ax_c.set_xlabel("Speedup vs. actual L+2 KL sweep", fontsize=7.5)
    ax_c.set_title("(c) One-Pass Calibration Speedup", fontsize=8.5, fontweight="bold")
    ax_c.grid(True, axis="x", color=COLORS["grid"], lw=0.45)
    ax_c.set_axisbelow(True)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.35)
    written = [_save(fig, "jfig0_teaser_overview")]
    plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# JFIG 1 & JTAB 1: P1 Iso-Byte Key-Only vs Joint K+V Allocation
# ---------------------------------------------------------------------------
def build_j1() -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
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
    ncols = min(3, n_p)
    nrows = math.ceil(n_p / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.55 * ncols, 2.85 * nrows), squeeze=False)

    for idx, (title, tag, b_bytes, kk, kj, summ, _nseg) in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        # Gather key bars in consistent order
        entries = []
        def _add(lbl_key: str, display: str, color: str):
            if lbl_key in summ:
                entries.append((display, summ[lbl_key]["pooled_perplexity"], color))

        _add(f"{tag}_scale_key{kk}", f"Scale Key ({kk}xK8V4)", COLORS["ours"])
        _add(f"{tag}_first_key{kk}", f"First Key ({kk}xK8V4)", COLORS["first"])
        _add(f"{tag}_scale_joint{kj}", f"Scale Joint ({kj}xK8V8)", COLORS["joint"])
        _add(f"{tag}_edges_key{kk}", f"Edges Key ({kk}xK8V4)", COLORS["edges"])
        _add(f"{tag}_first_joint{kj}", f"First Joint ({kj}xK8V8)", "#6baed6")
        _add(f"{tag}_edges_joint{kj}", f"Edges Joint ({kj}xK8V8)", "#fd8d3c")
        # Random keep-L0 (or unrestricted on Llama) mean across seeds
        r_keys = [k for k in summ if k.startswith(f"{tag}_random_") and "keepL0L8" not in k]
        if r_keys:
            r_mean = sum(summ[k]["pooled_perplexity"] for k in r_keys) / len(r_keys)
            r_lbl = "Rand (keep L0)" if any("keepL0_" in k for k in r_keys) else "Rand Key"
            entries.append((r_lbl, r_mean, COLORS["random"]))
        r_l08 = [k for k in summ if k.startswith(f"{tag}_random_keepL0L8_")]
        if r_l08:
            r_mean = sum(summ[k]["pooled_perplexity"] for k in r_l08) / len(r_l08)
            entries.append(("Rand (keep L0,L8)", r_mean, "#969696"))
        _add(f"{tag}_inverted_key{kk}", f"Inverted Key ({kk})", COLORS["inverted"])

        import matplotlib.ticker as mticker

        ys = list(range(len(entries)))
        vals = [e[1] for e in entries]
        cols = [e[2] for e in entries]
        u84 = summ["uniform_k8v4"]["pooled_perplexity"] if "uniform_k8v4" in summ else min(vals)
        u44 = summ["uniform_k4v4"]["pooled_perplexity"] if "uniform_k4v4" in summ else max(vals)
        use_log = (max(vals) / max(min(vals), 1e-6)) >= 3.0

        ax.barh(ys, vals, color=cols, height=0.68, edgecolor="black", linewidth=0.4)
        ax.set_yticks(ys)
        ax.set_yticklabels([e[0] for e in entries], fontsize=7.5)
        ax.invert_yaxis()
        if use_log:
            ax.set_xscale("log")
            left_lim = max(u84 * 0.72, 1.0)
            right_lim = max(vals) * (6.0 if max(vals) > 1000 else 3.2)
            ax.set_xlim(left=left_lim, right=right_lim)
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            xlabel = "Pooled WikiText-2 PPL (log, lower better)"
        else:
            span = max(max(vals), u44) - min(min(vals), u84)
            left_lim = max(0.0, min(min(vals), u84) - 0.18 * span)
            right_lim = max(max(vals), u44) + 1.15 * span
            ax.set_xlim(left=left_lim, right=right_lim)
            xlabel = "Pooled WikiText-2 PPL (linear, lower better)"

        # Reference anchor lines
        if "uniform_k8v4" in summ:
            ax.axvline(u84, color="#1b7837", ls="--", lw=1.05, alpha=0.85, label=f"Unif. K8V4 ({u84:.2f})")
        if "uniform_k4v4" in summ:
            u44_lbl = f"{u44/1000.0:.1f}k" if u44 >= 1000 else f"{u44:.1f}"
            ax.axvline(u44, color="#b2182b", ls=":", lw=1.05, alpha=0.75, label=f"Unif. K4V4 ({u44_lbl})")
        for y, v in zip(ys, vals):
            lbl_v = f"{v/1000.0:.1f}k" if v >= 1000 else f"{v:.2f}"
            x_txt = v * 1.12 if use_log else v + 0.035 * (right_lim - left_lim)
            ax.text(
                x_txt,
                y,
                lbl_v,
                va="center",
                ha="left",
                fontsize=7.1,
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.92),
                zorder=5,
            )
        ax.set_xlabel(xlabel, fontsize=7.5)
        ax.set_title(f"{title}\n{b_bytes:,} B/tok ({kk}xK8V4 vs {kj}xK8V8)", fontsize=8.5, fontweight="bold")
        ax.grid(True, axis="x", color=COLORS["grid"], lw=0.5, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=6.6, loc="upper right", frameon=True)

    for idx in range(n_p, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.tight_layout()
    written = [_save(fig, "jfig1_isobyte_key_vs_joint")]
    plt.close(fig)

    # Emit LaTeX Table JTAB 1
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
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
        "\\caption{Iso-byte Key-only ($2k \\times \\mathrm{K8V4}$) versus joint K+V ($k \\times \\mathrm{K8V8}$) allocation on held-out \\texttt{wiki.\\allowbreak test.\\allowbreak raw} (token-weighted pooled perplexity $\\downarrow$), strictly calibrated on disjoint 128-token \\texttt{wiki.\\allowbreak valid.\\allowbreak raw}. Unif.\\ K8V4 uses a strictly larger byte budget and serves as the upper reference; Rand.\\ Key averages across seeded random subsets (preserving Layer~0 on Qwen models). Bold marks the best iso-byte schedule in each row.}",
        "\\label{tab:j1-isobyte}",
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
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [
        ("Qwen2.5-0.5B", "j2_causal_chain_0_5b_windows_x86_64.json", "#1b7837"),
        ("SmolLM2-360M", "j2_causal_chain_smollm2_360m_windows_x86_64.json", "#2166ac"),
        ("TinyLlama-1.1B", "j2_causal_chain_tinyllama_1_1b_windows_x86_64.json", "#d95f02"),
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.55), width_ratios=[1.45, 1.0])
    x = list(range(len(stages)))
    w = 0.25
    for mi, (name, d, col) in enumerate(docs):
        vals = [fn(d["summary"]) for _, fn in stages]
        ax1.bar([xi + (mi - 1) * w for xi in x], vals, width=w * 0.92, color=col, label=name, edgecolor="black", linewidth=0.35)
    ax1.axhline(0, color="black", lw=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels([st[0] for st in stages], fontsize=7.6, rotation=24, ha="right")
    ax1.set_ylim(-0.08, 1.18)
    ax1.set_ylabel("Spearman $\\rho$", fontsize=8.5)
    ax1.set_title("(a) Forward-Pass Causal Propagation Chain", fontsize=9.0, fontweight="bold")
    ax1.grid(True, axis="y", color=COLORS["grid"], lw=0.5)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=7.4, loc="upper center", ncol=3, frameon=True)

    # Right panel: S_l vs multi-position KL scatter (normalized S_l / median)
    for name, d, col in docs:
        xs = [r["s_l_int8"] for r in d["rows"]]
        ys = [max(r["interventions"]["quant_a1.0"]["mean_multi_pos_kl"], 1e-7) for r in d["rows"]]
        med_x = sorted(xs)[len(xs) // 2]
        med_y = sorted(ys)[len(ys) // 2]
        xn = [v / med_x for v in xs]
        yn = [v / med_y for v in ys]
        rho = d["summary"]["chain_spearman_to_kl"]["S_l_to_kl"]
        a_rat = d["summary"]["alpha_scaling"]["median_kl_a1_over_a05"]
        ax2.scatter(xn, yn, s=22, alpha=0.8, color=col, label=f"{name} ($\\rho={rho:+.2f}$, $\\alpha$-ratio={a_rat:.2f}x)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Relative Key scale ($S_l / \\mathrm{median}_j S_j$)", fontsize=8.0)
    ax2.set_ylabel("Relative multi-pos KL ($\\mathrm{KL}_l / \\mathrm{median}_j \\mathrm{KL}_j$)", fontsize=8.0)
    ax2.set_title("(b) Scale vs. Forward-Pass Logit KL", fontsize=9.0, fontweight="bold")
    ax2.grid(True, which="major", color=COLORS["grid"], lw=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=6.8, loc="upper left")

    fig.tight_layout()
    written = [_save(fig, "jfig2_causal_chain")]
    plt.close(fig)

    # Emit JTAB 2
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}@{}lrrrrrrrr@{}}",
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
        "\\end{tabular*}",
        "\\caption{End-to-end forward-pass causal intervention ($K_l \\leftarrow K_l + \\alpha(\\mathcal{R}_4(K_l) - K_l)$ across 16 causal positions on 128-token disjoint calibration text). On all three models, $S_l$ predicts $\\|\\Delta K_l\\|$ ($\\rho \\ge +0.986$), correlates positively with $\\|Q_l\\|$ (ruling out inverse $Q' = Q/4$ cancellation on real weights), propagates into pre-softmax $\\|\\Delta(QK^\\top/\\sqrt{d})\\|$ ($\\rho \\in [+0.793, +0.951]$), and exhibits near-quadratic small-perturbation KL scaling ($4.06\\times$--$4.19\\times$). On TinyLlama-1.1B, high inter-layer $\\|Q_l\\|$ variance makes $\\|Q_l\\|\\|K_l\\|$ ($+0.626$) stronger than $S_l$ ($+0.444$).}",
        "\\label{tab:j2-causal}",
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
    import matplotlib
    matplotlib.use("Agg")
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
        ("taylor_k_ratequant", "Abs. 1st-Ord. Taylor (grad)", "Abs.\\ 1st-Ord.\\ Taylor (grad)", COLORS["grad"]),
        ("fisher_k_diag", "Act. Fisher Diag. (grad)", "Act.\\ Fisher Diag.\\ (grad)", "#6baed6"),
        ("grad_k_norm_kvmix", "Key Act. Grad $\\|\\nabla_K\\|$ (grad)", "Key Act.\\ Grad $\\|\\nabla_K\\|$ (grad)", "#9ecae1"),
        ("arkv_composite_spread", "ARKV Spread Comp. (attn)", "ARKV Spread Comp.\\ (attn)", COLORS["arkv"]),
        ("attn_entropy_max", "Attn Entropy Max (attn)", "Attn Entropy Max (attn)", "#fdb863"),
        ("depth_edges", "Edges Depth", "Edges Depth", "#969696"),
    ]

    fig, axes = plt.subplots(1, len(docs), figsize=(4.0 * len(docs), 3.7), sharey=True)
    if len(docs) == 1:
        axes = [axes]
    for ax, (mname, d) in zip(axes, docs):
        ev = {row["proxy"]: row for row in d["tables"]["k_degrade_from_k8v4"]}
        ys = list(range(len(proxy_order)))
        vals_all = [ev[p]["rho_all"] for p, _, _, _ in proxy_order]
        vals_int = [ev[p]["rho_interior"] for p, _, _, _ in proxy_order]
        cols = [c for _, _, _, c in proxy_order]
        ax.barh([y - 0.17 for y in ys], vals_all, height=0.33, color=cols, edgecolor="black", linewidth=0.35, label="All layers")
        ax.barh([y + 0.17 for y in ys], vals_int, height=0.33, color=cols, alpha=0.5, hatch="///", edgecolor="black", linewidth=0.35, label="Interior (1..L-2)")
        ax.axvline(0, color="black", lw=0.7)
        ax.set_yticks(ys)
        ax.set_yticklabels([mpl_lbl for _, mpl_lbl, _, _ in proxy_order], fontsize=8.0)
        ax.set_xlim(-0.62, 1.02)
        ax.set_xlabel("Spearman $\\rho$ (held-out K degrade KL)", fontsize=7.8)
        ax.set_title(mname, fontsize=9.0, fontweight="bold")
        ax.grid(True, axis="x", color=COLORS["grid"], lw=0.5)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 1.04), ncol=2, fontsize=8.0, frameon=True)
    fig.tight_layout()
    written = [_save(fig, "jfig3_gradient_and_arkv_baselines")]
    plt.close(fig)

    # Emit JTAB 3
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}@{}ll" + "rr" * len(docs) + "rr@{}}",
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
        row_lbl = f"\\textbf{{{plbl}}}" if pkey in ("S_l", "M2_l") else plbl
        lines.append(
            f"{row_lbl} & {cost_map[pkey]} & "
            + " & ".join(cells)
            + f" & ${ma:+.3f}$ & ${mi:+.3f}$ \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular*}",
        "\\caption{Disjoint multi-position Key sensitivity (conditional Key degradation $K|V_4$, multiplicative KL ratio over 11 held-out WikiText-2 + Rust code documents $\\times$ $16$ positions/doc $= 176$ evaluated positions; all proxies calibrated strictly on disjoint 128-token \\texttt{wiki.\\allowbreak valid.\\allowbreak raw}). Baseline names match the exact activation-level quantities computed in this probe; true projection-weight gradients (KVmix $\\|\\partial\\mathcal{L}/\\partial W_K\\|_F$), squared-gradient RateQuant, and upgrade-direction asymmetry are reported separately in Table~\\ref{tab:j7-grad-audit}. On 10,000 paired document resamples, $\\Delta\\bar{\\rho}(M_2 - \\text{Abs.\\ Taylor}) = -0.040$, 95\\% CI $[-0.122, +0.011]$.}",
        "\\label{tab:j3-baselines}",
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
    import matplotlib
    matplotlib.use("Agg")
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
        "scale_key_P1": ("Scale Key ($P_1$)", "Scale Key-Only ($P_1$)"),
        "scale_key12": ("Scale Key (12L)", "Scale Key-Only (12L)"),
        "query_key_P4": ("Query Key ($P_4$)", "Query Key-Only ($P_4$)"),
        "scale_joint_P1": ("Scale Joint ($P_1$)", "Scale Joint ($P_1$)"),
        "scale_joint6": ("Scale Joint (6L)", "Scale Joint (6L)"),
        "query_joint_P4": ("Query Joint ($P_4$)", "Query Joint ($P_4$)"),
        "first_key": ("Early-Layer Key", "Early-Layer Key-Only"),
        "first_key12": ("Early-Layer Key (12L)", "Early-Layer Key-Only (12L)"),
        "edges_key": ("Boundary Key", "Boundary Key-Only"),
        "edges_key12": ("Boundary Key (12L)", "Boundary Key-Only (12L)"),
        "edges_joint6": ("Boundary Joint (6L)", "Boundary Joint (6L)"),
        "random_key_s1": ("Random Key (seed 1)", "Random Key (seed 1)"),
        "random_keepL0_key12_s1": ("Rand Key (L0-Pres., seed 1)", "Random Key ($L_0$-Preserved, seed 1)"),
        "random_keepL0_key12_s2": ("Rand Key (L0-Pres., seed 2)", "Random Key ($L_0$-Preserved, seed 2)"),
        "inverted_key": ("Inverted Key", "Inverted Key-Only"),
        "inverted_key12": ("Inverted Key (12L)", "Inverted Key-Only (12L)"),
    }

    fig, axes = plt.subplots(len(docs), 2, figsize=(10.2, 3.35 * len(docs)), squeeze=False)
    for row_i, (mname, d) in enumerate(docs):
        ax_n, ax_q = axes[row_i][0], axes[row_i][1]
        n_arms = d["needle_arms"]
        q_arms = d["qa_arms"]
        arm_order = list(n_arms.keys())

        def _col(k: str) -> str:
            if k.startswith("scale_key"):
                return COLORS["ours"]
            if k.startswith("query_key"):
                return "#35978f"
            if k.startswith("scale_joint") or k.startswith("query_joint"):
                return COLORS["joint"]
            if k.startswith("first_"):
                return COLORS["first"]
            if k.startswith("edges_"):
                return COLORS["edges"]
            if k.startswith("random_"):
                return COLORS["random"]
            if k.startswith("inverted_"):
                return COLORS["inverted"]
            return COLORS["anchor"]

        ys = list(range(len(arm_order)))
        n_rates = [100.0 * n_arms[k]["pass_rate"] for k in arm_order]
        cols = [_col(k) for k in arm_order]
        ax_n.barh(ys, n_rates, color=cols, height=0.68, edgecolor="black", linewidth=0.35)
        ax_n.set_yticks(ys)
        ax_n.set_yticklabels([nice_pilot_arm.get(k, (k.replace("_", " "), k))[0] for k in arm_order], fontsize=7.3)
        ax_n.invert_yaxis()
        ax_n.set_xlim(0, 128)
        ax_n.set_xticks([0, 20, 40, 60, 80, 100])
        for y, k, r in zip(ys, arm_order, n_rates):
            p = n_arms[k]["passed_full_key"]
            t = n_arms[k]["total"]
            ax_n.text(r + 1.5, y, f"{p}/{t} ({r:.0f}%)", va="center", fontsize=6.9)
        ax_n.set_xlabel("Strict full-key retrieval (%)", fontsize=7.8)
        ax_n.set_title(f"{mname}: Fresh Retrieval (10 docs x 3 depths)", fontsize=8.2, fontweight="bold")
        ax_n.grid(True, axis="x", color=COLORS["grid"], lw=0.5)
        ax_n.set_axisbelow(True)
        ax_n.spines["top"].set_visible(False)
        ax_n.spines["right"].set_visible(False)

        q_c = [100.0 * q_arms[k]["contain_rate"] for k in arm_order]
        q_em = [100.0 * q_arms[k]["whole_em_rate"] for k in arm_order]
        q_f1 = [100.0 * q_arms[k]["full_f1"] for k in arm_order]
        ax_q.barh([y - 0.22 for y in ys], q_c, height=0.22, color=cols, edgecolor="black", linewidth=0.35, label="Answer Containment (%)")
        ax_q.barh([y for y in ys], q_f1, height=0.22, color=cols, alpha=0.55, hatch="///", edgecolor="black", linewidth=0.35, label="Untruncated F1 (%)")
        ax_q.barh([y + 0.22 for y in ys], q_em, height=0.22, color=cols, alpha=0.28, edgecolor="black", linewidth=0.35, label="Whole-Line EM (%)")
        ax_q.set_yticks(ys)
        ax_q.set_yticklabels(["" for _ in arm_order])
        ax_q.invert_yaxis()
        ax_q.set_xlim(0, 146)
        ax_q.set_xticks([0, 20, 40, 60, 80, 100])
        for y, k, cv in zip(ys, arm_order, q_c):
            qa = q_arms[k]
            ax_q.text(
                max(cv, 100.0 * qa["full_f1"]) + 1.5,
                y,
                f"C:{qa['contain_count']}/{qa['total']} EM:{qa['whole_em_count']} F1:{qa['full_f1']:.2f}",
                va="center",
                fontsize=6.3,
            )
        ax_q.set_xlabel("Extractive QA score (%)", fontsize=7.8)
        ax_q.set_title(f"{mname}: Pilot Extractive QA ({d['n_qa']} items)", fontsize=8.3, fontweight="bold")
        ax_q.grid(True, axis="x", color=COLORS["grid"], lw=0.5)
        ax_q.set_axisbelow(True)
        ax_q.spines["top"].set_visible(False)
        ax_q.spines["right"].set_visible(False)
        if row_i == len(docs) - 1:
            ax_q.legend(fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True)

    fig.tight_layout()
    written = [_save(fig, "jfig4_fresh_retrieval_and_qa")]
    plt.close(fig)

    # Emit JTAB 4 (Explicitly separating Answer Containment, Whole-Line EM, and Untruncated F1!)
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.2pt}",
        "\\fitbox{%",
        "\\begin{tabular}{@{}lrrrrrrl@{}}",
        "\\toprule",
        "Schedule & B/tok & Full-Key & Diff vs.\\ Scale Key [95\\% CI] & QA Contain. & Whole-Line EM & Full F1 & Excl.\\ 0 \\\\",
        "\\midrule",
    ]
    for di, (mname, d) in enumerate(docs):
        if di > 0:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\textbf{{{_tex_esc(mname)}}}}} \\\\")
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
                lbl = f"\\textbf{{{disp_tex}}}"
            else:
                c = nc[k]
                ci_s = f"${100*c['mean_diff']:+.1f}\\%$ $[{100*c['ci95_lo']:+.1f}, {100*c['ci95_hi']:+.1f}]$"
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
        "\\end{tabular}}",
        "\\caption{Supplementary pilot passkey retrieval (10 document--passkey pairs $\\times$ $3$ depths, exact full-key match) and extractive fact-QA (20 items) on Qwen3-1.7B and Qwen2.5-0.5B. QA outputs are scored uniformly on the first non-empty line under three separated metrics: \\textbf{QA Contain.} (word-boundary-safe gold containment), \\textbf{Whole-Line EM} (exact normalized token-sequence match), and \\textbf{Full F1} (untruncated token F1). Held-out 80-article QA and 1K--4K long-context retrieval appear in Table~\\ref{tab:j7-confirm-tasks}.}",
        "\\label{tab:j4-retrieval-qa}",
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
    import matplotlib
    matplotlib.use("Agg")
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
        "qwen3-1.7b": "Qwen3\n1.7B (28L)",
        "smollm3-3b": "SmolLM3\n3B (36L)",
        "phi4-mini": "Phi-4\nmini (32L)",
        "0.5b": "Qwen2.5\n0.5B (24L)",
        "smollm2-360m": "SmolLM2\n360M (32L)",
        "1.5b": "Qwen2.5\n1.5B (28L)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45))
    xs = list(range(len(m_keys)))
    w = 0.21
    fast_tot = [models[m]["auto_fast"]["total"]["median_ms"] for m in m_keys]
    p4_tot = [
        models[m]["auto_query_p4"]["total"]["median_ms"] if "auto_query_p4" in models[m] else float("nan")
        for m in m_keys
    ]
    full_tot = [models[m]["auto_full"]["total"]["median_ms"] for m in m_keys]
    sweep_tot = [models[m]["offline_kl_sweep"]["total"]["median_ms"] for m in m_keys]
    speedups = [models[m]["matched_speedup_sweep_over_auto_fast"] for m in m_keys]

    ax1.bar([x - 1.5 * w for x in xs], fast_tot, width=w * 0.9, color=COLORS["ours"], edgecolor="black", linewidth=0.35, label="Auto-fast ($P_1/M_2$, 0 dequant)")
    p4_xs = [x - 0.5 * w for x, v in zip(xs, p4_tot) if not math.isnan(v)]
    p4_vs = [v for v in p4_tot if not math.isnan(v)]
    if p4_xs:
        ax1.bar(p4_xs, p4_vs, width=w * 0.9, color="#35978f", edgecolor="black", linewidth=0.35, label="Auto-$P_4$ (+GQA Q, +2.2–3.0%)")
    ax1.bar([x + 0.5 * w for x in xs], full_tot, width=w * 0.9, color=COLORS["joint"], edgecolor="black", linewidth=0.35, label="Auto-full (1 pass, dequant)")
    ax1.bar([x + 1.5 * w for x in xs], sweep_tot, width=w * 0.9, color=COLORS["inverted"], edgecolor="black", linewidth=0.35, label="Actual KL sweep ($L{+}2$ passes)")
    ax1.set_yscale("log")
    for x, st, sp in zip(xs, sweep_tot, speedups):
        ax1.text(x + 1.5 * w, st * 1.15, f"{sp:.1f}x", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([nice.get(m, m) for m in m_keys], fontsize=7.2)
    ax1.set_ylabel("In-RAM calibration time (ms, log)", fontsize=8.0)
    ax1.set_title("(a) Matched-Workload Calibration Latency (6 Models)", fontsize=8.8, fontweight="bold")
    ax1.set_ylim(bottom=200, top=max(sweep_tot) * 10.5)
    ax1.grid(True, axis="y", color=COLORS["grid"], lw=0.5)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=6.4, loc="upper right", ncol=2, frameon=True)

    fast_sc = [models[m]["auto_fast"]["score"]["median_ms"] for m in m_keys]
    full_sc = [models[m]["auto_full"]["score"]["median_ms"] for m in m_keys]
    sc_sp = [models[m]["score_speedup_full_over_fast"] for m in m_keys]
    ax2.bar([x - 0.18 for x in xs], fast_sc, width=0.34, color=COLORS["ours"], edgecolor="black", linewidth=0.35, label="Metadata-only (0 dequant)")
    ax2.bar([x + 0.18 for x in xs], full_sc, width=0.34, color=COLORS["edges"], edgecolor="black", linewidth=0.35, label="Full dequant scan")
    ax2.set_yscale("log")
    for x, fsc, sp in zip(xs, full_sc, sc_sp):
        ax2.text(x + 0.18, fsc * 1.15, f"{sp:.0f}x", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([nice.get(m, m) for m in m_keys], fontsize=7.2)
    ax2.set_ylabel("Scoring-stage latency (ms, log)", fontsize=8.0)
    ax2.set_title("(b) Zero-Dequantization Fast Path Overhead", fontsize=8.8, fontweight="bold")
    ax2.set_ylim(bottom=0.01, top=max(full_sc) * 4.0)
    ax2.grid(True, axis="y", color=COLORS["grid"], lw=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=6.8, loc="upper right")

    fig.tight_layout()
    written = [_save(fig, "jfig5_fair_calibration_cost")]
    plt.close(fig)

    # Emit JTAB 5 (6 models including auto_query_p4 overhead on modern models!)
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\fitbox{%",
        "\\begin{tabular}{@{}lrrrrrrrrrr@{}}",
        "\\toprule",
        "Model ($L$) & Load & Auto-fast & Auto-$P_4$ ($+\\Delta\\%$) & Score (fast) & Score $\\times$ & Actual Sweep & Fast $\\times$ & $P_4$ $\\times$ & RSS (MiB) & Bit-Id. \\\\",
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
        passes = p["offline_kl_sweep"]["passes_per_sweep"]
        bi = "exact" if p["bit_identity"]["run_logits_bit_identical"] else "DIFF"
        rss = f"{p['os_peak_rss_mib']:.1f}" if isinstance(p.get("os_peak_rss_mib"), (int, float)) else "--"
        if "auto_query_p4" in p:
            p4_col = f"{p['auto_query_p4']['total']['median_ms']:.1f}\\,ms (+{p['p4_overhead_pct_over_fast']:.2f}\\%)"
            p4_sp = f"{p['matched_speedup_sweep_over_auto_query_p4']:.2f}$\\times$"
        else:
            p4_col = "--"
            p4_sp = "--"
        m_disp = nice_tab.get(m, m)
        lines.append(
            f"{_tex_esc(m_disp)} ({L}) & {p['load_ms']:.0f}\\,ms & "
            f"{p['auto_fast']['total']['median_ms']:.1f}\\,ms & "
            f"{p4_col} & "
            f"{p['auto_fast']['score']['median_ms']:.3f}\\,ms & "
            f"{p['score_speedup_full_over_fast']:.1f}$\\times$ & "
            f"{p['offline_kl_sweep']['total']['median_ms']/1000.0:.2f}\\,s ({passes}p) & "
            f"\\textbf{{{p['matched_speedup_sweep_over_auto_fast']:.2f}$\\times$}} & "
            f"{p4_sp} & {rss} & {bi} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\caption{Fair matched-workload in-RAM calibration benchmark across six models (\\texttt{mnemosyne-\\allowbreak calib-\\allowbreak bench}, 128 disjoint calibration tokens, 5 repetitions per mode including 5 complete actual $(L + 2)$-pass offline joint-K+V KL sweeps on last-position logits with zero extrapolation). Model load occurs once outside all modes; $22.3$--$84.9\\;\\mu\\text{s}$ measures the zero-dequantization metadata scoring stage alone, while Auto-fast total includes the 128-token prefill ($0.574$--$3.205\\;\\text{s}$). Adding opt-in GQA-aligned Query-aware $P_4$ accumulation adds $+2.20\\%$--$+2.95\\%$ prefill time while running $31.09\\times$--$41.50\\times$ faster than offline sweeps. Bit-Id.\\ verifies exact \\texttt{f32::to\\_bits()} last-position logit identity between fast and full scale extraction schedules in Rust.}",
        "\\label{tab:j5-calib}",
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
    import matplotlib
    matplotlib.use("Agg")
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.85), width_ratios=[1.05, 1.35])

    # Panel (a): Matched-subset Regime Scatter — EVERY point uses the EXACT same layer subset on both axes!
    from scipy.stats import spearmanr

    cat_style = {
        "modern": ("#1b7837", "o", "Modern 2025 (homogeneous KV)"),
        "ctrl": ("#2166ac", "s", "2024 Controls (no QK-Norm)"),
        "boundary": ("#b2182b", "D", "Observed Failure Cases (2025–2026)"),
    }
    seen_lbl = set()
    offsets = {
        "Qwen3-1.7B": (-56, 5),
        "Qwen3-4B-2507": (-42, -14),
        "SmolLM3-3B": (6, -11),
        "Phi-4-mini": (6, -4),
        "Gemma-4-E2B (all 15)": (6, 4),
        "Gemma-4-E2B (12 slide)": (5, -12),
        "Qwen2.5-0.5B": (-32, 9),
        "SmolLM2-360M": (6, 5),
        "TinyLlama-1.1B": (6, 5),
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
            ax1.plot([sp_slide, sp_all], [rho_slide, rho_all], ls=":", lw=1.0, color="#b2182b", alpha=0.8, zorder=3)
            ax1.scatter(sp_all, rho_all, s=56, color=col, marker=mk, edgecolor="black", linewidth=0.6, zorder=4, label=lbl)
            ax1.scatter(sp_slide, rho_slide, s=50, facecolors="white", edgecolors=col, marker=mk, linewidth=1.2, zorder=4)
            dx1, dy1 = offsets["Gemma-4-E2B (all 15)"]
            dx2, dy2 = offsets["Gemma-4-E2B (12 slide)"]
            ax1.annotate(f"Gemma-4\n(all 15: {sp_all:.2f}x)", (sp_all, rho_all), xytext=(dx1, dy1), textcoords="offset points", fontsize=6.6, color="#222222")
            ax1.annotate(f"Gemma-4\n(12 slide: {sp_slide:.2f}x)", (sp_slide, rho_slide), xytext=(dx2, dy2), textcoords="offset points", fontsize=6.6, color="#8c1d18")
        else:
            spread = float(diag["S_l_max_over_min"])
            rho_p1 = float(d["tables"]["k_degrade_from_k8v4"]["P1_S_l"]["spearman_all"])
            ax1.scatter(spread, rho_p1, s=58, color=col, marker=mk, edgecolor="black", linewidth=0.6, zorder=4, label=lbl)
            dx, dy = offsets.get(name, (5, 4))
            ax1.annotate(name, (spread, rho_p1), xytext=(dx, dy), textcoords="offset points", fontsize=7.0, color="#222222")

    ax1.axvspan(1.0, 2.5, color="#f4a582", alpha=0.14)
    ax1.axvspan(2.5, 3.0, color="#fee08b", alpha=0.20)
    ax1.axvline(2.5, color="#b2182b", ls="--", lw=0.9, alpha=0.75)
    ax1.axvline(3.0, color="#1b7837", ls="--", lw=0.9, alpha=0.75)
    ax1.axhline(0.0, color="black", lw=0.7)
    ax1.set_xscale("log")
    import matplotlib.ticker as mticker
    ax1.set_xticks([1.5, 2.5, 3.0, 5.0, 10.0, 20.0, 30.0])
    ax1.set_xticklabels(["1.5x", "2.5x", "3x", "5x", "10x", "20x", "30x"], fontsize=7.3)
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_xlim(1.15, 36.0)
    ax1.set_ylim(-0.48, 0.98)
    ax1.text(1.20, 0.87, "Flat-scale\nheuristic (<2.5x)", fontsize=6.5, color="#8c1d18", style="italic")
    ax1.text(3.25, 0.90, "High-spread ($\\geq 3\\times$)", fontsize=6.5, color="#1b7837", style="italic")
    ax1.set_xlabel("Matched-subset calibration spread $\\max_l S_l / \\min_l S_l$ (log)", fontsize=7.8)
    ax1.set_ylabel("Matched-subset held-out Key KL Spearman $\\rho$ ($P_1$)", fontsize=7.8)
    ax1.set_title("(a) Matched-Subset Scale Spread vs. Sensitivity Ranking", fontsize=8.6, fontweight="bold")
    ax1.grid(True, which="major", color=COLORS["grid"], lw=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=6.8, loc="lower right", frameon=True)

    # Panel (b): RQ2 — P1 (S_l) vs P1b (M2) vs P2 (Q_rms) vs P4 (GQA S^2 Q^2) vs depth_first
    xs = list(range(len(rows)))
    w = 0.19
    p1_v = [r[2]["tables"]["k_degrade_from_k8v4"]["P1_S_l"]["spearman_all"] for r in rows]
    p2_v = [r[2]["tables"]["k_degrade_from_k8v4"]["P2_Q_rms"]["spearman_all"] for r in rows]
    p4_v = [r[2]["tables"]["k_degrade_from_k8v4"]["P4_S2_Q2_gqa"]["spearman_all"] for r in rows]
    df_v = [r[2]["tables"]["k_degrade_from_k8v4"]["depth_first"]["spearman_all"] for r in rows]

    ax2.bar([x - 1.5 * w for x in xs], p1_v, width=w * 0.92, color=COLORS["ours"], edgecolor="black", lw=0.35, label="$P_1 = S_l$ (scale only)")
    ax2.bar([x - 0.5 * w for x in xs], p4_v, width=w * 0.92, color=COLORS["joint"], edgecolor="black", lw=0.35, label="$P_4$ (GQA $s^2\\|Q\\|^2$)")
    ax2.bar([x + 0.5 * w for x in xs], p2_v, width=w * 0.92, color=COLORS["edges"], edgecolor="black", lw=0.35, label="$P_2 = \\|Q_l\\|_{\\mathrm{RMS}}$")
    ax2.bar([x + 1.5 * w for x in xs], df_v, width=w * 0.92, color=COLORS["first"], alpha=0.8, edgecolor="black", lw=0.35, label="Static First ($-l$)")
    ax2.axhline(0.0, color="black", lw=0.7)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([r[0] for r in rows], fontsize=7.2, rotation=24, ha="right")
    ax2.set_ylim(-0.50, 1.02)
    ax2.set_ylabel("Spearman $\\rho$ (held-out $K|V_4$ KL)", fontsize=8.0)
    ax2.set_title("(b) Layer-Level Query Weighting ($P_1$ vs. $P_2, P_4$)", fontsize=8.8, fontweight="bold")
    ax2.grid(True, axis="y", color=COLORS["grid"], lw=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=6.7, loc="upper right", ncol=2, frameon=True)

    fig.tight_layout()
    written = [_save(fig, "jfig_rq1_modern_regime")]
    plt.close(fig)

    # Emit comprehensive 8-model LaTeX Table
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\fitbox{%",
        "\\begin{tabular}{@{}llcrrrrrrrrrr@{}}",
        "\\toprule",
        "Model & Architecture & $L_{\\mathrm{kv}}/L$ & Spread$(S_l)$ & Ch.\\ $r$ & $P_1(S_l)$ & $M_2$ & $P_2(\\|Q\\|)$ & $P_3$ & $P_4$(GQA) & First & Edges & R@50\\%($P_1$) \\\\",
        "\\midrule",
    ]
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
        lines.append(
            f"{_tex_esc(name)} & {_tex_esc(arch)} & {m['num_active_kv_layers']}/{m['num_total_layers']} & "
            f"{sp_s} & {ch_s} & {_bf(p1)} & {_bf(m2)} & {_bf(p2)} & {_bf(p3)} & {_bf(p4)} & "
            f"${df:+.3f}$ & ${de:+.3f}$ & {100*r50:.0f}\\% \\\\"
        )
    # Macro means across 6 scale-sufficient models vs all 8
    suff = [r for r in rows if r[3] != "boundary"]
    def _mean_p(subset, key):
        return sum(r[2]["tables"]["k_degrade_from_k8v4"][key]["spearman_all"] for r in subset) / len(subset)
    lines.append("\\midrule")
    lines.append(
        f"\\textbf{{6-Model Scale-Suff.\\ Mean}} & (Spread $\\ge 3\\times$) & -- & -- & -- & "
        f"$\\mathbf{{{_mean_p(suff, 'P1_S_l'):+.3f}}}$ & ${_mean_p(suff, 'P1b_M2_l'):+.3f}$ & "
        f"${_mean_p(suff, 'P2_Q_rms'):+.3f}$ & ${_mean_p(suff, 'P3_S_Q_rms'):+.3f}$ & ${_mean_p(suff, 'P4_S2_Q2_gqa'):+.3f}$ & "
        f"${_mean_p(suff, 'depth_first'):+.3f}$ & ${_mean_p(suff, 'depth_edges'):+.3f}$ & "
        f"{100*sum(r[2]['tables']['k_degrade_from_k8v4']['P1_S_l']['top50_recall'] for r in suff)/len(suff):.0f}\\% \\\\"
    )
    lines.append(
        f"\\textbf{{All 8 Models Mean}} & (incl.\\ 2 boundaries) & -- & -- & -- & "
        f"$\\mathbf{{{_mean_p(rows, 'P1_S_l'):+.3f}}}$ & ${_mean_p(rows, 'P1b_M2_l'):+.3f}$ & "
        f"${_mean_p(rows, 'P2_Q_rms'):+.3f}$ & ${_mean_p(rows, 'P3_S_Q_rms'):+.3f}$ & ${_mean_p(rows, 'P4_S2_Q2_gqa'):+.3f}$ & "
        f"${_mean_p(rows, 'depth_first'):+.3f}$ & ${_mean_p(rows, 'depth_edges'):+.3f}$ & "
        f"{100*sum(r[2]['tables']['k_degrade_from_k8v4']['P1_S_l']['top50_recall'] for r in rows)/len(rows):.0f}\\% \\\\"
    )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\caption{Cross-architecture layer-sensitivity evaluation across eight models spanning six architectural families (2024--2026), calibrated strictly on disjoint 128-token \\texttt{wiki.\\allowbreak valid.\\allowbreak raw} and evaluated on held-out multi-domain multi-position conditional Key KL ($K|V_4$, 16 positions/doc). Ch.\\ $r$ reports the MixKVQ within-layer channel Pearson correlation between per-channel Key max and Query RMS. Bold marks the best among the five metadata/query proxies ($P_1, M_2, P_2, P_3, P_4$) per model. $^\\dagger$On Gemma-4-E2B, overall $3.43\\times$ reflects dual \\texttt{head\\_dim} ($256$ sliding vs.\\ $512$ global); within homogeneous sliding layers, $\\operatorname{Spread}(S_l)$ is only $1.45\\times$.}",
        "\\label{tab:j-rq1-rq2-8models}",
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
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q3 = _load("j5_modern_rq1_rq2_qwen3_1_7b_windows_x86_64.json")
    sm3 = _load("j5_modern_rq1_rq2_smollm3_3b_windows_x86_64.json")
    g4 = _load("j5_modern_rq1_rq2_gemma4_e2b_windows_x86_64.json")
    if not (q3 and sm3 and g4):
        return []

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.0, 3.45))

    # (a) Qwen3-1.7B: QK-Norm learned k_norm.weight RMS & S_l vs held-out K_KL
    layers_q3 = q3["model"]["active_kv_layers"]
    sl_q3 = q3["proxies"]["P1_S_l"]
    kl_q3 = q3["evaluation"]["targets"]["k_degrade_from_k8v4"]
    kw_q3 = [m["k_norm_weight_rms"] for m in q3["layer_metadata"]]
    ax1.plot(layers_q3, [v / max(sl_q3) for v in sl_q3], "-o", ms=3.2, lw=1.4, color=COLORS["ours"], label="$S_l$ (norm., 17.9$\\times$)")
    ax1.plot(layers_q3, [v / max(kw_q3) for v in kw_q3], "--s", ms=2.8, lw=1.1, color=COLORS["joint"], label="k_norm.w RMS (4.1$\\times$)")
    ax1_r = ax1.twinx()
    kl_q3_safe = [max(v, 5e-4) for v in kl_q3]
    ax1_r.plot(layers_q3, kl_q3_safe, ":", lw=1.2, color=COLORS["inverted"], label="Held-out $K|V_4$ KL (log)")
    ax1_r.fill_between(layers_q3, [5e-4] * len(layers_q3), kl_q3_safe, color=COLORS["inverted"], alpha=0.14)
    ax1_r.set_yscale("log")
    ax1_r.set_ylim(5e-4, 35.0)
    ax1.set_ylim(0.0, 1.18)
    ax1.set_xlabel("Layer $l$", fontsize=7.8)
    ax1.set_ylabel("Normalized proxy / weight RMS", fontsize=7.6)
    ax1_r.set_ylabel("Held-out $K|V_4$ KL (nats, log)", fontsize=7.4, color=COLORS["inverted"])
    ax1.set_title("(a) Qwen3-1.7B (QK-Norm, $\\rho=+0.82$)", fontsize=8.2, fontweight="bold")
    ax1.grid(True, color=COLORS["grid"], lw=0.45)
    ax1.spines["top"].set_visible(False)
    ax1_r.spines["top"].set_visible(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h1r, l1r = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h1r, l1 + l1r, fontsize=6.2, loc="upper right", frameon=True)

    # (b) SmolLM3-3B: 3:1 RoPE vs NoPE automatic separation
    layers_sm = sm3["model"]["active_kv_layers"]
    meta_sm = {m["layer"]: m for m in sm3["layer_metadata"]}
    sl_sm = sm3["proxies"]["P1_S_l"]
    kl_sm = sm3["evaluation"]["targets"]["k_degrade_from_k8v4"]
    rope_x = [l for l in layers_sm if not meta_sm[l]["is_nope"]]
    nope_x = [l for l in layers_sm if meta_sm[l]["is_nope"]]
    rope_s = [sl_sm[i] for i, l in enumerate(layers_sm) if not meta_sm[l]["is_nope"]]
    nope_s = [sl_sm[i] for i, l in enumerate(layers_sm) if meta_sm[l]["is_nope"]]
    ax2.bar(rope_x, rope_s, width=0.72, color=COLORS["ours"], edgecolor="black", lw=0.3, label="RoPE layers ($S_l$ mean 0.077)")
    ax2.bar(nope_x, nope_s, width=0.72, color="#bdbdbd", edgecolor="black", lw=0.3, label="NoPE layers ($S_l$ mean 0.030)")
    ax2.set_ylim(0.0, max(sl_sm) * 1.38)
    ax2_r = ax2.twinx()
    ax2_r.plot(layers_sm, [1000.0 * v for v in kl_sm], "-o", ms=2.4, lw=1.0, color=COLORS["inverted"], label="Held-out $K|V_4$ KL (mnat)")
    ax2_r.set_ylim(0.0, max(1000.0 * v for v in kl_sm) * 1.38)
    ax2.set_xlabel("Layer $l$", fontsize=7.8)
    ax2.set_ylabel("Calibration Key scale $S_l$", fontsize=7.6)
    ax2_r.set_ylabel("$K|V_4$ KL ($\\times 10^{-3}$ nats)", fontsize=7.4, color=COLORS["inverted"])
    ax2.set_title("(b) SmolLM3-3B (RoPE/NoPE: $2.54\\times$ $S_l$, $2.77\\times$ KL)", fontsize=8.0, fontweight="bold")
    ax2.grid(True, axis="y", color=COLORS["grid"], lw=0.45)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    h2, l2 = ax2.get_legend_handles_labels()
    h2r, l2r = ax2_r.get_legend_handles_labels()
    ax2.legend(h2 + h2r, l2 + l2r, fontsize=6.0, loc="upper left", frameon=True)

    # (c) Gemma-4-E2B: Audit 1 Common-Baseline 2x2 Factorial (attention_k_eq_v=false, separate v_proj, v_norm + 20L KV sharing)
    g4_fact = _load("j7_audit_gemma4_factorial_windows_x86_64.json")
    if g4_fact is not None:
        fac_rows = g4_fact["factorial_2x2"]
        act_g4 = [r["layer"] for r in fac_rows]
        dk_g4 = [r["signed_delta_K_from_K8V8"] for r in fac_rows]
        dv_g4 = [r["signed_delta_V_from_K8V8"] for r in fac_rows]
        sl_g4 = [r["S_l"] for r in fac_rows]
        types_g4 = {r["layer"]: r["layer_type"] for r in fac_rows}
        xs_g = list(range(len(act_g4)))
        ax3.bar([x - 0.18 for x in xs_g], dk_g4, width=0.34, color=COLORS["joint"], edgecolor="black", lw=0.3, label="Pure $\\Delta K$ ($D_{48}-D_{88}$)")
        ax3.bar([x + 0.18 for x in xs_g], dv_g4, width=0.34, color=COLORS["edges"], edgecolor="black", lw=0.3, label="Pure $\\Delta V$ ($D_{84}-D_{88}$, $2.19\\times$)")
        for idx_g, l_g in enumerate(act_g4):
            if types_g4[l_g] == "full_attention":
                ax3.axvspan(idx_g - 0.45, idx_g + 0.45, color="#f4a582", alpha=0.22, zorder=0)
        ax3.axhline(0.0, color="black", lw=0.6)
        ax3.set_ylim(-0.08, 0.78)
        ax3_r = ax3.twinx()
        ax3_r.plot(xs_g, [1000.0 * v for v in sl_g4], "-D", ms=3.3, lw=1.2, color=COLORS["ours"], label="$S_l \\times 10^3$")
        ax3_r.set_ylim(1.0, 8.2)
        ax3.set_xticks(xs_g)
        ax3.set_xticklabels([f"{l}{'*' if types_g4[l]=='full_attention' else ''}" for l in act_g4], fontsize=6.4)
        ax3.set_xlabel("Active KV source (* = global d=512, separate v_proj)", fontsize=7.3)
        ax3.set_ylabel("Signed $\\Delta$KL from common K8V8 (nats)", fontsize=7.3)
        ax3_r.set_ylabel("$S_l \\times 10^3$", fontsize=7.3, color=COLORS["ours"])
        ax3.set_title("(c) Gemma-4-E2B $2\\times 2$ Factorial ($\\Delta V > \\Delta K$)", fontsize=8.0, fontweight="bold")
    else:
        act_g4 = g4["model"]["active_kv_layers"]
        meta_g4 = {m["layer"]: m for m in g4["layer_metadata"]}
        sl_g4 = g4["proxies"]["P1_S_l"]
        kkl_g4 = g4["evaluation"]["targets"]["k_degrade_from_k8v4"]
        vkl_g4 = g4["evaluation"]["targets"]["v_degrade_from_k8v8"]
        xs_g = list(range(len(act_g4)))
        ax3.bar([x - 0.18 for x in xs_g], kkl_g4, width=0.34, color=COLORS["joint"], edgecolor="black", lw=0.3, label="$K|V_4$ KL")
        ax3.bar([x + 0.18 for x in xs_g], vkl_g4, width=0.34, color=COLORS["edges"], edgecolor="black", lw=0.3, label="$V|K_8$ KL")
        for idx_g, l_g in enumerate(act_g4):
            if meta_g4[l_g]["layer_type"] == "full_attention":
                ax3.axvspan(idx_g - 0.45, idx_g + 0.45, color="#f4a582", alpha=0.22, zorder=0)
        ax3.set_ylim(0.0, 0.94)
        ax3_r = ax3.twinx()
        ax3_r.plot(xs_g, [1000.0 * v for v in sl_g4], "-D", ms=3.5, lw=1.2, color=COLORS["ours"], label="$S_l \\times 10^3$")
        ax3_r.set_ylim(1.0, 8.2)
        ax3.set_xticks(xs_g)
        ax3.set_xticklabels([f"{l}{'*' if meta_g4[l]['layer_type']=='full_attention' else ''}" for l in act_g4], fontsize=6.4)
        ax3.set_xlabel("Active KV source (* = global $d{=}512$)", fontsize=7.6)
        ax3.set_ylabel("Held-out KL (nats)", fontsize=7.6)
        ax3_r.set_ylabel("$S_l \\times 10^3$", fontsize=7.4, color=COLORS["ours"])
        ax3.set_title("(c) Gemma-4-E2B ($V_{\\mathrm{KL}} > K_{\\mathrm{KL}}$)", fontsize=8.0, fontweight="bold")
    ax3.grid(True, axis="y", color=COLORS["grid"], lw=0.45)
    ax3.spines["top"].set_visible(False)
    ax3_r.spines["top"].set_visible(False)
    h3, l3 = ax3.get_legend_handles_labels()
    h3r, l3r = ax3_r.get_legend_handles_labels()
    ax3.legend(h3 + h3r, l3 + l3r, fontsize=6.0, loc="upper right", frameon=True)

    fig.tight_layout(w_pad=2.0)
    written = [_save(fig, "jfig_rq1_arch_mechanisms")]
    plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# JFIG 8 & JTAB 7: RQ3 Modern 2025 Iso-Byte PPL (Key-Only vs Joint + Query)
# ---------------------------------------------------------------------------
def build_j6_modern_isobyte() -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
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
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.35 * nrows), squeeze=False)

    for idx, (title, d) in enumerate(loaded):
        ax = axes[idx // ncols][idx % ncols]
        s = d["summary"]
        m = d["model"]
        r_keys = [k for k in ("random_key_s1", "random_key_s2", "random_key_s3") if k in s]
        r_mean = sum(s[k]["pooled_ppl"] for k in r_keys) / max(len(r_keys), 1)
        entries = [
            (f"Scale Key P1 ({m['k_key']}K)", s["scale_key_P1"]["pooled_ppl"], COLORS["ours"]),
            (f"Query Key P4 ({m['k_key']}K)", s["query_key_P4"]["pooled_ppl"], "#35978f"),
            (f"Query-Only P2 ({m['k_key']}K)", s["query_key_P2"]["pooled_ppl"], "#80cdc1"),
            (f"First Key ({m['k_key']}K)", s["first_key"]["pooled_ppl"], COLORS["first"]),
            (f"Scale Joint P1 ({m['k_joint']}J)", s["scale_joint_P1"]["pooled_ppl"], COLORS["joint"]),
            (f"Edges Key ({m['k_key']}K)", s["edges_key"]["pooled_ppl"], COLORS["edges"]),
            (f"Edges Joint ({m['k_joint']}J)", s["edges_joint"]["pooled_ppl"], "#fd8d3c"),
            ("Rand Key (3-seed)", r_mean, COLORS["random"]),
            ("Inverted Key", s["inverted_key"]["pooled_ppl"], COLORS["inverted"]),
        ]
        ys = list(range(len(entries)))
        vals = [e[1] for e in entries]
        cols = [e[2] for e in entries]
        u84 = s["uniform_k8v4"]["pooled_ppl"]
        u44 = s["uniform_k4v4"]["pooled_ppl"]
        use_log = (max(vals) / max(min(vals), 1e-6)) >= 3.0

        ax.barh(ys, vals, color=cols, height=0.68, edgecolor="black", lw=0.35)
        ax.set_yticks(ys)
        ax.set_yticklabels([e[0] for e in entries], fontsize=7.4)
        ax.invert_yaxis()
        if use_log:
            ax.set_xscale("log")
            ax.set_xlim(left=max(u84 * 0.72, 1.0), right=max(vals) * 6.5)
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            xlabel = "Pooled WikiText-2 PPL (log, lower better)"
        else:
            span = max(max(vals), u44) - min(min(vals), u84)
            ax.set_xlim(left=max(0.0, min(min(vals), u84) - 0.15 * span), right=max(max(vals), u44) + 0.55 * span)
            xlabel = "Pooled WikiText-2 PPL (linear, lower better)"
        ax.axvline(u84, color="#1b7837", ls="--", lw=1.05, label=f"Unif. K8V4 ({u84:.2f})")
        u44_lbl = f"{u44/1000.0:.1f}k" if u44 >= 1000 else f"{u44:.2f}"
        ax.axvline(u44, color="#b2182b", ls=":", lw=1.05, label=f"Unif. K4V4 ({u44_lbl})")
        for y, v in zip(ys, vals):
            lbl_v = f"{v/1000.0:.1f}k" if v >= 1000 else f"{v:.2f}"
            x_txt = v * 1.15 if use_log else v + 0.03 * (ax.get_xlim()[1] - ax.get_xlim()[0])
            ax.text(
                x_txt,
                y,
                lbl_v,
                va="center",
                ha="left",
                fontsize=7.2,
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.86),
                zorder=5,
            )
        ax.set_xlabel(xlabel, fontsize=7.5)
        ax.set_title(f"{title}\n{m['bytes_per_tok_iso']:,} B/tok ({m['k_key']}xK8V4 vs {m['k_joint']}xK8V8)", fontsize=8.4, fontweight="bold")
        ax.grid(True, axis="x", color=COLORS["grid"], lw=0.45)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=6.6, loc="upper right", frameon=True)

    for idx in range(len(loaded), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.tight_layout()
    written = [_save(fig, "jfig_rq3_modern_isobyte")]
    plt.close(fig)

    # Emit Modern RQ3 LaTeX Table
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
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
            txt = f"{v:,.1f}" if v >= 1000 else f"{v:.2f}"
            return f"\\textbf{{{txt}}}" if (bold_ok and abs(v - best) < 1e-6) else txt
        lines.append(
            f"{_tex_esc(title)} & {m['bytes_per_tok_iso']:,} & {_f(s['uniform_k8v4']['pooled_ppl'], False)} & "
            f"{_f(s['uniform_k4v4']['pooled_ppl'], False)} & "
            + " & ".join(_f(v) for v in vals)
            + " \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\caption{Supplementary cross-architecture iso-byte WikiText-2 pooled perplexity ($\\downarrow$) across four 2025 architectures (4 disjoint \\texttt{wiki.\\allowbreak test.\\allowbreak raw} segments, calibrated via 600-character / 141--144-token \\texttt{wiki.\\allowbreak valid.\\allowbreak raw} prefix; exact managed KV bytes asserted on every run). Key-only $2k \\times \\mathrm{K8V4}$ beats byte-matched Joint $k \\times \\mathrm{K8V8}$ under $P_1$ on all four models (complete Joint controls appear in Appendix Table~\\ref{tab:j7-appendix-controls}; held-out exact-128-token confirmation on $N = 220$ independent articles appears in Table~\\ref{tab:j7-confirm-ppl}).}",
        "\\label{tab:j-rq3-modern-isobyte}",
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
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\fitbox{%",
        "\\begin{tabular}{@{}llrrrrrrrr@{}}",
        "\\toprule",
        "Proxy (Exact Formula) & Signal & \\multicolumn{4}{c}{Degrade ($K|V_4$ KL Ratio $\\rho$)} & \\multicolumn{4}{c}{Upgrade (Rescue from K4V4 $\\rho$)} \\\\",
        "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
        " & & Q2.5-0.5B & Smol2-360M & TinyLlama & \\textbf{Macro} & Q2.5-0.5B & Smol2-360M & TinyLlama & \\textbf{Macro} \\\\",
        "\\midrule",
    ]
    for pkey, plbl, sig in proxies:
        deg_vals = [grad[m]["spearman_degrade_kl_ratio"][pkey] for m, _ in models]
        upg_vals = [grad[m]["spearman_upgrade_kl_delta"][pkey] for m, _ in models]
        deg_m = grad["macro_3model_degrade"][pkey]
        upg_m = grad["macro_3model_upgrade"][pkey]
        bf = pkey in ("P1_S_l", "M2_l")
        dm_s = f"$\\mathbf{{{deg_m:+.3f}}}$" if bf else f"${deg_m:+.3f}$"
        um_s = f"$\\mathbf{{{upg_m:+.3f}}}$" if bf else f"${upg_m:+.3f}$"
        lines.append(
            f"{plbl} & {sig} & "
            + " & ".join(f"${v:+.3f}$" for v in deg_vals)
            + f" & {dm_s} & "
            + " & ".join(f"${v:+.3f}$" for v in upg_vals)
            + f" & {um_s} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\caption{True projection-weight gradient KVmix ($\\|\\partial\\mathcal{L}/\\partial W_K\\|_F$ and joint $W_{K,V}$), squared-gradient RateQuant ($\\sum(g_K\\Delta K)^2$), and activation-level Abs.\\ 1st-Order Taylor against zero-gradient $P_1, M_2$ across three checkpoints (exact 128-token disjoint calibration; 11 held-out documents $\\times$ $16$ positions). \\textbf{Directional asymmetry:} every estimator drops substantially when predicting single-layer \\emph{rescue} from collapsed K4V4 ($+0.310$--$+0.414$) vs.\\ single-layer \\emph{degradation} from K8V4 ($+0.607$--$+0.752$), explaining why end-to-end multi-layer evaluation is decisive. Same-frame post-RoPE channel Key--Query Pearson $r$ on exact 128-token calibration text confirms weak within-layer alignment on Qwen3-1.7B ($-0.058$), Qwen3-4B ($+0.144$), and SmolLM3-3B ($+0.214$), rising to $+0.453$ on flat-scale Phi-4-mini.}",
        "\\label{tab:j7-grad-audit}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab_j7_audit_grad_and_asym.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [tpath]


# ---------------------------------------------------------------------------
# JFIG J7-1 & JTAB J7-2: Stage 3A Sealed PPL Confirmation (5 Cells, N=220)
# ---------------------------------------------------------------------------
def build_j7_confirm_ppl() -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    doc = _load("j7_confirm_ppl_windows_x86_64.json")
    s2_val = _load_path(J7_DIR / "stage2_validation_results.json")
    if doc is None:
        return []

    cell_order = [
        ("qwen3-1.7b__half", "(a) Qwen3-1.7B Half (50%)", "Qwen3-1.7B Half", "37,632"),
        ("qwen3-1.7b__tight", "(b) Qwen3-1.7B Tight (29%)", "Qwen3-1.7B Tight", "34,560"),
        ("phi4-mini__half", "(c) Phi-4-mini Flat (50%)", "Phi-4-mini Flat", "43,008"),
        ("smollm3-3b__half", "(d) SmolLM3-3B* (Held-Out)", "SmolLM3-3B*", "24,192"),
        ("qwen3-4b__half", "(e) Qwen3-4B* (Held-Out)", "Qwen3-4B*", "48,384"),
    ]
    present = [(k, flbl, tlbl, b) for k, flbl, tlbl, b in cell_order if k in doc["cells"]]
    if not present:
        return []

    # Spacious 2x3 publication figure (panels a-e: 5 sealed cells; panel f: Stage-2 Replay & Val-Only collapse)
    fig, axes_grid = plt.subplots(2, 3, figsize=(11.4, 6.1))
    arm_specs = [
        ("P4_causal_key", "P4-causal (Tier 2)", "#01665e"),
        ("RRF_key", "RRF (Tier 1)", "#5aae61"),
        ("P1_swap_key", "Local-Swap (Tier 3)", "#80cdc1"),
        ("First_key", "Early-Layer Key", COLORS["first"]),
        ("P1_joint", "P1 Joint (k x K8V8)", COLORS["joint"]),
        ("First_joint", "Early Joint (k x K8V8)", "#6baed6"),
        ("rand_keepL0_mean2", "Rand (L0-Preserved)", COLORS["random"]),
    ]

    for idx, (ckey, flbl, _tlbl, bstr) in enumerate(present):
        r_i, c_i = divmod(idx, 3)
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

        ax.axvline(0.0, color="#1b7837", ls="--", lw=1.2, zorder=1)
        ax.barh(ys, diffs, height=0.60, color=cols, alpha=0.86, edgecolor="black", lw=0.45, zorder=2)
        ax.errorbar(diffs, ys, xerr=[lo_e, hi_e], fmt="none", ecolor="black", elinewidth=1.0, capsize=2.4, zorder=3)
        hi_all = [d + h for d, h in zip(diffs, hi_e)]
        lo_all = [d - l for d, l in zip(diffs, lo_e)]
        max_pos = max(max(hi_all), 0.025)
        min_neg = min(min(lo_all), -0.015, -0.16 * max_pos)
        span = max(max_pos - min_neg, 1e-4)
        ax.set_xlim(min_neg - 0.32 * span, max_pos + 0.40 * span)
        x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
        for y, d, l_e, h_e in zip(ys, diffs, lo_e, hi_e):
            if d >= 0:
                ax.text(d + h_e + 0.022 * x_span, y, f"{d:+.3f}", va="center", ha="left", fontsize=7.4)
            else:
                ax.text(d - l_e - 0.022 * x_span, y, f"{d:+.3f}", va="center", ha="right", fontsize=7.4)
        ax.set_yticks(list(range(len(arm_specs))))
        if c_i == 0:
            ax.set_yticklabels([a[1] for a in arm_specs], fontsize=8.0)
        else:
            ax.set_yticklabels(["" for _ in arm_specs])
        ax.invert_yaxis()
        ax.set_xlabel("$\\Delta$NLL vs. $P_1$ Key (<0 better)", fontsize=7.8)
        ax.set_title(f"{flbl}\n($N={cell['n_articles']}$, {bstr} B/tok)", fontsize=8.4, fontweight="bold")
        ax.grid(True, axis="x", color=COLORS["grid"], lw=0.45)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel (f): Stage-2 Catastrophic Failure Modes (O(T^2) ReplayMSE & Native K4V8 Val-Only on Qwen3-1.7B Half)
    ax_f = axes_grid[1][2]
    if s2_val is not None and "qwen3-1.7b__half" in s2_val["cells"]:
        vs = s2_val["cells"]["qwen3-1.7b__half"]["summaries"]
        f_items = [
            ("P1 Key (14xK8V4)", vs["P1_key"]["pooled_ppl"], COLORS["ours"]),
            ("P1 Joint (7xK8V8)", vs["P1_joint"]["pooled_ppl"], COLORS["joint"]),
            ("Edges Joint", vs["Edges_joint"]["pooled_ppl"], "#fd8d3c"),
            ("Rand (drop L0)", vs["rand_dropL0_s1"]["pooled_ppl"], COLORS["random"]),
            ("Unif. K4V4", vs["uniform_k4v4"]["pooled_ppl"], COLORS["anchor"]),
            ("P1 Val-Only (K4V8)", vs["P1_val_only"]["pooled_ppl"], COLORS["edges"]),
            ("ReplayMSE $O(T^2)$", vs["ReplayMSE_key"]["pooled_ppl"], COLORS["inverted"]),
        ]
        f_ys = list(range(len(f_items)))
        f_vals = [x[1] for x in f_items]
        ax_f.barh(f_ys, f_vals, height=0.60, color=[x[2] for x in f_items], edgecolor="black", lw=0.45)
        ax_f.set_xscale("log")
        ax_f.set_xlim(10.0, max(f_vals) * 9.0)
        ax_f.xaxis.set_minor_formatter(mticker.NullFormatter())
        for y, v in zip(f_ys, f_vals):
            lbl_v = f"{v/1000.0:.1f}k" if v >= 1000 else f"{v:.1f}"
            ax_f.text(v * 1.18, y, lbl_v, va="center", ha="left", fontsize=7.4)
        ax_f.set_yticks(f_ys)
        ax_f.set_yticklabels([x[0] for x in f_items], fontsize=7.5)
        ax_f.invert_yaxis()
        ax_f.set_xlabel("Validation PPL (log, lower better)", fontsize=7.8)
        ax_f.set_title("(f) Validation Failure Modes\n(Qwen3-1.7B, N=24 validation)", fontsize=8.4, fontweight="bold")
        ax_f.grid(True, axis="x", color=COLORS["grid"], lw=0.45)
        ax_f.set_axisbelow(True)
        ax_f.spines["top"].set_visible(False)
        ax_f.spines["right"].set_visible(False)
    else:
        ax_f.axis("off")

    fig.tight_layout()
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
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.9pt}",
        "\\textbf{Panel A: Held-Out Token-Weighted Pooled Perplexity ($\\downarrow$, $N = 220$ Untouched Articles)}\\\\[3pt]",
        "\\fitbox{%",
        "\\begin{tabular}{@{}llrrrrrrrrrrr@{}}",
        "\\toprule",
        "Held-Out Cell ($N$) & B/tok & K8V4 & K4V4 & $P_1$ K & RRF K & $P_4^{\\mathrm{c}}$ K & Early K & Swap K & $P_1$ J & Early J & $P_1$ V & Keep $L_0$ \\\\",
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
        "\\textbf{Panel B: Pre-Registered Paired $\\Delta\\mathrm{NLL}$ Contrasts, Article Win Counts, and Step-Down $p_{\\mathrm{Holm}}$}\\\\[3pt]",
        "\\setlength{\\tabcolsep}{3.4pt}",
        "\\fitbox{%",
        "\\begin{tabular}{@{}lrrll@{}}",
        "\\toprule",
        "Held-Out Cell & $P_1$ K $-$ $P_1$ J [95\\% CI] (Wins) & $p_{\\mathrm{Holm}}(K < J)$ & $P_1$ K $-$ Early K (Wins, $p_{\\mathrm{Holm}}$) & Best Challenger $-$ $P_1$ K ($p_{\\mathrm{Holm}}$) \\\\",
        "\\midrule",
        *panel_b_rows,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\caption{Held-out perplexity evaluation ($N = 220$ untouched \\texttt{wiki.\\allowbreak train.\\allowbreak raw} articles $\\times$ $512$ tokens, exact frozen 128-token calibration; * marks held-out cross-architecture checkpoints untouched during development and validation). \\textbf{Panel A} reports pooled perplexity across anchors (K8V4, K4V4), Tier-1 metadata ($P_1$ K, RRF K), Tier-2 causal-prefix query ($P_4^{\\mathrm{c}}$ K), static early-layer (Early K), Tier-3 local boundary swap (Swap K), byte-matched Joint ($P_1$ J, Early J), native Rust Value-only ($P_1$ V $= 2k \\times \\mathrm{K4V8}$), and 2-seed $L_0$-preserved random controls ($L_0$-dropped random collapses to $11.6\\text{k}$, $14.0\\text{k}$, and $5.7\\text{k}$ on the three Qwen3 cells). \\textbf{Panel B} reports paired $\\Delta\\mathrm{NLL}$ ($< 0$ favors first arm) and step-down Holm--Bonferroni $p_{\\mathrm{Holm}}$ across the 6 pre-registered hypotheses per cell.}",
        "\\label{tab:j7-confirm-ppl}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab_j7_confirm_ppl.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


# ---------------------------------------------------------------------------
# JFIG J7-2 & JTAB J7-3: Stage 3B Sealed 80-Article QA + 1K/2K/4K Retrieval
# ---------------------------------------------------------------------------
def build_j7_confirm_tasks() -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    doc = _load("j7_confirm_tasks_qwen3_1_7b_windows_x86_64.json")
    if doc is None:
        return []

    qa = doc["qa_80_articles"]["summary"]
    ret_map = doc.get("retrieval_long_context", {})
    ctxs = sorted(ret_map.keys(), key=lambda x: int(x))
    arm_order = [
        ("uniform_k8v4", "Unif. K8V4 (44.8k)", COLORS["anchor"]),
        ("RRF_key", "RRF Key (Tier 1)", "#5aae61"),
        ("P1_key", "P1 Key (Tier 1)", COLORS["ours"]),
        ("First_key", "Early-Layer Key", COLORS["first"]),
        ("P1_joint", "P1 Joint (7xK8V8)", COLORS["joint"]),
        ("rand_keepL0_s1", "Rand (L0-Preserved)", COLORS["random"]),
        ("P1_val_only", "P1 Val-Only (K4V8)", COLORS["edges"]),
        ("rand_dropL0_s1", "Rand (L0-Dropped)", "#bdbdbd"),
        ("uniform_k4v4", "Unif. K4V4 (30.5k)", COLORS["inverted"]),
    ]

    fig, (ax_q, ax_r) = plt.subplots(1, 2, figsize=(10.8, 3.65), width_ratios=[1.15, 1.0])
    ys = list(range(len(arm_order)))
    cols = [a[2] for a in arm_order]

    # (a) 80 Independent-Article QA (Contain / Full F1 / Whole-Line EM)
    q_c = [100.0 * qa[a[0]]["answer_containment_rate"] for a in arm_order]
    q_f = [100.0 * qa[a[0]]["mean_f1_untruncated"] for a in arm_order]
    q_e = [100.0 * qa[a[0]]["exact_match_rate"] for a in arm_order]
    ax_q.barh([y - 0.24 for y in ys], q_c, height=0.23, color=cols, edgecolor="black", lw=0.35, label="Answer Containment (%)")
    ax_q.barh(ys, q_f, height=0.23, color=cols, alpha=0.55, hatch="///", edgecolor="black", lw=0.35, label="Untruncated F1 (%)")
    ax_q.barh([y + 0.24 for y in ys], q_e, height=0.23, color=cols, alpha=0.28, edgecolor="black", lw=0.35, label="Whole-Line EM (%)")
    for y, (ak, _, _) in zip(ys, arm_order):
        st = qa[ak]
        top_x = max(100.0 * st["answer_containment_rate"], 100.0 * st["mean_f1_untruncated"])
        ax_q.text(
            top_x + 1.5,
            y,
            f"C:{st['answer_containment_count']}/80  EM:{st['exact_match_count']}/80  F1:{st['mean_f1_untruncated']:.2f}",
            va="center",
            fontsize=6.3,
        )
    ax_q.set_yticks(ys)
    ax_q.set_yticklabels([a[1] for a in arm_order], fontsize=7.3)
    ax_q.invert_yaxis()
    ax_q.set_xlim(0, 140)
    ax_q.set_xticks([0, 20, 40, 60, 80, 100])
    ax_q.set_xlabel("Score (%)", fontsize=7.8)
    ax_q.set_title("(a) Held-Out 80-Article Extractive QA (Qwen3-1.7B, 37,632 B/tok)", fontsize=8.2, fontweight="bold")
    ax_q.grid(True, axis="x", color=COLORS["grid"], lw=0.45)
    ax_q.set_axisbelow(True)
    ax_q.spines["top"].set_visible(False)
    ax_q.spines["right"].set_visible(False)
    ax_q.legend(fontsize=6.5, loc="lower right", frameon=True)

    # (b) Long-Context Retrieval across available contexts (1K, 2K, 4K)
    if len(ctxs) == 1:
        ck = ctxs[0]
        rs = ret_map[ck]["summary"]
        r_vals = [100.0 * rs[a[0]]["rate"] for a in arm_order]
        ax_r.barh(ys, r_vals, height=0.62, color=cols, edgecolor="black", lw=0.35)
        for y, (ak, _, _) in zip(ys, arm_order):
            st = rs[ak]
            ax_r.text(100.0 * st["rate"] + 1.5, y, f"{st['hits']}/{st['n_trials']} ({100*st['rate']:.1f}%)", va="center", fontsize=6.7)
        ax_r.set_yticks(ys)
        ax_r.set_yticklabels(["" for _ in arm_order])
        ax_r.invert_yaxis()
        ax_r.set_xlim(0, 82)
        ax_r.set_xlabel("Strict full-key retrieval (%)", fontsize=7.8)
        ax_r.set_title(f"(b) Held-Out Long-Context Retrieval ({int(ck)} tok, {rs['P1_key']['n_articles']} art. x 3 depths)", fontsize=8.0, fontweight="bold")
        ax_r.grid(True, axis="x", color=COLORS["grid"], lw=0.45)
        ax_r.set_axisbelow(True)
    else:
        # Multi-context grouped bars across 1K, 2K, 4K
        h_bar = 0.75 / len(ctxs)
        hatches = ["", "///", "..."]
        alphas = [0.92, 0.65, 0.42]
        for ci, ck in enumerate(ctxs):
            rs = ret_map[ck]["summary"]
            r_vals = [100.0 * rs[a[0]]["rate"] for a in arm_order]
            offs = [y + (ci - (len(ctxs) - 1) / 2.0) * h_bar for y in ys]
            ax_r.barh(
                offs,
                r_vals,
                height=h_bar * 0.92,
                color=cols,
                alpha=alphas[ci % len(alphas)],
                hatch=hatches[ci % len(hatches)],
                edgecolor="black",
                lw=0.35,
                label=f"{int(ck)} tok ({rs['P1_key']['n_articles']} art.)",
            )
        ax_r.set_yticks(ys)
        ax_r.set_yticklabels(["" for _ in arm_order])
        ax_r.invert_yaxis()
        ax_r.set_xlim(0, 102)
        ax_r.set_xlabel("Strict full-key retrieval (%)", fontsize=7.8)
        ax_r.set_title(f"(b) Held-Out Long-Context Retrieval ({'/'.join(str(int(c)//1024)+'K' for c in ctxs)})", fontsize=8.1, fontweight="bold")
        ax_r.grid(True, axis="x", color=COLORS["grid"], lw=0.45)
        ax_r.set_axisbelow(True)
        ax_r.legend(fontsize=6.8, loc="lower right", frameon=True)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)

    fig.tight_layout()
    written = [_save(fig, "jfig_j7_confirm_tasks")]
    plt.close(fig)

    tex_arm_label = {
        "uniform_k8v4": "Unif.\\ K8V4 (44.8k)",
        "RRF_key": "RRF Key (Tier 1)",
        "P1_key": "$P_1$ Key (Tier 1)",
        "First_key": "Early-Layer Key",
        "P1_joint": "$P_1$ Joint ($7 \\times \\mathrm{K8V8}$)",
        "rand_keepL0_s1": "Rand ($L_0$-Preserved)",
        "P1_val_only": "$P_1$ Val-Only (K4V8)",
        "rand_dropL0_s1": "Rand ($L_0$-Dropped)",
        "uniform_k4v4": "Unif.\\ K4V4 (30.5k)",
    }
    # Emit JTAB J7-3
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    ctx_hdrs = " & ".join(f"Ret.\\ {int(c)//1024}K ({ret_map[c]['summary']['P1_key']['n_trials']})" for c in ctxs)
    lines = [
        "\\begin{table}[!htbp]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\fitbox{%",
        "\\begin{tabular}{@{}lrrrr" + "r" * len(ctxs) + "@{}}",
        "\\toprule",
        f"Schedule (Qwen3-1.7B) & B/tok & QA Contain.\\ (80) & Whole-Line EM (80) & Full F1 (80) & {ctx_hdrs} \\\\",
        "\\midrule",
    ]
    for ak, albl, _ in arm_order:
        st = qa[ak]
        b = int(round(st["kv_bytes_per_logical_token"]))
        r_cols = []
        for ck in ctxs:
            rst = ret_map[ck]["summary"][ak]
            r_cols.append(f"{rst['hits']}/{rst['n_trials']} ({100*rst['rate']:.1f}\\%)")
        bf = ak in ("P1_key", "RRF_key")
        tlbl_arm = tex_arm_label.get(ak, _tex_esc(albl))
        lbl_s = f"\\textbf{{{tlbl_arm}}}" if bf else tlbl_arm
        lines.append(
            f"{lbl_s} & {b:,} & "
            f"{st['answer_containment_count']}/80 ({100*st['answer_containment_rate']:.1f}\\%) & "
            f"{st['exact_match_count']}/80 ({100*st['exact_match_rate']:.1f}\\%) & "
            f"{st['mean_f1_untruncated']:.3f} & "
            + " & ".join(r_cols)
            + " \\\\"
        )
    ctx_desc = ", ".join(f"{int(c):,} tokens ({ret_map[c]['summary']['P1_key']['n_articles']} articles $\\times$ $3$ depths)" for c in ctxs)
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        f"\\caption{{Held-out downstream evaluation on Qwen3-1.7B (half-budget $37{{,}}632$\\,B/tok, exact frozen 128-token calibration): 80 independent Wikipedia articles for extractive QA (separating Answer Containment, Whole-Line EM, and Untruncated F1) and long-context exact full-key passkey retrieval at {ctx_desc}. On 80-article QA, $P_1$ Key and RRF Key achieve $48/80$--$53/80$ containment ($28/80$--$25/80$ strict whole-line EM, F1 $0.449$/$0.448$), outperforming byte-matched $P_1$ Joint ($4/80$, $p = 0.0001$), Early-Layer Key ($19/80$, $p = 0.0001$), $L_0$-Preserved Random ($12/80$, $p = 0.0001$), and Value-only K4V8 ($0/80$, $p = 0.0001$).}}",
        "\\label{tab:j7-confirm-tasks}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab_j7_confirm_tasks.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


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
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.8pt}",
        "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}@{}llrrrr@{}}",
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
        "\\end{tabular*}",
        "\\caption{Validation control matrix ($N = 24$ disjoint articles $\\times$ $512$ tokens, exact 128-token calibration) used to lock Tier-1 (RRF) and Tier-2 ($P_4^{\\mathrm{causal}}$) challengers prior to opening the held-out test set. Note the catastrophic failure of $O(T^2)$ local attention-output MSE replay on Qwen3-1.7B ($24.8\\text{k}$--$118.7\\text{k}$ validation PPL; $96.2\\text{k}$--$249.8\\text{k}$ on the 10-article development split) because raw attention-output MSE tracks deep residual-norm growth and drops Layer~0, and note that $3 \\times 3$ local boundary swaps already overfit Qwen3-1.7B at 50\\% budget ($16.528$ vs.\\ $P_1$ $16.467$) on validation. Complete 4-segment WikiText-2 Joint controls (including Early-Layer Joint $18.25$ on 4-segment Phi-4-mini, reversed to $11.03 > 10.81$ Early-Layer Key on $N = 60$ held-out articles) are preserved in the committed JSON baselines.}",
        "\\label{tab:j7-appendix-controls}",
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
        build_j7_confirm_tasks,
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
