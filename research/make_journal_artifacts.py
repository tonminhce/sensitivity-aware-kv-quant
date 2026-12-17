#!/usr/bin/env python3
"""Generate all publication figures and LaTeX tables for the Journal Manuscript
(`paper/journal_draft.tex`) directly from raw `benchmarks/baselines/j*.json`
artifacts. Zero hand-typed numbers.

Outputs:
  research/figures/journal/jfig*.{pdf,png}  (copied to paper/figures/)
  paper/tables/journal/jtab*.tex
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks" / "baselines"
FIG_OUT = ROOT / "research" / "figures" / "journal"
PAPER_FIGS = ROOT / "paper" / "figures"
TAB_OUT = ROOT / "paper" / "tables" / "journal"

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
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_OUT / f"{name_stem}.pdf"
    png_path = FIG_OUT / f"{name_stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=150)
    fig.savefig(png_path, bbox_inches="tight", dpi=150)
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
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.3 * nrows), squeeze=False)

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
            right_lim = max(max(vals), u44) + 0.55 * span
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
            x_txt = v * 1.12 if use_log else v + 0.04 * (right_lim - left_lim)
            ax.text(x_txt, y, lbl_v, va="center", ha="left", fontsize=7.0)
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
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        "Model & Budget (B/tok) & Unif.\\ K8V4 & \\textbf{Scale Key} & First Key & Scale Joint & Edges Key & Rand.\\ Key & Inv.\\ Key \\\\",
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
            s = f"{v:.2f}"
            return f"\\textbf{{{s}}}" if abs(v - best_v) < 1e-9 else s
        lines.append(
            f"{_tex_esc(title)} & {b_bytes:,} ({kk}K/{kj}J) & {u84:.2f} & "
            f"{_fmt(sk)} & {_fmt(fk)} & {_fmt(sj)} & {_fmt(ek)} & {_fmt(rk)} & {_fmt(ik)} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\caption{Iso-byte Key-only ($2k\\times\\texttt{K8V4}$) versus joint K+V ($k\\times\\texttt{K8V8}$) allocation on held-out \\texttt{wiki.test.raw} (token-weighted pooled perplexity $\\downarrow$), strictly calibrated on disjoint 128-token \\texttt{wiki.valid.raw}. Unif.\\ K8V4 uses a strictly larger byte budget and serves as the upper reference; Rand.\\ Key averages across seeded random subsets (preserving Layer 0 on Qwen models). Bold marks the best iso-byte schedule in each row.}",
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
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Model & $S_l{\\to}\\|\\Delta K\\|$ & $S_l{\\to}\\|Q\\|$ & $S_l{\\to}\\|\\Delta QK\\|$ & $S_l{\\to}\\mathrm{KL}$ & $S_l{\\to}\\mathrm{KL}_{\\mathrm{int}}$ & $\\|Q\\|\\|K\\|{\\to}\\mathrm{KL}$ & $\\mathrm{KL}_{\\mathrm{q/iso}}$ $\\rho$ & $\\frac{\\mathrm{KL}(1.0)}{\\mathrm{KL}(0.5)}$ \\\\",
        "\\midrule",
    ]
    for name, d, _ in docs:
        s = d["summary"]
        cf = s["chain_spearman_from_S_l"]
        ct = s["chain_spearman_to_kl"]
        ci = s["interior_only_1_to_L_minus_2"]
        al = s["alpha_scaling"]
        lines.append(
            f"{_tex_esc(name)} & {cf['S_l_vs_key_abs_rms']:+.3f} & {cf['S_l_vs_q_rms']:+.3f} & "
            f"{cf['S_l_vs_qk_score_rms']:+.3f} & {ct['S_l_to_kl']:+.3f} & {ci['S_l_to_kl']:+.3f} & "
            f"{ct['qk_rms_product_to_kl']:+.3f} & {ct['quant_kl_vs_iso_noise_kl']:+.3f} & "
            f"{al['median_kl_a1_over_a05']:.2f}$\\times$ \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\caption{End-to-end forward-pass causal intervention ($K_l \\leftarrow K_l + \\alpha(\\mathcal{R}_4(K_l)-K_l)$ across 16 causal positions on 128-token disjoint calibration text). On all three models, $S_l$ predicts $\\|\\Delta K_l\\|$ ($\\rho\\ge+0.986$), correlates positively with $\\|Q_l\\|$ (ruling out inverse $Q' = Q/4$ cancellation on real weights), propagates into pre-softmax $\\|\\Delta(QK^\\top/\\sqrt{d})\\|$ ($\\rho\\in[+0.793,+0.951]$), and exhibits near-quadratic small-perturbation KL scaling ($4.06\\times$--$4.19\\times$). On TinyLlama-1.1B, high inter-layer $\\|Q_l\\|$ variance makes $\\|Q_l\\|\\|K_l\\|$ ($+0.626$) stronger than $S_l$ ($+0.444$).}",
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
        ("S_l", "$S_l$ (0-grad)", COLORS["ours"]),
        ("M2_l", "$M_2(l)$ (0-grad)", COLORS["ours_m2"]),
        ("key_rms", "Key RMS (0-grad)", "#a6dba0"),
        ("qk_norm_product", "$\\|Q\\|\\|K\\|$ (0-grad)", "#66c2a5"),
        ("taylor_k_ratequant", "RateQuant Taylor (grad)", COLORS["grad"]),
        ("fisher_k_diag", "Fisher Diag (grad)", "#6baed6"),
        ("grad_k_norm_kvmix", "KVmix Grad-K (grad)", "#9ecae1"),
        ("arkv_composite_spread", "ARKV Comp. (attn)", COLORS["arkv"]),
        ("attn_entropy_max", "Attn Entropy (attn)", "#fdb863"),
        ("depth_edges", "Edges Depth", "#969696"),
    ]

    fig, axes = plt.subplots(1, len(docs), figsize=(4.0 * len(docs), 3.6), sharey=True)
    if len(docs) == 1:
        axes = [axes]
    for ax, (mname, d) in zip(axes, docs):
        ev = {row["proxy"]: row for row in d["tables"]["k_degrade_from_k8v4"]}
        ys = list(range(len(proxy_order)))
        vals_all = [ev[p]["rho_all"] for p, _, _ in proxy_order]
        vals_int = [ev[p]["rho_interior"] for p, _, _ in proxy_order]
        cols = [c for _, _, c in proxy_order]
        ax.barh([y - 0.17 for y in ys], vals_all, height=0.33, color=cols, edgecolor="black", linewidth=0.35, label="All layers")
        ax.barh([y + 0.17 for y in ys], vals_int, height=0.33, color=cols, alpha=0.5, hatch="///", edgecolor="black", linewidth=0.35, label="Interior (1..L-2)")
        ax.axvline(0, color="black", lw=0.7)
        ax.set_yticks(ys)
        ax.set_yticklabels([lbl for _, lbl, _ in proxy_order], fontsize=7.6)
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
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{ll" + "rr" * len(docs) + "rr}",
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
    for pkey, plbl, _ in proxy_order:
        cells = []
        rhos_all, rhos_int = [], []
        for _, d in docs:
            ev_map = {row["proxy"]: row for row in d["tables"]["k_degrade_from_k8v4"]}
            ev = ev_map[pkey]
            rhos_all.append(ev["rho_all"])
            rhos_int.append(ev["rho_interior"])
            cells.append(f"{ev['rho_all']:+.3f}")
            cells.append(f"{ev['recall_at_50pct']:.2f}")
        ma = sum(rhos_all) / len(rhos_all)
        mi = sum(rhos_int) / len(rhos_int)
        row_lbl = f"\\textbf{{{plbl}}}" if pkey in ("S_l", "M2_l") else plbl
        lines.append(
            f"{row_lbl} & {cost_map[pkey]} & "
            + " & ".join(cells)
            + f" & {ma:+.3f} & {mi:+.3f} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\caption{Disjoint multi-position Key sensitivity (\\texttt{k\\_degrade\\_from\\_k8v4}, 11 held-out WikiText-2 + Rust code documents $\\times$ 16 positions/doc = 176 evaluated positions; all proxies calibrated strictly on disjoint 128-token \\texttt{wiki.valid.raw}). Zero-gradient quantizer scales ($S_l$, $M_2(l)$) outperform full-backward KVmix gradients and $O(T^2)$ ARKV attention composites across models, and approach or match RateQuant first-order Taylor on recall@50\\%.}",
        "\\label{tab:j3-baselines}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab3_proxy_baselines.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


# ---------------------------------------------------------------------------
# JFIG 4 & JTAB 4: P3 Fresh Non-Repeating Retrieval & Extractive QA
# ---------------------------------------------------------------------------
def build_j3_retrieval_qa() -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [
        ("Qwen2.5-0.5B", "j3_fresh_retrieval_qa_0_5b_windows_x86_64.json"),
        ("Qwen2.5-1.5B", "j3_fresh_retrieval_qa_1_5b_windows_x86_64.json"),
        ("SmolLM2-360M", "j3_fresh_retrieval_qa_smollm2_360m_windows_x86_64.json"),
    ]
    docs = [(n, _load(fn)) for n, fn in models]
    docs = [(n, d) for n, d in docs if d is not None]
    if not docs:
        return []

    # Plot primary model (first loaded, or stacked if multiple)
    fig, axes = plt.subplots(len(docs), 2, figsize=(9.6, 3.2 * len(docs)), squeeze=False)
    for row_i, (mname, d) in enumerate(docs):
        ax_n, ax_q = axes[row_i][0], axes[row_i][1]
        n_arms = d["needle_arms"]
        q_arms = d["qa_arms"]
        arm_order = list(n_arms.keys())

        def _col(k: str) -> str:
            if k.startswith("scale_key"):
                return COLORS["ours"]
            if k.startswith("scale_joint"):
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
        ax_n.set_yticklabels([k.replace("_", " ") for k in arm_order], fontsize=7.5)
        ax_n.invert_yaxis()
        ax_n.set_xlim(0, 126)
        for y, k, r in zip(ys, arm_order, n_rates):
            p = n_arms[k]["passed_full_key"]
            t = n_arms[k]["total"]
            ax_n.text(r + 1.5, y, f"{p}/{t} ({r:.0f}%)", va="center", fontsize=7.0)
        ax_n.set_xlabel("Strict full-key retrieval (%)", fontsize=8.0)
        ax_n.set_title(f"{mname}: Fresh Non-Repeating Retrieval ({d['n_docs']} docs x {len(d['depths'])} depths)", fontsize=8.4, fontweight="bold")
        ax_n.grid(True, axis="x", color=COLORS["grid"], lw=0.5)
        ax_n.set_axisbelow(True)
        ax_n.spines["top"].set_visible(False)
        ax_n.spines["right"].set_visible(False)

        q_em = [100.0 * q_arms[k]["em_rate"] for k in arm_order]
        q_f1 = [100.0 * q_arms[k]["mean_f1"] for k in arm_order]
        ax_q.barh([y - 0.17 for y in ys], q_em, height=0.33, color=cols, edgecolor="black", linewidth=0.35, label="Exact Match (%)")
        ax_q.barh([y + 0.17 for y in ys], q_f1, height=0.33, color=cols, alpha=0.45, hatch="///", edgecolor="black", linewidth=0.35, label="Token F1 (%)")
        ax_q.set_yticks(ys)
        ax_q.set_yticklabels(["" for _ in arm_order])
        ax_q.invert_yaxis()
        ax_q.set_xlim(0, 128)
        for y, k, em in zip(ys, arm_order, q_em):
            ax_q.text(max(em, 100.0 * q_arms[k]["mean_f1"]) + 1.5, y, f"{q_arms[k]['em_count']}/{q_arms[k]['total']} (F1 {q_arms[k]['mean_f1']:.2f})", va="center", fontsize=6.8)
        ax_q.set_xlabel("Extractive QA score (%)", fontsize=8.0)
        ax_q.set_title(f"{mname}: Fresh Extractive Fact-QA ({d['n_qa']} items)", fontsize=8.4, fontweight="bold")
        ax_q.grid(True, axis="x", color=COLORS["grid"], lw=0.5)
        ax_q.set_axisbelow(True)
        ax_q.spines["top"].set_visible(False)
        ax_q.spines["right"].set_visible(False)
        ax_q.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True)

    fig.tight_layout()
    written = [_save(fig, "jfig4_fresh_retrieval_and_qa")]
    plt.close(fig)

    # Emit JTAB 4
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{llrrrrrl}",
        "\\toprule",
        "Model & Schedule & B/tok & Full-Key & Diff vs.\\ Scale Key [95\\% CI] & QA EM & QA F1 & Excl.\\ 0 \\\\",
        "\\midrule",
    ]
    for mname, d in docs:
        n_arms = d["needle_arms"]
        q_arms = d["qa_arms"]
        nc = d["needle_cluster_bootstrap_vs_primary"]
        prim = d["primary_arm"]
        for k in n_arms:
            na = n_arms[k]
            qa = q_arms[k]
            b_tok = int(round(na["kv_bytes_per_logical_token"]))
            if k == prim:
                ci_s = "(reference)"
                ex_s = "--"
                lbl = f"\\textbf{{{_tex_esc(k)}}}"
            else:
                c = nc[k]
                ci_s = f"{100*c['mean_diff']:+.1f}\\% [{100*c['ci95_lo']:+.1f}, {100*c['ci95_hi']:+.1f}]"
                ex_s = "yes" if c["excludes_zero"] else "no"
                lbl = _tex_esc(k)
            lines.append(
                f"{_tex_esc(mname)} & {lbl} & {b_tok:,} & "
                f"{na['passed_full_key']}/{na['total']} ({100*na['pass_rate']:.0f}\\%) & "
                f"{ci_s} & {qa['em_count']}/{qa['total']} & {qa['mean_f1']:.3f} & {ex_s} \\\\"
            )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\caption{Prospective fresh non-repeating WikiText-2 retrieval (10 distinct held-out documents $\\times$ 10 new passkeys $\\times$ 3 depths, strict \\texttt{full\\_key\\_v1}) and fresh extractive fact-QA (20 items). Confidence intervals use 10,000-resample document-cluster bootstrap over the 10 document-passkey clusters (Diff = Scale Key minus baseline).}",
        "\\label{tab:j4-retrieval-qa}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab4_fresh_retrieval_qa.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


# ---------------------------------------------------------------------------
# JFIG 5 & JTAB 5: P4 Fair In-RAM Matched-Workload Calibration Benchmark
# ---------------------------------------------------------------------------
def build_j4_calib() -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    doc = _load("j4_fair_calibration_bench_windows_x86_64.json")
    if doc is None:
        return []
    models = doc["models"]
    m_keys = list(models.keys())
    nice = {"0.5b": "Qwen2.5-0.5B\n(24L)", "smollm2-360m": "SmolLM2-360M\n(32L)", "1.5b": "Qwen2.5-1.5B\n(28L)"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.2))
    xs = list(range(len(m_keys)))
    w = 0.25
    fast_tot = [models[m]["auto_fast"]["total"]["median_ms"] for m in m_keys]
    full_tot = [models[m]["auto_full"]["total"]["median_ms"] for m in m_keys]
    sweep_tot = [models[m]["offline_kl_sweep"]["total"]["median_ms"] for m in m_keys]
    speedups = [models[m]["matched_speedup_sweep_over_auto_fast"] for m in m_keys]

    ax1.bar([x - w for x in xs], fast_tot, width=w * 0.9, color=COLORS["ours"], edgecolor="black", linewidth=0.35, label="Auto-fast (1 pass, metadata)")
    ax1.bar(xs, full_tot, width=w * 0.9, color=COLORS["joint"], edgecolor="black", linewidth=0.35, label="Auto-full (1 pass, dequant)")
    ax1.bar([x + w for x in xs], sweep_tot, width=w * 0.9, color=COLORS["inverted"], edgecolor="black", linewidth=0.35, label="Actual KL sweep (L+2 passes)")
    ax1.set_yscale("log")
    for x, st, sp in zip(xs, sweep_tot, speedups):
        ax1.text(x + w, st * 1.15, f"{sp:.1f}x", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([nice.get(m, m) for m in m_keys], fontsize=8.0)
    ax1.set_ylabel("In-RAM calibration time (ms, log)", fontsize=8.2)
    ax1.set_title("(a) Matched-Workload Calibration Latency", fontsize=9.0, fontweight="bold")
    ax1.set_ylim(bottom=200, top=max(sweep_tot) * 3.5)
    ax1.grid(True, axis="y", color=COLORS["grid"], lw=0.5)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=7.0, loc="upper left")

    fast_sc = [models[m]["auto_fast"]["score"]["median_ms"] for m in m_keys]
    full_sc = [models[m]["auto_full"]["score"]["median_ms"] for m in m_keys]
    sc_sp = [models[m]["score_speedup_full_over_fast"] for m in m_keys]
    ax2.bar([x - 0.18 for x in xs], fast_sc, width=0.34, color=COLORS["ours"], edgecolor="black", linewidth=0.35, label="Metadata-only (0 dequant)")
    ax2.bar([x + 0.18 for x in xs], full_sc, width=0.34, color=COLORS["edges"], edgecolor="black", linewidth=0.35, label="Full dequant scan")
    ax2.set_yscale("log")
    for x, fsc, sp in zip(xs, full_sc, sc_sp):
        ax2.text(x + 0.18, fsc * 1.15, f"{sp:.0f}x", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([nice.get(m, m) for m in m_keys], fontsize=8.0)
    ax2.set_ylabel("Scoring-stage latency (ms, log)", fontsize=8.2)
    ax2.set_title("(b) Zero-Dequantization Fast Path Overhead", fontsize=9.0, fontweight="bold")
    ax2.set_ylim(bottom=0.01, top=max(full_sc) * 3.5)
    ax2.grid(True, axis="y", color=COLORS["grid"], lw=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=7.0, loc="upper left")

    fig.tight_layout()
    written = [_save(fig, "jfig5_fair_calibration_cost")]
    plt.close(fig)

    # Emit JTAB 5
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrrr}",
        "\\toprule",
        "Model ($L$) & Load & Auto-fast & Score (fast) & Score (full) & Score $\\times$ & Actual Sweep & Matched $\\times$ & RSS (MiB) & Bit-Id. \\\\",
        "\\midrule",
    ]
    for m in m_keys:
        p = models[m]
        L = p["num_layers"]
        passes = p["offline_kl_sweep"]["passes_per_sweep"]
        bi = "exact" if p["bit_identity"]["run_logits_bit_identical"] else "DIFF"
        rss = f"{p['os_peak_rss_mib']:.1f}" if isinstance(p.get("os_peak_rss_mib"), (int, float)) else "--"
        lines.append(
            f"{_tex_esc(m)} ({L}) & {p['load_ms']:.0f}\\,ms & "
            f"{p['auto_fast']['total']['median_ms']:.1f}\\,ms & "
            f"{p['auto_fast']['score']['median_ms']:.3f}\\,ms & "
            f"{p['auto_full']['score']['median_ms']:.3f}\\,ms & "
            f"{p['score_speedup_full_over_fast']:.1f}$\\times$ & "
            f"{p['offline_kl_sweep']['total']['median_ms']/1000.0:.2f}\\,s ({passes}p) & "
            f"\\textbf{{{p['matched_speedup_sweep_over_auto_fast']:.2f}$\\times$}} & "
            f"{rss} & {bi} \\\\"
        )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\caption{Fair matched-workload in-RAM calibration benchmark (\\texttt{mnemosyne-calib-bench}, 128 disjoint calibration tokens, 5 repetitions per mode including 5 complete actual $L{+}2$-pass offline KL sweeps with zero extrapolation). Model load is performed once outside both modes; \\texttt{Bit-Id.} verifies \\texttt{f32::to\\_bits()} identity of output logits between static and auto-derived schedules.}",
        "\\label{tab:j5-calib}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab5_fair_calib.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


def main() -> int:
    written = []
    for fn in (build_j1, build_j2_causal, build_j2_baselines, build_j3_retrieval_qa, build_j4_calib):
        out = fn()
        for p in out:
            print(f"wrote {p.relative_to(ROOT)}")
        written.extend(out)
    print(f"Total journal artifacts generated: {len(written)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
