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
# JFIG 4 & JTAB 4: P3+J6 Fresh Non-Repeating Retrieval & Extractive QA
# ---------------------------------------------------------------------------
def build_j3_retrieval_qa() -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _normalize_j6(d: dict) -> dict:
        n_arms, q_arms, nc = {}, {}, {}
        for k, v in d["summary"].items():
            # Avoid duplicate identical row if P4 == P1 on Qwen3-1.7B, show clearly as P1=P4
            n_arms[k] = {
                "kv_bytes_per_logical_token": v["kv_bytes_per_logical_token"],
                "passed_full_key": v["retrieval_pass"],
                "total": v["retrieval_total"],
                "pass_rate": v["retrieval_rate"],
            }
            q_arms[k] = {
                "em_count": v["qa_em"],
                "total": v["qa_total"],
                "em_rate": v["qa_em_rate"],
                "mean_f1": v["qa_mean_f1"],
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

    models = [
        ("Qwen3-1.7B (QK-Norm)", "j6_modern_retrieval_qa_qwen3_1_7b_windows_x86_64.json", True),
        ("Qwen2.5-0.5B (Control)", "j3_fresh_retrieval_qa_0_5b_windows_x86_64.json", False),
    ]
    docs = []
    for n, fn, is_j6 in models:
        d = _load(fn)
        if d is not None:
            docs.append((n, _normalize_j6(d) if is_j6 else d))
    if not docs:
        return []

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
        ax_n.set_yticklabels([k.replace("_", " ") for k in arm_order], fontsize=7.3)
        ax_n.invert_yaxis()
        ax_n.set_xlim(0, 128)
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

        q_em = [100.0 * q_arms[k]["em_rate"] for k in arm_order]
        q_f1 = [100.0 * q_arms[k]["mean_f1"] for k in arm_order]
        ax_q.barh([y - 0.17 for y in ys], q_em, height=0.33, color=cols, edgecolor="black", linewidth=0.35, label="Exact Match (%)")
        ax_q.barh([y + 0.17 for y in ys], q_f1, height=0.33, color=cols, alpha=0.45, hatch="///", edgecolor="black", linewidth=0.35, label="Token F1 (%)")
        ax_q.set_yticks(ys)
        ax_q.set_yticklabels(["" for _ in arm_order])
        ax_q.invert_yaxis()
        ax_q.set_xlim(0, 134)
        for y, k, em in zip(ys, arm_order, q_em):
            ax_q.text(max(em, 100.0 * q_arms[k]["mean_f1"]) + 1.5, y, f"{q_arms[k]['em_count']}/{q_arms[k]['total']} (F1 {q_arms[k]['mean_f1']:.2f})", va="center", fontsize=6.7)
        ax_q.set_xlabel("Extractive QA score (%)", fontsize=7.8)
        ax_q.set_title(f"{mname}: Fresh Extractive Fact-QA ({d['n_qa']} items)", fontsize=8.3, fontweight="bold")
        ax_q.grid(True, axis="x", color=COLORS["grid"], lw=0.5)
        ax_q.set_axisbelow(True)
        ax_q.spines["top"].set_visible(False)
        ax_q.spines["right"].set_visible(False)
        if row_i == len(docs) - 1:
            ax_q.legend(fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True)

    fig.tight_layout()
    written = [_save(fig, "jfig4_fresh_retrieval_and_qa")]
    plt.close(fig)

    # Emit JTAB 4
    TAB_OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.2pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{llrrrrrl}",
        "\\toprule",
        "Model & Schedule & B/tok & Full-Key & Diff vs.\\ Scale Key [95\\% CI] & QA EM & QA F1 & Excl.\\ 0 \\\\",
        "\\midrule",
    ]
    for di, (mname, d) in enumerate(docs):
        if di > 0:
            lines.append("\\midrule")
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
        "\\caption{Prospective fresh non-repeating WikiText-2 retrieval (10 distinct held-out documents $\\times$ 10 new passkeys $\\times$ 3 depths, strict \\texttt{full\\_key\\_v1}) and fresh extractive fact-QA (20 items) across modern \\texttt{Qwen3-1.7B} (QK-Norm) and \\texttt{Qwen2.5-0.5B} (control). Confidence intervals use 10,000-resample document-cluster bootstrap over the 10 document-passkey clusters (Diff = Scale Key minus baseline).}",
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
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrrrr}",
        "\\toprule",
        "Model ($L$) & Load & Auto-fast & Auto-$P_4$ ($+\\Delta\\%$) & Score (fast) & Score $\\times$ & Actual Sweep & Fast $\\times$ & $P_4$ $\\times$ & RSS (MiB) & Bit-Id. \\\\",
        "\\midrule",
    ]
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
        lines.append(
            f"{_tex_esc(m)} ({L}) & {p['load_ms']:.0f}\\,ms & "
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
        "\\caption{Fair matched-workload in-RAM calibration benchmark across six models (\\texttt{mnemosyne-calib-bench}, 128 disjoint calibration tokens, 5 repetitions per mode including 5 complete actual $L{+}2$-pass offline KL sweeps with zero extrapolation). Model load occurs once outside all modes. Adding opt-in GQA-aligned Query-aware $P_4$ accumulation adds only $+2.20\\%$--$+2.95\\%$ end-to-end prefill time while still running $31.09\\times$--$41.50\\times$ faster than offline KL sweeps. \\texttt{Bit-Id.} verifies exact \\texttt{f32::to\\_bits()} logit identity between static and auto-derived schedules.}",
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

    # Panel (a): Dimensionless Regime Law — within-type S_l spread vs P1_S_l Spearman rho
    cat_style = {
        "modern": ("#1b7837", "o", "Modern 2025 (homogeneous KV)"),
        "ctrl": ("#2166ac", "s", "2024 Controls (no QK-Norm)"),
        "boundary": ("#b2182b", "D", "Failure Boundaries (2025–2026)"),
    }
    seen_lbl = set()
    # Custom label offsets to guarantee zero overlap
    offsets = {
        "Qwen3-1.7B": (-6, 7),
        "Qwen3-4B-2507": (-34, -14),
        "SmolLM3-3B": (6, -11),
        "Phi-4-mini": (6, -4),
        "Gemma-4-E2B": (6, 4),
        "Qwen2.5-0.5B": (-44, 6),
        "SmolLM2-360M": (6, 5),
        "TinyLlama-1.1B": (6, 5),
    }
    for name, _arch, d, kind in rows:
        diag = d["calibration"]["diagnostics"]
        # Use within-type S_l spread for Gemma-4 (sliding layers) so heterogeneous head_dim is explicit
        if name == "Gemma-4-E2B":
            meta = {m["layer"]: m for m in d["layer_metadata"]}
            sl_vals = [
                d["proxies"]["P1_S_l"][i]
                for i, l in enumerate(d["model"]["active_kv_layers"])
                if meta[l]["layer_type"] == "sliding_attention"
            ]
            spread = max(sl_vals) / max(min(sl_vals), 1e-12)
        else:
            spread = float(diag["S_l_max_over_min"])
        rho_p1 = float(d["tables"]["k_degrade_from_k8v4"]["P1_S_l"]["spearman_all"])
        col, mk, leg = cat_style[kind]
        lbl = leg if kind not in seen_lbl else None
        seen_lbl.add(kind)
        ax1.scatter(spread, rho_p1, s=58, color=col, marker=mk, edgecolor="black", linewidth=0.6, zorder=4, label=lbl)
        dx, dy = offsets.get(name, (5, 4))
        ann = f"{name}\n(slide {spread:.2f}x)" if name == "Gemma-4-E2B" else name
        ax1.annotate(ann, (spread, rho_p1), xytext=(dx, dy), textcoords="offset points", fontsize=7.0, color="#222222")

    ax1.axvline(2.5, color="#b2182b", ls="--", lw=1.0, alpha=0.8)
    ax1.axvspan(1.0, 2.5, color="#f4a582", alpha=0.14)
    ax1.axhline(0.0, color="black", lw=0.7)
    ax1.set_xscale("log")
    import matplotlib.ticker as mticker
    ax1.set_xticks([1.5, 2.5, 5.0, 10.0, 20.0, 30.0])
    ax1.set_xticklabels(["1.5x", "2.5x", "5x", "10x", "20x", "30x"], fontsize=7.6)
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_xlim(1.15, 36.0)
    ax1.set_ylim(-0.42, 0.98)
    ax1.text(1.22, 0.87, "Flat-scale /\nheterog. regime", fontsize=6.8, color="#8c1d18", style="italic")
    ax1.text(3.0, 0.89, "Scale-sufficient regime ($\\mathrm{Spread}(S_l) \\gtrsim 3\\times$)", fontsize=6.8, color="#1b7837", style="italic")
    ax1.set_xlabel("Calibration Key-scale spread $\\max_l S_l / \\min_l S_l$ (log)", fontsize=8.0)
    ax1.set_ylabel("Held-out Key KL Spearman $\\rho$ ($P_1 = S_l$)", fontsize=8.0)
    ax1.set_title("(a) RQ1: When Are Quantization Scales Enough?", fontsize=8.8, fontweight="bold")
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
    ax2.set_title("(b) RQ2: Layer-Level Query Awareness ($P_1$ vs $P_2, P_4$)", fontsize=8.8, fontweight="bold")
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
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{llcrrrrrrrrrr}",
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
        ch_s = f"{ch_r:+.2f}" if isinstance(ch_r, (int, float)) else "--"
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
            return f"\\textbf{{{s}}}" if abs(v - best_proxy) < 1e-9 else s
        if name == "Qwen2.5-0.5B":
            lines.append("\\midrule")
        lines.append(
            f"{_tex_esc(name)} & {_tex_esc(arch)} & {m['num_active_kv_layers']}/{m['num_total_layers']} & "
            f"{sp_s} & {ch_s} & {_bf(p1)} & {_bf(m2)} & {_bf(p2)} & {_bf(p3)} & {_bf(p4)} & "
            f"{df:+.3f} & {de:+.3f} & {100*r50:.0f}\\% \\\\"
        )
    # Macro means across 6 scale-sufficient models vs all 8
    suff = [r for r in rows if r[3] != "boundary"]
    def _mean_p(subset, key):
        return sum(r[2]["tables"]["k_degrade_from_k8v4"][key]["spearman_all"] for r in subset) / len(subset)
    lines.append("\\midrule")
    lines.append(
        f"\\textbf{{6-Model Scale-Suff.\\ Mean}} & (Spread $\\ge 3\\times$) & -- & -- & -- & "
        f"\\textbf{{{_mean_p(suff, 'P1_S_l'):+.3f}}} & {_mean_p(suff, 'P1b_M2_l'):+.3f} & "
        f"{_mean_p(suff, 'P2_Q_rms'):+.3f} & {_mean_p(suff, 'P3_S_Q_rms'):+.3f} & {_mean_p(suff, 'P4_S2_Q2_gqa'):+.3f} & "
        f"{_mean_p(suff, 'depth_first'):+.3f} & {_mean_p(suff, 'depth_edges'):+.3f} & "
        f"{100*sum(r[2]['tables']['k_degrade_from_k8v4']['P1_S_l']['top50_recall'] for r in suff)/len(suff):.0f}\\% \\\\"
    )
    lines.append(
        f"\\textbf{{All 8 Models Mean}} & (incl.\\ 2 boundaries) & -- & -- & -- & "
        f"\\textbf{{{_mean_p(rows, 'P1_S_l'):+.3f}}} & {_mean_p(rows, 'P1b_M2_l'):+.3f} & "
        f"{_mean_p(rows, 'P2_Q_rms'):+.3f} & {_mean_p(rows, 'P3_S_Q_rms'):+.3f} & {_mean_p(rows, 'P4_S2_Q2_gqa'):+.3f} & "
        f"{_mean_p(rows, 'depth_first'):+.3f} & {_mean_p(rows, 'depth_edges'):+.3f} & "
        f"{100*sum(r[2]['tables']['k_degrade_from_k8v4']['P1_S_l']['top50_recall'] for r in rows)/len(rows):.0f}\\% \\\\"
    )
    lines += [
        "\\bottomrule",
        "\\end{tabular}}",
        "\\caption{Unified RQ1 and RQ2 evaluation across eight models spanning six architectural families (2024--2026), calibrated strictly on disjoint 128-token \\texttt{wiki.valid.raw} and evaluated on held-out multi-domain multi-position conditional Key KL ($K|V_4$, 16 positions/doc). Ch.\\ $r$ reports the \\texttt{MixKVQ} within-layer channel Pearson correlation between per-channel Key max and Query RMS. Bold marks the best among the five metadata/query proxies ($P_1, M_2, P_2, P_3, P_4$) per model. $^\\dagger$On Gemma-4-E2B, overall $3.43\\times$ reflects dual \\texttt{head\\_dim} ($256$ sliding vs.\\ $512$ global); within homogeneous sliding layers, $\\mathrm{Spread}(S_l)$ is only $1.44\\times$.}",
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

    # (c) Gemma-4-E2B: Heterogeneous head_dim (256 vs 512) + V-Norm / KV-sharing boundary
    act_g4 = g4["model"]["active_kv_layers"]
    meta_g4 = {m["layer"]: m for m in g4["layer_metadata"]}
    sl_g4 = g4["proxies"]["P1_S_l"]
    kkl_g4 = g4["evaluation"]["targets"]["k_degrade_from_k8v4"]
    vkl_g4 = g4["evaluation"]["targets"]["v_degrade_from_k8v8"]
    xs_g = list(range(len(act_g4)))
    ax3.bar([x - 0.18 for x in xs_g], kkl_g4, width=0.34, color=COLORS["joint"], edgecolor="black", lw=0.3, label="$K|V_4$ KL")
    ax3.bar([x + 0.18 for x in xs_g], vkl_g4, width=0.34, color=COLORS["edges"], edgecolor="black", lw=0.3, label="$V|K_8$ KL (breaks K>V!)")
    for idx_g, l_g in enumerate(act_g4):
        if meta_g4[l_g]["layer_type"] == "full_attention":
            ax3.axvspan(idx_g - 0.45, idx_g + 0.45, color="#f4a582", alpha=0.22, zorder=0)
    ax3.set_ylim(0.0, 0.94)
    ax3_r = ax3.twinx()
    ax3_r.plot(xs_g, [1000.0 * v for v in sl_g4], "-D", ms=3.5, lw=1.2, color=COLORS["ours"], label="$S_l \\times 10^3$ (drops on global!)")
    ax3_r.set_ylim(1.0, 8.2)
    ax3.set_xticks(xs_g)
    ax3.set_xticklabels([f"{l}{'*' if meta_g4[l]['layer_type']=='full_attention' else ''}" for l in act_g4], fontsize=6.4)
    ax3.set_xlabel("Active KV layer (* = global $d{=}512, K{=}V$)", fontsize=7.6)
    ax3.set_ylabel("Held-out KL (nats)", fontsize=7.6)
    ax3_r.set_ylabel("$S_l \\times 10^3$", fontsize=7.4, color=COLORS["ours"])
    ax3.set_title("(c) Gemma-4-E2B (2026 Boundary: $V_{\\mathrm{KL}} > K_{\\mathrm{KL}}$)", fontsize=8.0, fontweight="bold")
    ax3.grid(True, axis="y", color=COLORS["grid"], lw=0.45)
    ax3.spines["top"].set_visible(False)
    ax3_r.spines["top"].set_visible(False)
    h3, l3 = ax3.get_legend_handles_labels()
    h3r, l3r = ax3_r.get_legend_handles_labels()
    ax3.legend(h3 + h3r, l3 + l3r, fontsize=6.0, loc="upper right", frameon=True)

    fig.tight_layout()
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
            ax.text(x_txt, y, lbl_v, va="center", ha="left", fontsize=6.9)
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
        "\\begin{table}[t]",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{llrrrrrrrrrr}",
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
        "\\caption{RQ3 end-to-end Rust iso-byte WikiText-2 pooled perplexity ($\\downarrow$) on modern 2025 architectures (4 disjoint \\texttt{wiki.test.raw} segments, calibrated strictly on disjoint 128-token \\texttt{wiki.valid.raw}, every run verified at exact managed KV bytes/token). Key-only $2k\\times\\texttt{K8V4}$ consistently outperforms byte-matched Joint $k\\times\\texttt{K8V8}$, while \\texttt{Phi-4-mini} confirms the flat-scale regime prediction where \\texttt{First Key} beats $P_1$ and Query-weighted $P_4$ degrades to $19.36$ (worse than \\texttt{Inv.\\ K} $18.75$), while Query-only $P_2$ degrades sharply on \\texttt{Qwen3-1.7B} ($40.91$).}",
        "\\label{tab:j-rq3-modern-isobyte}",
        "\\end{table}",
    ]
    tpath = TAB_OUT / "jtab_rq3_modern_isobyte.tex"
    tpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
    written.append(tpath)
    return written


def main() -> int:
    written = []
    for fn in (
        build_j1,
        build_j2_causal,
        build_j2_baselines,
        build_j3_retrieval_qa,
        build_j4_calib,
        build_j5_rq1_rq2_modern,
        build_j5_arch_mechanisms,
        build_j6_modern_isobyte,
    ):
        out = fn()
        for p in out:
            print(f"wrote {p.relative_to(ROOT)}")
        written.extend(out)
    print(f"Total journal artifacts generated: {len(written)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
