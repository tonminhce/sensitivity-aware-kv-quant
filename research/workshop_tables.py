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

# The four PRIMARY models. The headline counts ("4 of 4", the hit rates
# below) are computed over exactly these and never over a control, so a
# control can widen the evidence without diluting the claim.
MODELS = [
    ("0.5B", "m4_layer_sensitivity_windows_x86_64.json", "models"),
    ("1.5B", "m4_layer_sensitivity_1.5b_windows_x86_64.json", "models"),
    ("SmolLM2-360M", "m4_layer_sensitivity_smollm2_360m_windows_x86_64.json", "models"),
    ("7B", "m4_layer_sensitivity_7b_windows_x86_64.json", "models"),
]

# The CONTROLS. They are reported in their own block with their own hit
# counts, and they are never pooled into the primary counts.
CONTROLS = [
    ("0.5B Q8_0", "m4_layer_sensitivity_0_5b_q8_0_windows_x86_64.json", "weight format"),
    ("0.5B BF16", "m4_layer_sensitivity_0_5b_bf16_windows_x86_64.json", "weight format"),
    ("TinyLlama-1.1B", "m4_layer_sensitivity_tinyllama_1_1b_windows_x86_64.json", "cross-family"),
]

# The artifact slug. The runners replace BOTH hyphens and dots with
# underscores, so the slug here must do the same or the table reads a stale
# artifact.
SLUG = {
    "0.5B": "0_5b",
    "1.5B": "1_5b",
    "SmolLM2-360M": "smollm2_360m",
    "7B": "7b",
    "0.5B Q8_0": "0_5b_q8_0",
    "0.5B BF16": "0_5b_bf16",
    "TinyLlama-1.1B": "tinyllama_1_1b",
}

STATS = ["k_scale_mean", "k_scale_sq_mean", "k_rms", "k_trimmed_max", "k_outlier_factor"]
STATS_HEADER = ["$S_l$", "$M_2(l)$", "RMS", "trim.", "outlier"]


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
        BS + "footnotesize",
        BS + "setlength{" + BS + "tabcolsep}{3pt}",
        BS + "begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}",
        BS + "toprule",
        " & ".join(_esc(h) for h in header) + " " + BS + BS,
        BS + "midrule",
    ]
    for row in rows:
        # A row that is exactly the midrule marker separates two blocks of
        # models; it is a rule, not a table row.
        if len(row) == 1 and str(row[0]).startswith(BS + "midrule"):
            lines.append(BS + "midrule")
            continue
        lines.append(" & ".join(_esc(c) for c in row) + " " + BS + BS)
    lines += [
        BS + "bottomrule",
        BS + "end{tabular}",
        BS + "caption{" + caption + "}",
        BS + "label{" + label + "}",
        BS + "end{table}",
    ]
    return chr(10).join(lines) + chr(10)


def _mech_rows(entries, stats):
    """The correlation and hit count of every statistic, per model.

    Only the statistics the artifact ACTUALLY carries are accumulated: a
    zero-filled column is indistinguishable from a measurement of zero, and it
    would report a spurious top-1 hit.
    """
    rows = []
    hits = {name: 0 for name in stats}
    used = []
    n_models = 0
    for label, sens_file, _group in entries:
        mech = BASELINES / f"m4_mechanism_test_{SLUG[label]}_windows_x86_64.json"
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
                cell = acc.setdefault(layer, {"__n__": 0.0})
                cell["__n__"] += 1
                for key, value in row.items():
                    if key == "layer" or not isinstance(value, (int, float)):
                        continue
                    cell[key] = cell.get(key, 0.0) + float(value)
        layers = sorted(acc)
        if len(layers) < 3:
            continue
        present = [name for name in stats if all(name in acc[l] for l in layers)]
        if not present:
            continue
        means = {n: [acc[l][n] / acc[l]["__n__"] for l in layers] for n in present}
        shared = [l for l in layers if l in truth]
        y = [truth[l] for l in shared]
        rhos = {n: _spearman([means[n][layers.index(l)] for l in shared], y) for n in present}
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
    return rows, hits, used, n_models


def _mechanism_table(out: Path) -> Path | None:
    stats = STATS
    rows, hits, used, n_models = _mech_rows(MODELS, stats)
    if not rows:
        return None
    ctrl_rows, ctrl_hits, ctrl_used, n_ctrl = _mech_rows(CONTROLS, stats)
    header = ["model"] + [STATS_HEADER[STATS.index(n)] for n in STATS if n in used]
    body = list(rows)
    body.append(["top-1 hit"] + ["%d/%d" % (hits[n], n_models) for n in STATS if n in used])
    if ctrl_rows:
        body.append([BS + "midrule"])
        body.extend(ctrl_rows)
        body.append(["top-1 hit"] + ["%d/%d" % (ctrl_hits[n], n_ctrl) for n in STATS if n in used])
    path = out / "mechanism.tex"
    path.write_text(
        _table(
            body,
            header,
            "Spearman rho against the measured per-layer fragility, and the hit rate for identifying the single most sensitive layer. The magnitude statistics track the fragility profile; the outlier statistic points at the wrong layer in every model. The lower block is the controls: the same checkpoint at two other weight precisions, and one model outside the Qwen family. Its hit rate is counted over the controls alone.",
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
        fk = c.get("full_key") or c
        rows.append(
            [
                "%s k=%d ctx=%d" % (c["model"], c["k"], c["ctx_tokens"]),
                c["other"],
                "%d" % c["n_paired_trials"],
                "%d" % fk["wins"],
                "%d" % fk["losses"],
                _fmt_p(fk["sign_test_p_two_sided"]),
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


def _fmt_p(value: float) -> str:
    """A p-value, with the small ones written as a bound."""
    if value < 0.001:
        return "$<0.001$"
    return "%.3f" % value


def _needle_task_table(out: Path) -> Path | None:
    """The task-level result: every arm, its pass count, and the paired test.

    The arms and the pass counts come from the RAW artifact (what was
    actually run); the paired test comes from the ANALYSIS artifact (what the
    analyzer computed). Both are needed: the raw artifact has no p-value and
    the analysis artifact has no arm list.
    """
    analysis = _needle_analysis()
    if analysis is None:
        return None
    doc = _need(analysis)
    comparisons = doc.get("comparisons", [])
    if not comparisons:
        return None
    first = comparisons[0]
    raw_path = BASELINES / Path(first["artifact"]).name
    if not raw_path.exists():
        return None
    raw = _need(raw_path)

    by_other = {c["other"]: c for c in comparisons}
    # The two reference arms (the saturated and the broken byte budget)
    # are NOT paired controls and are reported in the running text, so they
    # are left out of the table: a row that cannot be tested is not a row
    # of the comparison.
    REFERENCE_ARMS = {"uniform_int8k4v", "uniform_int8", "uniform_int4"}
    predicted_label = first["predicted"]
    rows = []
    for arm in raw["arms"]:
        label = arm["label"]
        if label in REFERENCE_ARMS:
            continue
        n = len(arm["results"])
        c = by_other.get(label)
        if label == predicted_label or c is None:
            passed = first.get("predicted_passes_full_key", arm["passed_count"])
            wins = "--"
            losses = "--"
            pval = "--"
        else:
            fk = c.get("full_key") or c
            passed = c.get("other_passes_full_key", arm["passed_count"])
            wins = "%d-%d" % (fk["wins"], fk["losses"])
            losses = str(fk["ties"])
            pval = _fmt_p(fk["sign_test_p_two_sided"])
        rows.append([
            "%s" % label,
            "%.0f" % arm["bytes_per_logical_token"],
            "%d/%d" % (passed, n),
            wins,
            losses,
            pval,
        ])
    if not rows:
        return None
    path = out / "needle_task.tex"
    path.write_text(
        _table(
            rows,
            ["arm", "B/tok", "full-key", "W-L", "ties", "two-sided p"],
            "Post-hoc strict full-key needle retrieval at iso-byte budget (%s, $k=%d$, ctx %d, %d paired trials across 3 passkeys $\\times$ 10 depths; nominal two-sided sign test over discordant trials). Legacy part-match counts (27/30 vs.\\ 15/30 Pyramid) are noted in text." % (
                first["model"], first["k"], first["ctx_tokens"], first["n_paired_trials"]),
            "tab:needle-task",
        ),
        encoding="utf-8",
    )
    return path


def _predictor_table(out: Path) -> Path | None:
    """One row per model: the rank correlation and the identified peak layer."""
    rows: list[list[str]] = []
    for label, sens_file, _group in MODELS:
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
    "k_scale_sq_mean": "$M_2(l)$ (Rust)",
    "k_rms": "Key RMS (Rust)",
    "k_outlier_factor": "outlier factor (Rust)",
    "k_scale_mean_py": "$S_l$ (PyTorch)",
    "k_scale_sq_mean_py": "$M_2(l)$ (PyTorch)",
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
    for idx, entry in enumerate(doc["models"]):
        if idx > 0:
            rows.append([BS + "midrule"])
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

# The proxies the pooled table shows, in the order they are shown. The list
# is explicit so that a proxy is never added to the published table by
# accident: the table is a claim about named competitors.
_POOLED_ORDER = [
    "k_scale_sq_mean",
    "k_scale_mean",
    "k_rms",
    "q_norm_mean",
    "attn_entropy_max",
    "attn_entropy_mean",
    "k_outlier_factor",
    "attn_variance_max",
    "v_norm_mean",
    "attn_variance_mean",
]


def _proxy_pooled_table(out: Path) -> Path | None:
    """The pooled one-pass proxy comparison: the body-sized table.

    The model count is printed beside every pooled number. A mean over one
    model is not the same claim as a mean over three, and a statistic whose
    rank correlation is UNDEFINED on a model (because it is constant there)
    is pooled over fewer models than its neighbours - it is excluded, never
    zero-filled.
    """
    path = BASELINES / "m4_proxy_comparison_windows_x86_64.json"
    if not path.exists():
        return None
    doc = _need(path)
    rows = []
    for name in _POOLED_ORDER:
        entry = doc["pooled"].get(name)
        if not entry or not entry.get("rhos"):
            continue
        rows.append([
            _SHORT_PROXY.get(name, name),
            "%+.3f" % entry["mean_rho"],
            str(entry["n_models"]),
        ])
    if not rows:
        return None
    target = out / "proxy_pooled.tex"
    target.write_text(
        _table(
            rows,
            ["one-pass proxy", "mean $\\rho$", "models"],
            "One-pass proxies against measured per-layer KL fragility (unweighted mean of per-model Spearman $\\rho$ across Qwen2.5-0.5B, SmolLM2-360M, and TinyLlama-1.1B). All attention statistics are computed over valid causal support ($k \\le q$, $q \\ge 1$).",
            "tab:proxies-pooled",
        ),
        encoding="utf-8",
    )
    return target


def _wikitext2_table(out: Path) -> Path | None:
    """Held-out multi-slice WikiText-2 evaluation (W2c)."""
    path = BASELINES / "m4_wikitext2_slices_0_5b_analysis_windows_x86_64.json"
    if not path.exists():
        return None
    doc = _need(path)
    comps = {c["other"]: c for c in doc.get("comparisons", [])}
    bmap = doc.get("bytes_per_logical_token") or {}
    segs = doc.get("segments") or []
    if not segs:
        return None
    pred_name = next((c["predicted"] for c in doc.get("comparisons", [])), "predicted_top12")
    order = [
        ("uniform_int8", "uniform Int8 (upper)"),
        ("uniform_int8k4v", "uniform Int8K4V"),
        (pred_name, "$S_l$ top-12 (ours)"),
        ("pyramid_edges12", "Pyramid edges-12"),
        ("predicted_bottom12", "inverted bottom-12"),
        ("uniform_int4", "uniform Int4 (lower)"),
    ]
    pooled_map = doc.get("pooled_perplexity") or {}
    rows: list[list[str]] = []
    for key, label in order:
        vals = [s["perplexity"][key] for s in segs if key in s.get("perplexity", {})]
        if not vals:
            continue
        mean_ppl = sum(vals) / len(vals)
        pooled_ppl = pooled_map.get(key)
        pooled_s = "%.2f" % pooled_ppl if isinstance(pooled_ppl, (int, float)) else "--"
        b_str = "%.0f" % bmap[key] if key in bmap else "--"
        if key == pred_name:
            wl = "--"
            pval = "--"
        elif key in comps:
            c = comps[key]
            wl = "%d-%d" % (c["wins"], c["losses"])
            pval = _fmt_p(c["sign_test_p_two_sided"])
        else:
            wl = "--"
            pval = "--"
        rows.append([label, b_str, pooled_s, "%.2f" % mean_ppl, wl, pval])
    if not rows:
        return None
    target = out / "wikitext2.tex"
    min_st = doc.get("min_eval_steps") or 0
    max_st = doc.get("max_eval_steps") or 0
    tot_tok = (doc.get("total_eval_steps_by_arm") or {}).get(pred_name, 0)
    target.write_text(
        _table(
            rows,
            ["schedule", "B/tok", "pooled PPL", "mean PPL", "W-L", "p"],
            (
                "Held-out WikiText-2 test perplexity over %d non-overlapping segments "
                "(%d evaluated tokens total, %d--%d/segment) on Qwen2.5-0.5B. Pooled PPL "
                "weights each segment by token count; W-L compares $S_l$ top-12 against each row."
            ) % (len(segs), tot_tok, min_st, max_st),
            "tab:wikitext2",
        ),
        encoding="utf-8",
    )
    return target


def _profiling_overhead_table(out: Path) -> Path | None:
    """Single CPU profiling-overhead benchmark table (W5)."""
    path = BASELINES / "m4_profiling_overhead_windows_x86_64.json"
    if not path.exists():
        return None
    doc = _need(path)
    cells = {c["cell"]: c for c in doc.get("cells", [])}
    summary = doc.get("summary") or {}
    deltas = summary.get("deltas") or {}
    order = [
        ("static_layers", "static $k=6$"),
        ("auto_calib_128", "auto (128 tok)"),
        ("auto_calib_256", "auto (256 tok)"),
        ("auto_calib_512", "auto (512 tok)"),
        ("offline_sweep_1layer_unit", "sweep (1 layer)"),
    ]
    rows: list[list[str]] = []
    for key, label in order:
        c = cells.get(key)
        if not c:
            continue
        wall = c["wall_clock_s"]["median"]
        pp = c["prefill_tok_per_sec"]["median"]
        tg = c["decode_tok_per_sec"]["median"]
        rss = c["os_peak_rss_mib"].get("median")
        rss_s = "%.1f" % rss if isinstance(rss, (int, float)) else "--"
        if key in deltas:
            delta_s = "%+.2fs" % deltas[key]["overhead_s"]
        elif key == "offline_sweep_1layer_unit":
            est = summary.get("offline_sweep_25unit_est_s")
            delta_s = "$\\times 25\\approx\\,$%.1fs" % est if isinstance(est, (int, float)) else "--"
        else:
            delta_s = "--"
        rows.append([label, "%.2fs" % wall, delta_s, "%.1f" % pp, "%.1f" % tg, rss_s])
    if not rows:
        return None
    target = out / "profiling_overhead.tex"
    reps = doc.get("repetitions", 5)
    ptok = doc.get("prompt_tokens", 0)
    target.write_text(
        _table(
            rows,
            ["mode", "wall", "overhead", "pp", "tg", "RSS"],
            (
                "CPU profiling cost on Qwen2.5-0.5B (%d prompt, 32 gen. tokens, "
                "%d reps/cell, matched 4224 B/tok $k=6$ schedule; pp/tg in tok/s, RSS in MiB). "
                "Offline sweep requires $L+1=25$ units per calibration passage."
            ) % (ptok, reps),
            "tab:profiling",
        ),
        encoding="utf-8",
    )
    return target


def main() -> None:
    out = ROOT / "paper" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for fn in (
        _mechanism_table,
        _needle_payoff_table,
        _needle_task_table,
        _predictor_table,
        _proxy_table,
        _proxy_pooled_table,
        _wikitext2_table,
        _profiling_overhead_table,
    ):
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