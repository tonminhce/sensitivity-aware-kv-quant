"""Analysis of the per-layer KV sensitivity sweep (H6 / RQ4 / E4 / A3).

What this measures
------------------
For each layer `k`, the model is run with **only** that layer degraded to a
cheap KV precision and every other layer at the baseline precision. The
logit divergence from the F32 reference is therefore attributable to layer `k`.

The questions it answers:

1. **Which layers matter most?** A layer-wise sensitivity profile.
2. **Are the edges special?** The fixed `Pyramid` schedule protects layers 0
   and L-1 on the assumption that they are the sensitive ones. If the measured
   profile does not single them out, that assumption is wrong and the schedule
   should be replaced by a measured one.
3. **Is the ranking stable?** The sweep is run with two degraded precisions
   (Int4 and Int8KInt4V); the two rankings are compared with a rank
   correlation. A layer-ranking that only holds for one precision would not
   support a sensitivity-aware schedule.

The per-layer KL is reported relative to the all-baseline configuration, so
that the numbers answer "how much does this layer add", not "how wrong is this
layer".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def _rank(values: list[float]) -> list[float]:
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
    if len(xs) < 2:
        return float("nan")
    rx, ry = _rank(xs), _rank(ys)
    n = len(xs)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den = (sum((r - mx) ** 2 for r in rx) * sum((r - my) ** 2 for r in ry)) ** 0.5
    if den == 0:
        return float("nan")
    return num / den


def analyse(doc: dict) -> str:
    rows = doc.get("rows", [])
    if not rows:
        return "_no sweep rows recorded_"
    out: list[str] = []
    out.append("## Per-layer KV sensitivity (H6 / RQ4)")
    out.append("")

    # Aggregate per (degraded, layer) over the passages.
    agg: dict = {}
    for r in rows:
        key = (r.get("degraded"), r.get("layer"))
        e = agg.setdefault(key, {"kl": [], "ppl": []})
        if r.get("kl_ref_got") is not None:
            e["kl"].append(r["kl_ref_got"])
        if r.get("perplexity") is not None:
            e["ppl"].append(r["perplexity"])
    labels = sorted({k[0] for k in agg if k[0] != "none"})
    base = agg.get(("none", -1), {}).get("kl", [])
    base_mean = sum(base) / len(base) if base else 0.0
    out.append("")
    out.append(
        "Mean logit divergence from the F32 reference, per degraded layer, "
        "averaged over the passages. The `all-baseline` row is the "
        "configuration in which **no** layer is degraded; a per-layer value "
        "above it means that layer adds error.",
    )
    out.append("")
    out.append(
        _table(
            [
                "degraded precision",
                "all-baseline KL",
                "layers with the highest KL",
                "edge layers 0 / L-1 mean KL",
                "interior mean KL",
                "edge / interior ratio",
            ],
            [
                [
                    str(label),
                    "{:.6f}".format(base_mean),
                    "",
                    "",
                    "",
                    "",
                ]
                for label in labels
            ],
        )
    )
    out.append("")

    per_label = {}
    for label in labels:
        entries = []
        for (lab, layer), e in agg.items():
            if lab != label or not e["kl"]:
                continue
            entries.append((layer, sum(e["kl"]) / len(e["kl"])))
        entries.sort(key=lambda t: t[1], reverse=True)
        per_label[label] = entries
        if not entries:
            continue
        num_layers = doc.get("num_layers") or (max(l for l, _ in entries) + 1)
        edge = [v for l, v in entries if l in (0, num_layers - 1)]
        interior = [v for l, v in entries if l not in (0, num_layers - 1)]
        e_mean = sum(edge) / len(edge) if edge else float("nan")
        i_mean = sum(interior) / len(interior) if interior else float("nan")
        ratio = (e_mean / i_mean) if i_mean else float("nan")
        top = ", ".join(f"L{l} ({v:.4f})" for l, v in entries[:5])
        bottom = ", ".join(f"L{l} ({v:.4f})" for l, v in entries[-3:])
        out.append(f"### Degraded precision: `{label}`")
        out.append("")
        out.append(f"- all-baseline KL: **{base_mean:.6f}**")
        out.append(f"- highest-sensitivity layers: {top}")
        out.append(f"- lowest-sensitivity layers: {bottom}")
        out.append(
            f"- edge layers (0 and L-1) mean KL **{e_mean:.6f}** vs interior mean KL "
            f"**{i_mean:.6f}** -> ratio **{ratio:.3f}**",
        )
        out.append("")
        out.append(
            _table(
                ["layer", "mean KL", "vs all-baseline"],
                [
                    [
                        str(l),
                        "{:.6f}".format(v),
                        "{:+.6f}".format(v - base_mean),
                    ]
                    for l, v in sorted(entries, key=lambda t: t[0])
                ],
            )
        )
        out.append("")

    if len(per_label) >= 2:
        labels2 = sorted(per_label)
        common = sorted(set(l for l, _ in per_label[labels2[0]]) & set(l for l, _ in per_label[labels2[1]]))
        if len(common) >= 3:
            a = [dict(per_label[labels2[0]])[l] for l in common]
            b = [dict(per_label[labels2[1]])[l] for l in common]
            rho = _spearman(a, b)
            out.append("### Is the layer ranking stable across degraded precisions?")
            out.append("")
            out.append(
                f"Spearman rho between the `{labels2[0]}` and `{labels2[1]}` layer "
                f"rankings over {len(common)} layers: **{rho:+.3f}**",
            )
            out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    path = (
        Path(args.json)
        if args.json
        else ROOT / "benchmarks" / "baselines" / "m4_layer_sensitivity_windows_x86_64.json"
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    print(analyse(doc))