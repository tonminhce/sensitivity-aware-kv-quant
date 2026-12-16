"""Paired analysis of the actionable layer-allocation experiment.

Why a paired analysis
---------------------
The three evaluation passages have very different logit-divergence *scales*
(for the 0.5B reference schedule: 0.0124, 0.0303 and 0.0911 - a 7x range). An
arithmetic mean over such passages is dominated by whichever passage has the
largest magnitude, so a **mean ratio** can and did report an improvement that
the per-passage data does not support.

The correct statistic for a paired comparison across passages of different
scale is the **mean log-ratio** (equivalently, the geometric mean of the
per-passage ratios), together with the **sign test** (how many passages
improve). Both are reported here, and where they disagree that disagreement is
stated rather than resolved by choosing the favourable one.

What is measured
----------------
Starting from the best known schedule (`uniform_int8k4v`), move a small,
fixed number of extra bytes onto one or two layers:

* `base_plus_L0_int8` - layer 0 up to Int8.
* `base_plus_Llast_int8` - the last layer up to Int8 (the Pyramid choice).
* `base_plus_L0_L2_int8` - layers 0 and 2 up to Int8.
* `base_plus_L0_int4` - the control: layer 0 *down* to Int4.

The `base_plus_L0_int8` and `base_plus_Llast_int8` arms cost **exactly the
same** number of bytes, so they are a matched comparison of *which* layer
receives the extra precision.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def _ratio_stats(cell: dict, variant: str, ref: str, passages: list[str]) -> dict:
    """Paired statistics of `variant` against `ref`, per passage."""
    ratios = []
    ppl_ratios = []
    for p in passages:
        a = cell[variant][p]
        b = cell[ref][p]
        if a[0] > 0 and b[0] > 0:
            ratios.append(a[0] / b[0])
        if a[1] > 0 and b[1] > 0:
            ppl_ratios.append(a[1] / b[1])
    if not ratios:
        return {}
    geo = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    geo_ppl = (
        math.exp(sum(math.log(r) for r in ppl_ratios) / len(ppl_ratios))
        if ppl_ratios
        else float("nan")
    )
    return {
        "ratios": ratios,
        "ppl_ratios": ppl_ratios,
        "geo_ratio": geo,
        "geo_ppl_ratio": geo_ppl,
        "kl_wins": sum(1 for r in ratios if r < 1.0),
        "ppl_wins": sum(1 for r in ppl_ratios if r < 1.0),
        "n": len(ratios),
        "bytes": cell[variant][passages[0]][2],
        "ref_bytes": cell[ref][passages[0]][2],
    }


def analyse(doc: dict) -> str:
    rows = doc.get("rows", [])
    if not rows:
        return "_no rows recorded_"
    cell: dict = {}
    for r in rows:
        cell.setdefault(r["variant"], {})[r["passage"]] = (
            r["kl_ref_got"],
            r["perplexity"],
            r["kv_bytes_per_logical_token"],
        )
    passages = sorted({r["passage"] for r in rows})
    ref = "uniform_int8k4v"

    out: list[str] = []
    out.append("## Actionable layer allocation: paired statistics")
    out.append("")
    out.append("")
    out.append(
        "`geo ratio` is the geometric mean of the per-passage KL ratios against "
        "the reference schedule `uniform_int8k4v`; **below 1 is better**. The "
        "`sign test` columns count how many passages improve. The arithmetic "
        "mean over passages is *not* reported: the passages differ in KL "
        "magnitude by up to 7x, so the arithmetic mean is dominated by the "
        "largest one.",
    )
    out.append("")
    table_rows = []
    for variant in [
        "base_plus_L0_int8",
        "base_plus_Llast_int8",
        "base_plus_L0_L2_int8",
        "base_plus_L0_int4",
    ]:
        if variant not in cell:
            continue
        st = _ratio_stats(cell, variant, ref, passages)
        if not st:
            continue
        table_rows.append(
            [
                variant,
                "{:.0f}".format(st["bytes"]),
                "{:+.1f}%".format((st["geo_ratio"] - 1) * 100),
                "{}/{}".format(st["kl_wins"], st["n"]),
                "{:+.1f}%".format((st["geo_ppl_ratio"] - 1) * 100),
                "{}/{}".format(st["ppl_wins"], st["n"]),
                ", ".join("{:+.1f}%".format((r - 1) * 100) for r in st["ratios"]),
            ]
        )
    out.append(
        _table(
            [
                "arm",
                "B/token",
                "geo KL ratio",
                "sign test (KL)",
                "geo PPL ratio",
                "sign test (PPL)",
                "per-passage KL deltas",
            ],
            table_rows,
        )
    )
    out.append("")

    out.append("### The matched comparison: same extra bytes, different layer")
    out.append("")
    out.append("")
    out.append(
        "`base_plus_L0_int8` and `base_plus_Llast_int8` cost **exactly the "
        "same** number of bytes, so their ratio to each other isolates *which* "
        "layer receives the extra precision.",
    )
    out.append("")
    mrows = []
    if "base_plus_L0_int8" in cell and "base_plus_Llast_int8" in cell:
        ratios = []
        for p in passages:
            a = cell["base_plus_L0_int8"][p][0]
            b = cell["base_plus_Llast_int8"][p][0]
            if a > 0 and b > 0:
                ratios.append(a / b)
        geo = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        mrows.append(
            [
                "L0 upgrade vs last-layer upgrade",
                "{:.0f} vs {:.0f}".format(
                    cell["base_plus_L0_int8"][passages[0]][2],
                    cell["base_plus_Llast_int8"][passages[0]][2],
                ),
                "{:+.1f}%".format((geo - 1) * 100),
                "{}/{}".format(sum(1 for r in ratios if r < 1.0), len(ratios)),
                ", ".join("{:+.1f}%".format((r - 1) * 100) for r in ratios),
            ]
        )
    out.append(_table(["comparison", "B/token", "geo KL ratio", "sign test", "per-passage"], mrows))
    out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    path = (
        Path(args.json)
        if args.json
        else ROOT / "benchmarks" / "baselines" / "m4_layer_actionable_0.5b_windows_x86_64.json"
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    print(analyse(doc))