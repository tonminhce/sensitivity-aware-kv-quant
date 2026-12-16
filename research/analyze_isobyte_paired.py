"""Paired cross-check of the iso-byte grid claims (`research/RESULTS.md` §3.5).

Why
---
Section 3.6.7-3.6.8 showed that an **arithmetic mean over passages** can
produce a misleading result when the passages differ in divergence magnitude:
the mean was dominated by the largest passage and the aggregate reversed the
sign of the effect. The iso-byte claims of section 3.5 were computed the same
way (a ratio of arithmetic means), so they are re-checked here with the
paired statistic.

What is checked
---------------
For each headline pair, the per-passage ratio is computed and then:

* the **arithmetic mean of the per-passage ratios** (mean-of-ratios),
* the **geometric mean of the per-passage ratios** (the paired statistic, the
  mean log-ratio),
* the **sign test** (how many passages favour the first variant),
* the **ratio of arithmetic means** (the convention used in section 3.5).

The sign test is the decisive one: a unanimous 3/3 or 0/3 cannot be an
artifact of one dominant passage.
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


PAIRS = [
    ("interleaved_int8_int4", "int8k4v"),
    ("pyramid_int8_4", "int4"),
    ("pyramid_int8_4v", "int8k4v"),
    ("int8", "int8k4v"),
]


def analyse(doc: dict) -> str:
    rows = doc.get("exp2_ppl_and_logit_divergence", [])
    if not rows:
        return "_no exp2 rows recorded_"
    cell: dict = {}
    for r in rows:
        cell.setdefault((r["model"], r["variant"]), {})[r["passage"]] = (
            r["logit_divergence"]["kl_ref_got"],
            r["perplexity"],
        )
    passages = sorted({r["passage"] for r in rows})

    out = ["## Paired cross-check of the iso-byte claims (§3.5)", ""]
    out.append("")
    out.append(
        "`ratio-of-means` is the section 3.5 convention (a ratio of arithmetic "
        "means). `mean-of-ratios` is the arithmetic mean of the per-passage "
        "ratios. `geo` is the geometric mean of the per-passage ratios, the "
        "paired statistic. A ratio **above 1** means the *first* variant is "
        "worse.",
    )
    out.append("")
    table_rows = []
    for model in sorted({r["model"] for r in rows}):
        for a_v, b_v in PAIRS:
            if (model, a_v) not in cell or (model, b_v) not in cell:
                continue
            ratios = []
            a_vals = []
            b_vals = []
            for p in passages:
                a = cell[(model, a_v)].get(p)
                b = cell[(model, b_v)].get(p)
                if not a or not b or a[0] <= 0 or b[0] <= 0:
                    continue
                ratios.append(a[0] / b[0])
                a_vals.append(a[0])
                b_vals.append(b[0])
            if not ratios:
                continue
            geo = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
            rom = (sum(a_vals) / len(a_vals)) / (sum(b_vals) / len(b_vals))
            mor = sum(ratios) / len(ratios)
            wins = sum(1 for r in ratios if r < 1.0)
            table_rows.append(
                [
                    model,
                    f"`{a_v}` / `{b_v}`",
                    "{:.3f}x".format(rom),
                    "{:.3f}x".format(mor),
                    "**{:.3f}x**".format(geo),
                    "{}/{}".format(len(ratios) - wins, len(ratios)),
                    ", ".join("{:.2f}".format(r) for r in ratios),
                ]
            )
    out.append(
        _table(
            [
                "model",
                "comparison (A/B)",
                "ratio-of-means",
                "mean-of-ratios",
                "geo (paired)",
                "sign test (B better)",
                "per-passage ratios",
            ],
            table_rows,
        )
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
        else ROOT
        / "benchmarks"
        / "baselines"
        / "m4_adaptive_memory_exp2a_exp2b_windows_x86_64.json"
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    print(analyse(doc))