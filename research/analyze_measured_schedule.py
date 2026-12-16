"""Paired analysis of the ranking-based schedule comparison (`RESULTS.md` §3.6.5).

What it measures
---------------
Two schedules are built from a per-layer sensitivity ranking: `measured_top12`
(Int8 on the 12 layers the ranking calls most sensitive, Int4 on the rest) and
`measured_bottom12` (the **inverted** ranking, which is the control). Both are
at exactly 4,992 B/token on the 0.5B, the same as the `uniform_int8k4v`
reference.

The control is what makes the comparison interpretable: if `measured_top12` beats
`measured_bottom12`, the ranking carries information; if it does not, the
result is noise. The experiment is run with **two** rankings (from two
different probes of the same model), and the question is whether the conclusion
depends on which probe is used.

The statistics are paired: the geometric mean of the per-passage ratios (the
mean log-ratio) and the sign test. The arithmetic mean over passages is not
reported, because the passages differ in divergence magnitude by up to 7x and
the arithmetic mean is then dominated by the largest one.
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


def analyse(doc: dict) -> str:
    rows = doc.get("rows", [])
    if not rows:
        return "_no rows recorded_"
    cell: dict = {}
    for r in rows:
        cell.setdefault(r["variant"], {})[r["passage"]] = r["kl_ref_got"]
    passages = sorted({r["passage"] for r in rows})
    source = doc.get("ranking_source_degraded_precision", "?")

    out = [f"## Ranking-based schedules, paired statistics (ranking source: `{source}`)", ""]
    out.append("")

    def paired(a_v: str, b_v: str) -> tuple[float, int, int, list[float]]:
        ratios = []
        for p in passages:
            a = cell.get(a_v, {}).get(p)
            b = cell.get(b_v, {}).get(p)
            if not a or not b or a <= 0 or b <= 0:
                continue
            ratios.append(a / b)
        if not ratios:
            return float("nan"), 0, 0, []
        geo = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        return geo, sum(1 for r in ratios if r > 1.0), len(ratios), ratios

    table_rows = []
    for a_v, b_v in [
        ("measured_bottom12", "measured_top12"),
        ("measured_top12", "uniform_int8k4v"),
        ("measured_bottom12", "uniform_int8k4v"),
        ("interleaved_int8_int4", "uniform_int8k4v"),
    ]:
        if a_v not in cell or b_v not in cell:
            continue
        geo, wins, n, ratios = paired(a_v, b_v)
        table_rows.append(
            [
                f"`{a_v}` / `{b_v}`",
                "{:.3f}x".format(geo),
                "{}/{}".format(wins, n),
                ", ".join("{:.2f}".format(r) for r in ratios),
            ]
        )
    out.append(
        _table(
            [
                "comparison (A/B)",
                "geo KL ratio",
                "sign test (A worse)",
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
        / "m4_measured_schedule_rank_int4_windows_x86_64.json"
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    print(analyse(doc))