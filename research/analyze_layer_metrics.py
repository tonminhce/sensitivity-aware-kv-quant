"""Metric comparison for the per-layer KV sensitivity measurement.

Why
---
The literature check found a **contradicting** result: TurboAngle reports the
*earliest* layer group as the *least* sensitive for phi-1.5, under a
perplexity metric, while this project measures layer 0 as the most sensitive
under logit divergence. One candidate reconciliation is **metric dependence**.

What this analyzer measures
-------------------------
The layer-confirmation experiment already records **both** metrics for every
(layer, degraded precision, passage) cell, so the reconciliation can be tested
without a new experiment. For each degraded layer it computes the **paired**
ratio against the uniform baseline *within the same passage*, under both
metrics:

* the **geometric mean** of the per-passage KL ratios,
* the **geometric mean** of the per-passage perplexity ratios,
* the **sign test** - how many passages get worse under each metric.

The decisive question is whether the two metrics **rank the layers the same
way**. If they do, metric dependence is not the explanation for the
contradicting result, and the remaining candidate is model family or quantizer.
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


def _geo(values: list[float]) -> float:
    if not values or any(v <= 0 for v in values):
        return float("nan")
    return math.exp(sum(math.log(v) for v in values) / len(values))


def analyse(doc: dict) -> str:
    rows = doc.get("rows", [])
    if not rows:
        return "_no rows recorded_"
    cell: dict = {}
    for r in rows:
        cell.setdefault(r["variant"], {})[r["passage"]] = (r["kl_ref_got"], r["perplexity"])
    passages = sorted({r["passage"] for r in rows})
    base = "uniform_int8"

    out = ["## Per-layer sensitivity under two metrics (logit divergence vs perplexity)", ""]
    out.append("")
    out.append(
        "Ratios are **paired** against the uniform `int8` baseline within the "
        "same passage, then combined as a geometric mean. `KL worse` and "
        "`PPL worse` count how many passages the degraded layer makes worse. "
        "A ratio **above 1** means the degraded layer costs accuracy.",
    )
    out.append("")
    rows_out = []
    for variant in sorted(cell):
        if not variant.startswith("only_"):
            continue
        klr = []
        pplr = []
        kl_worse = 0
        ppl_worse = 0
        for p in passages:
            a = cell[variant][p]
            b = cell.get(base, {}).get(p)
            if not b or b[0] <= 0 or b[1] <= 0:
                continue
            klr.append(a[0] / b[0])
            pplr.append(a[1] / b[1])
            kl_worse += a[0] > b[0]
            ppl_worse += a[1] > b[1]
        if not klr:
            continue
        rows_out.append(
            [
                f"`{variant}`",
                "{:.2f}x".format(_geo(klr)),
                "{}/{}".format(kl_worse, len(klr)),
                "{:.2f}x".format(_geo(pplr)),
                "{}/{}".format(ppl_worse, len(pplr)),
            ]
        )
    out.append(
        _table(
            [
                "degraded layer",
                "KL ratio",
                "KL worse",
                "PPL ratio",
                "PPL worse",
            ],
            rows_out,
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
        else ROOT / "benchmarks" / "baselines" / "m4_layer_confirm_0.5b_windows_x86_64.json"
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    print(analyse(doc))