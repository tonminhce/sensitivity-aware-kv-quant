"""Analysis of the minimum-viable-budget probe (RQ3 / H8).

The probe records, for each scenario and each configuration (static or
adaptive), the smallest memory ceiling at which the run survives. The
comparison that answers RQ3 is:

    adaptive_floor  vs  min over static configurations of static_floor

A lower adaptive floor means the closed-loop controller buys survival that no
static plan can buy at the same budget. An equal floor means the controller is
not buying survival, only reordering decisions it could have made in advance. A
higher floor is a negative result and must be reported as one.

The ladder is coarse (a geometric sequence of 5 points), so a floor is
"the smallest probed budget at which the run survived", not the true minimum.
The report says so.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _fmt(value, digits: int = 0) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def analyse(doc: dict) -> str:
    out: list[str] = []
    out.append("## Minimum-viable-budget probe (adaptive vs static)")
    out.append("")
    out.append("")
    out.append(
        "FLOORS: lower is better. A floor is the smallest *probed* budget at which the "
        "run survived; the ladder is coarse, so the true minimum may be lower."
    )
    out.append("")
    for scenario in sorted({p.get("scenario") for p in doc.get("probes", []) if p.get("scenario")}):
        probes = [p for p in doc.get("probes", []) if p.get("scenario") == scenario]
        target = probes[0].get("target_budget_mb") if probes else None
        statics = [p for p in probes if not p.get("adaptive")]
        adaptives = [p for p in probes if p.get("adaptive")]
        static_floors = [p["floor_budget_mb"] for p in statics if p.get("floor_budget_mb")]
        best_static = min(static_floors) if static_floors else None
        rows = []
        for p in sorted(statics, key=lambda x: (x.get("floor_budget_mb") is None, x.get("floor_budget_mb") or 0)):
            rows.append(
                [
                    "'" + str(p.get("label")) + "'",
                    "SURVIVED" if p.get("survived_at_target") else "FAILED",
                    _fmt(p.get("floor_budget_mb")),
                    _fmt(p.get("floor_prefill_chunk")),
                    _fmt(p.get("floor_peak_tracked_bytes")),
                    _fmt(p.get("floor_kv_bytes_per_token"), 1),
                ]
            )
        for p in adaptives:
            rows.append(
                [
                    "**" + str(p.get("label")) + "**",
                    "**SURVIVED**" if p.get("survived_at_target") else "**FAILED**",
                    "**" + _fmt(p.get("floor_budget_mb")) + "**",
                    "**" + _fmt(p.get("floor_prefill_chunk")) + "**",
                    "**" + _fmt(p.get("floor_peak_tracked_bytes")) + "**",
                    "**" + _fmt(p.get("floor_kv_bytes_per_token"), 1) + "**",
                ]
            )
        out.append(f"### {scenario} (target budget {target} MiB)")
        out.append("")
        out.append(
            _table(
                [
                    "configuration",
                    "at target",
                    "floor (MiB)",
                    "chunk",
                    "peak B",
                    "KV B/token",
                ],
                rows,
            )
        )
        out.append("")
        for v in doc.get("verdicts", []):
            if v.get("scenario") != scenario:
                continue
            out.append(
                f"- adaptive floor **{v.get('adaptive_floor_mb')} MiB** vs best static floor "
                f"**{v.get('best_static_floor_mb')} MiB** -> **{v.get('verdict')}**"
            )
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json",
        default=str(ROOT / "benchmarks" / "baselines" / "m4_budget_probe_windows_x86_64.json"),
    )
    args = parser.parse_args()
    doc = json.loads(Path(args.json).read_text(encoding="utf-8"))
    print(analyse(doc))