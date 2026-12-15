"""Analysis of the static-oracle grid (E6 / H8 / A12).

Answers the central thesis question of the study:

    Does closed-loop adaptive memory control earn its complexity, or would a
    well-chosen *static* KV plan have done at least as well?

Inputs
------
* benchmarks/baselines/m4_static_oracle_windows_x86_64.json  (new runs)
* benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json  (adaptive rows)

Method
------
For each scenario we enumerate the static configurations that were run and
keep the ones that (a) completed and (b) stayed inside the hard ceiling.
Among those we define:

* **quality oracle** - the surviving configuration with the lowest measured
  mean KL. This is the best *model quality* a static plan can deliver at this
  budget. Its quality is scored with the Exp 2A measurement on the 0.5B model
  and its retrieval safety with the Exp 2B measurement on the 1.5B model, so
  the two axes are reported separately rather than collapsed.
* **memory oracle** - the surviving configuration with the smallest tracked
  peak. This is the static plan that leaves the most headroom.

The adaptive controller's outcome is then compared against both. Three
outcomes are distinguished:

* **beats the quality oracle** - the controller reached a configuration with
  better measured quality than any static plan that fits.
* **matches the quality oracle** - same quality rung, but the controller
  reached it without having to be told which one to use.
* **below the quality oracle** - a static plan would have given a better
  model at the same budget. This is the interesting failure mode.

The comparison uses the Exp 2A mean-KL ordering as the quality scale, so it
is valid only for the formats that were measured there, and it says nothing
about the 7B model, which has no model-matched quality measurement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Measured mean KL on Qwen2.5-0.5B-Q4_0 over 3 passages (research/RESULTS.md
# Section 3.3). Lower is better.
MEAN_KL = {
    "f32": 0.000000,
    "f16": 0.001064,
    "int8": 0.015800,
    "pyramid_int8_4v": 0.024776,
    "int8k4v": 0.028132,
    "kivi2": 0.477898,
    "pyramid_int8_4": 0.587703,
    "int4": 1.098353,
}

# Exact needle-retrieval verdict on Qwen2.5-1.5B-Q4_0 (Sections 2.7 and 3.3).
NEEDLE = {
    "f32": (4, 4),
    "f16": (0, 0),
    "int8": (4, 4),
    "pyramid_int8_4v": (4, 4),
    "int8k4v": (4, 4),
    "kivi2": (0, 4),
    "pyramid_int8_4": (0, 0),
    "int4": (0, 3),
}

# The adaptive label reported by the controller maps onto the same quality scale.
ADAPTIVE_TO_LABEL = {
    "f32": "f32",
    "f16": "f16",
    "int8": "int8",
    "int8k4v": "int8k4v",
    "int4": "int4",
    "kivi2": "kivi2",
}

# Adaptive modes compared, in the order they appear in the results document.
ADAPTIVE_MODES = [
    ("adaptive_lossy", "total-fraction pressure, byte ladder"),
    ("adaptive_lossy_headroom", "headroom pressure, byte ladder"),
    ("adaptive_lossy_quality_ladder", "headroom pressure, quality ladder"),
    ("adaptive_lossy_quality_guard", "headroom pressure, quality ladder, quality guard"),
]


def _fmt(value, digits: int = 2) -> str:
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


def _quality_rank(label: str) -> float:
    return MEAN_KL.get(label, float("inf"))


def _needle_text(label: str) -> str:
    passed, total = NEEDLE.get(label, (0, 0))
    return f"{passed}/{total}"


def analyse(oracle_doc: dict, baseline_doc: dict) -> str:
    static_runs = oracle_doc.get("static_runs", [])
    adaptive_rows = baseline_doc.get("exp3_adaptive_budget_survival", [])
    scenarios = sorted({r.get("scenario") for r in static_runs if r.get("scenario")})
    out: list[str] = []

    for scenario in scenarios:
        rows = [r for r in static_runs if r.get("scenario") == scenario]
        # The grid sweeps the prefill chunk for every configuration, so each
        # label produces several attempts. Collapse to one row per label: the
        # surviving attempt if there is one, otherwise the last attempt (which
        # carries the most informative error).
        by_label: dict = {}
        for r in rows:
            label = r.get("label", "?")
            current = by_label.get(label)
            if current is None or (r.get("succeeded") and not current.get("succeeded")):
                by_label[label] = r
        collapsed = list(by_label.values())
        survivors = [r for r in collapsed if r.get("succeeded")]
        rejected = [r for r in collapsed if not r.get("succeeded")]
        out.append(f"### {scenario}")
        out.append("")
        out.append(
            f"Static configurations attempted: **{len(rows)}** runs over "
            f"**{len(collapsed)}** distinct configurations; completed inside the ceiling: "
            f"**{len(survivors)}**; rejected: **{len(rejected)}**."
        )
        out.append("")
        static_table = []
        for r in sorted(collapsed, key=lambda x: _quality_rank(x.get("label", "?"))):
            label = r.get("label", "?")
            if r.get("succeeded"):
                static_table.append(
                    [
                        "'" + label + "'",
                        "completes",
                        str(r.get("prefill_chunk", "-")),
                        _fmt(r.get("peak_tracked_bytes")),
                        _fmt(_quality_rank(label), 4),
                        _needle_text(label),
                        _fmt(r.get("tg_tok_s_median")),
                    ]
                )
            else:
                static_table.append(
                    [
                        "'" + label + "'",
                        "REJECTED",
                        "-",
                        "-",
                        _fmt(_quality_rank(label), 4),
                        _needle_text(label),
                        "-",
                    ]
                )
        out.append(
            _table(
                [
                    "Static config",
                    "outcome",
                    "prefill chunk",
                    "tracked peak B",
                    "mean KL (0.5B)",
                    "needle (1.5B)",
                    "decode tok/s",
                ],
                static_table,
            )
        )
        out.append("")

        if survivors:
            quality_oracle = min(survivors, key=lambda r: _quality_rank(r.get("label", "?")))
            memory_oracle = min(survivors, key=lambda r: r.get("peak_tracked_bytes") or (1 << 62))
            out.append(
                "- **quality oracle** (lowest measured mean KL among survivors): "
                + "'" + str(quality_oracle.get("label")) + "'"
                + " (mean KL "
                + _fmt(_quality_rank(quality_oracle.get("label", "?")), 4)
                + ", peak "
                + _fmt(quality_oracle.get("peak_tracked_bytes"))
                + " B)"
            )
            out.append(
                "- **memory oracle** (smallest tracked peak among survivors): "
                + "'" + str(memory_oracle.get("label")) + "'"
                + " (peak "
                + _fmt(memory_oracle.get("peak_tracked_bytes"))
                + " B, mean KL "
                + _fmt(_quality_rank(memory_oracle.get("label", "?")), 4)
                + ")"
            )
        else:
            quality_oracle = None
            memory_oracle = None
            out.append("- **no static configuration completed inside this ceiling**")
        out.append("")

        adaptive_table = []
        for mode, desc in ADAPTIVE_MODES:
            match = next(
                (
                    r
                    for r in adaptive_rows
                    if r.get("scenario") == scenario and r.get("mode_label") == mode
                ),
                None,
            )
            if match is None:
                continue
            adaptive_payload = match.get("adaptive")
            if not isinstance(adaptive_payload, dict):
                adaptive_table.append(["'" + mode + "'", desc, "REJECTED", "-", "-", "-"])
                continue
            final = adaptive_payload.get("final_kv_precision", "?")
            label = ADAPTIVE_TO_LABEL.get(final, final)
            rank = _quality_rank(label)
            if quality_oracle is None:
                verdict = "no static plan exists to beat"
            elif rank < _quality_rank(quality_oracle.get("label", "?")):
                verdict = "**beats the quality oracle**"
            elif rank == _quality_rank(quality_oracle.get("label", "?")):
                verdict = "matches the quality oracle"
            else:
                verdict = "**below the quality oracle**"
            adaptive_table.append(
                [
                    "'" + mode + "'",
                    desc,
                    "completes",
                    "'" + final + "'",
                    _fmt(rank, 4),
                    verdict,
                ]
            )
        if adaptive_table:
            out.append(
                _table(
                    [
                        "Adaptive mode",
                        "policy",
                        "outcome",
                        "final KV",
                        "mean KL (0.5B)",
                        "verdict vs static oracle",
                    ],
                    adaptive_table,
                )
            )
            out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--oracle",
        default=str(
            ROOT / "benchmarks" / "baselines" / "m4_static_oracle_windows_x86_64.json"
        ),
    )
    parser.add_argument(
        "--baseline",
        default=str(
            ROOT / "benchmarks" / "baselines" / "m4_adaptive_memory_windows_x86_64.json"
        ),
    )
    args = parser.parse_args()
    oracle_doc = json.loads(Path(args.oracle).read_text(encoding="utf-8"))
    baseline_doc = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    print("## Static-oracle comparison (E6 / H8 / A12)")
    print()
    print(analyse(oracle_doc, baseline_doc))
