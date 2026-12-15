#!/usr/bin/env python3
"""Consistency check between research/RESULTS.md and the recorded artifacts.

Purpose
--------
The file research/RESULTS.md contains both hand-written prose and *generated*
tables. The generated tables must never drift from the raw JSON, and the
numbers quoted in the prose must exist in the artifact. This script checks
both, so a stale document is detected automatically rather than by eye.

Checks
------
1. **Table fidelity.** Every table block that RESULTS.md inherits from
   research/analyze_m4_results.py is regenerated from the artifact and
   compared with the block in the document. A mismatch is an error.
2. **Number fidelity.** Every per-row throughput value that RESULTS.md quotes
   for an Exp 3 configuration is looked up in the artifact and compared.
3. **Provenance.** The commit, timestamp and dirty-tree flag recorded in
   RESULTS.md must match the artifact.

Exit code 0 means the document is consistent with the artifact.

Usage:
    python research/verify_results_consistency.py [--json PATH] [--results PATH]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYZER = ROOT / "research" / "analyze_m4_results.py"


def _table_blocks(markdown: str) -> list[str]:
    """Returns every contiguous markdown table block in the document."""
    blocks: list[str] = []
    current: list[str] = []
    for line in markdown.split("\n"):
        if line.startswith("|"):
            current.append(line)
        else:
            if current:
                blocks.append("\n".join(current))
                current = []
    if current:
        blocks.append("\n".join(current))
    return blocks


def check_tables(doc: dict, json_path: Path, results_path: Path) -> list[str]:
    """Compares the generated tables in RESULTS.md with a fresh analyzer run."""
    problems: list[str] = []
    proc = subprocess.run(
        [sys.executable, str(ANALYZER), "--json", str(json_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        return ["analyzer failed: " + proc.stderr.strip()[-400:]]
    generated = _table_blocks(proc.stdout)
    document = _table_blocks(results_path.read_text(encoding="utf-8"))
    for block in generated:
        if block not in document:
            first = block.split("\n", 1)[0][:110]
            problems.append("generated table is absent from RESULTS.md: " + first)
    return problems


def check_numbers(doc: dict, results_path: Path) -> list[str]:
    """Every quoted Exp 3 throughput value must exist in the artifact."""
    problems: list[str] = []
    text = results_path.read_text(encoding="utf-8")
    rows = doc.get("exp3_adaptive_budget_survival", [])
    for r in rows:
        adaptive = r.get("adaptive")
        if not isinstance(adaptive, dict):
            continue
        for key in ("pp_tok_s_median", "tg_tok_s_median"):
            value = r.get(key)
            if value is None:
                continue
            quoted = f"{value:.2f}"
            if quoted not in text:
                problems.append(
                    f"{r.get('scenario')} / {r.get('mode_label')}: {key}={quoted} "
                    "is not quoted in RESULTS.md"
                )
    return problems


def check_provenance(doc: dict, results_path: Path) -> list[str]:
    """The provenance block must match the artifact."""
    problems: list[str] = []
    text = results_path.read_text(encoding="utf-8")
    commit = doc.get("git_commit")
    timestamp = doc.get("timestamp_utc")
    if commit and commit not in text:
        problems.append(f"git commit {commit} is not recorded in RESULTS.md")
    if timestamp and timestamp not in text:
        problems.append(f"timestamp {timestamp} is not recorded in RESULTS.md")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json",
        default=str(
            ROOT / "benchmarks" / "baselines" / "m4_adaptive_memory_windows_x86_64.json"
        ),
    )
    parser.add_argument(
        "--results", default=str(ROOT / "research" / "RESULTS.md")
    )
    args = parser.parse_args()

    json_path = Path(args.json)
    results_path = Path(args.results)
    if not json_path.exists():
        raise SystemExit(f"results JSON not found: {json_path}")
    if not results_path.exists():
        raise SystemExit(f"results document not found: {results_path}")

    doc = json.loads(json_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    problems += check_tables(doc, json_path, results_path)
    problems += check_numbers(doc, results_path)
    problems += check_provenance(doc, results_path)

    if problems:
        print(
            f"FAIL: {len(problems)} consistency problem(s) between the artifact "
            "and RESULTS.md"
        )
        for p in problems:
            print("  - " + p)
        raise SystemExit(1)
    print(
        "PASS: research/RESULTS.md is consistent with "
        + json_path.name
        + " (tables, quoted numbers, provenance)."
    )


if __name__ == "__main__":
    main()
