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
4. **Artifact references.** Every artifact path quoted in RESULTS.md must exist
   on disk, so a number can never be written up against a file that was never
   produced or was later renamed.
5. **Artifact adoption.** Every raw measurement artifact under
   `benchmarks/baselines/` must be mentioned in RESULTS.md or DEVLOG.md, so a
   measurement that was taken but never reported is caught automatically.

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


def check_artifact_references(results_path: Path) -> list[str]:
    """Every artifact path quoted in RESULTS.md must exist on disk.

    This catches the failure mode where a number is written up but the raw
    file it came from was never produced, was overwritten, or was renamed.
    """
    problems: list[str] = []
    text = results_path.read_text(encoding="utf-8")
    import re

    for match in sorted(set(re.findall(r"benchmarks/baselines/[A-Za-z0-9_.\-]+", text))):
        if not (ROOT / match).exists():
            problems.append(f"RESULTS.md quotes a missing artifact: {match}")
    return problems


def check_artifacts_are_reported(results_path: Path, primary: Path) -> list[str]:
    """Every measurement artifact must be written up, not just produced.

    A raw artifact that no results document mentions is a measurement that was
    taken but never reported - which is exactly the failure mode the research
    integrity rules forbid. The **primary** artifact and the **superseded**
    ones are exempt (the superseded ones are historical by design).
    """
    problems: list[str] = []
    text = results_path.read_text(encoding="utf-8")
    devlog = ROOT / "DEVLOG.md"
    devlog_text = devlog.read_text(encoding="utf-8") if devlog.exists() else ""
    baselines = ROOT / "benchmarks" / "baselines"

    # Artifacts that are explicitly historical or are intermediate.
    exempt = {
        # Superseded full-protocol baselines, retained for history.
        "m4_adaptive_memory_run2_windows_x86_64.json",
        "m4_adaptive_memory_run3_windows_x86_64.json",
        # Milestone-3 profiling artifacts, reported in the M3 section of
        # DEVLOG.md before the research directory existed.
        "m3_profile_before_windows_x86_64.json",
        "m3_profile_after_windows_x86_64.json",
        # The first measured-schedule artifact. It was written before the
        # output path carried the ranking source, so the second ranking
        # overwrote it; it is byte-equivalent in content to
        # m4_measured_schedule_rank_int8k4v_windows_x86_64.json, which is the
        # artifact actually cited. Retained, not deleted.
        "m4_measured_schedule_windows_x86_64.json",
    }

    for path in sorted(baselines.glob("*.json")):
        name = path.name
        if name in exempt:
            continue
        if name == primary.name:
            continue
        if name not in text and name not in devlog_text:
            problems.append(
                f"artifact is never reported in RESULTS.md or DEVLOG.md: {name}"
            )
    return problems

def check_bib_syntax() -> list[str]:
    """Check that `research/references.bib` parses as BibTeX.

    Imported from `research/check_references_bib.py` so there is a single
    implementation of the syntax rules.
    """
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import check_references_bib  # noqa: PLC0415

        return check_references_bib.check(check_references_bib.BIB)
    except Exception as exc:  # pragma: no cover - a checker must not crash the gate
        return [f"could not check research/references.bib: {exc}"]


def check_paper_claims() -> list[str]:
    """Check that the numbers the PAPER quotes match the artifacts.

    The results document was checked against its artifact, but the paper is a
    separate document with its own numbers, and the paper is what a reviewer
    reads. A claim file maps each quoted number to the artifact it comes from.
    """
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import check_paper_claims  # noqa: PLC0415

        problems: list[str] = []
        spec_path = ROOT / "paper" / "claims.json"
        if not spec_path.exists():
            return ["paper/claims.json is missing"]
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        paper_path = ROOT / spec["paper"]
        if not paper_path.exists():
            return [f"the paper {spec['paper']} is missing"]
        paper = paper_path.read_text(encoding="utf-8")
        # The paper is the draft PLUS the generated tables it includes.
        for entry in spec.get("sources", []):
            table_path = ROOT / entry["path"]
            if table_path.exists() and entry["path"] != spec["paper"]:
                paper = paper + "\n" + table_path.read_text(encoding="utf-8")
        for claim in spec["claims"]:
            art = ROOT / claim["artifact"]
            if not art.exists():
                problems.append(f"{claim['id']}: artifact not found: {claim['artifact']}")
                continue
            doc = json.loads(art.read_text(encoding="utf-8"))
            try:
                value = check_paper_claims._resolve(doc, claim["path"])
            except (KeyError, IndexError, ValueError, TypeError) as exc:
                problems.append(f"{claim['id']}: cannot read {claim['path']} ({exc})")
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"{claim['id']}: {claim['path']} is not a number: {value!r}")
                continue
            tol = float(claim.get("tolerance", 0.0005))
            if abs(float(value) - float(claim["value"])) > tol:
                problems.append(
                    f"{claim['id']}: {claim['artifact']}:{claim['path']} is {value!r}, "
                    f"but the claim says {claim['value']!r}"
                )
            for literal in claim.get("paper_strings", []):
                if not check_paper_claims._contains_literal(paper, literal):
                    problems.append(f"{claim['id']}: the paper does not contain {literal!r}")
        # Every signed decimal in the scanned region of the paper must be
        # accounted for by a claim: a number that is in the paper and in
        # neither the artifacts nor the claims is an unverified number.
        # The paper is the draft PLUS the generated tables it includes.
        sources = []
        for entry in spec.get("sources", []):
            path = ROOT / entry["path"]
            sources.append((entry["path"], path.read_text(encoding="utf-8") if path.exists() else ""))
        problems += check_paper_claims.scan_unverified(spec, paper, sources)
        return problems
    except Exception as exc:  # pragma: no cover - a checker must not crash the gate
        return [f"could not check the paper claims: {exc}"]


def check_markdown_anchors() -> list[str]:
    """Check that the in-document anchors of the research notes resolve.

    A broken `#section` link is invisible to every other check and it silently
    sends a reader to the wrong section of a long document, which matters most
    in a document that is used as the paper\'s evidence index.
    """
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import check_markdown_anchors  # noqa: PLC0415

        problems: list[str] = []
        for name in check_markdown_anchors.DOCS:
            path = ROOT / "research" / name
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
            known = check_markdown_anchors.anchors_of(text)
            import re as _re

            for anchor in sorted(
                {m.group(1) for m in _re.finditer(r"\]\(#([^)]+)\)", text)}
            ):
                if anchor not in known:
                    problems.append(f"{name}: broken in-document anchor #{anchor}")
        return problems
    except Exception as exc:  # pragma: no cover - a checker must not crash the gate
        return [f"could not check the markdown anchors: {exc}"]


def check_regression_scripts() -> list[str]:
    """Run unit-level regression checks for statistical/proxy helpers."""
    problems: list[str] = []
    for script in ("check_sign_test.py", "check_attention_stats.py", "check_causal_ablation.py"):
        path = ROOT / "research" / script
        if not path.exists():
            continue
        proc = subprocess.run(
            [sys.executable, str(path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if proc.returncode != 0:
            msg = (proc.stdout + "\n" + proc.stderr).strip()
            problems.append(f"{script} failed: {msg[-300:]}")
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
    problems += check_artifact_references(results_path)
    problems += check_artifacts_are_reported(results_path, json_path)
    # The bibliography had twelve missing commas between fields. Nothing in the
    # gate looked at it, because a BibTeX parse error only shows up when the
    # file is compiled. `check_references_bib` is a syntax checker for it, and
    # it is wired in here so the failure cannot come back.
    problems += check_bib_syntax()
    # A broken `#section` link is invisible to every other check and it silently
    # sends a reader to the wrong section of a long document.
    problems += check_markdown_anchors()
    # Statistical and causal-attention regression tests.
    problems += check_regression_scripts()
    # The paper quotes its own numbers; they are checked against the same
    # artifacts the results document is checked against.
    problems += check_paper_claims()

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
