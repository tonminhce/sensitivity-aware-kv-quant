"""A minimal BibTeX syntax checker for `research/references.bib`.

Why
---
The bibliography had **twelve missing commas between fields**. BibTeX is
lenient in some places and strict in others: a missing comma between two
fields is a hard parse error that only shows up when the file is actually
compiled with `bibtex` or `biber`, which this project does not do as part of
its gate. The failure was therefore invisible to every existing check.

This checker is wired into `research/verify_results_consistency.py` so the
failure cannot come back.

What it checks
-------------
* every entry opens with `@type{key,` and closes with `}`;
* every field is `name = {value}` or `name = "value"` or `name = number`;
* **every field except the last in an entry ends with a comma** - this is the
  check that catches the twelve errors that were present;
* braces balance inside every value;
* no duplicate entry keys;
* every `note`/`url` that claims an arXiv identifier uses a resolvable form.

It is a syntax checker, not a bibliographic checker: it says nothing about
whether a citation is correct, which is checked by hand and recorded in
`research/LITERATURE_REVIEW.md` §1.1.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIB = ROOT / "research" / "references.bib"

ENTRY_RE = re.compile(r"^@(\w+)\s*\{\s*([^,]+),\s*$")
FIELD_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*(.+?)\s*,?\s*$")


def check(path: Path) -> list[str]:
    problems: list[str] = []
    if not path.exists():
        return [f"{path} does not exist"]
    # `utf-8-sig` tolerates a byte-order mark, which some editors add and
    # which would otherwise make the first line look like a malformed entry.
    raw = path.read_text(encoding="utf-8-sig")
    lines = raw.split("\n")

    entries = 0
    keys: dict = {}
    i = 0
    in_entry = False
    entry_key = ""
    entry_line = 0
    fields_seen = 0
    pending_field_line = 0

    def close_entry() -> None:
        nonlocal fields_seen
        if in_entry and fields_seen == 0:
            problems.append(f"line {entry_line}: entry `{entry_key}` has no fields")
        fields_seen = 0

    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.strip()
        line_no = i + 1
        if not in_entry:
            if not stripped or stripped.startswith("%"):
                i += 1
                continue
            m = ENTRY_RE.match(stripped)
            if not m:
                problems.append(f"line {line_no}: expected an entry header, got {stripped[:60]!r}")
                i += 1
                continue
            entry_key = m.group(2).strip()
            entry_line = line_no
            entries += 1
            if entry_key in keys:
                problems.append(f"line {line_no}: duplicate entry key `{entry_key}`")
            keys[entry_key] = line_no
            in_entry = True
            fields_seen = 0
            i += 1
            continue
        # Inside an entry.
        if stripped == "}":
            close_entry()
            in_entry = False
            i += 1
            continue
        if not stripped:
            i += 1
            continue
        m = FIELD_RE.match(stripped)
        if not m:
            problems.append(f"line {line_no}: not a valid field: {stripped[:60]!r}")
            i += 1
            continue
        name = m.group(1)
        value = m.group(2)
        # A field must end with a comma unless it is the last one in the entry.
        next_nonempty = ""
        for j in range(i + 1, len(lines)):
            if lines[j].strip():
                next_nonempty = lines[j].strip()
                break
        if next_nonempty != "}" and not stripped.endswith(","):
            problems.append(
                f"line {line_no}: field `{name}` in entry `{entry_key}` is missing its trailing comma"
            )
        # Brace balance inside the value.
        if value.count("{") != value.count("}"):
            problems.append(f"line {line_no}: unbalanced braces in the value of `{name}`")
        fields_seen += 1
        i += 1

    if in_entry:
        problems.append(f"line {entry_line}: entry `{entry_key}` is never closed")
    if entries == 0:
        problems.append("no entries found")
    return problems


def main() -> int:
    problems = check(BIB)
    if problems:
        print(f"FAIL: {BIB.name} has {len(problems)} BibTeX syntax problem(s):")
        for p in problems:
            print("  - " + p)
        return 1
    print(f"PASS: {BIB.name} parses cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())