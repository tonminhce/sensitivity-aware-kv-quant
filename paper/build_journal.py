#!/usr/bin/env python3
"""Build the Journal Manuscript (`paper/journal_draft.tex` -> `paper/build/journal_draft.pdf`).

Regenerates all journal figures and LaTeX tables directly from committed
`benchmarks/baselines/j*.json` artifacts, compiles the verified bibliography
from `research/references.bib`, invokes `tectonic`, and verifies zero
unresolved LaTeX cross-references or citations in the rendered PDF.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
BUILD = PAPER / "build"
TECTONIC = ROOT / "tools" / "tectonic" / "tectonic.exe"


def run(cmd: list[str]) -> None:
    print("$ " + " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if res.stdout.strip():
        print(res.stdout.strip())
    if res.returncode != 0:
        if res.stderr.strip():
            print(res.stderr.strip(), file=sys.stderr)
        raise SystemExit(f"step failed ({res.returncode}): {' '.join(cmd)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-latex", action="store_true")
    args = parser.parse_args()

    run([sys.executable, str(ROOT / "research" / "make_journal_artifacts.py")])
    run([sys.executable, str(ROOT / "research" / "check_journal_claims.py")])
    run([
        sys.executable,
        str(PAPER / "make_bibliography.py"),
        "--draft",
        str(PAPER / "journal_draft.tex"),
        "--out",
        str(PAPER / "generated_journal_references.tex"),
    ])

    if args.skip_latex:
        return 0
    if not TECTONIC.exists():
        raise SystemExit(f"tectonic not found at {TECTONIC}")

    BUILD.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["TECTONIC_CACHE_DIR"] = str(ROOT / ".tectonic-cache")
    cmd = [
        str(TECTONIC),
        "--keep-logs",
        "--keep-intermediates",
        "--outdir",
        str(BUILD),
        str(PAPER / "journal_draft.tex"),
    ]
    print("$ " + " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env)
    for line in (res.stdout or "").strip().splitlines()[-12:]:
        print(line)
    if res.returncode != 0:
        if res.stderr.strip():
            print(res.stderr.strip(), file=sys.stderr)
        raise SystemExit(f"latex failed with exit code {res.returncode}")

    pdf = BUILD / "journal_draft.pdf"
    import pypdf

    reader = pypdf.PdfReader(str(pdf))
    full_text = "\n".join((p.extract_text() or "") for p in reader.pages)
    if "??" in full_text or re.search(r"\[\?\]", full_text):
        raise SystemExit("ERROR: unresolved ?? or [?] reference found in journal_draft.pdf")

    log_path = BUILD / "journal_draft.log"
    if log_path.exists():
        log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
        over_h = re.findall(r"Overfull \\hbox.*", log_txt)
        if over_h:
            for ln in over_h[:10]:
                print(f"  [OVERFULL] {ln}", file=sys.stderr)
            raise SystemExit(f"ERROR: {len(over_h)} Overfull \\hbox warning(s) in journal_draft.log")

    print(
        f"built {pdf.relative_to(ROOT)} ({pdf.stat().st_size // 1024} KiB, "
        f"{len(reader.pages)} pages, 0 unresolved refs, 0 Overfull \\hbox)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
