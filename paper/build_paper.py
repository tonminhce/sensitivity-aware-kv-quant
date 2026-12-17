"""Build the workshop paper: figures, bibliography, then the PDF.

Why
---
The paper must be reproducible from the committed artifacts alone, so the
build is a script rather than a set of manual steps:

1. `research/make_workshop_figures.py` regenerates every figure **from the
   committed JSON artifacts** (it refuses to run if an artifact is missing),
2. the figure PDFs are copied next to the draft, because the draft references
   them by a path that does not escape the paper directory,
3. `paper/make_bibliography.py` regenerates the reference list from
   `research/references.bib` and fails if the draft cites a key that is not
   in the bibliography,
4. `tectonic` compiles the result.

Usage
-----
    python paper/build_paper.py [--skip-latex]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIG_SRC = ROOT / "research" / "figures"
FIG_DST = PAPER / "figures"
BUILD = PAPER / "build"
TECTONIC = ROOT / "tools" / "tectonic" / "tectonic.exe"


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("$ " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(cwd or ROOT), capture_output=True, text=True)
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.returncode != 0:
        if result.stderr.strip():
            print(result.stderr.strip(), file=sys.stderr)
        raise SystemExit(f"step failed with exit code {result.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-latex", action="store_true")
    args = parser.parse_args()

    run([sys.executable, str(ROOT / "research" / "make_workshop_figures.py")])
    run([sys.executable, str(ROOT / "research" / "workshop_tables.py")])

    FIG_DST.mkdir(parents=True, exist_ok=True)
    copied = 0
    for pdf in sorted(FIG_SRC.glob("*.pdf")):
        shutil.copy2(pdf, FIG_DST / pdf.name)
        copied += 1
    print(f"copied {copied} figure(s) into {FIG_DST.relative_to(ROOT)}")

    run([sys.executable, str(PAPER / "make_bibliography.py")])
    # The paper quotes its own numbers. The build refuses to produce a PDF
    # whose numbers have drifted from the artifacts they come from: a paper
    # that compiles is not the same as a paper that is true.
    run([sys.executable, str(ROOT / "research" / "make_paper_claims.py")])
    # Check claims against sources before compiling (PDF may not exist yet on a clean checkout).
    run([sys.executable, str(ROOT / "research" / "check_paper_claims.py"), "--no-pdf"])

    if args.skip_latex:
        return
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
        str(PAPER / "workshop_draft.tex"),
    ]
    print("$ " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env)
    tail = (result.stdout or "").strip().splitlines()[-12:]
    for line in tail:
        print(line)
    if result.returncode != 0:
        if result.stderr.strip():
            print(result.stderr.strip(), file=sys.stderr)
        raise SystemExit(f"latex failed with exit code {result.returncode}")
    pdf = BUILD / "workshop_draft.pdf"
    print(f"built {pdf.relative_to(ROOT)} ({pdf.stat().st_size // 1024} KiB)")
    # Re-run the claim gate AFTER compilation so unresolved `??` cross-references
    # in the freshly built PDF are caught immediately rather than one build late.
    run([sys.executable, str(ROOT / "research" / "check_paper_claims.py")])


if __name__ == "__main__":
    main()