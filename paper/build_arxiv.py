#!/usr/bin/env python3
"""Package a self-contained arXiv LaTeX submission tarball and verify clean standalone build.

Creates `paper/build/arxiv_submission.tar.gz` containing ONLY the files required by arXiv:
  - main.tex (copy of paper/journal_draft.tex with verified relative includes)
  - generated_journal_references.tex
  - figures/*.pdf (only the figures actually referenced by journal_draft.tex)
  - tables/journal/*.tex (only the tables actually referenced by journal_draft.tex)
  - 00README.XXX (arXiv build manifest)

Then extracts the tarball into an isolated temporary directory and compiles it with
Tectonic to verify 100% standalone compilability with 0 unresolved references.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
TEX_SRC = PAPER / "journal_draft.tex"
OUT_TAR = PAPER / "build" / "arxiv_submission.tar.gz"
TECTONIC = ROOT / "tools" / "tectonic" / "tectonic.exe"


def collect_referenced_files(tex_text: str) -> tuple[list[str], list[str], list[str]]:
    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_text)))
    inputs = sorted(set(re.findall(r"\\input\{([^}]+)\}", tex_text)))
    pkgs = sorted(set(re.findall(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", tex_text)))
    local_stys: list[str] = []
    for pkg_group in pkgs:
        for pkg in pkg_group.split(","):
            sty_name = f"{pkg.strip()}.sty"
            if (PAPER / sty_name).exists() and sty_name not in local_stys:
                local_stys.append(sty_name)
    return figs, inputs, local_stys


def main() -> int:
    if not TEX_SRC.exists():
        raise FileNotFoundError(TEX_SRC)
    tex_text = TEX_SRC.read_text(encoding="utf-8")
    figs, inputs, local_stys = collect_referenced_files(tex_text)

    OUT_TAR.parent.mkdir(parents=True, exist_ok=True)
    files_to_pack: list[tuple[Path, str]] = [(TEX_SRC, "main.tex")]

    for sty_rel in local_stys:
        files_to_pack.append((PAPER / sty_rel, sty_rel))

    for rel in figs:
        p = PAPER / rel
        if not p.exists():
            raise FileNotFoundError(f"Referenced figure missing: {p}")
        files_to_pack.append((p, rel))

    for rel in inputs:
        rel_tex = rel if rel.endswith(".tex") else f"{rel}.tex"
        p = PAPER / rel_tex
        if not p.exists():
            raise FileNotFoundError(f"Referenced \\input file missing: {p}")
        files_to_pack.append((p, rel_tex))

    with tarfile.open(OUT_TAR, "w:gz") as tf:
        for src, arcname in files_to_pack:
            tf.add(src, arcname=arcname)
        # Add minimal arXiv 00README.XXX telling arXiv main.tex is toplevel pdflatex
        readme_bytes = b"main.tex toplevelfile\n"
        import io
        ti = tarfile.TarInfo(name="00README.XXX")
        ti.size = len(readme_bytes)
        tf.addfile(ti, io.BytesIO(readme_bytes))

    print(f"Packed {len(files_to_pack) + 1} files into {OUT_TAR.relative_to(ROOT)} ({OUT_TAR.stat().st_size // 1024} KiB)")

    # Verify standalone compilation in an isolated clean temp directory
    tmp_root = ROOT / "target" / "tmp" / "arxiv_verify"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(OUT_TAR, "r:gz") as tf:
        tf.extractall(tmp_root, filter="data")

    out_dir = tmp_root / "out"
    out_dir.mkdir(exist_ok=True)
    if TECTONIC.exists():
        import os
        env = dict(os.environ)
        env["TECTONIC_CACHE_DIR"] = str(ROOT / ".tectonic-cache")
        cmd = [str(TECTONIC), "--keep-logs", "--outdir", str(out_dir), str(tmp_root / "main.tex")]
        subprocess.run(cmd, cwd=tmp_root, env=env, check=True)
        pdf = out_dir / "main.pdf"
        log_txt = (out_dir / "main.log").read_text(encoding="utf-8", errors="ignore")
        unresolved = re.findall(r"LaTeX Warning: Reference .* undefined|Citation .* undefined", log_txt)
        overfull = re.findall(r"Overfull \\hbox", log_txt)
        if unresolved:
            raise RuntimeError(f"Standalone arXiv build has unresolved refs: {unresolved[:5]}")
        print(
            f"VERIFIED standalone arXiv build: {pdf.stat().st_size // 1024} KiB, "
            f"0 unresolved refs, {len(overfull)} overfull hboxes."
        )
    else:
        print("WARN: tectonic binary not found; skipped standalone compile verification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
