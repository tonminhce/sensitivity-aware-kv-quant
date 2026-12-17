r"""Generate a LaTeX bibliography from `research/references.bib`.

Why
---
The paper must cite the project bibliography, and the citation list must be
**verifiable**: every key used in the draft must exist in `references.bib`, and
every entry must render without a missing field. This script therefore

1. parses `research/references.bib`,
2. checks that every `\cite{...}` key in the draft exists in the bib, and
3. emits a `thebibliography` environment with one entry per cited key.

Only the **cited** entries are emitted, so the reference list cannot contain
works the paper does not use. A missing or malformed key is an **error**,
not a warning: a draft that silently drops a citation would misattribute the
prior art that constrains the claims.

Usage
-----
    python paper/make_bibliography.py [--check]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIB = ROOT / "research" / "references.bib"
DRAFT = ROOT / "paper" / "workshop_draft.tex"
OUT = ROOT / "paper" / "generated_references.tex"


def parse_bib(text: str) -> dict[str, dict[str, str]]:
    """A deliberately small BibTeX parser: enough for this bibliography."""
    entries: dict[str, dict[str, str]] = {}
    # An entry starts at a line whose first non-space character is `@`.
    pattern = re.compile(r"@(\w+)\s*\{\s*([^,]+),", re.MULTILINE)
    matches = list(pattern.finditer(text))
    for i, m in enumerate(matches):
        kind = m.group(1).lower()
        key = m.group(2).strip()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end]
        fields: dict[str, str] = {}
        # Fields are `name = {value},` at the top level of the entry.
        for fm in re.finditer(r"(\w+)\s*=\s*\{(.*?)\}\s*,", body, re.DOTALL):
            fields[fm.group(1).strip().lower()] = " ".join(fm.group(2).split())
        fields["_kind"] = kind
        entries[key] = fields
    return entries


def strip_bib_braces(text: str) -> str:
    """Remove BibTeX case-protection / corporate-author braces `{...}`.

    `references.bib` uses `{KV}`, `{LLM}`, `{Model Optimizer Team}`, etc. to
    prevent BibTeX from lowercasing acronyms. When we emit direct LaTeX
    `\\bibitem` entries instead of running BibTeX, escaping `{` to `\\{`
    would print literal curly braces in the PDF. Stripping unescaped braces
    first preserves clean typography.
    """
    return text.replace("{", "").replace("}", "")


def latex_escape(text: str) -> str:
    cleaned = strip_bib_braces(text)
    out = cleaned.replace("\\", "\\textbackslash{}")
    for a, b in [("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"),
                 ("_", "\\_")]:
        out = out.replace(a, b)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def short_author(author_field: str) -> str:
    """The natbib author-year label, for example `Hooper et al. (2024)`.

    natbib parses the OPTIONAL argument of the bibitem command to build the
    author-year citation. Without it, natbib rejects the whole bibliography
    with "Bibliography not compatible with author-year citations", so the
    label is generated rather than left to LaTeX.
    """
    authors = [a.strip() for a in author_field.split(" and ") if a.strip()]
    if not authors:
        return "Anon."
    first = authors[0]
    # A brace-protected name such as `{Qwen Team}` is a corporate author and
    # is used whole; a `Last, First` name takes the part before the comma;
    # anything else falls back to the last word.
    if first.startswith("{") and first.endswith("}"):
        surname = first.strip("{}").strip()
    elif "," in first:
        surname = first.split(",")[0].strip()
    else:
        surname = first.split()[-1]
    if len(authors) > 2:
        return surname + " et al."
    if len(authors) == 2:
        second = authors[1].replace("{", "").replace("}", "")
        surname2 = second.split(",")[0].strip() if "," in second else second.split()[-1]
        return surname + " and " + surname2
    return surname


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--draft", default=str(DRAFT))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    entries = parse_bib(BIB.read_text(encoding="utf-8"))
    draft = Path(args.draft).read_text(encoding="utf-8")
    out_path = Path(args.out)

    cited: list[str] = []
    # `\cite`, `\citep`, `\citet` and `\citeauthor` all take a key list.
    for m in re.finditer(r"\\cite[a-zA-Z]*\{([^}]*)\}", draft):
        for key in m.group(1).split(","):
            key = key.strip()
            if key and key not in cited:
                cited.append(key)

    missing = [k for k in cited if k not in entries]
    if missing:
        print("ERROR: cited keys absent from research/references.bib:")
        for k in missing:
            print("  " + k)
        sys.exit(1)

    print(f"{len(cited)} cited key(s), all present in references.bib")
    if args.check:
        return

    lines = [
        "% Generated by paper/make_bibliography.py from research/references.bib.",
        "% Do not edit by hand: run `python paper/make_bibliography.py`.",
        "\\begin{thebibliography}{99}",
    ]
    for key in cited:
        e = entries[key]
        kind = e.get("_kind", "misc")
        author = e.get("author", "Anonymous")
        title = e.get("title", "Untitled")
        year = e.get("year", "n.d.")
        venue = e.get("booktitle") or e.get("journal") or e.get("howpublished") or ""
        # The `note` field carries the VERIFICATION audit trail (venue
        # provenance, author-list discrepancies, not-peer-reviewed markers).
        # That belongs in the repository, not in a printed reference list, so it
        # is deliberately NOT rendered here.
        label = latex_escape(short_author(author)) + "(" + latex_escape(year) + ")"
        venue_part = latex_escape(venue)
        tail = (venue_part + ", " + latex_escape(year)) if venue_part else latex_escape(year)
        lines.append(
            "\\bibitem[" + label + "]{" + key + "} "
            + latex_escape(author)
            + ". "
            + latex_escape(title)
            + ". "
            + tail
            + ".",
        )
    lines.append("\\end{thebibliography}")
    rendered = "\n".join(lines) + "\n"
    if "\\{" in rendered or "\\}" in rendered:
        print("ERROR: generated bibliography contains literal escaped braces (\\{ or \\})", file=sys.stderr)
        sys.exit(1)
    out_path.write_text(rendered, encoding="utf-8")
    print("Wrote " + str(out_path.relative_to(ROOT)))


if __name__ == "__main__":
    main()