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


def format_authors(author_field: str) -> tuple[str, str]:
    """Return (formatted_author_string, sort_key_surname) in clean archival style.

    First author is rendered `Surname, Given` for instant alphabetical scanning
    on hanging-indented lines; subsequent authors are rendered `Given Surname`,
    joined with commas and `, and ` before the final author (eliminating raw
    BibTeX `and` tokens and trailing double periods).
    """
    raw_authors = [a.strip() for a in author_field.split(" and ") if a.strip()]
    if not raw_authors:
        return ("Anonymous", "anonymous")

    formatted: list[str] = []
    sort_surname = ""
    for idx, raw in enumerate(raw_authors):
        is_corp = raw.startswith("{") and raw.endswith("}")
        clean = strip_bib_braces(raw).strip()
        if is_corp:
            name = clean
            if idx == 0:
                sort_surname = clean.lower()
        elif "," in clean:
            last, given = [part.strip() for part in clean.split(",", 1)]
            if idx == 0:
                name = f"{last}, {given}" if given else last
                sort_surname = last.lower()
            else:
                name = f"{given} {last}".strip()
        else:
            parts = clean.split()
            if idx == 0 and len(parts) > 1:
                name = f"{parts[-1]}, {' '.join(parts[:-1])}"
                sort_surname = parts[-1].lower()
            else:
                name = clean
                if idx == 0:
                    sort_surname = clean.lower()
        formatted.append(latex_escape(name))

    if len(formatted) == 1:
        joined = formatted[0]
    elif len(formatted) == 2:
        joined = f"{formatted[0]} and {formatted[1]}"
    else:
        joined = ", ".join(formatted[:-1]) + f", and {formatted[-1]}"
    return joined.rstrip("."), sort_surname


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

    # Sort cited entries alphabetically by (surname, year, title) for author-year natbib
    def _sort_key(k: str) -> tuple[str, str, str]:
        e = entries[k]
        _, surname = format_authors(e.get("author", "Anonymous"))
        return (
            surname,
            strip_bib_braces(e.get("year", "")),
            strip_bib_braces(e.get("title", "")).lower(),
        )

    cited_sorted = sorted(cited, key=_sort_key)

    lines = [
        "% Generated by paper/make_bibliography.py from research/references.bib.",
        "% Do not edit by hand: run `python paper/make_bibliography.py`.",
        "\\begin{thebibliography}{99}",
        "\\small",
        "\\setlength{\\itemsep}{3pt plus 1pt minus 1pt}",
        "\\setlength{\\parskip}{0pt}",
    ]
    for key in cited_sorted:
        e = entries[key]
        author_raw = e.get("author", "Anonymous")
        author_fmt, _ = format_authors(author_raw)
        title_esc = latex_escape(e.get("title", "Untitled")).rstrip()
        title_sep = "" if title_esc.endswith(("?", "!", ".")) else "."
        year_esc = latex_escape(e.get("year", "n.d."))
        venue = e.get("booktitle") or e.get("journal") or e.get("howpublished") or ""
        label = latex_escape(short_author(author_raw)) + "(" + year_esc + ")"
        venue_part = latex_escape(venue).rstrip(".")
        tail = (f"\\emph{{{venue_part}}}, {year_esc}" if venue_part else year_esc)
        lines.append(
            f"\\bibitem[{label}]{{{key}}} {author_fmt}. {title_esc}{title_sep} {tail}.",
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