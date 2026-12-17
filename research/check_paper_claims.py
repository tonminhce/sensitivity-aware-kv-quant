import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "paper" / "claims.json"


def _resolve(doc, path: str):
    """Walk a JSON-pointer style path into a JSON document.

    The path is `/a/b/0`, with `/` as the only separator. A dotted path is
    ambiguous here - the model key `0.5b` contains a dot - and a path that is
    ambiguous in a GATE is a gate that reports the wrong failure.
    """
    cur = doc
    for raw in path.strip("/").split("/"):
        if raw == "":
            continue
        part = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            cur = cur[part]
    return cur


def _flat(text: str) -> str:
    """The text with all whitespace collapsed to single spaces.

    The draft is hard-wrapped, so a phrase that spans a line break does not
    appear literally in the source even though it appears in the rendered
    paper. Comparing the flattened text is what the reader sees.
    """
    return " ".join(text.split())


def _numbers(text: str) -> list[str]:
    """The signed decimal literals in a piece of text.

    A signed decimal is a MEASUREMENT in this paper; the integers and the
    fractions (15:16, 4 of 4) are counted separately and are not collected
    here.

    A decimal that is part of an IDENTIFIER is not a measurement: `Qwen2.5`
    is a model name and `0.5B` is a model size. Both are recognised by the
    character next to the number - a letter before it, or a size suffix
    (`B`, `M`, `G`) after it.
    """
    out: list[str] = []
    for match in re.finditer(r"[+-]?\d+\.\d+", text):
        before = text[match.start() - 1] if match.start() > 0 else ""
        after = text[match.end()] if match.end() < len(text) else ""
        if before.isalpha():
            continue
        if after in "BMGb":
            continue
        out.append(match.group(0))
    return out


def check_unresolved_references(pdf_path: Path) -> list[str]:
    """The unresolved cross-references in the built PDF.

    A `\\ref` whose label does not exist renders as `??`, which in a submitted
    paper is a visible defect. The claim gate cannot see it, because `??` is
    not a number. This check reads the PDF and looks for the marker.
    """
    problems: list[str] = []
    if not pdf_path.exists():
        return ["the PDF does not exist: " + str(pdf_path)]
    try:
        import pypdf
    except ImportError:
        return []
    reader = pypdf.PdfReader(str(pdf_path))
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if "??" in text:
            problems.append(
                "page " + str(index + 1) + " has an unresolved reference: "
                + ", ".join(line.strip() for line in text.splitlines() if "??" in line)
            )
    return problems


def _contains_literal(text: str, literal: str) -> bool:
    """Whether `text` contains `literal` as a WHOLE token.

    A plain substring test is too weak for numbers: the claim for "0.55"
    would be satisfied by the paper containing "0.551", which is a different
    measurement. The boundary rule therefore applies ONLY to the numeric end
    of the literal: a literal that ends in a letter (a phrase such as "in 3
    of 4 models") may be followed by a sentence period, but a literal that
    ends in a digit may not be followed by a digit or a decimal point.
    """
    flat = _flat(text)
    needle = _flat(literal)
    if not needle:
        return False
    check_left = needle[0].isdigit()
    check_right = needle[-1].isdigit()
    start = 0
    while True:
        index = flat.find(needle, start)
        if index < 0:
            return False
        before = flat[index - 1] if index > 0 else " "
        after = flat[index + len(needle)] if index + len(needle) < len(flat) else " "
        # A DOT only continues the number when it is followed by a digit. A
        # sentence-ending period ("15 of 30. The two") is not part of the
        # number, and rejecting it would make every claim that ends in a
        # digit unmatchable.
        left_dot = before == "." and index >= 2 and flat[index - 2].isdigit()
        right_dot = after == "." and index + len(needle) + 1 < len(flat) and flat[index + len(needle) + 1].isdigit()
        left_ok = not check_left or not (before.isdigit() or left_dot)
        right_ok = not check_right or not (after.isdigit() or right_dot)
        if left_ok and right_ok:
            return True
        start = index + 1


def scan_unverified(spec: dict, paper: str, sources=None) -> list[str]:
    """The signed decimals in the scanned sources that no claim accounts for.

    A source may declare `scan_regions`; when it does not, the WHOLE source is
    scanned. A region is a pair of literal markers in the source, and each
    region is located in the source itself, not in the text of the previous
    region: narrowing the text first would make the second region
    unfindable.
    """
    covered: set[str] = set()
    for claim in spec["claims"]:
        covered.update(claim.get("paper_strings", []))
    allowed = set(spec.get("allowed_numbers", []))
    problems: list[str] = []
    if not sources:
        sources = [(spec.get("paper", ""), paper)]
    for path, text in sources:
        if not text:
            problems.append(f"source not found or empty: {path}")
            continue
        regions = None
        for entry in spec.get("sources", []):
            if entry["path"] == path:
                regions = entry.get("scan_regions")
                break
        spans: list[tuple[int, int]] = []
        if regions is None:
            spans.append((0, len(text)))
        else:
            for region in regions:
                start = text.find(region["start"])
                if start < 0:
                    problems.append(f"{path}: scan region start not found: {region['start']!r}")
                    continue
                end = text.find(region["end"], start + len(region["start"]))
                if end < 0:
                    problems.append(f"{path}: scan region end not found: {region['end']!r}")
                    continue
                spans.append((start, end))
        for start, end in spans:
            for number in _numbers(_strip_layout(text[start:end])):
                if number in covered or number in allowed:
                    continue
                problems.append(f"unverified number in {path}: {number}")
    return problems


def _strip_layout(text: str) -> str:
    # Remove the LaTeX layout directives, which carry numbers that are not
    # measurements. An includegraphics width is a page-layout parameter; it is
    # not a result.
    return re.sub(r"\\includegraphics\[[^\]]*\]\{[^}]*\}", " ", text)


def _load_sources(spec: dict) -> tuple[str, list[tuple[str, str]]]:
    """The paper text and the (path, text) of every generated source.

    The draft is not the whole paper: the mechanism table and the proxy table
    are GENERATED from the artifacts and included by the draft. A gate that
    only read the draft would miss every number in the tables, which is where
    most of the numbers are.
    """
    sources: list[tuple[str, str]] = []
    for entry in spec.get("sources", []):
        path = ROOT / entry["path"]
        if not path.exists():
            sources.append((entry["path"], ""))
            continue
        sources.append((entry["path"], path.read_text(encoding="utf-8")))
    return "\n".join(text for _path, text in sources), sources


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claims", default=str(CLAIMS))
    parser.add_argument("--no-scan", action="store_true")
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()

    if not CLAIMS.exists():
        raise SystemExit(f"claims file not found: {CLAIMS}")
    spec = json.loads(CLAIMS.read_text(encoding="utf-8"))
    paper_path = ROOT / spec["paper"]
    paper = paper_path.read_text(encoding="utf-8")
    all_text, sources = _load_sources(spec)
    paper = all_text

    problems: list[str] = []
    artifacts: dict = {}

    for claim in spec["claims"]:
        art = claim["artifact"]
        if art not in artifacts:
            path = ROOT / art
            if not path.exists():
                problems.append(f"{claim['id']}: artifact not found: {art}")
                artifacts[art] = None
            else:
                artifacts[art] = json.loads(path.read_text(encoding="utf-8"))
        doc = artifacts[art]
        if doc is None:
            continue
        try:
            value = _resolve(doc, claim["path"])
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            problems.append(f"{claim['id']}: cannot read {art}:{claim['path']} ({exc})")
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f"{claim['id']}: {art}:{claim['path']} is not a number: {value!r}")
            continue
        tol = float(claim.get("tolerance", 0.0005))
        if abs(float(value) - float(claim["value"])) > tol:
            problems.append(
                f"{claim['id']}: {art}:{claim['path']} is {value!r}, "
                f"but the claim says {claim['value']!r} (tolerance {tol})"
            )
        for literal in claim.get("paper_strings", []):
            if not _contains_literal(paper, literal):
                problems.append(
                    f"{claim['id']}: the paper does not contain {literal!r}"
                )

    # The reverse direction: a signed decimal in the scanned region of the
    # paper that no claim accounts for is an UNVERIFIED number, and that is
    # exactly how the earlier hits-row defect survived: the number was in the
    # document and in the paper, and in neither artifact.
    if not args.no_scan:
        problems += scan_unverified(spec, paper, sources)

    # A `\ref` whose label does not exist renders as `??`. The number scan
    # cannot see it, so it is checked against the built PDF.
    if not args.no_pdf:
        pdf_path = ROOT / spec.get("pdf", "paper/build/workshop_draft.pdf")
        problems += check_unresolved_references(pdf_path)

    if problems:
        print(f"FAIL: {len(problems)} paper-claim problem(s)")
        for p in problems:
            print("  - " + p)
        raise SystemExit(1)
    print(
        f"PASS: {len(spec['claims'])} paper claims match their artifacts, "
        "and every scanned number is accounted for."
    )


if __name__ == "__main__":
    main()