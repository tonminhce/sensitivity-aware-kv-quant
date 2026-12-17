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
            if _flat(literal) not in _flat(paper):
                problems.append(
                    f"{claim['id']}: the paper does not contain {literal!r}"
                )

    # The reverse direction: a signed decimal in the scanned region of the
    # paper that no claim accounts for is an UNVERIFIED number, and that is
    # exactly how the earlier hits-row defect survived: the number was in the
    # document and in the paper, and in neither artifact.
    if not args.no_scan:
        problems += scan_unverified(spec, paper, sources)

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