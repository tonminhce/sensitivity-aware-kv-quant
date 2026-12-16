import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"

DOCS = [
    "RESULTS.md",
    "HYPOTHESES.md",
    "LIMITATIONS.md",
    "RESEARCH_QUESTIONS.md",
    "NOVELTY_ANALYSIS.md",
    "LITERATURE_REVIEW.md",
    "EXPERIMENT_PROTOCOL.md",
    "AI_USAGE_DISCLOSURE.md",
    "BASELINES.md",
    "WORKSHOP_PLAN.md",
]


def slug(text: str) -> str:
    """The GitHub anchor algorithm.

    Lowercase, drop everything that is not a word character, a space or a
    hyphen, then turn EVERY space into a hyphen - so two spaces become two
    hyphens. Collapsing the whitespace instead would produce a different
    anchor and report a false break.
    """
    s = text.strip().lower().replace("`", "")
    s = "".join(ch for ch in s if ch.isalnum() or ch in " _-")
    return s.replace(" ", "-")


def anchors_of(text: str) -> set[str]:
    out: set[str] = set()
    counts: dict[str, int] = {}
    for m in re.finditer(r"^(#{1,6})\s+(.*)$", text, re.M):
        key = slug(m.group(2))
        n = counts.get(key, 0)
        counts[key] = n + 1
        if n:
            key = key + "-" + str(n)
        out.add(key)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default="")
    args = parser.parse_args()

    names = [d.strip() for d in args.docs.split(",") if d.strip()] or DOCS
    broken = 0
    for name in names:
        path = RESEARCH / name
        if not path.exists():
            print(f"  {name}: not present, skipped")
            continue
        text = path.read_text(encoding="utf-8")
        known = anchors_of(text)
        bad = sorted({m.group(1) for m in re.finditer(r"\]\(#([^)]+)\)", text) if m.group(1) not in known})
        if bad:
            broken += len(bad)
            print(f"FAIL: {name} has {len(bad)} broken anchor(s):")
            for a in bad:
                print("  " + a)
        else:
            print(f"PASS: {name} has no broken in-document anchors.")

    if broken:
        raise SystemExit(1)


if __name__ == "__main__":
    main()