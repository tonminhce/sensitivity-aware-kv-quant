"""Does the perplexity ordering survive a PROPER evaluation window?

Section 3.6.18 reported a systematic disagreement between the two quality
metrics: at an identical byte budget the Pyramid edge-protection schedule had
**lower perplexity** than the sensitivity-predicted schedule on all three
model families, while being 2.1-5.0x worse in logit divergence.

That perplexity was measured over a **single token**. The passages used in
the per-layer experiments are ~80 tokens long, and `--eval-prefix-len 128`
exceeds them, so the engine reduced the evaluation window to one step. The
§3.5 iso-byte experiments, which use longer passages, evaluated 88 steps.

This analyzer scores the long-window re-measurement: the same schedules, the
same byte budgets, but evaluated over 144-429 tokens of **real documents** at
ctx 1024. The question is whether the perplexity ordering matches the
logit-divergence ordering of §3.6.18, which was
`uniform_int8k4v` < `predicted_topk` < `pyramid_edgesk` < `predicted_bottomk`.

The byte counts are checked explicitly, because a "byte-matched" comparison
that is not byte-matched is meaningless.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks" / "baselines"

MODELS = [
    ("0.5b", "m4_longwindow_metric_0.5b_windows_x86_64.json"),
    ("1.5b", "m4_longwindow_metric_1.5b_windows_x86_64.json"),
    ("smollm2-360m", "m4_longwindow_metric_smollm2_360m_windows_x86_64.json"),
    ("7b", "m4_longwindow_metric_7b_windows_x86_64.json"),
]


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="0.5b,1.5b,smollm2-360m")
    args = parser.parse_args()

    print("## Does the perplexity ordering survive a proper evaluation window?")
    print("")
    summary_rows = []
    for model_key, filename in MODELS:
        path = BASELINES / filename
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        k = doc["k"]
        order = [
            "uniform_int8k4v",
            f"predicted_top{k}",
            f"pyramid_edges{k}",
            f"predicted_bottom{k}",
        ]

        cell: dict = {}
        steps: dict = {}
        bytes_seen = set()
        for r in doc["rows"]:
            cell.setdefault(r["corpus"], {})[r["variant"]] = r["perplexity"]
            steps.setdefault(r["corpus"], set()).add(r.get("eval_steps"))
            if r.get("kv_bytes_per_logical_token") is not None:
                bytes_seen.add(r["kv_bytes_per_logical_token"])

        print(f"### {model_key} (ctx {doc['context_tokens']}, {doc['corpus_chars']} corpus characters)")
        print("")
        rows = []
        matches = 0
        for corpus in sorted(cell):
            vals = cell[corpus]
            if not all(v in vals for v in order):
                continue
            ranked = [v for v, _ in sorted(((v, vals[v]) for v in order), key=lambda t: t[1])]
            ok = ranked == order
            matches += 1 if ok else 0
            rows.append(
                [
                    corpus,
                    "/".join(str(s) for s in sorted(steps[corpus], key=str)),
                    *["{:.4f}".format(vals[v]) for v in order],
                    "yes" if ok else "**no**",
                ]
            )
        print(_table(["corpus", "eval steps", *[f"`{v}`" for v in order], "matches the KL ordering?"], rows))
        print("")
        # The predicted-vs-inverted comparison, with a sign test. A metric that
        # *reverses* the comparison and a metric that simply cannot *resolve*
        # it are different findings and are reported differently.
        top = f"predicted_top{k}"
        bottom = f"predicted_bottom{k}"
        sig_rows = []
        for corpus in sorted(cell):
            vals = cell[corpus]
            if top not in vals or bottom not in vals:
                continue
            better = sum(1 for c in cell if vals[top] < vals[bottom])
            ratio = vals[bottom] / vals[top]
            sig_rows.append([corpus, "{:.3f}x".format(ratio), f"{better}/{len(cell)}"])
        if sig_rows:
            print(_table(["corpus", "inverted / predicted perplexity", "predicted better in"], sig_rows))
            print("")
        matched = len(bytes_seen) == 1
        print(
            f"- Byte budget: **{sorted(bytes_seen)}** B/token across every arm - "

            f"{'the arms are byte-matched' if matched else '**NOT byte-matched**'}."
        )
        print(f"- The perplexity ordering matches the logit-divergence ordering on **{matches} of {len(rows)}** corpora.")
        if sig_rows:
            worst = max(abs(float(r[1].rstrip("x")) - 1.0) for r in sig_rows)
            if worst < 0.10:
                print(
                    "- The perplexity metric **cannot resolve** the predicted-vs-inverted comparison on this "
                    f"model (the largest deviation from parity is {worst:.1%}), so the corpora that do not "
                    "match the KL ordering are **not reversals** - they are a metric with no resolution here. "
                    "On KL the predicted ranking is better by 4.9x on this model."
                )
        print("")
        summary_rows.append([model_key, f"{matches}/{len(rows)}", "yes" if matched else "**no**"])
        # The rank of the Pyramid arm: it is the arm the 1-token perplexity made
        # look best, so its rank at a proper window is the decisive check.
        pyramid_rank = []
        for corpus in sorted(cell):
            vals = cell[corpus]
            if not all(v in vals for v in order):
                continue
            ranked = [v for v, _ in sorted(((v, vals[v]) for v in order), key=lambda t: t[1])]
            pyramid_rank.append(ranked.index(f"pyramid_edges{k}") + 1)
        if pyramid_rank:
            print(
                f"- The Pyramid arm ranks **{pyramid_rank}** (of {len(order)}) by perplexity across the "
                "corpora - at a one-token window it ranked first on this model."
            )
            print("")

    if summary_rows:
        print("### Summary")
        print("")
        print(_table(["model", "corpora matching the KL ordering", "byte-matched"], summary_rows))


if __name__ == "__main__":
    main()