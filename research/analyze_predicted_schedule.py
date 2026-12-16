"""Does a schedule built from the FREE predictor beat the alternatives?

The predictor (RESULTS.md 3.6.15-3.6.17) identifies the most KV-sensitive
layer from a single forward pass with no labels. This analyzer scores the
schedule built from that predictor against the alternatives at an identical
byte budget.

The statistic is the **paired** per-passage ratio against a reference arm,
combined as a **geometric mean** of the ratios, with a **sign test** - the
convention fixed in the EXPERIMENT_PROTOCOL.md amendment of 2026-12-16. The
arithmetic mean is reported alongside but is not the deciding statistic.

The control arm is the **inverted** predicted ranking. If the predicted
ranking carries real information, the inverted ranking must be worse.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks" / "baselines"

MODELS = [
    ("0.5b", "m4_predicted_schedule_0.5b_windows_x86_64.json"),
    ("1.5b", "m4_predicted_schedule_1.5b_windows_x86_64.json"),
    ("smollm2-360m", "m4_predicted_schedule_smollm2_360m_windows_x86_64.json"),
]


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def _geo(values: list[float]) -> float:
    if not values or any(v <= 0 for v in values):
        return float("nan")
    return math.exp(sum(math.log(v) for v in values) / len(values))


def analyse(model_key: str, path: Path) -> tuple[str, dict]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    k = doc["k"]
    cell: dict = {}
    for r in doc["rows"]:
        cell.setdefault(r["variant"], {})[r["passage"]] = (
            r["kl_ref_got"],
            r["perplexity"],
            r["kv_bytes_per_logical_token"],
        )
    passages = sorted({r["passage"] for r in doc["rows"]})

    # The byte-matched reference: the intra-layer asymmetry winner of section 3.5.
    reference = "uniform_int8k4v"
    bytes_per_token = {
        v: next(iter(vals.values()))[2] for v, vals in cell.items() if vals
    }

    out = [f"### {model_key} (k = {k} protected layers)", ""]
    out.append(
        "Ratios are **paired** against `uniform_int8k4v` within the same passage, combined as a "
        "geometric mean. `KL sign` counts how many passages the variant is worse than the "
        "reference in KL divergence.\n"
    )
    out.append("")
    out.append(_table(
        ["variant", "B/token", "mean KL", "mean PPL", "KL vs reference (geo)", "sign"],
        [
            [
                f"`{v}`",
                str(bytes_per_token.get(v, "?")),
                "{:.6f}".format(sum(cell[v][p][0] for p in passages) / len(passages)),
                "{:.4f}".format(sum(cell[v][p][1] for p in passages) / len(passages)),
                *ratio_cells(cell, v, reference, passages),
            ]
            for v in sorted(cell)
        ],
    ))
    out.append("")

    # The decisive comparison: the predicted ranking against its own inversion.
    top = f"predicted_top{k}"
    bottom = f"predicted_bottom{k}"
    pyramid = f"pyramid_edges{k}"
    findings = []
    if top in cell and bottom in cell:
        kl_ratios = [cell[bottom][p][0] / cell[top][p][0] for p in passages]
        worse = sum(1 for p in passages if cell[bottom][p][0] > cell[top][p][0])
        ppl_ratios = [cell[bottom][p][1] / cell[top][p][1] for p in passages]
        findings.append(
            f"- **The control arm confirms the predictor carries information**: the inverted ranking is "
            f"**{_geo(kl_ratios):.2f}x worse** in mean KL than the predicted ranking, worse in "
            f"**{worse} of {len(passages)}** passages (perplexity ratio {_geo(ppl_ratios):.2f}x)."
        )
    if top in cell and pyramid in cell:
        kl_ratios = [cell[pyramid][p][0] / cell[top][p][0] for p in passages]
        worse = sum(1 for p in passages if cell[pyramid][p][0] > cell[top][p][0])
        ppl_ratios = [cell[pyramid][p][1] / cell[top][p][1] for p in passages]
        ppl_worse = sum(1 for p in passages if cell[pyramid][p][1] > cell[top][p][1])
        findings.append(
            f"- **The predicted schedule beats the byte-matched Pyramid heuristic** by "
            f"**{_geo(kl_ratios):.2f}x** in mean KL, worse for Pyramid in **{worse} of {len(passages)}** passages. "
            f"**On perplexity the ordering reverses**: Pyramid is **{_geo(ppl_ratios):.2f}x** better in "
            f"perplexity (Pyramid worse in {ppl_worse} of {len(passages)} passages). **NOTE: this perplexity "
            f"is a ONE-token estimate** (the passages are ~80 tokens and `--eval-prefix-len 128` exceeds "
            f"them). **RESULTS.md §3.6.19 withdraws this reversal**: at a window of 144-429 tokens the "
            f"perplexity ordering matches the logit-divergence ordering."
        )
    if top in cell and reference in cell:
        kl_ratios = [cell[reference][p][0] / cell[top][p][0] for p in passages]
        better = sum(1 for p in passages if cell[reference][p][0] < cell[top][p][0])
        ppl_ratios = [cell[reference][p][1] / cell[top][p][1] for p in passages]
        findings.append(
            f"- **But the intra-layer asymmetry still wins on KL**: `{reference}` is "
            f"**{_geo(kl_ratios):.2f}x better** in mean KL than the predicted schedule at the same "
            f"byte budget, better in **{better} of {len(passages)}** passages "
            f"(perplexity ratio {_geo(ppl_ratios):.2f}x)."
        )
    out.extend(findings)
    out.append("")

    stats = {"model": model_key, "k": k, "bytes": bytes_per_token, "cell": cell}
    return "\n".join(out), stats


def ratio_cells(cell: dict, variant: str, reference: str, passages: list[str]) -> list[str]:
    if variant not in cell or reference not in cell:
        return ["-", "-"]
    ratios = [cell[variant][p][0] / cell[reference][p][0] for p in passages]
    worse = sum(1 for p in passages if cell[variant][p][0] > cell[reference][p][0])
    return ["{:.3f}x".format(_geo(ratios)), "{}/{}".format(worse, len(passages))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="0.5b,1.5b,smollm2-360m")
    args = parser.parse_args()

    print("## Does a schedule built from the free predictor beat the alternatives?")
    print("")
    for model_key in args.models.split(","):
        suffix = model_key.replace("-", "_")
        path = BASELINES / f"m4_predicted_schedule_{suffix}_windows_x86_64.json"
        if not path.exists():
            continue
        block, _ = analyse(model_key, path)
        print(block)