"""Statistical analysis for the Milestone 4 Exp 1 throughput sweep.

Answers the question the descriptive tables cannot: **is the difference between
two KV precisions larger than the measurement noise of the procedure itself?**

Method
------
For every context length, the F32 row is the reference. For each other variant
we bootstrap (10,000 resamples, fixed seed for determinism) the *difference of
medians* between the variant and F32, resampling within each group with
replacement. The reported interval is the 2.5th / 97.5th percentile of the
bootstrap distribution, i.e. a 95% percentile interval.

The bootstrap is used instead of a t-test because the sample size is small
(n = 5 by protocol) and the per-repetition samples are not assumed normal; a
rank-based summary is more honest at this size.

Interpretation rule used in research/RESULTS.md
-----------------------------------------------
* The interval **excludes 0** -> the difference is resolvable at this n.
* The interval **includes 0** -> the difference is *not* resolvable; the
  procedure's own noise dominates the effect.

The bootstrap needs the raw per-repetition samples, which the bench binary now
emits in "pp_tok_s_samples" / "tg_tok_s_samples". Older artifacts do not have
them; in that case the function returns a table saying so rather than
inventing numbers.

Caveats (stated so the numbers are not over-read)
-----------------------------------------------
* **n = 5 per variant.** A bootstrap of a *median* at n = 5 has coarse
  resolution: the resampled median can only take a limited set of values, so
  the interval is wide and lumpy. It is a descriptive device, not a
  hypothesis test with calibrated error rates.
* **The comparison is unpaired.** All repetitions of one variant run
  consecutively, then the next variant starts. A slow drift in host state
  (thermal, frequency, background load) therefore biases the comparison in
  proportion to the *order* of the variants, not only in proportion to their
  true difference. The host-load control recorded per window is the only
  mitigation available at this design; a fully paired, interleaved design
  would be stronger and is listed as future work.
* **The reference is one particular run of F32**, not a population of F32
  runs. A difference is therefore relative to "the F32 measurements that
  happened to be recorded", not to a stable F32 baseline.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261215


def _median(values: list[float]) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    n = len(ordered)
    if n % 2:
        return ordered[n // 2]
    return 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def bootstrap_median_difference(
    variant: list[float], reference: list[float], resamples: int = BOOTSTRAP_RESAMPLES
) -> tuple[float, float, float]:
    """Returns (point_estimate, ci_low, ci_high) for median(variant) - median(reference)."""
    if not variant or not reference:
        return (float("nan"), float("nan"), float("nan"))
    point = _median(variant) - _median(reference)
    rng = random.Random(BOOTSTRAP_SEED)
    diffs: list[float] = []
    for _ in range(resamples):
        a = [variant[rng.randrange(len(variant))] for _ in variant]
        b = [reference[rng.randrange(len(reference))] for _ in reference]
        diffs.append(_median(a) - _median(b))
    diffs.sort()
    return (point, _percentile(diffs, 0.025), _percentile(diffs, 0.975))


def _fmt(value: float, digits: int = 2) -> str:
    if value != value:  # NaN
        return "n/a"
    return f"{value:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def exp1_significance_table(doc: dict, metric: str = "tg") -> str:
    """Bootstrap comparison of every KV precision against the F32 reference."""
    rows = doc.get("exp1_simd_kv_throughput", [])
    if not rows:
        return "_no Exp 1 rows_"
    sample_key = "tg_tok_s_samples" if metric == "tg" else "pp_tok_s_samples"
    unit = "decode tok/s" if metric == "tg" else "prefill tok/s"

    contexts = sorted({r.get("n_prompt") for r in rows})
    out: list[str] = []
    for ctx in contexts:
        ctx_rows = [r for r in rows if r.get("n_prompt") == ctx]
        ref = next((r for r in ctx_rows if r.get("label") == "f32"), None)
        out.append(f"#### ctx {ctx:,} - {unit}")
        out.append("")
        if ref is None or not ref.get(sample_key):
            out.append(
                "_The recorded artifact does not contain the raw per-repetition "
                "samples (" + sample_key + "), so no interval can be computed. "
                "Re-run Exp 1 with the current bench binary to populate them._"
            )
            out.append("")
            continue
        ref_samples = [float(x) for x in ref[sample_key]]
        table_rows: list[list[str]] = []
        for r in ctx_rows:
            label = r.get("label", "?")
            samples = [float(x) for x in (r.get(sample_key) or [])]
            if not samples:
                continue
            med = _median(samples)
            if label == "f32":
                table_rows.append(
                    [
                        "'" + str(label) + "'",
                        _fmt(med),
                        _fmt(min(samples)),
                        _fmt(max(samples)),
                        "reference",
                        "-",
                        "-",
                    ]
                )
                continue
            point, lo, hi = bootstrap_median_difference(samples, ref_samples)
            excludes_zero = (lo > 0.0) or (hi < 0.0)
            table_rows.append(
                [
                    "'" + str(label) + "'",
                    _fmt(med),
                    _fmt(min(samples)),
                    _fmt(max(samples)),
                    _fmt(point),
                    _fmt(lo),
                    _fmt(hi),
                    "**yes**" if excludes_zero else "no",
                ]
            )
        out.append(
            _table(
                [
                    "Variant",
                    "median",
                    "min",
                    "max",
                    "median diff vs f32",
                    "95% CI low",
                    "95% CI high",
                    "CI excludes 0",
                ],
                table_rows,
            )
        )
        out.append("")
    return "\n".join(out)


def host_load_table(doc: dict) -> str:
    """Host-load control recorded during the run."""
    summary = doc.get("host_load_summary") or {"samples": 0}
    rows = doc.get("exp1_simd_kv_throughput", [])
    per_row = [
        [
            "'" + str(r.get("label", "?")) + "'",
            f"{r.get('n_prompt', 0):,}",
            _fmt(r.get("host_busy_fraction"), 3),
            _fmt(r.get("host_load_window_s"), 1),
        ]
        for r in rows
        if r.get("host_busy_fraction") is not None
    ]
    out = [
        f"- windows measured: **{summary.get('samples', 0)}**",
        f"- median system-wide CPU busy fraction: **{summary.get('median_busy_fraction', 'n/a')}**",
        f"- range: {summary.get('min_busy_fraction', 'n/a')} - {summary.get('max_busy_fraction', 'n/a')}",
    ]
    if per_row:
        out.append("")
        out.append(
            _table(
                ["Variant", "ctx", "host busy fraction", "window (s)"],
                per_row,
            )
        )
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json",
        default=str(
            Path(__file__).resolve().parents[1]
            / "benchmarks"
            / "baselines"
            / "m4_adaptive_memory_windows_x86_64.json"
        ),
    )
    parser.add_argument("--metric", default="tg", choices=["tg", "pp"])
    args = parser.parse_args()
    doc = json.loads(Path(args.json).read_text(encoding="utf-8"))
    title = "decode" if args.metric == "tg" else "prefill"
    print("## Exp 1 bootstrap significance (" + title + ")")
    print()
    print(exp1_significance_table(doc, args.metric))
    print("## Host-load control")
    print()
    print(host_load_table(doc))
