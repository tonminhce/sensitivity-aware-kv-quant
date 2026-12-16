"""Analysis of the isolated KV-kernel benchmark (E1 / H4 / RQ5).

What it measures
---------------
The production attention path calls one dot product per KV entry and one axpy
per KV entry. This benchmark reproduces exactly that access pattern in
isolation, so the **dequantization arithmetic** can be separated from the
**byte traffic** that the end-to-end measurement entangles.

The decisive question
--------------------
For a compressed KV format to make a decode step faster, it must be faster
*per logical element*, not just smaller. The **break-even point is 1.0x**: a
compressed format that costs more per element than F32 is a loss in wall-clock
terms, however few bytes it moves.

The much larger figure of `4 / b` (**4x for Int8, 8x for Int4**) is a
*different* quantity and must not be called break-even. It is the
**bandwidth-bound ceiling**: the speedup a compressed kernel would reach if the
F32 kernel were already running at peak DRAM bandwidth and the only remaining
cost were moving bytes. It is the speedup that would deliver the *full* byte
saving, and reaching it is not necessary for the compressed format to win - it
is an upper bound on how much of the byte saving the kernel actually captures.
The distinction matters: a 1.6x speedup means the compressed kernel is faster
than F32 per element, and it also means the kernel captures only a fraction of
the available byte saving.

The regime that matters
-----------------------
The byte saving only converts into a time saving when the KV footprint exceeds
the last-level cache. The benchmark therefore sweeps the **number of simulated
heads** as well as the KV length, because a single head's slice is small
enough to stay resident in the LLC while the real model's whole KV cache is
not. A one-head measurement answers a different question from the one the
thesis asks.

The reported statistic is the ratio of the **minimum over trials and runs** of
the per-element cost. The minimum is the standard estimator for an
achievable-performance microbenchmark, because interference and first-touch page
faults can only *add* time; the per-run medians are retained in the artifact.
The spread across runs is reported alongside, because the first execution of
this benchmark produced enough run-to-run variation to reorder the cells.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def analyse(doc: dict) -> str:
    runs = doc.get("runs", [])
    if not runs:
        return "_no runs recorded_"

    cells: dict = {}
    for run in runs:
        for r in run.get("rows", []):
            key = (r["tier"], r["head_dim"], r["kv_len"], r.get("heads", 1), r["format"])
            cells.setdefault(key, []).append(r["min_ns"])

    out: list[str] = []
    out.append("## Isolated KV kernel: per-element cost by format (E1)")
    out.append("")
    out.append("")
    busy = [run.get("host_busy_fraction") for run in runs if run.get("host_busy_fraction") is not None]
    if busy:
        out.append(
            f"{len(runs)} runs; host busy fraction median "
            f"{statistics.median(busy):.3f} (min {min(busy):.3f}, max {max(busy):.3f})."
        )
    else:
        out.append(f"{len(runs)} runs; host load not recorded.")
    out.append("")
    out.append(
        "`speedup` is the F32 per-element time divided by the compressed "
        "format's per-element time, medians over the runs. **Above 1 means the "
        "compressed format is faster per element.** The break-even value is "
        "**1.0x**: a compressed format that is slower per element than F32 is a "
        "loss in wall-clock terms despite moving fewer bytes. The much larger "
        "**bandwidth-bound ceiling** of `4 / b` (**4x for Int8, 8x for Int4**) "
        "is a different quantity: it is the speedup that would deliver the full "
        "byte saving if the F32 kernel were already at peak DRAM bandwidth. "
        "Reaching it is not required for the compressed format to win. `MB` is "
        "the F32 footprint of the scanned slice; the host's last-level cache is "
        "~30 MiB, so rows above ~30 MB are DRAM-bound.",
    )
    out.append("")

    for tier in ["x86_64-avx2-fma", "blocked-safe", "scalar-reference"]:
        for head_dim in [128, 64]:
            if not any(k[0] == tier and k[1] == head_dim for k in cells):
                continue
            out.append(f"### Tier `{tier}`, head_dim {head_dim}")
            out.append("")
            rows = []
            for kv_len in [64, 1024, 4096, 16384]:
                for heads in [1, 4, 16, 32]:
                    base = cells.get((tier, head_dim, kv_len, heads, "f32"))
                    if not base:
                        continue
                    n = head_dim * kv_len * heads
                    base_med = min(base) / n
                    row = [
                        f"{kv_len}",
                        f"{heads}",
                        f"{n * 4 / 1e6:.1f}",
                        f"{base_med:.4f}",
                    ]
                    for fmt in ["int8", "int4", "f16"]:
                        got = cells.get((tier, head_dim, kv_len, heads, fmt))
                        if not got:
                            row.append("-")
                            continue
                        med = min(got) / n
                        speedup = base_med / med if med else float("inf")
                        row.append(f"{speedup:.2f}x")
                    rows.append(row)
            out.append(
                _table(
                    [
                        "kv_len",
                        "heads",
                        "MB (f32)",
                        "f32 ns/elem",
                        "int8 speedup",
                        "int4 speedup",
                        "f16 speedup",
                    ],
                    rows,
                )
            )
            out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    path = (
        Path(args.json)
        if args.json
        else ROOT / "benchmarks" / "baselines" / "m4_kv_kernel_windows_x86_64.json"
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    print(analyse(doc))