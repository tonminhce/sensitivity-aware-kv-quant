"""Comparison of two executions of the same Exp 1 protocol.

Why this exists
---------------
The Exp 1 protocol was executed twice with the same design (5 repetitions,
64 generated tokens, host-load control):

* **isolated** - benchmarks/baselines/m4_exp1_repeated_windows_x86_64.json,
  run on its own with nothing else scheduled.
* **embedded** - the Exp 1 phase of the full-protocol run
  benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json, which runs
  Exp 1 as the first phase of a much longer job, while the agent session is
  doing other work on the same host.

The comparison is not a hypothesis test. It is a **measurement-hygiene
observation**: it asks how much of the reported throughput depends on the
measurement context rather than on the code being measured. Two things are
compared:

1. **Absolute median throughput** per variant and context.
2. **Within-variant relative spread** (max-min)/mean over the repetitions,
   which is a direct measure of how noisy each measurement window was.

A large difference between the two executions is a statement about the
measurement apparatus, not about KV quantization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _median(values: list[float]) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    n = len(ordered)
    if n % 2:
        return ordered[n // 2]
    return 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


def _spread(samples: list[float]) -> float:
    if not samples:
        return float("nan")
    mean = sum(samples) / len(samples)
    if mean == 0:
        return float("nan")
    return (max(samples) - min(samples)) / mean * 100.0


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def _index(doc: dict) -> dict:
    out = {}
    for r in doc.get("exp1_simd_kv_throughput", []):
        samples = [float(x) for x in (r.get("tg_tok_s_samples") or [])]
        out[(r.get("n_prompt"), r.get("label"))] = {
            "median": _median(samples),
            "spread": _spread(samples),
            "n": len(samples),
            "busy": r.get("host_busy_fraction"),
            "bytes": r.get("kv_bytes_per_logical_token"),
        }
    return out


def compare(isolated: dict, embedded: dict) -> str:
    a = _index(isolated)
    b = _index(embedded)
    shared = sorted(set(a) & set(b), key=lambda k: (k[0], k[1]))
    out: list[str] = []
    for ctx in sorted({k[0] for k in shared}):
        rows = []
        deltas = []
        spreads_a = []
        spreads_b = []
        for key in [k for k in shared if k[0] == ctx]:
            ra, rb = a[key], b[key]
            delta = rb["median"] - ra["median"]
            pct = (delta / ra["median"] * 100.0) if ra["median"] else float("nan")
            deltas.append(pct)
            spreads_a.append(ra["spread"])
            spreads_b.append(rb["spread"])
            rows.append(
                [
                    "'" + str(key[1]) + "'",
                    _fmt(ra["median"]),
                    _fmt(rb["median"]),
                    f"{pct:+.1f}%",
                    _fmt(ra["spread"], 1) + "%",
                    _fmt(rb["spread"], 1) + "%",
                ]
            )
        out.append(f"#### ctx {ctx:,} - decode tok/s")
        out.append("")
        out.append(
            _table(
                [
                    "Variant",
                    "isolated median",
                    "embedded median",
                    "delta",
                    "isolated spread",
                    "embedded spread",
                ],
                rows,
            )
        )
        out.append("")
        out.append(
            "- median absolute throughput difference between the two executions: "
            + f"**{sum(deltas) / len(deltas):+.1f}%** on average"
        )
        out.append(
            f"- median within-variant spread: isolated **{_fmt(_median(spreads_a), 1)}%**, "
            f"embedded **{_fmt(_median(spreads_b), 1)}%**"
        )
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--isolated",
        default=str(
            ROOT / "benchmarks" / "baselines" / "m4_exp1_repeated_windows_x86_64.json"
        ),
    )
    parser.add_argument(
        "--embedded",
        default=str(
            ROOT / "benchmarks" / "baselines" / "m4_adaptive_memory_windows_x86_64.json"
        ),
    )
    args = parser.parse_args()
    iso = json.loads(Path(args.isolated).read_text(encoding="utf-8"))
    emb = json.loads(Path(args.embedded).read_text(encoding="utf-8"))
    print("## Exp 1: isolated execution vs embedded-in-full-protocol execution")
    print()
    print(compare(iso, emb))
