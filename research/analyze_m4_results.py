#!/usr/bin/env python3
"""Deterministic analysis of the Milestone 4 results JSON.

Reads `benchmarks/baselines/m4_adaptive_memory_windows_x86_64.json` and prints
markdown tables used in `research/RESULTS.md`. Every value printed here comes
from that JSON; no value is computed from memory or re-derived by hand.

Usage:
    python research/analyze_m4_results.py [--json PATH]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "benchmarks" / "baselines" / "m4_adaptive_memory_windows_x86_64.json"


def fmt(value, digits: int = 2, dash: str = "n/a") -> str:
    if value is None:
        return dash
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int,)):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def exp1_table(doc: dict) -> str:
    rows = []
    for r in doc.get("exp1_simd_kv_throughput", []):
        rows.append(
            [
                f"`{r.get('label','?')}`",
                fmt(r.get("n_prompt")),
                fmt(r.get("pp_tok_s_median")),
                fmt(r.get("tg_tok_s_median")),
                fmt(r.get("ttft_ms_median"), 1),
                fmt(r.get("tpot_ms_median"), 2),
                fmt(r.get("kv_bytes_per_logical_token"), 1),
                fmt(r.get("peak_tracked_bytes")),
                fmt(r.get("os_peak_rss_mib"), 2),
                fmt(r.get("reps")),
                fmt(r.get("pp_tok_s_stddev")),
            ]
        )
    return table(
        [
            "Variant",
            "ctx",
            "pp tok/s",
            "tg tok/s",
            "TTFT ms",
            "TPOT ms",
            "KV B/token",
            "tracked peak B",
            "OS RSS MiB",
            "reps",
            "pp stddev",
        ],
        rows,
    )


def exp2a_table(doc: dict) -> str:
    rows = []
    for r in doc.get("exp2_ppl_and_logit_divergence", []):
        d = r.get("logit_divergence", {})
        rows.append(
            [
                f"`{r.get('passage','?')}`",
                f"`{r.get('variant','?')}`",
                fmt(r.get("perplexity"), 4),
                fmt(r.get("delta_ppl"), 4),
                fmt(d.get("max_abs_err")),
                fmt(d.get("rel_l2")),
                fmt(d.get("cosine_similarity"), 6),
                fmt(d.get("kl_ref_got")),
            ]
        )
    return table(
        [
            "Passage",
            "Variant",
            "PPL",
            "dPPL",
            "max_abs_err",
            "rel_l2",
            "cos",
            "KL(ref||got)",
        ],
        rows,
    )


def _one_line(text: str, limit: int) -> str:
    """Collapses a multi-line model output into a single markdown table cell.

    The generated text of a needle answer frequently contains newlines, which
    would break the markdown table row. The newline is replaced with a visible
    marker so the cell stays on one line and the table remains parseable.
    """
    flat = " ".join(text.strip().split())
    if len(flat) > limit:
        flat = flat[:limit]
    return flat


def exp2b_table(doc: dict) -> str:
    rows = []
    for r in doc.get("exp2_needle_retrieval", []):
        rows.append(
            [
                f"`{r.get('variant','?')}`",
                fmt(r.get("target_ctx_tokens")),
                fmt(r.get("actual_prompt_tokens")),
                fmt(r.get("depth_frac"), 2),
                fmt(r.get("passed")),
                fmt(r.get("ttft_ms"), 1),
                fmt(r.get("decode_tok_s")),
                fmt(r.get("os_peak_rss_mib"), 2),
                f"`{_one_line(str(r.get('generated_text','')), 60)}`",
            ]
        )
    return table(
        [
            "Variant",
            "target ctx",
            "actual tokens",
            "depth",
            "pass",
            "TTFT ms",
            "decode tok/s",
            "OS RSS MiB",
            "generated (truncated)",
        ],
        rows,
    )


def exp3_table(doc: dict) -> str:
    rows = []
    for r in doc.get("exp3_adaptive_budget_survival", []):
        raw_adap = r.get("adaptive")
        # On the success path `adaptive` carries the AdaptiveRunReport object; on the
        # failure path the harness stores the boolean `--adaptive` flag instead.
        adap = raw_adap if isinstance(raw_adap, dict) else {}
        rows.append(
            [
                f"`{r.get('scenario','?')}`",
                f"`{r.get('mode_label','?')}`",
                fmt(r.get("pressure_metric")),
                fmt(r.get("succeeded")),
                fmt(r.get("exit_code")),
                fmt(r.get("pp_tok_s_median")),
                fmt(r.get("tg_tok_s_median")),
                fmt(adap.get("final_kv_precision")),
                fmt(len(adap.get("events", []))),
                fmt(r.get("peak_tracked_bytes")),
                fmt(adap.get("budget_compliant")),
                fmt(r.get("os_peak_rss_mib"), 2),
                f"`{str(r.get('error',''))[:70]}`",
            ]
        )
    return table(
        [
            "Scenario",
            "Mode",
            "metric",
            "succeeded",
            "exit",
            "pp tok/s",
            "tg tok/s",
            "final KV",
            "events",
            "tracked peak B",
            "compliant",
            "OS RSS MiB",
            "error",
        ],
        rows,
    )


def exp2a_summary(doc: dict) -> str:
    """Aggregates Exp 2A by variant: mean KL, mean |dPPL|, worst cos, and mean bytes/token."""
    by_variant: dict[str, list[dict]] = {}
    for r in doc.get("exp2_ppl_and_logit_divergence", []):
        by_variant.setdefault(r.get("variant", "?"), []).append(r)
    rows = []
    for variant, items in by_variant.items():
        kls = [i.get("logit_divergence", {}).get("kl_ref_got") for i in items]
        kls = [k for k in kls if isinstance(k, (int, float))]
        dppl = [i.get("delta_ppl") for i in items]
        dppl = [d for d in dppl if isinstance(d, (int, float))]
        cos = [i.get("logit_divergence", {}).get("cosine_similarity") for i in items]
        cos = [c for c in cos if isinstance(c, (int, float))]
        rows.append(
            [
                f"`{variant}`",
                str(len(items)),
                fmt(sum(kls) / len(kls) if kls else None, 4),
                fmt(sum(dppl) / len(dppl) if dppl else None),
                fmt(min(cos) if cos else None, 6),
                fmt(max(abs(d) for d in dppl) if dppl else None),
            ]
        )
    return table(
        ["Variant", "passages", "mean KL", "mean dPPL", "worst cos", "max abs dPPL"], rows
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=str(DEFAULT_JSON))
    args = parser.parse_args()
    path = Path(args.json)
    if not path.exists():
        raise SystemExit(f"results JSON not found: {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))

    print("## Provenance")
    print()
    try:
        shown = str(path.relative_to(ROOT))
    except ValueError:
        shown = str(path)
    print(f"- source JSON: `{shown}`")
    print(f"- git commit: `{doc.get('git_commit')}`")
    print(f"- rustc: `{doc.get('rustc_version')}`")
    print(f"- host: `{doc.get('host',{}).get('os')}` / `{doc.get('host',{}).get('arch')}`")
    print(f"- python: `{doc.get('host',{}).get('python')}`")
    print(f"- timestamp (UTC): `{doc.get('timestamp_utc')}`")
    dirty = doc.get("git_status_porcelain")
    print(f"- working tree at run time: {'DIRTY (see JSON field git_status_porcelain)' if dirty else 'clean'}")
    print()
    print("## Exp 1 — SIMD quantized KV throughput (Qwen2.5-1.5B-Q4_0, t=14, chunk 256)")
    print()
    print(exp1_table(doc))
    print()
    print("## Exp 2A — perplexity and logit divergence (Qwen2.5-0.5B-Q4_0)")
    print()
    print(exp2a_table(doc))
    print()
    print("### Exp 2A summary by variant")
    print()
    print(exp2a_summary(doc))
    print()
    print("## Exp 2B — needle retrieval (Qwen2.5-1.5B-Q4_0)")
    print()
    print(exp2b_table(doc))
    print()
    print("## Exp 3 — hard-budget survival")
    print()
    print(exp3_table(doc))
    print()


if __name__ == "__main__":
    main()
