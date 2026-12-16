"""Roofline-mechanism analysis for the Exp 1 throughput result (E1 / E5).

Why this exists
---------------
`research/RESULTS.md` section 4.3 measured that quantized KV raises decode
throughput at ctx 4096 but not at ctx 2048, while prefill is slower at both,
and offered an *interpretation*: decode is bandwidth-bound on the KV cache and
benefits from a smaller cache, while prefill is compute-bound and pays a
dequantization cost per prompt token. The stated decisive test is a
phase-separated profile.

The bench binary already emits one: with `--profile` it records cumulative
per-operator timings for the prefill phase and for the decode phase
separately (`prefill_profile` / `decode_profile`), including `sdpa_us` (the
attention stage, which streams the KV cache) and the projection/MLP stages
(which stream the *weights* and are independent of the context length).

What this analyzer measures
--------------------------
1. **Per-token stage costs.** Prefill costs are divided by the number of
   *prompt* tokens; decode costs by the number of *generated* tokens. The
   decode attention cost per generated token is the quantity that should fall
   when the KV cache shrinks, if decode is bandwidth-bound.
2. **The bandwidth signature.** If decode is bandwidth-bound on the KV cache,
   the attention cost per generated token must grow with the context length
   while the weight cost per token stays flat.
3. **The prefill/decode asymmetry.** The attention cost per prompt token in
   prefill should be much lower than the attention cost per generated token
   in decode at the same context length, because prefill amortises the weight
   read over many tokens and runs the attention as a batched, high-arithmetic-
   intensity matmul.
4. **A throughput prediction from the profile.** The stage timings predict the
   end-to-end decode throughput change relative to F32. Those predictions are
   compared with the end-to-end measurement in section 4.3.

The verdict is a statement about the *mechanism*, not about the end-to-end
throughput, which section 4.3 already measured.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def _stages(profile: dict, tokens: int) -> dict:
    """Per-token stage costs in microseconds for one phase."""
    if not profile or not tokens:
        return {}
    total = profile.get("total_us") or 0
    sdpa = profile.get("sdpa_us") or 0
    weights = (
        (profile.get("qkv_proj_us") or 0)
        + (profile.get("mlp_gate_up_us") or 0)
        + (profile.get("mlp_down_us") or 0)
        + (profile.get("o_proj_us") or 0)
        + (profile.get("lm_head_us") or 0)
    )
    return {
        "total_per_token_us": total / tokens,
        "sdpa_per_token_us": sdpa / tokens,
        "weights_per_token_us": weights / tokens,
        "sdpa_share": (sdpa / total) if total else float("nan"),
    }


def analyse(doc: dict) -> str:
    rows = doc.get("benchmarks", [])
    out: list[str] = []
    out.append("## Roofline mechanism: phase-separated stage profile (E1 / E5)")
    out.append("")
    out.append("")
    out.append(
        "Per-token stage costs in microseconds. `attn` is the attention stage "
        "(`sdpa_us`), which streams the KV cache; `weights` is the projection and "
        "MLP stages, which stream the model weights and do not depend on the "
        "context length. Prefill costs are per *prompt* token, decode costs per "
        "*generated* token.",
    )
    out.append("")
    data: dict = {}
    table_rows = []
    for r in rows:
        label = r.get("label")
        ctx = r.get("n_prompt")
        pp = _stages(r.get("prefill_profile") or {}, ctx)
        tg = _stages(r.get("decode_profile") or {}, r.get("decode_profile", {}).get("steps") or 0)
        if not pp or not tg:
            continue
        data[(label, ctx)] = {"pp": pp, "tg": tg}
        table_rows.append(
            [
                str(label),
                str(ctx),
                "{:.0f}".format(pp["sdpa_per_token_us"]),
                "{:.0f}".format(tg["sdpa_per_token_us"]),
                "{:.0f}".format(tg["total_per_token_us"]),
                "{:.0f}".format(tg["weights_per_token_us"]),
                "{:.1f}%".format(tg["sdpa_share"] * 100),
                "{:.2f}".format(pp["sdpa_per_token_us"] and tg["sdpa_per_token_us"] / pp["sdpa_per_token_us"] or 0),
            ]
        )
    out.append(
        _table(
            [
                "variant",
                "ctx",
                "prefill attn us/prompt-tok",
                "decode attn us/gen-tok",
                "decode total us/gen-tok",
                "decode weights us/gen-tok",
                "decode attn share",
                "decode/prefill attn ratio",
            ],
            table_rows,
        )
    )
    out.append("")

    out.append("### The bandwidth signature, and the crossover")
    out.append("")
    out.append("")
    out.append(
        "The decode attention cost per generated token is the quantity that "
        "should fall when the KV cache shrinks, if decode is bandwidth-bound on "
        "it. It is compared against F32 at the same context length.",
    )
    out.append("")
    cross_rows = []
    for label in sorted({r.get("label") for r in rows}):
        for ctx in sorted({r.get("n_prompt") for r in rows}):
            base = data.get(("f32", ctx))
            cur = data.get((label, ctx))
            if not base or not cur:
                continue
            attn = (cur["tg"]["sdpa_per_token_us"] / base["tg"]["sdpa_per_token_us"] - 1) * 100
            tot = (cur["tg"]["total_per_token_us"] / base["tg"]["total_per_token_us"] - 1) * 100
            pp_attn = (cur["pp"]["sdpa_per_token_us"] / base["pp"]["sdpa_per_token_us"] - 1) * 100
            cross_rows.append(
                [
                    str(label),
                    str(ctx),
                    "{:+.1f}%".format(attn),
                    "{:+.1f}%".format(pp_attn),
                    "{:+.1f}%".format(tot),
                    "{:+.1f}%".format(-tot),
                ]
            )
    out.append(
        _table(
            [
                "variant",
                "ctx",
                "decode attn vs f32",
                "prefill attn vs f32",
                "decode total vs f32",
                "predicted decode throughput vs f32",
            ],
            cross_rows,
        )
    )
    out.append("")

    out.append("### Does the per-token attention cost grow with the context length?")
    out.append("")
    out.append("")
    out.append(
        "A **linear** growth in the decode attention cost per generated token, "
        "alongside a **flat** weight cost per token, is the bandwidth signature: "
        "the stage that grows is the one that streams the KV cache.",
    )
    out.append("")
    scale_rows = []
    for label in sorted({r.get("label") for r in rows}):
        lo = data.get((label, 2048))
        hi = data.get((label, 4096))
        if not lo or not hi:
            continue
        attn_ratio = hi["tg"]["sdpa_per_token_us"] / lo["tg"]["sdpa_per_token_us"]
        w_ratio = hi["tg"]["weights_per_token_us"] / lo["tg"]["weights_per_token_us"]
        scale_rows.append(
            [
                str(label),
                "2.00x",
                "{:.2f}x".format(attn_ratio),
                "{:.2f}x".format(w_ratio),
                "**yes**" if attn_ratio > 1.4 and w_ratio < 1.2 else "no",
            ]
        )
    out.append(
        _table(
            [
                "variant",
                "context growth",
                "decode attn/tok growth",
                "decode weights/tok growth",
                "bandwidth signature",
            ],
            scale_rows,
        )
    )
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    path = (
        Path(args.json)
        if args.json
        else ROOT / "benchmarks" / "baselines" / "m4_roofline_profile_windows_x86_64.json"
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    print(analyse(doc))