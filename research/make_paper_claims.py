"""Regenerate `paper/claims.json` from the committed artifacts.

The claims file is the bridge between the paper and the artifacts: it says
which number in the paper comes from which artifact, so that
`research/check_paper_claims.py` can fail when either side drifts.

It is GENERATED, not hand-maintained, because a hand-maintained claims file
eventually drifts from the artifacts it claims to describe - which is the
defect this whole mechanism exists to catch.

Every number in the paper is either

* backed by a claim (the artifact and the JSON path it comes from), or
* an ALLOWED number, which is a number that is deliberately not a
  measurement (a significance convention, a quoted figure from another paper,
  a hardware fact). Every allowed number carries its reason, so the list
  cannot grow silently.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MECH = "benchmarks/baselines/m4_mechanism_analysis_windows_x86_64.json"
PROXY = "benchmarks/baselines/m4_proxy_comparison_windows_x86_64.json"
W6 = "benchmarks/baselines/m4_magnitude_vs_outlier_ablation_windows_x86_64.json"
ROBUST = "benchmarks/baselines/m4_predictor_robustness_analysis_windows_x86_64.json"
AUTO = "benchmarks/baselines/m4_auto_schedule_equivalence_windows_x86_64.json"
# The needle analysis is written PER RUN DESIGN, so the claims must name
# the design the paper quotes. The powered design is preferred; the pilot is
# the fallback while the powered run has not been analyzed yet.
NEEDLE_DESIGNS = [
    "p3d10",
    "pilot",
]


def _needle_artifact() -> str:
    for design in NEEDLE_DESIGNS:
        path = (
            ROOT
            / "benchmarks"
            / "baselines"
            / f"m4_needle_payoff_analysis_{design}_windows_x86_64.json"
        )
        if path.exists():
            return f"benchmarks/baselines/m4_needle_payoff_analysis_{design}_windows_x86_64.json"
    return "benchmarks/baselines/m4_needle_payoff_analysis_pilot_windows_x86_64.json"

MODELS = ["0.5b", "1.5b", "smollm2-360m", "7b"]

# The causal ablation has been run on more than one model, and every model it
# was run on must be covered by a claim.
W6_ARTIFACTS = {
    "0.5b": "benchmarks/baselines/m4_magnitude_vs_outlier_ablation_windows_x86_64.json",
    "smollm2_360m": "benchmarks/baselines/m4_magnitude_vs_outlier_ablation_smollm2_360m_windows_x86_64.json",
}

# The numbers in the paper that are deliberately NOT measurements.
ALLOWED = {
    "1.07": "quoted from RateQuant (arXiv:2605.06675); not a measurement of ours",
    "0.05": "the conventional significance threshold; a convention, not a measurement",
    "10.0": "the Windows 11 build number of the measurement host; a host fact",
    "15.77": "the RAM of the measurement host in GiB; a host fact",
}


def main() -> None:
    mech = json.loads((ROOT / MECH).read_text(encoding="utf-8"))
    proxy = json.loads((ROOT / PROXY).read_text(encoding="utf-8"))
    w6 = json.loads((ROOT / W6).read_text(encoding="utf-8"))
    robust = json.loads((ROOT / ROBUST).read_text(encoding="utf-8"))
    auto = json.loads((ROOT / AUTO).read_text(encoding="utf-8"))
    needle = json.loads((ROOT / _needle_artifact()).read_text(encoding="utf-8"))

    claims: list[dict] = []

    def add(cid: str, artifact: str, path: str, value, strings, tol: float = 0.0005) -> None:
        claims.append({
            "id": cid,
            "artifact": artifact,
            "path": path,
            "value": round(float(value), 12),
            "tolerance": tol,
            "paper_strings": list(strings),
        })

    # --- The project statistic, per model, and its range across the models. ---
    scale_rhos = [mech["models"][m]["rhos"]["k_scale_mean"] for m in MODELS]
    rms_rhos = [mech["models"][m]["rhos"]["k_rms"] for m in MODELS]
    out_rhos = [mech["models"][m]["rhos"]["k_outlier_factor"] for m in MODELS]
    p90_rhos = [mech["models"][m]["rhos"]["k_p90_max"] for m in MODELS]
    trim_rhos = [mech["models"][m]["rhos"]["k_trimmed_max"] for m in MODELS]
    for model in MODELS:
        rho = mech["models"][model]["rhos"]["k_scale_mean"]
        add(
            f"predictor.rho.{model}",
            MECH,
            f"/models/{model}/rhos/k_scale_mean",
            rho,
            [f"{rho:.3f}"],
        )
    for name, rhos in (
        ("k_scale_mean", scale_rhos),
        ("k_rms", rms_rhos),
        ("k_outlier_factor", out_rhos),
    ):
        lo = min(range(len(MODELS)), key=lambda i: rhos[i])
        hi = max(range(len(MODELS)), key=lambda i: rhos[i])
        add(
            f"predictor.{name}.min",
            MECH,
            f"/models/{MODELS[lo]}/rhos/{name}",
            rhos[lo],
            [f"{rhos[lo]:.2f}"],
        )
        add(
            f"predictor.{name}.max",
            MECH,
            f"/models/{MODELS[hi]}/rhos/{name}",
            rhos[hi],
            [f"{rhos[hi]:.2f}"],
        )

    # --- Every cell of the mechanism table. ---
    for model in MODELS:
        for name, rhos in (
            ("k_scale_mean", scale_rhos),
            ("k_rms", rms_rhos),
            ("k_outlier_factor", out_rhos),
            ("k_p90_max", p90_rhos),
            ("k_trimmed_max", trim_rhos),
        ):
            index = MODELS.index(model)
            add(
                f"table.{name}.{model}",
                MECH,
                f"/models/{model}/rhos/{name}",
                rhos[index],
                [f"{rhos[index]:+.3f}"],
            )
    add(
        "results.rho.range.lo",
        MECH,
        f"/models/{MODELS[min(range(len(MODELS)), key=lambda i: scale_rhos[i])]}/rhos/k_scale_mean",
        min(scale_rhos),
        [f"{min(scale_rhos):.3f}"],
    )
    add(
        "results.rho.range.hi",
        MECH,
        f"/models/{MODELS[max(range(len(MODELS)), key=lambda i: scale_rhos[i])]}/rhos/k_scale_mean",
        max(scale_rhos),
        [f"{max(scale_rhos):.3f}"],
    )

    # --- The top-1 hit counts. ---
    # The paper states each count in a phrase that BINDS it to its statistic,
    # so the phrase is what the gate checks: a bare "2 of 4" would match
    # whichever statistic happened to print it first.
    hit_phrases = {
        "k_scale_mean": ["sensitive layer in \\textbf{4 of 4} models"],
        "k_outlier_factor": ["sensitive layer in \\textbf{0 of 4} models"],
        "k_rms": ["sensitive layer in 3 of 4 models"],
        "k_trimmed_max": ["top layer in 2 of 4 models"],
        "k_scale_max": ["peak in only 1 of 4"],
        "k_p90_max": [],
    }
    for name in ("k_scale_mean", "k_outlier_factor", "k_rms", "k_trimmed_max", "k_scale_max", "k_p90_max"):
        hits = mech["statistics"][name]["top1_hits"]
        phrases = hit_phrases.get(name, [])
        add(
            f"mechanism.{name}.hits",
            MECH,
            f"/statistics/{name}/top1_hits",
            hits,
            phrases,
            tol=0,
        )

    # --- The tail of the channel-maximum distribution of layer 0. ---
    raw = mech["models"]["0.5b"]["raw_layer0"]
    add("raw.trimmed_max", MECH, "/models/0.5b/raw_layer0/k_trimmed_max", raw["k_trimmed_max"], [f"{raw['k_trimmed_max']:.2f}"])
    add("raw.p90_max", MECH, "/models/0.5b/raw_layer0/k_p90_max", raw["k_p90_max"], [f"{raw['k_p90_max']:.2f}"])
    add("raw.max_abs", MECH, "/models/0.5b/raw_layer0/max_abs", raw["max_abs"], [f"{raw['max_abs']:.2f}"])

    # --- Every row of the proxy comparison table. ---
    for model_index, entry in enumerate(proxy["models"]):
        for proxy_index, row in enumerate(entry["proxies"]):
            rho = row.get("rho")
            if rho is None:
                continue
            add(
                f"proxy.row.{entry['model']}.{row['proxy']}",
                PROXY,
                f"/models/{model_index}/proxies/{proxy_index}/rho",
                rho,
                [f"{rho:+.3f}"],
            )

    # --- The paired task-level comparison table. ---
    for index, comparison in enumerate(needle["comparisons"]):
        p = comparison["sign_test_p_two_sided"]
        add(
            f"needle.p.{comparison['model']}.k{comparison['k']}.{comparison['other']}",
            _needle_artifact(),
            f"/comparisons/{index}/sign_test_p_two_sided",
            p,
            [f"{p:.3f}"],
        )

    # --- The weight-format and cross-family controls. ---
    # The controls live in their OWN groups in the analysis artifact, so the
    # paper's "4 of 4" stays a statement about the four primary models.
    # The paper quotes only some of the control statistics; the rest are
    # still verified against the artifact, but carry no paper string.
    quoted = {
        ("0.5b-q8_0", "k_scale_mean"): True,
        ("0.5b-q8_0", "k_rms"): True,
        ("0.5b-q8_0", "k_trimmed_max"): False,
        ("0.5b-q8_0", "k_outlier_factor"): True,
        ("0.5b-bf16", "k_scale_mean"): True,
        ("0.5b-bf16", "k_rms"): True,
        ("0.5b-bf16", "k_trimmed_max"): False,
        ("0.5b-bf16", "k_outlier_factor"): True,
        ("tinyllama-1.1b", "k_scale_mean"): True,
        ("tinyllama-1.1b", "k_rms"): True,
        ("tinyllama-1.1b", "k_trimmed_max"): True,
        ("tinyllama-1.1b", "k_outlier_factor"): True,
    }
    for group, models in (
        ("weight-format", ["0.5b-q8_0", "0.5b-bf16"]),
        ("cross-family", ["tinyllama-1.1b"]),
    ):
        for model in models:
            for field in ("k_scale_mean", "k_rms", "k_trimmed_max", "k_outlier_factor"):
                rho = mech["models"][model]["rhos"][field]
                add(
                    f"control.{group}.{model}.{field}",
                    MECH,
                    f"/models/{model}/rhos/{field}",
                    rho,
                    [f"{rho:+.3f}"] if quoted.get((model, field)) else [],
                )

    # --- The pooled one-pass proxy comparison. ---
    for name, key, strings in (
        ("project", "k_scale_mean", ["+0.604"]),
        ("attn_best", "attn_variance_max", ["+0.455"]),
        ("act_best", "q_norm_mean", ["+0.199"]),
        ("v_norm", "v_norm_mean", []),
        ("outlier", "k_outlier_factor", []),
        ("rms", "k_rms", []),
    ):
        add(f"proxy.pooled.{name}", PROXY, f"/pooled/{key}/mean_rho", proxy["pooled"][key]["mean_rho"], strings)
    add(
        "proxy.pooled.project.n_models",
        PROXY,
        "/pooled/k_scale_mean/n_models",
        proxy["pooled"]["k_scale_mean"]["n_models"],
        [],
        tol=0,
    )

    # --- The cross-implementation agreement between Rust and PyTorch. ---
    for index, entry in enumerate(proxy["cross_implementation"]):
        strings = ["+0.990"] if entry["model"] == "0.5b" else []
        add(
            f"proxy.crossimpl.{entry['model']}",
            PROXY,
            f"/cross_implementation/{index}/spearman_rust_vs_pytorch",
            entry["spearman_rust_vs_pytorch"],
            strings,
        )

    # --- The prompt-stability of the predictor. ---
    for model, entry in robust["models"].items():
        strings = ["+0.872"] if model == "1.5b" else []
        add(
            f"robustness.min_pairwise.{model}",
            ROBUST,
            f"/models/{model}/min_pairwise_rho",
            entry["min_pairwise_rho"],
            strings,
        )

    # --- The bit-identical auto schedule. ---
    for index, check in enumerate(auto["checks"]):
        add(
            f"auto.perplexity.{check['model']}",
            AUTO,
            f"/checks/{index}/auto_perplexity",
            check["auto_perplexity"],
            [f"{check['auto_perplexity']:.12f}"],
            tol=1e-9,
        )

    # --- The causal ablation, on every model the probe was run on. ---
    for model, artifact in W6_ARTIFACTS.items():
        w6_model = json.loads((ROOT / artifact).read_text(encoding="utf-8"))["summary"]
        add(
            f"w6.{model}.scale_invariance",
            artifact,
            "/summary/per_token_symmetric/scaled_relative_ratio",
            w6_model["per_token_symmetric"]["scaled_relative_ratio"],
            ["1.00"] if model == "0.5b" else [],
        )
        add(
            f"w6.{model}.absolute_ratio",
            artifact,
            "/summary/per_token_symmetric/scaled_absolute_ratio",
            w6_model["per_token_symmetric"]["scaled_absolute_ratio"],
            ["4.00"] if model == "0.5b" else [],
        )
        add(
            f"w6.{model}.spike_per_token",
            artifact,
            "/summary/per_token_symmetric/spiked_relative_ratio",
            w6_model["per_token_symmetric"]["spiked_relative_ratio"],
            # The paper quotes the per-token effect of the spike, which is the
            # part that does NOT replicate, so it must be artifact-backed too.
            [f"{w6_model['per_token_symmetric']['spiked_relative_ratio']:.2f}"],
        )
        add(
            f"w6.{model}.spike_per_channel",
            artifact,
            "/summary/per_channel_symmetric/spiked_relative_ratio",
            w6_model["per_channel_symmetric"]["spiked_relative_ratio"],
            [],
        )
        ratio = w6_model["outlier_effect_per_channel_over_per_token"]
        add(
            f"w6.{model}.outlier_effect_ratio",
            artifact,
            "/summary/outlier_effect_per_channel_over_per_token",
            ratio,
            [f"{ratio:.2f}"],
        )
        within = w6_model["within_token_outlier_factor_vs_fragility"]
        add(
            f"w6.{model}.within_token_rho",
            artifact,
            "/summary/within_token_outlier_factor_vs_fragility/rho",
            within["rho"],
            [f"{within['rho']:+.3f}"],
        )

    spec = {
        "paper": "paper/workshop_draft.tex",
        "claims": claims,
        # The paper is the draft PLUS the generated tables it includes. A gate
        # that read only the draft would miss every number in the tables, and
        # the tables are where most of the numbers are.
        "sources": [
            {
                "path": "paper/workshop_draft.tex",
                "scan_regions": [
                    {"start": "\\begin{abstract}", "end": "\\end{abstract}"},
                    {"start": "\\section{Introduction}", "end": "\\section*{Limitations of the Artifact}"},
                ],
            },
            {"path": "paper/tables/mechanism.tex"},
            {"path": "paper/tables/predictor.tex"},
            {"path": "paper/tables/proxy_comparison.tex"},
            {"path": "paper/tables/needle_payoff.tex"},
        ],
        "allowed_numbers": ALLOWED,
    }
    out = ROOT / "paper" / "claims.json"
    out.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out} with {len(claims)} claims.")


if __name__ == "__main__":
    main()