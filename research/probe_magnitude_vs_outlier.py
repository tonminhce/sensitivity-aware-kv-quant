"""CAUSAL ablation: is layer fragility driven by magnitude or by outliers?

Why
---
The mechanism result (`research/RESULTS.md` §3.6.25) is **correlational**: the
magnitude statistics predict the measured fragility and the outlier statistics
do not. A correlation cannot distinguish two explanations that happen to
co-vary in real models. This probe makes the distinction **causal** by
constructing Keys with a controlled (RMS, max/RMS) and measuring what the
quantizer does to them.

The construction, per layer:

* **baseline** - the real post-RoPE Keys, unchanged.
* **scaled** - the real Keys multiplied by a constant c. This multiplies the
  RMS and the maximum together, so the magnitude grows and the outlier
  factor max/RMS is unchanged. It is the pure-magnitude intervention.
* **spiked** - the real Keys with a small number of sparse spikes injected and
  the bulk scaled down so that the RMS is held fixed while max/RMS grows. It
  is the pure-outlier intervention.

Each variant is then quantized twice:

* **per-token symmetric** (the regime of the project: one scale per token per
  head, max_abs / qmax), and
* **per-channel symmetric** (KIVI-style: one scale per channel over all
  tokens),

and the reconstruction error is measured. The prediction the mechanism claim
makes is specific and falsifiable:

* under per-token symmetric quantization the magnitude intervention should
  hurt much more than the outlier intervention, because the scale is set by
  the maximum and every other channel is crushed into the remaining bits;
* under per-channel symmetric quantization the relationship should reverse,
  because each channel carries its own scale and a sparse spike only damages
  its own channel.

If that reversal is observed, the mechanism claim is not merely that magnitude
correlates with fragility: it is a statement about which quantizer the
magnitude argument applies to, and it delineates the scope boundary exactly
as the workshop plan requires.

Outputs
-------
benchmarks/baselines/m4_magnitude_vs_outlier_ablation_windows_x86_64.json
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

QMAX = 127.0


def _keys_from_cache(cache, index: int):
    layers = getattr(cache, "layers", None)
    if layers is not None:
        try:
            entry = layers[index]
        except (IndexError, TypeError):
            entry = None
        if entry is not None:
            for attr in ("keys", "key"):
                if hasattr(entry, attr):
                    return getattr(entry, attr)
    for attr in ("key_cache", "key_states"):
        seq = getattr(cache, attr, None)
        if seq is not None and index < len(seq):
            return seq[index]
    return None


def quantize_per_token(x, qmax: float = QMAX):
    # Symmetric per-token quantization: one scale per (token, head). The scale
    # of a token is max_abs / qmax over its channels, which is exactly what the
    # runtime computes; everything else in the token is crushed into the
    # remaining bits.
    import torch

    scale = x.abs().amax(dim=-1, keepdim=True) / qmax
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(x / scale), -qmax, qmax)
    return q * scale


def quantize_per_channel(x, qmax: float = QMAX):
    # Symmetric per-channel quantization (KIVI-style): one scale per channel.
    import torch

    scale = x.abs().amax(dim=-2, keepdim=True) / qmax
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(x / scale), -qmax, qmax)
    return q * scale


def relative_error(recon, ref) -> float:
    # The normalized reconstruction error, ||recon - ref||^2 / ||ref||^2.
    import torch

    num = float((recon - ref).pow(2).sum())
    den = float(ref.pow(2).sum())
    return num / den if den > 0 else 0.0


def absolute_error(recon, ref) -> float:
    # The absolute RMS reconstruction error. A symmetric quantizer is
    # SCALE-INVARIANT in the relative error, so the relative error alone
    # cannot see a pure-magnitude change; the absolute error is what enters
    # the residual stream, and it is the quantity the mechanism claim is about.
    import torch

    return float((recon - ref).pow(2).mean().sqrt())


def within_token_outlier_factor(x) -> float:
    # The WITHIN-token outlier factor: for each (token, head), max_abs over the
    # channels divided by the RMS over those channels, averaged over tokens and
    # heads. This is a DIFFERENT quantity from the project's layer-level
    # outlier factor (max_abs / RMS over the whole layer, i.e. BETWEEN-token
    # dispersion), and it is the quantity that actually sets the relative
    # error of a per-token symmetric quantizer.
    import torch

    mx = x.abs().amax(dim=-1)
    rms = x.pow(2).mean(dim=-1).sqrt()
    ratio = torch.where(rms > 0, mx / rms, torch.zeros_like(rms))
    return float(ratio.mean())


def _spearman(xs, ys) -> float:
    # The Spearman rank correlation of two equal-length sequences.
    import math as _math

    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            mean_rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = mean_rank
            i = j + 1
        return out

    rx = ranks(xs)
    ry = ranks(ys)
    n = len(rx)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = _math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 0 else float("nan")


def stats_of(x) -> dict:
    # The (RMS, max/RMS) pair that the two interventions manipulate.
    import torch

    rms = float(x.pow(2).mean().sqrt())
    mx = float(x.abs().max())
    return {"rms": rms, "max_abs": mx, "max_over_rms": mx / rms if rms > 0 else 0.0}


def make_scaled(x, c: float):
    # The pure-magnitude intervention: RMS and max both grow by c, so the
    # outlier factor max/RMS is unchanged.
    return x * c


def make_spiked(x, spike_factor: float, fraction: float):
    """The pure-outlier intervention: inject sparse within-token spikes while
    holding the layer RMS **strictly fixed**.

    **Energy-budget guard.** An earlier version used `spike_factor = 8.0` with
    `remain = max(target_sq - spike_sq, 1e-12)`. On layers with high baseline
    `max/RMS` (layer 0 of SmolLM2-360M and TinyLlama-1.1B), `spike_sq` exceeded
    `target_sq`, violating RMS invariance (`rms` grew 1.11x-1.17x) and crushing
    every non-spike element to ~1e-8 (producing a spurious ~1e-15 quantization
    error that pulled the geometric mean below 1.0x).

    Here we guarantee BOTH exact RMS conservation and non-degenerate bulk
    energy: if the requested `spike_factor * base_max` would consume more than
    50% of the layer's total L2 energy (`target_sq`), we cap the injected spike
    amplitude at `sqrt(0.5 * target_sq / n_spike_entries)` so the bulk always
    retains at least 50% of the layer energy, and we assert `|rms_new / rms_old - 1| < 1e-4`.
    """
    import torch

    y = x.clone()
    b, h, t, d = y.shape
    n_spike = max(1, int(d * fraction))
    mid = t // 2
    target = float(x.pow(2).mean().sqrt())
    target_sq = target * target * y.numel()
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[:, :, mid, :n_spike] = False
    n_spike_entries = int((~mask).sum().item())

    base_max = float(x.abs().max())
    max_feasible_amp = math.sqrt(0.5 * target_sq / max(n_spike_entries, 1))
    amp = min(base_max * spike_factor, max_feasible_amp)
    y[~mask] = amp

    others = y[mask]
    others_sq = float(others.pow(2).sum())
    spike_sq = float((y[~mask]).pow(2).sum())
    remain = target_sq - spike_sq
    if remain <= 0.0 or others_sq <= 0.0:
        raise RuntimeError(
            f"make_spiked energy invariant failed: remain={remain}, others_sq={others_sq}"
        )
    factor = math.sqrt(remain / others_sq)
    y[mask] = others * factor

    new_rms = float(y.pow(2).mean().sqrt())
    if target > 0.0 and abs(new_rms / target - 1.0) > 1e-4:
        raise RuntimeError(
            f"make_spiked failed to conserve RMS: new_rms={new_rms}, target={target}"
        )
    return y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--model-size", default="0.5b")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--scale-factor", type=float, default=4.0)
    parser.add_argument("--spike-factor", type=float, default=4.0)
    parser.add_argument("--spike-fraction", type=float, default=0.015625)
    # The measured per-layer fragility the candidate statistics are scored
    # against. It is the artifact of the Rust layer-sensitivity sweep for the
    # SAME model, so a claim about a statistic on one model is never scored
    # against another model\'s ground truth.
    parser.add_argument(
        "--sensitivity",
        default="benchmarks/baselines/m4_layer_sensitivity_windows_x86_64.json",
    )
    parser.add_argument(
        "--out",
        default="benchmarks/baselines/m4_magnitude_vs_outlier_ablation_windows_x86_64.json",
    )
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    model_dir = ROOT / args.model_dir
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()

    text = (
        "In autoregressive Transformer decoding, memory bandwidth dominates "
        "single-sequence latency because every newly generated token must load "
        "all linear projection weights plus every historical key and value "
        "vector across every attention layer. While matrix multiplications "
        "during prefill achieve high arithmetic intensity by sharing weights "
        "across a batch of prompt tokens, single-token decoding executes "
        "matrix-vector products with arithmetic intensity near two FLOPs per "
        "byte on unquantized weights."
    )
    ids = tok(text, return_tensors="pt").input_ids[:, : args.max_tokens]
    started = time.time()
    with torch.no_grad():
        out = model(ids, output_attentions=False, use_cache=True)
    elapsed = time.time() - started
    cache = out.past_key_values

    rows = []
    for index in range(len(model.model.layers)):
        keys = _keys_from_cache(cache, index)
        if keys is None:
            continue
        k = keys.detach().to(torch.float32)
        variants = {
            "baseline": k,
            "scaled": make_scaled(k, args.scale_factor),
            "spiked": make_spiked(k, args.spike_factor, args.spike_fraction),
        }
        row = {"layer": index}
        for name, variant in variants.items():
            row[name] = {
                **stats_of(variant),
                "within_token_outlier_factor": within_token_outlier_factor(variant),
                "err_per_token_symmetric": relative_error(quantize_per_token(variant), variant),
                "err_per_channel_symmetric": relative_error(quantize_per_channel(variant), variant),
                "abs_err_per_token_symmetric": absolute_error(quantize_per_token(variant), variant),
                "abs_err_per_channel_symmetric": absolute_error(quantize_per_channel(variant), variant),
            }
        rows.append(row)
        print(
            "  layer {0:2d}  within-token max/rms {1:6.2f}  baseline max/rms {2:6.2f}  spiked {3:6.2f}".format(
                index,
                row["baseline"]["within_token_outlier_factor"],
                row["baseline"]["max_over_rms"],
                row["spiked"]["max_over_rms"],
            ),
            flush=True,
        )

    # The summary is stored WITH the raw rows so that every ratio the paper
    # quotes is an artifact value, not a number recomputed by hand in the
    # prose.
    def geo_mean(values):
        product = 1.0
        for value in values:
            product *= value
        return product ** (1.0 / len(values))

    summary = {}
    for scheme in ("per_token_symmetric", "per_channel_symmetric"):
        base = geo_mean([r["baseline"]["err_" + scheme] for r in rows])
        scaled = geo_mean([r["scaled"]["err_" + scheme] for r in rows])
        spiked = geo_mean([r["spiked"]["err_" + scheme] for r in rows])
        abs_base = geo_mean([r["baseline"]["abs_err_" + scheme] for r in rows])
        abs_scaled = geo_mean([r["scaled"]["abs_err_" + scheme] for r in rows])
        abs_spiked = geo_mean([r["spiked"]["abs_err_" + scheme] for r in rows])
        summary[scheme] = {
            "baseline_relative_error": base,
            "scaled_relative_error": scaled,
            "spiked_relative_error": spiked,
            "scaled_relative_ratio": scaled / base,
            "spiked_relative_ratio": spiked / base,
            "baseline_absolute_error": abs_base,
            "scaled_absolute_error": abs_scaled,
            "spiked_absolute_error": abs_spiked,
            "scaled_absolute_ratio": abs_scaled / abs_base,
            "spiked_absolute_ratio": abs_spiked / abs_base,
            "layers_where_spike_hurts": sum(
                1 for r in rows if r["spiked"]["err_" + scheme] > r["baseline"]["err_" + scheme]
            ),
        }
    summary["outlier_effect_per_channel_over_per_token"] = (
        summary["per_channel_symmetric"]["spiked_relative_ratio"]
        / summary["per_token_symmetric"]["spiked_relative_ratio"]
    )
    summary["n_layers"] = len(rows)

    # The within-token outlier factor is a CANDIDATE statistic that this
    # project had never measured, so it is scored against the same measured
    # per-layer fragility the project statistic is scored against. The score
    # lives in the artifact, so the paper never has to recompute it.
    sensitivity_path = ROOT / args.sensitivity
    if sensitivity_path.exists():
        sweep = json.loads(sensitivity_path.read_text(encoding="utf-8"))
        baseline: dict = {}
        degraded: dict = {}
        for entry in sweep["rows"]:
            if entry["degraded"] == "none":
                baseline[entry["passage"]] = float(entry["kl_ref_got"])
            elif entry["degraded"] == "int4":
                degraded.setdefault(int(entry["layer"]), {})[entry["passage"]] = float(
                    entry["kl_ref_got"]
                )
        truth: dict = {}
        for layer, values in degraded.items():
            ratios = [
                values[p] / baseline[p]
                for p in baseline
                if baseline.get(p, 0.0) > 0 and values.get(p, 0.0) > 0
            ]
            if len(ratios) == len(baseline) and ratios:
                product = 1.0
                for ratio in ratios:
                    product *= ratio
                truth[layer] = product ** (1.0 / len(ratios))
        shared = sorted(set(truth) & {r["layer"] for r in rows})
        if len(shared) >= 3:
            observed = [
                next(r for r in rows if r["layer"] == layer)["baseline"][
                    "within_token_outlier_factor"
                ]
                for layer in shared
            ]
            expected = [truth[layer] for layer in shared]
            rho = _spearman(observed, expected)
            pick = shared[max(range(len(shared)), key=lambda i: observed[i])]
            peak = shared[expected.index(max(expected))]
            summary["within_token_outlier_factor_vs_fragility"] = {
                "rho": None if math.isnan(rho) else rho,
                "n_layers": len(shared),
                "picked_layer": pick,
                "measured_peak_layer": peak,
                "top1_hit": pick == peak,
            }

    doc = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {"os": platform.platform(), "arch": platform.machine(), "python": sys.version.split()[0]},
        "model": str(model_dir),
        "model_size": args.model_size,
        "prompt_tokens": int(ids.shape[1]),
        "qmax": QMAX,
        "scale_factor": args.scale_factor,
        "spike_factor": args.spike_factor,
        "spike_fraction": args.spike_fraction,
        "forward_s": elapsed,
        "summary": summary,
        "rows": rows,
    }
    out_path = ROOT / args.out
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print("Saved " + str(out_path))


if __name__ == "__main__":
    main()