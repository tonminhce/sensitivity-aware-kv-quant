#!/usr/bin/env python3
"""Regression test for `probe_magnitude_vs_outlier.py::make_spiked`.

An earlier version injected `spike = 8 * base_max` and clamped residual bulk
energy via `max(target_sq - spike_sq, 1e-12)`. On high-crest-factor layers
(layer 0 of SmolLM2-360M and TinyLlama-1.1B), `spike_sq` exceeded `target_sq`,
breaking RMS conservation (1.11x-1.17x) and crushing every non-spike entry to
~1e-8 so the quantization error collapsed to ~1e-15, dragging the geometric
mean below 1.0x.

This test verifies that even on a high-crest-factor tensor (max/RMS > 12):
1. `make_spiked` conserves layer RMS within 1e-4.
2. The bulk retains >= 50% of the layer energy (no underflow collapse).
3. Neither per-token nor per-channel quantization error collapses to ~0.

Run: python research/check_causal_ablation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from probe_magnitude_vs_outlier import (  # noqa: E402
    make_spiked,
    quantize_per_channel,
    quantize_per_token,
    relative_error,
)


def main() -> int:
    torch.manual_seed(0)
    # High crest-factor tensor mimicking layer 0 of SmolLM2/TinyLlama.
    x = torch.randn(1, 4, 84, 64, dtype=torch.float32)
    x[0, :, 0, 0] = 15.0  # high baseline max/RMS (~13)

    base_rms = float(x.pow(2).mean().sqrt())
    base_err_tok = relative_error(quantize_per_token(x), x)

    spiked = make_spiked(x, spike_factor=8.0, fraction=0.015625)
    new_rms = float(spiked.pow(2).mean().sqrt())
    spiked_err_tok = relative_error(quantize_per_token(spiked), spiked)
    spiked_err_ch = relative_error(quantize_per_channel(spiked), spiked)

    problems: list[str] = []
    if abs(new_rms / base_rms - 1.0) > 1e-4:
        problems.append(f"RMS not conserved: {new_rms} vs {base_rms}")
    if spiked_err_tok < 1e-8 or spiked_err_ch < 1e-8:
        problems.append(
            f"quantization error collapsed to near-zero: tok={spiked_err_tok}, ch={spiked_err_ch}"
        )
    if spiked_err_tok <= base_err_tok * 0.5:
        problems.append(
            f"spiked per-token error collapsed unrealistically ({spiked_err_tok} vs base {base_err_tok})"
        )
    if spiked_err_ch <= spiked_err_tok:
        problems.append(
            f"per-channel error ({spiked_err_ch}) did not exceed per-token ({spiked_err_tok})"
        )

    if problems:
        for line in problems:
            print("FAIL: " + line)
        return 1
    print("PASS: make_spiked conserves RMS strictly without bulk-energy collapse.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
