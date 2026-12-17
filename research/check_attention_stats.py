#!/usr/bin/env python3
"""Regression test for causal attention statistics in `probe_attention_proxies.py`.

An earlier implementation took `.mean(dim=-1)` and `.max()` across all `T`
key positions including future masked zeros (`k > q`) and the degenerate
first token `q = 0` (`p = [1, 0, ..., 0]`). That pinned `attn_variance_max`
to the theoretical upper bound `1/T - 1/T^2` on every layer, turning 1-ULP
IEEE-754 rounding noise into a spurious +0.455 correlation on Qwen2.5-0.5B
and producing constant (`NaN`) correlations on SmolLM2 and TinyLlama.

This test verifies:
1. Uniform causal attention yields exact variance 0.0 and exact analytical
   mean entropy over `q >= 1`.
2. Two causal layers sharing the identical `q = 0` one-hot row `[1, 0, ...]`
   but differing in `q >= 2` concentration produce strictly distinct
   `attn_variance_mean`, `attn_variance_max`, `attn_entropy_mean`, and
   `attn_kurtosis_mean` (never pinned to `1/T - 1/T^2`).
3. A sharper layer has strictly higher variance and lower entropy than a
   flatter layer.

Run: python research/check_attention_stats.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from probe_attention_proxies import _attention_stats  # noqa: E402


def _causal_probs(t: int, sharpness: float) -> torch.Tensor:
    """Construct a valid [1, 2, t, t] causal attention tensor.

    Head 0 is sharper than head 1; both have identical `[1, 0, ..., 0]` at
    `q = 0` just like every real causal transformer.
    """
    p = torch.zeros((1, 2, t, t), dtype=torch.float32)
    for h, scale in enumerate((sharpness, sharpness * 0.5)):
        for q in range(t):
            logits = torch.arange(q + 1, dtype=torch.float32) * scale
            p[0, h, q, : q + 1] = torch.softmax(logits, dim=-1)
    return p


def main() -> int:
    problems: list[str] = []
    t = 16

    # 1. Exact uniform causal attention.
    unif = _causal_probs(t, sharpness=0.0)
    st_u = _attention_stats(unif)
    expected_ent = sum(math.log(q + 1) for q in range(1, t)) / (t - 1)
    if abs(st_u["attn_variance_mean"]) > 1e-7:
        problems.append(f"uniform variance_mean={st_u['attn_variance_mean']} != 0")
    if abs(st_u["attn_variance_max"]) > 1e-7:
        problems.append(f"uniform variance_max={st_u['attn_variance_max']} != 0")
    if abs(st_u["attn_entropy_mean"] - expected_ent) > 1e-5:
        problems.append(f"uniform entropy={st_u['attn_entropy_mean']} != {expected_ent}")

    # 2. Distinct causal layers must NOT pin attn_variance_max to 1/T - 1/T^2.
    flat = _attention_stats(_causal_probs(t, sharpness=0.2))
    sharp = _attention_stats(_causal_probs(t, sharpness=2.0))
    q0_bound = 1.0 / t - 1.0 / (t * t)
    if abs(flat["attn_variance_max"] - q0_bound) < 1e-4:
        problems.append("flat attn_variance_max is pinned to the q=0 bound 1/T - 1/T^2")
    if abs(sharp["attn_variance_max"] - flat["attn_variance_max"]) < 1e-4:
        problems.append(
            f"sharp ({sharp['attn_variance_max']}) and flat ({flat['attn_variance_max']}) "
            "attn_variance_max collapsed to the same value"
        )
    if not (sharp["attn_variance_mean"] > flat["attn_variance_mean"]):
        problems.append("sharper attention did not have higher attn_variance_mean")
    if not (sharp["attn_variance_max"] > flat["attn_variance_max"]):
        problems.append("sharper attention did not have higher attn_variance_max")
    if not (sharp["attn_entropy_mean"] < flat["attn_entropy_mean"]):
        problems.append("sharper attention did not have lower attn_entropy_mean")
    if abs(sharp["attn_kurtosis_mean"] - flat["attn_kurtosis_mean"]) < 1e-3:
        problems.append("sharp and flat attn_kurtosis_mean did not separate")

    if problems:
        for line in problems:
            print("FAIL: " + line)
        return 1
    print("PASS: causal attention statistics exclude masked zeros and q=0 degeneracy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
