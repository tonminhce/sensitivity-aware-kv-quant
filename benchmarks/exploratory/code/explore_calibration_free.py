#!/usr/bin/env python3
"""EXPLORATORY: KL from the unquantized cache for maps without calibration text, at any token position.

Adds the kinds tdiag, wdiag, wdiag16 of explore_kv_transforms.py (v9) to explore_allocation.py without editing it. Uniform arms
only, so no `fisher` files are needed. OFFSET is the position of the first token of the scored articles. Control: the NLL of the
F16 arm must be the same for every offset (not for phi4-mini beyond 4096 tokens, where the model changes its rotary factors).
Use a new --out folder for every offset, because finished articles are skipped.

    OFFSET=3584 python research/explore_calibration_free.py arms --model qwen3-1.7b --out DIR_3584 --articles 12
"""
import os

import explore_allocation as al

ex, OFFSET = al.ex, int(os.environ.get("OFFSET", 0))
KINDS = ("rot", "diag", "tdiag", "wdiag", "wdiag16")
al.QUANTIZERS.update({k: (k, "mid+clip") for k in KINDS})
INNER, FIT = ex.attention, ex.fit


def attention(module, query, key, value, *args, **kw):
    if ex.S.stats is None and ex.S.bits is not None:
        ex.refresh(module.layer_idx, query, key, value)
    return INNER(module, query, key, value, *args, **kw)


def fit(*args):  # runs after the statistics were taken at position 0
    ex.S.offset, ex.S.context = OFFSET, OFFSET + 512
    return FIT(*args)


def build_arms(model_key, *_):
    n = al.json.loads((ex.ROOT / ex.MODELS[model_key][0] / "config.json").read_text())["num_hidden_layers"]
    return {"f16": ("paper", [(16, 16)] * n, 0), **{f"{q}_{b},{b}": (q, [(b, b)] * n, 0) for q in KINDS for b in (2, 3, 4)}}


ex.attention, ex.fit, al.build_arms = attention, fit, build_arms
if __name__ == "__main__":
    al.main()
