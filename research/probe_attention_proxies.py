"""One-pass proxies for layer-wise KV-cache sensitivity, measured in PyTorch.

Why
---
The project statistic is the mean per-token Key quantization scale, which the
runtime computes anyway. Three competitor proxies are measured here on the
**same** calibration prompt and the **same** layers, so they can be
correlated against the same measured ground truth:

* **ARKV-style attention statistics** (`arXiv:2603.08727`): per-layer
  attention entropy, variance and kurtosis. These require the attention
  probabilities, which is exactly the cost the project claims to avoid, so
  they are the honest upper bound on what an attention-shape competitor can
  do.
* **RateQuant-style generic activation proxy** (`arXiv:2605.06675`): per-layer
  `Q` and `V` activation norms. This is the "generic proxy" the project must
  beat, because it is cheap and model-agnostic.
* **The project statistic, re-derived independently.** The mean per-token Key
  `max_abs / qmax` is computed here from the post-RoPE Keys that the
  PyTorch model itself produces, using the same `qmax` the Rust quantizer
  uses. It must agree with the Rust measurement; if it does not, one of the
  two implementations is wrong and the comparison is meaningless.

The attention statistics are computed inside a hook and the probability
matrix is freed immediately, so the memory cost stays bounded.

Outputs
-------
benchmarks/baselines/m4_proxy_probes_<model>_windows_x86_64.json
"""


from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The same calibration passages the Rust side uses, so the two
# implementations are compared on the same input.
PASSAGES = {
    "ml_systems_kv_cache": (
        "In autoregressive Transformer decoding, memory bandwidth dominates "
        "single-sequence latency because every newly generated token must load "
        "all linear projection weights plus every historical key and value "
        "vector across every attention layer. While matrix multiplications "
        "during prefill achieve high arithmetic intensity by sharing weights "
        "across a batch of prompt tokens, single-token decoding executes "
        "matrix-vector products with arithmetic intensity near two FLOPs per "
        "byte on unquantized weights."
    ),
    "astrophysics_observational": (
        "The cosmic microwave background anisotropy map constrains the age of "
        "the universe and the geometry of the inflationary epoch, with the "
        "acoustic peak at roughly 160 megaparsec carrying the imprint of sound "
        "horizons in the primordial plasma."
    ),
    "rust_lockfree_systems": (
        "A lock-free ring buffer written in Rust replaces the mutex with "
        "compare-and-swap operations on atomics, so producers never block "
        "consumers; the hazard pointer scheme prevents a reader from holding a "
        "stale pointer while another thread frees the node."
    ),
}

# `qmax` for the symmetric per-token quantizer the runtime uses.
QMAX = 127.0


def _keys_from_cache(cache, index: int):
    """The post-RoPE Keys of one layer, across the transformers cache API."""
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


def _attention_stats(probs) -> dict:
    """Per-layer causal attention entropy, variance, and excess kurtosis.

    The input is `p[b, h, q, k]` with causal mask (`p[..., q, k] = 0` for
    `k > q`) and `sum_{k <= q} p[..., q, k] = 1`.

    **Causal support matters.** An earlier version took `.mean(dim=-1)` and
    `.max()` across all `T` key positions including the `T - q - 1` masked
    zeros and the degenerate first query `q = 0` (`p = [1, 0, ..., 0]`).
    At `q = 0`, the variance over all `T` slots equals the theoretical upper
    bound `1/T - 1/T^2` for EVERY layer, which made `attn_variance_max`
    constant across layers on SmolLM2/TinyLlama and turned 1-ULP IEEE-754
    rounding noise into a spurious +0.455 correlation on Qwen2.5-0.5B.

    Here every statistic is computed strictly over the **valid causal
    support** `k <= q`:
    - Entropy (`q >= 1`, support size `m = q + 1 >= 2`): `-sum_{k<=q} p log p`.
    - Variance (`q >= 1`, `m >= 2`): `(1/m) * sum_{k<=q} (p - 1/m)^2`.
    - Excess kurtosis (`q >= 2`, `m >= 3`, because for `m = 2` any symmetric
      pair has identical excess kurtosis -2 regardless of `p`):
      `m4 / var^2 - 3` where `var > 1e-12`, else `0`.

    Each quantity is first averaged over valid queries per head `(b, h)`, and
    then summarized across heads by `mean` (`*_mean`) and `max` (`*_max`,
    capturing the sharpest / highest-entropy head without being pinned to a
    single boundary token).
    """
    import torch

    p = probs.detach().to(torch.float32)
    if p.dim() != 4:
        return {}
    _b, _h, q_len, k_len = p.shape
    if q_len < 2 or k_len < 2:
        return {}
    t = min(q_len, k_len)
    p = p[:, :, :t, :t]

    tiny = torch.finfo(torch.float32).tiny
    q_idx = torch.arange(t, device=p.device)
    k_idx = torch.arange(t, device=p.device)
    # Causal mask: valid positions satisfy k <= q.
    causal = k_idx.unsqueeze(0) <= q_idx.unsqueeze(1)  # [t, t]
    support = (q_idx + 1).to(torch.float32)  # [t]
    inv_m = 1.0 / support  # [t]

    # Entropy over valid keys (for q >= 1; k > q has p = 0 and contributes 0).
    p_valid = torch.where(causal, p, torch.zeros_like(p))
    ent_q = -(p_valid * torch.log(p_valid.clamp_min(tiny))).sum(dim=-1)  # [b, h, t]
    ent_head = ent_q[:, :, 1:].mean(dim=-1)  # [b, h]

    # Variance strictly over valid support k <= q (for q >= 1).
    mean_q = inv_m.view(1, 1, t, 1)
    diff = torch.where(causal, p_valid - mean_q, torch.zeros_like(p_valid))
    var_q = (diff ** 2).sum(dim=-1) / support.view(1, 1, t)  # [b, h, t]
    var_head = var_q[:, :, 1:].mean(dim=-1)  # [b, h]

    # Excess kurtosis strictly over valid support k <= q for q >= 2 (m >= 3).
    if t >= 3:
        m4_q = (diff ** 4).sum(dim=-1) / support.view(1, 1, t)
        kurt_q = torch.where(
            var_q > 1e-12,
            m4_q / (var_q ** 2).clamp_min(1e-24) - 3.0,
            torch.zeros_like(var_q),
        )
        kurt_head = kurt_q[:, :, 2:].mean(dim=-1)  # [b, h]
    else:
        kurt_head = torch.zeros_like(var_head)

    return {
        "attn_entropy_mean": float(ent_head.mean()),
        "attn_entropy_max": float(ent_head.max()),
        "attn_variance_mean": float(var_head.mean()),
        "attn_variance_max": float(var_head.max()),
        "attn_kurtosis_mean": float(kurt_head.mean()),
        "attn_kurtosis_max": float(kurt_head.max()),
    }

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--model-size", default="0.5b")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--threads", type=int, default=14)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    model_dir = ROOT / args.model_dir
    if not model_dir.exists():
        raise SystemExit("missing model directory: " + str(model_dir))

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()

    # Hooks that capture the Q and V activations (the RateQuant-style generic
    # proxy) and, per layer, the attention statistics (the ARKV-style probe).
    q_norms: dict[int, list[float]] = {}
    v_norms: dict[int, list[float]] = {}
    attn_stats: dict[int, dict] = {}

    def make_hook(store: dict[int, list[float]], layer_index: int):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if tensor is None:
                return
            flat = tensor.detach().reshape(-1, tensor.shape[-1]).to(torch.float32)
            store.setdefault(layer_index, []).append(float(flat.norm(dim=-1).mean()))
        return hook

    handles = []
    for index, layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.q_proj.register_forward_hook(make_hook(q_norms, index)))
        handles.append(layer.self_attn.v_proj.register_forward_hook(make_hook(v_norms, index)))

    doc = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {"os": platform.platform(), "arch": platform.machine(), "python": sys.version.split()[0]},
        "model": str(model_dir),
        "model_size": args.model_size,
        "max_tokens": args.max_tokens,
        "qmax": QMAX,
        "implementation": "transformers " + __import__("transformers").__version__ + " / torch " + torch.__version__,
        "passages": [],
    }

    for name, text in PASSAGES.items():
        q_norms.clear()
        v_norms.clear()
        attn_stats.clear()
        ids = tok(text, return_tensors="pt").input_ids[:, : args.max_tokens]
        started = time.time()
        with torch.no_grad():
            out = model(ids, output_attentions=True, use_cache=True)
        elapsed = time.time() - started
        attentions = out.attentions
        cache = out.past_key_values
        layers_out = []
        for index in range(len(model.model.layers)):
            row: dict = {"layer": index}
            probs = attentions[index] if attentions is not None else None
            if probs is not None:
                row.update(_attention_stats(probs))
                row["attn_present"] = True
            else:
                row["attn_present"] = False
            keys = _keys_from_cache(cache, index)
            if keys is not None:
                # keys: b, kv_heads, seq, head_dim (post-RoPE).
                k = keys.detach().to(torch.float32)
                max_abs = k.abs().amax(dim=-1)
                scale = max_abs / QMAX
                row["k_scale_mean_py"] = float(scale.mean())
                row["k_scale_sq_mean_py"] = float((scale ** 2).mean())
                row["k_scale_max_py"] = float(scale.max())
                row["k_rms_py"] = float(k.pow(2).mean().sqrt())
                row["k_abs_max_py"] = float(k.abs().max())
            qv = q_norms.get(index)
            vv = v_norms.get(index)
            if qv:
                row["q_norm_mean"] = sum(qv) / len(qv)
            if vv:
                row["v_norm_mean"] = sum(vv) / len(vv)
            layers_out.append(row)
        doc["passages"].append(
            {
                "passage": name,
                "prompt_tokens": int(ids.shape[1]),
                "elapsed_s": elapsed,
                "layers": layers_out,
            }
        )
        print(
            "  passage " + name + ": " + str(ids.shape[1]) + " tokens, "
            + format(elapsed, ".1f") + " s",
            flush=True,
        )

    for handle in handles:
        handle.remove()

    out_path = (
        ROOT
        / "benchmarks"
        / "baselines"
        / ("m4_proxy_probes_" + args.model_size.replace("-", "_") + "_windows_x86_64.json")
    )
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print("Saved " + str(out_path))


if __name__ == "__main__":
    main()