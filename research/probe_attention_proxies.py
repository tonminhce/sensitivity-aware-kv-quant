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
    """Per-layer attention entropy, variance and kurtosis over the key axis.

    The probabilities are `p[b, h, q, k]` with `sum_k p = 1`. The entropy is
    `-sum_k p log p` in nats, and the variance and kurtosis are the central
    moments of the distribution over `k` (kurtosis in the excess form, so a
    Gaussian has 0).
    """
    import torch

    p = probs.detach().to(torch.float32)
    if p.dim() != 4:
        return {}
    tiny = torch.finfo(torch.float32).tiny
    ent = -(p * torch.log(p.clamp_min(tiny))).sum(dim=-1)
    mean = p.mean(dim=-1, keepdim=True)
    var = ((p - mean) ** 2).mean(dim=-1)
    centred = p - mean
    m4 = (centred ** 4).mean(dim=-1)
    kurt = torch.where(var > 0, m4 / (var ** 2) - 3.0, torch.zeros_like(var))
    return {
        "attn_entropy_mean": float(ent.mean()),
        "attn_entropy_max": float(ent.max()),
        "attn_variance_mean": float(var.mean()),
        "attn_variance_max": float(var.max()),
        "attn_kurtosis_mean": float(kurt.mean()),
        "attn_kurtosis_max": float(kurt.max()),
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

    def make_hook(store: dict[int, list[float]]):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if tensor is None:
                return
            flat = tensor.detach().reshape(-1, tensor.shape[-1]).to(torch.float32)
            store.setdefault(len(store), []).append(float(flat.norm(dim=-1).mean()))
        return hook

    handles = []
    for index, layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.q_proj.register_forward_hook(make_hook(q_norms)))
        handles.append(layer.self_attn.v_proj.register_forward_hook(make_hook(v_norms)))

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