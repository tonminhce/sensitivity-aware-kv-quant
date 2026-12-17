#!/usr/bin/env python3
"""RQ1 & RQ2 Modern Architecture Probe (2025-2026 Dense + Boundary Stress-Test).

Directly answers the two central journal questions across modern architectures:
  - RQ1 ("When Are Quantization Scales Enough?"):
      Tests QK-Norm (Qwen3-1.7B, Qwen3-4B-Instruct-2507, Gemma-4-E2B-it),
      Partial RoPE + LongRoPE (Phi-4-mini-instruct), and 3:1 RoPE/NoPE hybrid
      (SmolLM3-3B), alongside non-QK-Norm Qwen2.5 / SmolLM2 / TinyLlama controls.
      Records learned q_norm/k_norm weight profiles, RoPE vs NoPE layer sensitivity,
      and unique vs KV-shared layer structure (Gemma 4).
  - RQ2 ("Is Query Information Needed at Layer Granularity?"):
      Directly confronts MixKVQ (ACL 2026) by comparing:
        P1   = S_l = E_{t,h}[s_{l,t,h}]
        P1b  = M_2(l) = E_{t,h}[s_{l,t,h}^2]
        P2   = ||Q_l||_RMS  (post-QK-Norm Query RMS)
        P3   = S_l * ||Q_l||_RMS
        P4   = E_{t,h_kv}[s_{l,t,h_kv}^2 * mean_{g in G(h_kv)} ||Q_{l,t,g}||_2^2]
        P4a  = E_{t,h_kv}[s_{l,t,h_kv}   * mean_{g in G(h_kv)} ||Q_{l,t,g}||_2]
      plus MixKVQ's channel-level Pearson corr(K_chan_max, Q_chan_rms) diagnostic.

Strict methodological hygiene:
  - Calibration: strictly disjoint 128-token wiki.valid.raw (`calibration_128_v1.txt`).
  - Evaluation: strictly disjoint held-out multi-domain documents (wiki.test.raw + Rust code),
    M=16 evenly-spaced causal positions per document, exact FP64 log_softmax KL divergence.
  - Conditional decomposition: k_degrade_from_k8v4, v_degrade_from_k8v8, joint_degrade_from_k8v8.
  - Reports Spearman rho (all layers + interior 1..L-2), top-25% overlap, and top-50% recall.

Outputs:
  benchmarks/baselines/j5_modern_rq1_rq2_<model>_windows_x86_64.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
CALIB_FILE = ROOT / "benchmarks" / "corpora" / "calibration_128_v1.txt"
WIKI_TEST = ROOT / "benchmarks" / "corpora" / "wikitext-2-raw-v1" / "wikitext-2-raw" / "wiki.test.raw"
BASELINES = ROOT / "benchmarks" / "baselines"

CODE_SOURCES = [
    ROOT / "crates/mnemosyne-core/src/memory.rs",
    ROOT / "crates/mnemosyne-core/src/tensor.rs",
    ROOT / "crates/mnemosyne-nn/src/kv/range.rs",
    ROOT / "crates/mnemosyne-cpu/src/ops.rs",
    ROOT / "crates/mnemosyne-engine/src/adaptive.rs",
    ROOT / "README.md",
]

MODERN_MODELS: dict[str, dict[str, Any]] = {
    "qwen3-1.7b": {
        "dir": ROOT / "models/Qwen3-1.7B",
        "hf_id": "Qwen/Qwen3-1.7B",
        "family": "Qwen3 (QK-Norm)",
        "has_qk_norm": True,
        "load_dtype": "float32",
    },
    "qwen3-4b": {
        "dir": ROOT / "models/Qwen3-4B-Instruct-2507",
        "hf_id": "Qwen/Qwen3-4B-Instruct-2507",
        "family": "Qwen3 (QK-Norm)",
        "has_qk_norm": True,
        "load_dtype": "bfloat16",
    },
    "phi4-mini": {
        "dir": ROOT / "models/Phi-4-mini-instruct",
        "hf_id": "microsoft/Phi-4-mini-instruct",
        "family": "Phi-4-mini (Partial-RoPE 0.75)",
        "has_qk_norm": False,
        "load_dtype": "bfloat16",
    },
    "smollm3-3b": {
        "dir": ROOT / "models/SmolLM3-3B",
        "hf_id": "HuggingFaceTB/SmolLM3-3B",
        "family": "SmolLM3 (3:1 RoPE/NoPE)",
        "has_qk_norm": False,
        "load_dtype": "bfloat16",
    },
    "gemma4-e2b": {
        "dir": ROOT / "models/gemma-4-E2B-it",
        "hf_id": "google/gemma-4-E2B-it",
        "family": "Gemma-4 (QK-Norm + KV-Sharing)",
        "has_qk_norm": True,
        "multimodal_wrapper": True,
        "load_dtype": "bfloat16",
    },
    "qwen2.5-0.5b": {
        "dir": ROOT / "models/Qwen2.5-0.5B-Instruct",
        "hf_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "family": "Qwen2.5 (No QK-Norm control)",
        "has_qk_norm": False,
        "load_dtype": "float32",
    },
    "smollm2-360m": {
        "dir": ROOT / "models/SmolLM2-360M-Instruct",
        "hf_id": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "family": "SmolLM2 (No QK-Norm control)",
        "has_qk_norm": False,
        "load_dtype": "float32",
    },
    "tinyllama-1.1b": {
        "dir": ROOT / "models/TinyLlama-1.1B-Chat-v1.0",
        "hf_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "family": "TinyLlama (High Q-var control)",
        "has_qk_norm": False,
        "load_dtype": "float32",
    },
}


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _ranks(xs: list[float]) -> list[float]:
    n = len(xs)
    order = sorted(range(n), key=lambda i: xs[i])
    r = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    if dx < 1e-15 or dy < 1e-15:
        return None
    return num / (dx * dy)


def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    return pearson(_ranks(xs), _ranks(ys))


def quantize_per_token_per_head_sym(x: torch.Tensor, qmax: float) -> torch.Tensor:
    """Symmetric per-token, per-head quantization matching Mnemosyne's KV quantizer.

    x shape: [B, H, T, D]
    """
    orig_dtype = x.dtype
    xf = x.to(torch.float32)
    max_abs = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(max_abs > 0.0, max_abs / qmax, torch.ones_like(max_abs))
    q = torch.clamp(torch.round(xf / scale), -qmax, qmax)
    return (q * scale).to(orig_dtype)


def exact_multi_pos_kl_fp64(
    ref_logits: torch.Tensor, got_logits: torch.Tensor, pos_indices: list[int]
) -> float:
    """Mean forward KL(p_ref || p_got) in FP64 using exact log_softmax."""
    r = ref_logits[0, pos_indices, :].to(torch.float64)
    g = got_logits[0, pos_indices, :].to(torch.float64)
    log_p = F.log_softmax(r, dim=-1)
    log_q = F.log_softmax(g, dim=-1)
    p = torch.exp(log_p)
    kl = torch.sum(p * (log_p - log_q), dim=-1)
    kl = torch.clamp(kl, min=0.0)
    return float(kl.mean().item())


def load_heldout_docs(n_wiki: int = 3, n_code: int = 3) -> list[dict]:
    docs: list[dict] = []
    raw_wiki = WIKI_TEST.read_text(encoding="utf-8")
    stride = 30_000
    for i in range(n_wiki):
        start = 100_000 + i * stride
        chunk = raw_wiki[start : start + 4000].strip()
        docs.append({"id": f"wiki_test_{i}", "domain": "wikitext2_test", "text": chunk})
    for idx, src in enumerate(CODE_SOURCES[:n_code]):
        if src.exists():
            text = src.read_text(encoding="utf-8", errors="ignore")[:4000].strip()
            docs.append({"id": f"code_{idx}_{src.name}", "domain": "code_docs", "text": text})
    return docs


def get_text_backbone_and_layers(model):
    """Unwrap both standard *ForCausalLM and multimodal *ForConditionalGeneration (e.g. Gemma 4)."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model, model.model.layers, model.config
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        lm = model.model.language_model
        tcfg = getattr(model.config, "text_config", model.config)
        return lm, lm.layers, tcfg
    if hasattr(model, "language_model") and hasattr(model.language_model, "model") and hasattr(model.language_model.model, "layers"):
        lm = model.language_model.model
        tcfg = getattr(model.config, "text_config", model.config)
        return lm, lm.layers, tcfg
    raise RuntimeError(f"Could not locate transformer layers on {type(model).__name__}")


def enable_bf16_storage_fp32_compute(model: torch.nn.Module) -> int:
    """Keep weights stored in BF16 (~2 B/param) while executing nn.Linear in FP32 AVX2 GEMM.

    On x86-64 CPUs without AVX-512 BF16/AMX (e.g. Intel i5-14600K), native BF16 matmul
    falls back to slow software emulation. Casting each Linear weight slice to FP32 on
    the fly uses ~40 MB transient RAM and matches BF16-weight/FP32-accumulate GPU/Rust
    semantics at 4-8x higher CPU speed. Preserves all `register_forward_hook` hooks.
    """
    n_patched = 0

    def _wrap_linear(mod: torch.nn.Linear) -> None:
        def _fwd(x: torch.Tensor) -> torch.Tensor:
            w = mod.weight.to(torch.float32)
            b = mod.bias.to(torch.float32) if mod.bias is not None else None
            out = F.linear(x.to(torch.float32), w, b)
            return out.to(x.dtype)
        mod.forward = _fwd  # type: ignore[method-assign]

    for m in model.modules():
        if isinstance(m, torch.nn.Linear) and m.weight.dtype == torch.bfloat16:
            _wrap_linear(m)
            n_patched += 1
    return n_patched


def load_model_and_tokenizer(spec: dict[str, Any], fast_bf16_compute: bool = True):
    model_dir = spec["dir"]
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=False)
    dtype_name = spec.get("load_dtype", "bfloat16")
    dtype = torch.float32 if dtype_name == "float32" else torch.bfloat16
    if spec.get("multimodal_wrapper"):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            str(model_dir),
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=dtype,
            low_cpu_mem_usage=True,
        )
    model.eval()
    if dtype == torch.bfloat16 and fast_bf16_compute:
        n_p = enable_bf16_storage_fp32_compute(model)
        dtype_name = f"bfloat16_fp32gemm({n_p})"
    return model, tok, cfg, dtype_name


class ScheduleCache(DynamicCache):
    """Applies symmetric per-token, per-head quantization on K/V updates per layer."""

    def __init__(self, layer_qmax: dict[int, tuple[float | None, float | None]], config=None):
        if config is not None:
            try:
                super().__init__(config=config)
            except TypeError:
                super().__init__()
        else:
            super().__init__()
        self.layer_qmax = layer_qmax
        self.updated_layers: set[int] = set()

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        self.updated_layers.add(int(layer_idx))
        kq, vq = self.layer_qmax.get(layer_idx, (None, None))
        if kq is not None:
            key_states = quantize_per_token_per_head_sym(key_states, qmax=kq)
        if vq is not None:
            value_states = quantize_per_token_per_head_sym(value_states, qmax=vq)
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)


class CaptureCache(DynamicCache):
    """Captures exact post-RoPE/post-QK-Norm K and V tensors as written to the KV cache."""

    def __init__(self, config=None):
        if config is not None:
            try:
                super().__init__(config=config)
            except TypeError:
                super().__init__()
        else:
            super().__init__()
        self.captured_k: dict[int, torch.Tensor] = {}
        self.captured_v: dict[int, torch.Tensor] = {}

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        self.captured_k[int(layer_idx)] = key_states.detach().to(torch.float32).cpu()
        self.captured_v[int(layer_idx)] = value_states.detach().to(torch.float32).cpu()
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)


def extract_layer_meta(layers, tcfg) -> list[dict[str, Any]]:
    L = len(layers)
    layer_types = getattr(tcfg, "layer_types", None)
    no_rope = getattr(tcfg, "no_rope_layers", None)
    num_shared = int(getattr(tcfg, "num_kv_shared_layers", 0) or 0)
    meta = []
    for l_idx, layer in enumerate(layers):
        attn = layer.self_attn
        is_nope = False
        if isinstance(no_rope, list) and l_idx < len(no_rope):
            is_nope = (no_rope[l_idx] == 0)
        ltype = layer_types[l_idx] if isinstance(layer_types, list) and l_idx < len(layer_types) else "full_attention"
        is_kv_shared = (num_shared > 0 and l_idx >= L - num_shared)
        kn_w = getattr(getattr(attn, "k_norm", None), "weight", None)
        qn_w = getattr(getattr(attn, "q_norm", None), "weight", None)
        meta.append({
            "layer": l_idx,
            "layer_type": ltype,
            "is_nope": is_nope,
            "is_kv_shared": is_kv_shared,
            "has_k_norm": kn_w is not None,
            "has_q_norm": qn_w is not None,
            "k_norm_weight_rms": float(torch.sqrt(torch.mean(kn_w.detach().float() ** 2)).item()) if kn_w is not None else None,
            "k_norm_weight_max": float(kn_w.detach().float().abs().max().item()) if kn_w is not None else None,
            "q_norm_weight_rms": float(torch.sqrt(torch.mean(qn_w.detach().float() ** 2)).item()) if qn_w is not None else None,
        })
    return meta


def measure_calibration_proxies(model, layers, tcfg, calib_ids: torch.Tensor) -> tuple[list[int], dict[str, list[float]], dict[str, Any]]:
    """Run one disjoint 128-token calibration forward pass capturing post-QK-Norm Q and cached K/V."""
    L = len(layers)
    per_layer_cfgs = getattr(tcfg, "per_layer_config", None)
    captured_q: dict[int, torch.Tensor] = {}
    hooks = []

    def register_q_hook(l_idx: int):
        attn = layers[l_idx].self_attn
        lcfg = per_layer_cfgs[l_idx] if (per_layer_cfgs is not None and l_idx < len(per_layer_cfgs)) else tcfg
        h_q = int(attn.num_heads) if hasattr(attn, "num_heads") else int(lcfg.num_attention_heads)
        h_kv = int(attn.num_key_value_heads) if hasattr(attn, "num_key_value_heads") else int(getattr(lcfg, "num_key_value_heads", h_q))
        if hasattr(attn, "head_dim"):
            hd = int(attn.head_dim)
        elif hasattr(lcfg, "head_dim"):
            hd = int(lcfg.head_dim)
        else:
            hd = int(lcfg.hidden_size) // max(h_q, 1)

        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            def h_qnorm(_m, _i, out):
                q = out.detach().to(torch.float32).cpu()
                # Normalize shape to [1, H_q, T, D]
                if q.ndim == 4:
                    if q.shape[1] == h_q and q.shape[3] == hd:
                        captured_q[l_idx] = q
                    elif q.shape[2] == h_q and q.shape[3] == hd:
                        captured_q[l_idx] = q.transpose(1, 2).contiguous()
                    else:
                        captured_q[l_idx] = q.reshape(1, -1, h_q, hd).transpose(1, 2).contiguous()
                else:
                    captured_q[l_idx] = q.reshape(1, -1, h_q, hd).transpose(1, 2).contiguous()
            hooks.append(attn.q_norm.register_forward_hook(h_qnorm))
        elif hasattr(attn, "q_proj"):
            def h_qproj(_m, _i, out):
                q = out.detach().to(torch.float32).cpu()
                T = q.shape[1]
                captured_q[l_idx] = q.reshape(1, T, h_q, hd).transpose(1, 2).contiguous()
            hooks.append(attn.q_proj.register_forward_hook(h_qproj))
        elif hasattr(attn, "qkv_proj"):
            q_dim = h_q * hd
            def h_qkv(_m, _i, out):
                q = out.detach().to(torch.float32).cpu()[..., :q_dim]
                T = q.shape[1]
                captured_q[l_idx] = q.reshape(1, T, h_q, hd).transpose(1, 2).contiguous()
            hooks.append(attn.qkv_proj.register_forward_hook(h_qkv))
        else:
            raise RuntimeError(f"Unsupported attention Q projection on layer {l_idx}: {type(attn).__name__}")

    for l_idx in range(L):
        register_q_hook(l_idx)

    cache = CaptureCache(config=tcfg)
    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model(input_ids=calib_ids, past_key_values=cache, use_cache=True)
    calib_ms = (time.perf_counter() - t0) * 1000.0
    for h in hooks:
        h.remove()

    # Only evaluate layers that actually write their own KV cache (handles Gemma 4 KV-sharing cleanly!)
    active_layers = sorted(cache.captured_k.keys())
    proxies: dict[str, list[float]] = {
        "P1_S_l": [],
        "P1b_M2_l": [],
        "P2_Q_rms": [],
        "P3_S_Q_rms": [],
        "P4_S2_Q2_gqa": [],
        "P4a_S_Q_gqa": [],
        "k_rms": [],
        "k_within_outlier": [],
        "k_layer_outlier": [],
        "v_rms": [],
        "v_scale_mean": [],
        "q_l2_mean": [],
        "q_rms_x_k_rms": [],
        "depth_first": [],
        "depth_edges": [],
    }
    mixkvq_chan_pearsons: list[float | None] = []
    per_layer_diag: list[dict[str, Any]] = []

    for pos_in_active, l_idx in enumerate(active_layers):
        k = cache.captured_k[l_idx]  # [1, H_kv, T, D]
        v = cache.captured_v[l_idx]  # [1, H_kv, T, D]
        q = captured_q[l_idx]        # [1, H_q, T, D]
        _, h_kv, t_len, d_k = k.shape
        _, h_q, t_q, d_q = q.shape
        assert t_len == t_q and d_k == d_q and h_q % h_kv == 0, (
            f"Layer {l_idx} Q/K shape mismatch: Q={tuple(q.shape)}, K={tuple(k.shape)}"
        )
        g_size = h_q // h_kv

        # Symmetric per-token, per-head Int8 scales (ranking is scale-invariant to qmax)
        max_k = k.abs().amax(dim=-1)  # [1, H_kv, T]
        sc_k = torch.where(max_k > 0.0, max_k / 127.0, torch.ones_like(max_k))
        s_l = float(sc_k.mean().item())
        m2_l = float((sc_k * sc_k).mean().item())

        max_v = v.abs().amax(dim=-1)
        sc_v = torch.where(max_v > 0.0, max_v / 127.0, torch.ones_like(max_v))
        v_sc_mean = float(sc_v.mean().item())

        k_rms_val = float(torch.sqrt(torch.mean(k * k)).item())
        v_rms_val = float(torch.sqrt(torch.mean(v * v)).item())
        rms_th = torch.sqrt(torch.mean(k * k, dim=-1)).clamp(min=1e-12)
        within_out = float((max_k / rms_th).mean().item())
        layer_out = float(k.abs().max().item() / max(k_rms_val, 1e-12))

        q_rms_val = float(torch.sqrt(torch.mean(q * q)).item())
        # Group Q heads per KV head: [1, H_kv, G, T, D]
        q_grp = q.reshape(1, h_kv, g_size, t_len, d_q)
        q_l2_sq_per_head = (q_grp * q_grp).sum(dim=-1)          # [1, H_kv, G, T]
        q_l2_per_head = torch.sqrt(q_l2_sq_per_head)            # [1, H_kv, G, T]
        q_bar_sq = q_l2_sq_per_head.mean(dim=2)                 # [1, H_kv, T]
        q_bar_l2 = q_l2_per_head.mean(dim=2)                    # [1, H_kv, T]

        p3_val = s_l * q_rms_val
        p4_val = float(((sc_k * sc_k) * q_bar_sq).mean().item())
        p4a_val = float((sc_k * q_bar_l2).mean().item())
        q_l2_mean_val = float(q_l2_per_head.mean().item())

        # MixKVQ channel-level diagnostic: within this layer, Pearson corr between
        # per-channel Key max_abs and per-channel Query RMS (averaged over KV heads / Q groups)
        k_chan_max = k.abs().amax(dim=2)                        # [1, H_kv, D]
        q_chan_rms = torch.sqrt((q_grp * q_grp).mean(dim=(2, 3)))  # [1, H_kv, D]
        ch_r = pearson(k_chan_max.flatten().tolist(), q_chan_rms.flatten().tolist())
        mixkvq_chan_pearsons.append(ch_r)

        proxies["P1_S_l"].append(s_l)
        proxies["P1b_M2_l"].append(m2_l)
        proxies["P2_Q_rms"].append(q_rms_val)
        proxies["P3_S_Q_rms"].append(p3_val)
        proxies["P4_S2_Q2_gqa"].append(p4_val)
        proxies["P4a_S_Q_gqa"].append(p4a_val)
        proxies["k_rms"].append(k_rms_val)
        proxies["k_within_outlier"].append(within_out)
        proxies["k_layer_outlier"].append(layer_out)
        proxies["v_rms"].append(v_rms_val)
        proxies["v_scale_mean"].append(v_sc_mean)
        proxies["q_l2_mean"].append(q_l2_mean_val)
        proxies["q_rms_x_k_rms"].append(q_rms_val * k_rms_val)
        proxies["depth_first"].append(float(-l_idx))
        proxies["depth_edges"].append(float(-min(pos_in_active, len(active_layers) - 1 - pos_in_active)))

        per_layer_diag.append({
            "layer": l_idx,
            "h_q": h_q,
            "h_kv": h_kv,
            "head_dim": d_k,
            "P1_S_l": s_l,
            "P1b_M2_l": m2_l,
            "P2_Q_rms": q_rms_val,
            "P3_S_Q_rms": p3_val,
            "P4_S2_Q2_gqa": p4_val,
            "P4a_S_Q_gqa": p4a_val,
            "k_rms": k_rms_val,
            "k_within_outlier": within_out,
            "v_rms": v_rms_val,
            "mixkvq_channel_pearson_kmax_qrms": ch_r,
        })

    valid_ch = [r for r in mixkvq_chan_pearsons if r is not None]
    diag_summary = {
        "calib_forward_ms": round(calib_ms, 2),
        "num_total_layers": L,
        "num_active_kv_layers": len(active_layers),
        "active_kv_layers": active_layers,
        "mixkvq_channel_pearson_l0": mixkvq_chan_pearsons[0] if mixkvq_chan_pearsons else None,
        "mixkvq_channel_pearson_mean": (sum(valid_ch) / len(valid_ch)) if valid_ch else None,
        "layer_spearman_S_vs_Qrms": spearman(proxies["P1_S_l"], proxies["P2_Q_rms"]),
        "S_l_max_over_min": max(proxies["P1_S_l"]) / max(min(proxies["P1_S_l"]), 1e-12),
        "Q_rms_max_over_min": max(proxies["P2_Q_rms"]) / max(min(proxies["P2_Q_rms"]), 1e-12),
        "P4_max_over_min": max(proxies["P4_S2_Q2_gqa"]) / max(min(proxies["P4_S2_Q2_gqa"]), 1e-12),
        "per_layer": per_layer_diag,
    }
    return active_layers, proxies, diag_summary


def evaluate_heldout_kl(
    model,
    tokenizer,
    tcfg,
    active_layers: list[int],
    docs: list[dict],
    seq_len: int = 128,
    n_pos: int = 16,
    skip_joint: bool = False,
) -> dict[str, Any]:
    """Compute exact FP64 multi-position KL ground truth on held-out multi-domain documents."""
    n_act = len(active_layers)
    all_k8v4 = {l: (127.0, 7.0) for l in active_layers}
    all_k8v8 = {l: (127.0, 127.0) for l in active_layers}

    kl_k_degrade = [0.0] * n_act
    kl_v_degrade = [0.0] * n_act
    kl_joint_degrade = [0.0] * n_act
    base_k8v4_list: list[float] = []
    base_k8v8_list: list[float] = []

    doc_records = []
    t_eval0 = time.perf_counter()
    for d_idx, doc in enumerate(docs):
        ids = tokenizer.encode(doc["text"], add_special_tokens=True)[:seq_len]
        if len(ids) < 32:
            continue
        input_ids = torch.tensor([ids], dtype=torch.long)
        T = input_ids.shape[1]
        pos_indices = sorted(set(int(round(i * (T - 1) / max(n_pos - 1, 1))) for i in range(n_pos)))

        with torch.no_grad():
            ref_logits = model(input_ids=input_ids, use_cache=False).logits.detach()
            # Baseline K8V4 and K8V8
            c_k8v4 = ScheduleCache(all_k8v4, config=tcfg)
            logits_k8v4 = model(input_ids=input_ids, past_key_values=c_k8v4, use_cache=True).logits.detach()
            kl_base_k8v4 = exact_multi_pos_kl_fp64(ref_logits, logits_k8v4, pos_indices)
            del c_k8v4, logits_k8v4

            c_k8v8 = ScheduleCache(all_k8v8, config=tcfg)
            logits_k8v8 = model(input_ids=input_ids, past_key_values=c_k8v8, use_cache=True).logits.detach()
            kl_base_k8v8 = exact_multi_pos_kl_fp64(ref_logits, logits_k8v8, pos_indices)
            del c_k8v8, logits_k8v8

            base_k8v4_list.append(kl_base_k8v4)
            base_k8v8_list.append(kl_base_k8v8)

            doc_k_deg = []
            doc_v_deg = []
            doc_j_deg = []
            for idx_in_act, l_idx in enumerate(active_layers):
                # 1. Conditional Key fragility: degrade ONLY layer l from K8V4 -> K4V4
                sched_k = dict(all_k8v4)
                sched_k[l_idx] = (7.0, 7.0)
                ck = ScheduleCache(sched_k, config=tcfg)
                lk = model(input_ids=input_ids, past_key_values=ck, use_cache=True).logits.detach()
                d_k = max(exact_multi_pos_kl_fp64(ref_logits, lk, pos_indices) - kl_base_k8v4, 0.0)
                del ck, lk

                # 2. Conditional Value fragility: degrade ONLY layer l from K8V8 -> K8V4
                sched_v = dict(all_k8v8)
                sched_v[l_idx] = (127.0, 7.0)
                cv = ScheduleCache(sched_v, config=tcfg)
                lv = model(input_ids=input_ids, past_key_values=cv, use_cache=True).logits.detach()
                d_v = max(exact_multi_pos_kl_fp64(ref_logits, lv, pos_indices) - kl_base_k8v8, 0.0)
                del cv, lv

                # 3. Joint fragility: degrade ONLY layer l from K8V8 -> K4V4 (optional)
                if not skip_joint:
                    sched_j = dict(all_k8v8)
                    sched_j[l_idx] = (7.0, 7.0)
                    cj = ScheduleCache(sched_j, config=tcfg)
                    lj = model(input_ids=input_ids, past_key_values=cj, use_cache=True).logits.detach()
                    d_j = max(exact_multi_pos_kl_fp64(ref_logits, lj, pos_indices) - kl_base_k8v8, 0.0)
                    del cj, lj
                    kl_joint_degrade[idx_in_act] += d_j
                    doc_j_deg.append(d_j)

                kl_k_degrade[idx_in_act] += d_k
                kl_v_degrade[idx_in_act] += d_v
                doc_k_deg.append(d_k)
                doc_v_deg.append(d_v)

            del ref_logits
        doc_records.append({
            "id": doc["id"],
            "domain": doc["domain"],
            "tokens": T,
            "positions": len(pos_indices),
            "base_k8v4_kl": kl_base_k8v4,
            "base_k8v8_kl": kl_base_k8v8,
        })
        print(
            f"    doc {d_idx + 1}/{len(docs)} ({doc['id']}, T={T}): "
            f"base_k8v4={kl_base_k8v4:.5f}, base_k8v8={kl_base_k8v8:.5f}, "
            f"max_k_delta={max(doc_k_deg):.5f}, max_v_delta={max(doc_v_deg):.5f} "
            f"({time.perf_counter() - t_eval0:.1f}s)",
            flush=True,
        )

    n_docs = max(len(doc_records), 1)
    kl_k_degrade = [v / n_docs for v in kl_k_degrade]
    kl_v_degrade = [v / n_docs for v in kl_v_degrade]
    kl_joint_degrade = [v / n_docs for v in kl_joint_degrade]
    targets_out: dict[str, list[float]] = {
        "k_degrade_from_k8v4": kl_k_degrade,
        "v_degrade_from_k8v8": kl_v_degrade,
    }
    if not skip_joint:
        targets_out["joint_degrade_from_k8v8"] = kl_joint_degrade
    return {
        "docs": doc_records,
        "total_eval_positions": sum(d["positions"] for d in doc_records),
        "mean_base_k8v4_kl": sum(base_k8v4_list) / n_docs,
        "mean_base_k8v8_kl": sum(base_k8v8_list) / n_docs,
        "targets": targets_out,
        "eval_elapsed_s": round(time.perf_counter() - t_eval0, 2),
    }


def score_proxies_against_targets(
    active_layers: list[int],
    proxies: dict[str, list[float]],
    targets: dict[str, list[float]],
) -> dict[str, dict[str, dict[str, Any]]]:
    n = len(active_layers)
    k25 = (n + 2) // 4
    k50 = n // 2
    out: dict[str, dict[str, dict[str, Any]]] = {}

    def top_set(vals: list[float], k: int) -> set[int]:
        order = sorted(range(n), key=lambda i: (-vals[i], active_layers[i]))
        return {active_layers[i] for i in order[:k]}

    for tname, y in targets.items():
        y_top25 = top_set(y, k25)
        y_top50 = top_set(y, k50)
        y_int = y[1:-1] if n >= 5 else y
        t_rows: dict[str, dict[str, Any]] = {}
        for pname, x in proxies.items():
            x_int = x[1:-1] if n >= 5 else x
            p_top25 = top_set(x, k25)
            p_top50 = top_set(x, k50)
            ov25 = len(p_top25 & y_top25)
            ov50 = len(p_top50 & y_top50)
            t_rows[pname] = {
                "spearman_all": spearman(x, y),
                "spearman_interior": spearman(x_int, y_int),
                "top25_overlap": ov25,
                "top25_k": k25,
                "top25_recall": ov25 / max(k25, 1),
                "top50_overlap": ov50,
                "top50_k": k50,
                "top50_recall": ov50 / max(k50, 1),
                "top1_hit": (sorted(range(n), key=lambda i: (-x[i], active_layers[i]))[0]
                             == sorted(range(n), key=lambda i: (-y[i], active_layers[i]))[0]),
            }
        out[tname] = t_rows
    return out


def run_model(
    model_slug: str,
    n_wiki: int,
    n_code: int,
    seq_len: int,
    n_pos: int,
    threads: int,
    fast_bf16_compute: bool = True,
    skip_joint: bool = False,
) -> Path:
    spec = MODERN_MODELS[model_slug]
    torch.set_num_threads(threads)
    print(f"\n=== RQ1/RQ2 MODERN PROBE: {model_slug} ({spec['hf_id']}) ===", flush=True)
    t0 = time.perf_counter()
    model, tok, cfg, dtype_name = load_model_and_tokenizer(spec, fast_bf16_compute=fast_bf16_compute)
    backbone, layers, tcfg = get_text_backbone_and_layers(model)
    print(f"  Loaded in {time.perf_counter() - t0:.1f}s | L={len(layers)} | dtype={dtype_name} | family={spec['family']}", flush=True)

    calib_text = CALIB_FILE.read_text(encoding="utf-8")
    calib_sha = hashlib.sha256(calib_text.encode("utf-8")).hexdigest()
    calib_ids = torch.tensor([tok.encode(calib_text, add_special_tokens=True)[:128]], dtype=torch.long)

    layer_meta = extract_layer_meta(layers, tcfg)
    active_layers, proxies, calib_diag = measure_calibration_proxies(model, layers, tcfg, calib_ids)
    print(
        f"  Calib ({calib_ids.shape[1]} tok, {calib_diag['calib_forward_ms']:.1f} ms): "
        f"active_kv_layers={len(active_layers)}/{len(layers)} | "
        f"S_l ratio={calib_diag['S_l_max_over_min']:.2f}x | "
        f"Q_rms ratio={calib_diag['Q_rms_max_over_min']:.2f}x | "
        f"MixKVQ chan_r(L0/mean)={calib_diag['mixkvq_channel_pearson_l0']:.3f}/{calib_diag['mixkvq_channel_pearson_mean']:.3f}",
        flush=True,
    )

    docs = load_heldout_docs(n_wiki=n_wiki, n_code=n_code)
    eval_res = evaluate_heldout_kl(model, tok, tcfg, active_layers, docs, seq_len=seq_len, n_pos=n_pos, skip_joint=skip_joint)
    tables = score_proxies_against_targets(active_layers, proxies, eval_res["targets"])

    # Architecture-specific subgroup breakdowns
    subgroups: dict[str, Any] = {}
    k_deg = eval_res["targets"]["k_degrade_from_k8v4"]
    v_deg = eval_res["targets"]["v_degrade_from_k8v8"]
    meta_by_l = {m["layer"]: m for m in layer_meta}

    # SmolLM3 RoPE vs NoPE breakdown
    nope_idx = [i for i, l in enumerate(active_layers) if meta_by_l[l]["is_nope"]]
    rope_idx = [i for i, l in enumerate(active_layers) if not meta_by_l[l]["is_nope"]]
    if nope_idx and rope_idx:
        subgroups["rope_vs_nope"] = {
            "n_nope": len(nope_idx),
            "n_rope": len(rope_idx),
            "nope_mean_S_l": sum(proxies["P1_S_l"][i] for i in nope_idx) / len(nope_idx),
            "rope_mean_S_l": sum(proxies["P1_S_l"][i] for i in rope_idx) / len(rope_idx),
            "nope_mean_k_kl": sum(k_deg[i] for i in nope_idx) / len(nope_idx),
            "rope_mean_k_kl": sum(k_deg[i] for i in rope_idx) / len(rope_idx),
            "nope_mean_v_kl": sum(v_deg[i] for i in nope_idx) / len(nope_idx),
            "rope_mean_v_kl": sum(v_deg[i] for i in rope_idx) / len(rope_idx),
            "rope_only_S_l_rho": spearman([proxies["P1_S_l"][i] for i in rope_idx], [k_deg[i] for i in rope_idx]),
            "rope_only_P4_rho": spearman([proxies["P4_S2_Q2_gqa"][i] for i in rope_idx], [k_deg[i] for i in rope_idx]),
        }

    # Sliding vs Global attention breakdown (e.g. Gemma 4)
    slid_idx = [i for i, l in enumerate(active_layers) if meta_by_l[l]["layer_type"] == "sliding_attention"]
    glob_idx = [i for i, l in enumerate(active_layers) if meta_by_l[l]["layer_type"] == "full_attention"]
    if slid_idx and glob_idx:
        subgroups["sliding_vs_global"] = {
            "n_sliding": len(slid_idx),
            "n_global": len(glob_idx),
            "sliding_mean_S_l": sum(proxies["P1_S_l"][i] for i in slid_idx) / len(slid_idx),
            "global_mean_S_l": sum(proxies["P1_S_l"][i] for i in glob_idx) / len(glob_idx),
            "sliding_mean_k_kl": sum(k_deg[i] for i in slid_idx) / len(slid_idx),
            "global_mean_k_kl": sum(k_deg[i] for i in glob_idx) / len(glob_idx),
            "sliding_mean_v_kl": sum(v_deg[i] for i in slid_idx) / len(slid_idx),
            "global_mean_v_kl": sum(v_deg[i] for i in glob_idx) / len(glob_idx),
        }

    # QK-Norm learned weight correlation with S_l and KL
    kn_rms = [meta_by_l[l]["k_norm_weight_rms"] for l in active_layers]
    if all(x is not None for x in kn_rms):
        kn_vals = [float(x) for x in kn_rms]
        subgroups["qk_norm_weights"] = {
            "k_norm_weight_rms_min": min(kn_vals),
            "k_norm_weight_rms_max": max(kn_vals),
            "k_norm_weight_rms_ratio": max(kn_vals) / max(min(kn_vals), 1e-12),
            "spearman_knorm_w_vs_S_l": spearman(kn_vals, proxies["P1_S_l"]),
            "spearman_knorm_w_vs_k_kl": spearman(kn_vals, k_deg),
        }

    # Print clean summary table
    print(f"  --- Results on k_degrade_from_k8v4 ({model_slug}, active_L={len(active_layers)}) ---", flush=True)
    for p in ["P1_S_l", "P1b_M2_l", "P2_Q_rms", "P3_S_Q_rms", "P4_S2_Q2_gqa", "P4a_S_Q_gqa", "k_rms", "k_within_outlier", "depth_first", "depth_edges"]:
        r = tables["k_degrade_from_k8v4"][p]
        rv = tables["v_degrade_from_k8v8"][p]
        print(
            f"    {p:16s} K|V4: rho={r['spearman_all']:+.3f} (int={r['spearman_interior']:+.3f}) "
            f"top25={r['top25_overlap']}/{r['top25_k']} top50={r['top50_recall']:.2f} | "
            f"V|K8: rho={rv['spearman_all']:+.3f}",
            flush=True,
        )

    out_slug = model_slug.replace(".", "_").replace("-", "_")
    out_path = BASELINES / f"j5_modern_rq1_rq2_{out_slug}_windows_x86_64.json"
    artifact = {
        "schema": "j5_modern_rq1_rq2_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "torch": torch.__version__,
            "threads": threads,
            "weight_dtype": dtype_name,
        },
        "model": {
            "slug": model_slug,
            "hf_id": spec["hf_id"],
            "family": spec["family"],
            "has_qk_norm": spec["has_qk_norm"],
            "num_total_layers": len(layers),
            "num_active_kv_layers": len(active_layers),
            "active_kv_layers": active_layers,
        },
        "calibration": {
            "file": str(CALIB_FILE.relative_to(ROOT)),
            "sha256": calib_sha,
            "tokens": int(calib_ids.shape[1]),
            "diagnostics": calib_diag,
        },
        "layer_metadata": layer_meta,
        "proxies": proxies,
        "evaluation": eval_res,
        "tables": tables,
        "subgroups": subgroups,
    }
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"  Wrote {out_path}", flush=True)

    del model, backbone, layers, tok
    gc.collect()
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3-1.7b", "smollm3-3b", "phi4-mini", "qwen3-4b", "gemma4-e2b"])
    ap.add_argument("--n-wiki", type=int, default=3)
    ap.add_argument("--n-code", type=int, default=3)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--n-pos", type=int, default=16)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--no-fast-bf16-compute", action="store_true")
    ap.add_argument("--skip-joint", action="store_true")
    args = ap.parse_args()

    for m in args.models:
        if m not in MODERN_MODELS:
            raise ValueError(f"Unknown model {m}; choose from {list(MODERN_MODELS)}")
        if not MODERN_MODELS[m]["dir"].exists():
            print(f"[SKIP] {m}: directory {MODERN_MODELS[m]['dir']} not found yet", flush=True)
            continue
        run_model(
            m,
            args.n_wiki,
            args.n_code,
            args.seq_len,
            args.n_pos,
            args.threads,
            fast_bf16_compute=not args.no_fast_bf16_compute,
            skip_joint=args.skip_joint,
        )


if __name__ == "__main__":
    main()
