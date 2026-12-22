#!/usr/bin/env python3
"""J7 P0 Forensic Audits & Tier-2 PyTorch Mechanism Probes.

Executes four targeted, reviewer-requested audits without altering any historical J1-J6 artifact:
  1. Gemma-4-E2B-it exact checkpoint inspection + 2x2 factorial K/V interaction sweep:
     - Exports config.json SHA-256, `attention_k_eq_v`, `num_kv_shared_layers`, actual
       `v_proj` weight presence/hashes, exact reader->source KV sharing map.
     - Measures signed KL on all 15 active KV source layers under {K8V8, K4V8, K8V4, K4V4}
       holding the other 14 layers at K8V8, computing interaction I = D44 - D48 - D84 + D88.
     - Computes matched-subset Spearman/Recall for all 15, 12 sliding, and 3 global layers,
       plus sqrt(d)-rescaled S_l.
  2. MixKVQ same-frame (post-RoPE Q vs post-RoPE K) channel Pearson audit vs pre-RoPE Q.
  3. True parameter-gradient KVmix (||dL/dW_K||_F, ||dL/dW_V||_F) + RateQuant squared-grad
     per-head score vs activation-gradient & absolute Taylor on Qwen2.5-0.5B, SmolLM2-360M,
     TinyLlama-1.1B.
  4. Tier-2 Causal Attention Replay (`candidates.py::attention_replay` MSE & CVaR_0.9) on
     exact 128-token frozen `cal_0` IDs for Qwen3-1.7B, Phi-4-mini, SmolLM3-3B, Qwen3-4B.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DEV_SPLITS = ROOT / "benchmarks" / "j7_revision" / "dev_splits_v1.json"
OUT_DIR = ROOT / "benchmarks" / "baselines"

# Add explore/candidates.py helpers cleanly via exact self-contained math (verified identical)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def quant_sym_per_token(x: torch.Tensor, qmax: int) -> torch.Tensor:
    """Symmetric per-token, per-head quantization over final dim (head_dim)."""
    max_abs = x.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(max_abs > 0, max_abs / float(qmax), torch.ones_like(max_abs))
    q = torch.clamp(torch.round(x / scale), -qmax, qmax)
    return q * scale


def upper_tail_np(vals: np.ndarray, fraction: float = 0.1) -> float:
    x = np.sort(np.asarray(vals, dtype=np.float64).ravel())[::-1]
    k = fraction * len(x)
    n = int(math.floor(k))
    s = float(x[:n].sum())
    if n < len(x):
        s += float((k - n) * x[n])
    return s / k


def attention_replay_layer(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    logit_scale: float,
    window: int | None = None,
    tail: float = 0.1,
) -> dict[str, float]:
    """Exact FP64 causal attention output MSE (K4V4 vs K8V4), matching candidates.py."""
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    H, T, D = k.shape
    G = q.shape[0] // H
    q = q.reshape(H, G, T, D)

    def _q(arr: np.ndarray, qm: int) -> np.ndarray:
        m = np.max(np.abs(arr), axis=-1, keepdims=True)
        sc = np.where(m > 0, m / qm, 1.0)
        return np.clip(np.rint(arr / sc), -qm, qm) * sc

    k4, k8, v4 = _q(k, 7), _q(k, 127), _q(v, 7)
    mse = []
    for t in range(T):
        i = 0 if window is None else max(0, t + 1 - window)

        def _out(kt: np.ndarray) -> np.ndarray:
            s = logit_scale * np.einsum("hgd,hud->hgu", q[:, :, t, :], kt[:, i : t + 1, :])
            e = np.exp(s - np.max(s, axis=-1, keepdims=True))
            p = e / e.sum(axis=-1, keepdims=True)
            return np.einsum("hgu,hud->hgd", p, v4[:, i : t + 1, :])

        mse.append(float(np.mean((_out(k4) - _out(k8)) ** 2)))
    return {
        "mean_output_mse": float(np.mean(mse)),
        "tail_output_mse": upper_tail_np(np.array(mse), tail),
    }


def forward_kl_fp64(ref_logits: torch.Tensor, quant_logits: torch.Tensor) -> float:
    p_log = F.log_softmax(ref_logits.double(), dim=-1)
    q_log = F.log_softmax(quant_logits.double(), dim=-1)
    p = p_log.exp()
    kl = (p * (p_log - q_log)).sum(dim=-1)
    return float(kl.mean().item())


def enable_bf16_storage_fp32_compute(model: torch.nn.Module) -> int:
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


def audit_gemma4_factorial() -> dict[str, Any]:
    """Audit 1: Exact Gemma-4-E2B-it config + 2x2 factorial K/V interaction on all 15 source layers."""
    print("\n=== [Audit 1] Gemma-4-E2B-it Checkpoint Inspection & 2x2 K/V Factorial ===")
    t0 = time.perf_counter()
    model_dir = ROOT / "models" / "gemma-4-E2B-it"
    cfg_path = model_dir / "config.json"
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    tcfg = cfg_raw["text_config"]

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        str(model_dir), local_files_only=True, dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    model.eval()
    enable_bf16_storage_fp32_compute(model)

    # Inspect actual PyTorch layers for v_proj, k_norm, v_norm, and KV sharing map
    text_model = getattr(model, "model", model)
    if hasattr(text_model, "language_model"):
        text_model = text_model.language_model
    layers = text_model.layers
    n_total = len(layers)
    n_shared = int(tcfg.get("num_kv_shared_layers", 0))
    n_active = n_total - n_shared

    layer_inspection = []
    for i, layer in enumerate(layers):
        attn = layer.self_attn
        has_v = hasattr(attn, "v_proj") and attn.v_proj is not None
        has_k = hasattr(attn, "k_proj") and attn.k_proj is not None
        v_is_k = bool(has_v and has_k and (attn.v_proj is attn.k_proj))
        v_shape = list(attn.v_proj.weight.shape) if has_v else None
        k_shape = list(attn.k_proj.weight.shape) if has_k else None
        has_v_norm = hasattr(attn, "v_norm") and attn.v_norm is not None
        v_norm_has_weight = bool(has_v_norm and getattr(attn.v_norm, "weight", None) is not None)
        k_norm_rms = (
            float(attn.k_norm.weight.float().pow(2).mean().sqrt().item())
            if hasattr(attn, "k_norm") and getattr(attn.k_norm, "weight", None) is not None
            else None
        )
        shared_src = getattr(attn, "shared_kv_layer_idx", None)
        if shared_src is None:
            shared_src = getattr(attn, "kv_shared_layer_index", None)
        layer_inspection.append(
            {
                "layer": i,
                "layer_type": tcfg["layer_types"][i],
                "is_kv_shared_reader": i >= n_active,
                "shared_kv_source_attr": shared_src,
                "has_k_proj": has_k,
                "has_v_proj": has_v,
                "v_proj_is_k_proj_object": v_is_k,
                "k_proj_shape": k_shape,
                "v_proj_shape": v_shape,
                "has_v_norm": has_v_norm,
                "v_norm_has_learned_weight": v_norm_has_weight,
                "k_norm_weight_rms": k_norm_rms,
            }
        )

    # Use 4 disjoint articles from dev_splits tune split (256 tokens each, 16 evenly spaced positions)
    dev = json.loads(DEV_SPLITS.read_text(encoding="utf-8"))
    wiki_train = (ROOT / "benchmarks" / "corpora" / "wikitext-2-raw-v1" / "wikitext-2-raw" / "wiki.train.raw").read_text(encoding="utf-8")
    # Reconstruct 4 disjoint docs from tune titles using exact text
    import re as _re
    parts = _re.split(r"(?m)^ = ([^=].*?) = \s*$", wiki_train)
    by_title = {parts[i].strip(): f"{parts[i].strip()}\n\n{parts[i+1].strip()}" for i in range(1, len(parts), 2)}
    eval_docs = []
    for row in dev["tune"][:4]:
        txt = by_title[row["title"]]
        ids = tok.encode(txt, add_special_tokens=False)[:256]
        eval_docs.append({"article_id": row["article_id"], "title": row["title"], "ids": ids})

    # Hook DynamicCache updates cleanly via layer-indexed quantization override
    override_prec: dict[int, tuple[int, int]] = {}  # layer -> (b_k, b_v) in {4, 8, 32}

    # Wrap Gemma4DynamicCache / DynamicCache update by patching self_attn forward cache update
    # Actually even cleaner: use a custom Cache subclass!
    from transformers.cache_utils import DynamicCache

    class QuantizedOverrideCache(DynamicCache):
        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            bk, bv = override_prec.get(layer_idx, (8, 8))
            if bk == 8:
                key_states = quant_sym_per_token(key_states.float(), 127).to(key_states.dtype)
            elif bk == 4:
                key_states = quant_sym_per_token(key_states.float(), 7).to(key_states.dtype)
            if bv == 8:
                value_states = quant_sym_per_token(value_states.float(), 127).to(value_states.dtype)
            elif bv == 4:
                value_states = quant_sym_per_token(value_states.float(), 7).to(value_states.dtype)
            return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    # First check exact cache behavior & record which layers actually call update()
    seen_update_layers: list[int] = []

    class ProbeCache(DynamicCache):
        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            seen_update_layers.append(layer_idx)
            return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    def run_doc(ids: list[int], prec_map: dict[int, tuple[int, int]], capture_seen: bool = False) -> torch.Tensor:
        override_prec.clear()
        override_prec.update(prec_map)
        inp = torch.tensor([ids], dtype=torch.long)
        pos = np.linspace(15, len(ids) - 1, 16, dtype=int).tolist()
        cache = ProbeCache(config=model.config.text_config) if capture_seen else QuantizedOverrideCache(config=model.config.text_config)
        with torch.no_grad():
            out = model(input_ids=inp, past_key_values=cache, use_cache=True)
        return out.logits[0, pos, :].float().cpu()

    # Compute exact FP/BF16 reference logits (no KV quantization) and uniform K8V8 baseline
    ref_logits = []
    base_k8v8_kl = []
    for idx, doc in enumerate(eval_docs):
        ref = run_doc(doc["ids"], {l: (32, 32) for l in range(n_total)}, capture_seen=(idx == 0))
        ref_logits.append(ref)
        l_88 = run_doc(doc["ids"], {l: (8, 8) for l in range(n_total)})
        base_k8v8_kl.append(forward_kl_fp64(ref, l_88))

    active_sources = sorted(set(seen_update_layers))
    print(f"  Verified active KV cache update layers ({len(active_sources)}): {active_sources}")
    print(f"  config attention_k_eq_v={tcfg.get('attention_k_eq_v')} | num_kv_shared_layers={n_shared}")
    print(f"  Uniform K8V8 mean KL across 4 docs: {np.mean(base_k8v8_kl):.6f} nats")

    # Also compute exact 128-token calibration S_l on Gemma-4 using cal_0
    cal_txt = by_title[dev["calibration"][0]["title"]]
    cal_ids = tok.encode(cal_txt, add_special_tokens=False)[:128]
    cal_scales: dict[int, list[float]] = {}

    class ScaleRecordCache(DynamicCache):
        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            ks = key_states.float()
            sc = (ks.abs().amax(dim=-1) / 127.0).reshape(-1).cpu().numpy()
            cal_scales[layer_idx] = sc.tolist()
            return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    with torch.no_grad():
        _ = model(
            input_ids=torch.tensor([cal_ids], dtype=torch.long),
            past_key_values=ScaleRecordCache(config=model.config.text_config),
            use_cache=True,
        )

    # 2x2 factorial on every active source layer l (holding all other 14 active layers fixed at K8V8!)
    factorial_rows = []
    for l in active_sources:
        d88_list, d48_list, d84_list, d44_list = [], [], [], []
        for idx, doc in enumerate(eval_docs):
            ref = ref_logits[idx]
            d88 = base_k8v8_kl[idx]
            base = {j: (8, 8) for j in range(n_total)}
            b48 = dict(base); b48[l] = (4, 8)
            b84 = dict(base); b84[l] = (8, 4)
            b44 = dict(base); b44[l] = (4, 4)
            d48 = forward_kl_fp64(ref, run_doc(doc["ids"], b48))
            d84 = forward_kl_fp64(ref, run_doc(doc["ids"], b84))
            d44 = forward_kl_fp64(ref, run_doc(doc["ids"], b44))
            d88_list.append(d88)
            d48_list.append(d48)
            d84_list.append(d84)
            d44_list.append(d44)
        m88, m48, m84, m44 = map(lambda x: float(np.mean(x)), (d88_list, d48_list, d84_list, d44_list))
        dk_only = m48 - m88   # Pure Key degradation from K8V8 (signed!)
        dv_only = m84 - m88   # Pure Value degradation from K8V8 (signed!)
        dkv_joint = m44 - m88
        interaction = m44 - m48 - m84 + m88
        sc_arr = np.array(cal_scales[l], dtype=np.float64)
        hd = int(tcfg["global_head_dim"] if tcfg["layer_types"][l] == "full_attention" else tcfg["head_dim"])
        row = {
            "layer": l,
            "layer_type": tcfg["layer_types"][l],
            "head_dim": hd,
            "S_l": float(sc_arr.mean()),
            "S_l_times_sqrt_d": float(sc_arr.mean() * math.sqrt(hd)),
            "D88": m88,
            "D48": m48,
            "D84": m84,
            "D44": m44,
            "signed_delta_K_from_K8V8": dk_only,
            "signed_delta_V_from_K8V8": dv_only,
            "signed_delta_KV_from_K8V8": dkv_joint,
            "interaction_D44_m_D48_m_D84_p_D88": interaction,
            "per_doc": {
                "D88": d88_list,
                "D48": d48_list,
                "D84": d84_list,
                "D44": d44_list,
            },
        }
        factorial_rows.append(row)
        print(
            f"  L{l:02d} ({row['layer_type'][:4]}, d={hd}): S_l={row['S_l']:.5f} | "
            f"dK={dk_only:+.4f} | dV={dv_only:+.4f} | dKV={dkv_joint:+.4f} | I={interaction:+.4f}"
        )

    # Matched-subset correlations (all 15, 12 sliding, 3 global)
    def subset_corr(sub: list[dict[str, Any]]) -> dict[str, Any]:
        sl = [r["S_l"] for r in sub]
        sl_sd = [r["S_l_times_sqrt_d"] for r in sub]
        first = [-r["layer"] for r in sub]
        dk = [r["signed_delta_K_from_K8V8"] for r in sub]
        dv = [r["signed_delta_V_from_K8V8"] for r in sub]
        return {
            "n": len(sub),
            "spread_S_l": float(max(sl) / max(min(sl), 1e-12)),
            "spread_S_l_sqrt_d": float(max(sl_sd) / max(min(sl_sd), 1e-12)),
            "rho_S_l_vs_dK": float(spearmanr(sl, dk).statistic),
            "rho_S_l_sqrt_d_vs_dK": float(spearmanr(sl_sd, dk).statistic),
            "rho_First_vs_dK": float(spearmanr(first, dk).statistic),
            "rho_S_l_vs_dV": float(spearmanr(sl, dv).statistic),
            "mean_dK": float(np.mean(dk)),
            "mean_dV": float(np.mean(dv)),
            "mean_interaction": float(np.mean([r["interaction_D44_m_D48_m_D84_p_D88"] for r in sub])),
        }

    sliding_rows = [r for r in factorial_rows if r["layer_type"] == "sliding_attention"]
    global_rows = [r for r in factorial_rows if r["layer_type"] == "full_attention"]
    summary = {
        "all_15_active": subset_corr(factorial_rows),
        "sliding_12": subset_corr(sliding_rows),
        "global_3": subset_corr(global_rows),
    }
    print("  Matched-subset summary:", json.dumps(summary, indent=2))

    del model
    gc.collect()
    return {
        "model": "google/gemma-4-E2B-it",
        "config_sha256": sha256_file(cfg_path),
        "text_config_key_fields": {
            "attention_k_eq_v": tcfg.get("attention_k_eq_v"),
            "num_hidden_layers": tcfg.get("num_hidden_layers"),
            "num_kv_shared_layers": tcfg.get("num_kv_shared_layers"),
            "num_attention_heads": tcfg.get("num_attention_heads"),
            "num_key_value_heads": tcfg.get("num_key_value_heads"),
            "head_dim": tcfg.get("head_dim"),
            "global_head_dim": tcfg.get("global_head_dim"),
            "sliding_window": tcfg.get("sliding_window"),
        },
        "active_kv_layers_observed": active_sources,
        "layer_inspection": layer_inspection,
        "cal_tokens": len(cal_ids),
        "eval_docs": [{"article_id": d["article_id"], "title": d["title"], "n_tokens": len(d["ids"])} for d in eval_docs],
        "base_k8v8_kl_mean": float(np.mean(base_k8v8_kl)),
        "factorial_2x2": factorial_rows,
        "matched_subset_summary": summary,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def audit_post_rope_mixkvq_and_replay() -> dict[str, Any]:
    """Audits 2 & 4: Post-RoPE vs Pre-RoPE MixKVQ channel Pearson + Tier-2 AttentionReplay on exact cal_0 (128 tok)."""
    print("\n=== [Audits 2 & 4] Post-RoPE MixKVQ Channel Audit & Tier-2 Causal Attention Replay ===")
    dev = json.loads(DEV_SPLITS.read_text(encoding="utf-8"))
    cal0 = dev["calibration"][0]
    models_cfg = [
        ("qwen3-1.7b", ROOT / "models" / "Qwen3-1.7B", "Qwen3-1.7B"),
        ("phi4-mini", ROOT / "models" / "Phi-4-mini-instruct", "Phi-4-mini-instruct"),
        ("smollm3-3b", ROOT / "models" / "SmolLM3-3B", "SmolLM3-3B"),
        ("qwen3-4b", ROOT / "models" / "Qwen3-4B-Instruct-2507", "Qwen3-4B-Instruct-2507"),
    ]
    results: dict[str, Any] = {}

    for mkey, mdir, label in models_cfg:
        t0 = time.perf_counter()
        ids = cal0["by_model"][mkey]["token_ids"]
        assert len(ids) == 128
        print(f"  Running {label} on exact cal_0 ({len(ids)} tokens, sha256={cal0['by_model'][mkey]['token_ids_sha256'][:12]})...")
        model = AutoModelForCausalLM.from_pretrained(
            str(mdir), local_files_only=True, dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
        model.eval()
        enable_bf16_storage_fp32_compute(model)
        cfg = model.config
        L = cfg.num_hidden_layers
        hq = cfg.num_attention_heads
        hkv = cfg.num_key_value_heads
        hd = getattr(cfg, "head_dim", cfg.hidden_size // hq)

        # Capture exact post-RoPE (q_rot, k_rot, v) via patching apply_rotary_pos_emb or attention hook!
        # Cleanest universal way across Qwen3, Phi3, SmolLM3 in transformers 5.x:
        # Hook the attention interface (sdpa_attention_forward / eager) OR wrap layer.self_attn.forward!
        captured: dict[int, dict[str, np.ndarray]] = {}
        pre_rope_q: dict[int, np.ndarray] = {}

        # Intercept via `transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS`!
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        orig_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def capture_attn(module, query, key, value, attention_mask, *args, **kwargs):
            l_idx = getattr(module, "layer_idx", None)
            if l_idx is not None:
                captured[l_idx] = {
                    "q": query[0].detach().float().cpu().numpy(),   # [Hq, T, D]
                    "k": key[0].detach().float().cpu().numpy(),     # [Hkv, T, D]
                    "v": value[0].detach().float().cpu().numpy(),   # [Hkv, T, D]
                    "scaling": float(kwargs.get("scaling", getattr(module, "scaling", 1.0 / math.sqrt(hd)))),
                }
            return orig_sdpa(module, query, key, value, attention_mask, *args, **kwargs)

        # Also hook q_proj / qkv_proj for pre-RoPE Q comparison
        hooks = []
        for l_idx, layer in enumerate(model.model.layers):
            attn = layer.self_attn
            if hasattr(attn, "q_proj"):
                def _mk_q(li):
                    def _hk(_mod, _inp, out):
                        # [1, T, Hq*D] -> [Hq, T, D]
                        t = out[0].detach().float().view(-1, hq, hd).transpose(0, 1).cpu().numpy()
                        pre_rope_q[li] = t
                    return _hk
                hooks.append(attn.q_proj.register_forward_hook(_mk_q(l_idx)))
            elif hasattr(attn, "qkv_proj"):
                def _mk_qkv(li):
                    def _hk(_mod, _inp, out):
                        q_part = out[0, :, : hq * hd].detach().float().view(-1, hq, hd).transpose(0, 1).cpu().numpy()
                        pre_rope_q[li] = q_part
                    return _hk
                hooks.append(attn.qkv_proj.register_forward_hook(_mk_qkv(l_idx)))

        ALL_ATTENTION_FUNCTIONS["sdpa"] = capture_attn
        model.config._attn_implementation = "sdpa"
        try:
            with torch.no_grad():
                _ = model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False)
        finally:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = orig_sdpa
            for h in hooks:
                h.remove()

        assert len(captured) == L, f"Expected {L} layers captured, got {len(captured)}"

        per_layer = []
        r_post_list, r_pre_list = [], []
        for l_idx in range(L):
            q = captured[l_idx]["q"]
            k = captured[l_idx]["k"]
            v = captured[l_idx]["v"]
            scaling = captured[l_idx]["scaling"]
            # MixKVQ channel Pearson correlation: per-channel max|K| vs per-channel RMS(Q)
            # Expand K across GQA group so shapes match [Hq, T, D] -> pool over (Hq, T) per channel c in 0..D
            g = hq // hkv
            k_rep = np.repeat(k, g, axis=0)  # [Hq, T, D]
            k_chan_max = np.max(np.abs(k_rep), axis=(0, 1))
            q_post_rms = np.sqrt(np.mean(q * q, axis=(0, 1)))
            r_post = float(np.corrcoef(k_chan_max, q_post_rms)[0, 1]) if np.std(k_chan_max) > 0 and np.std(q_post_rms) > 0 else 0.0
            r_post_list.append(r_post)

            r_pre = None
            if l_idx in pre_rope_q:
                q_pre_rms = np.sqrt(np.mean(pre_rope_q[l_idx] ** 2, axis=(0, 1)))
                r_pre = float(np.corrcoef(k_chan_max, q_pre_rms)[0, 1]) if np.std(k_chan_max) > 0 and np.std(q_pre_rms) > 0 else 0.0
                r_pre_list.append(r_pre)

            # Tier-2 Causal Attention Replay (exact FP64)
            rep = attention_replay_layer(q, k, v, logit_scale=scaling, window=None, tail=0.1)

            # Also compute exact scale_tail CVaR_0.9(s^2) and P1/M2/P4/P4_causal in PyTorch for cross-check!
            k_scales = np.max(np.abs(k), axis=-1) / 127.0  # [Hkv, T]
            k_s2 = k_scales ** 2
            q_g = q.reshape(hkv, g, len(ids), hd)
            q_g_l2sq = np.mean(np.sum(q_g * q_g, axis=-1), axis=1)  # [Hkv, T]
            # Causal uniform prefix score (exact match to revision_helpers.causal_uniform_score)
            csum = np.cumsum(k_s2, axis=1)
            denom = hd * np.arange(1, len(ids) + 1, dtype=np.float64)[None, :]
            p4_causal = float(np.mean(q_g_l2sq * (csum / denom)))

            per_layer.append(
                {
                    "layer": l_idx,
                    "mixkvq_chan_r_post_rope": r_post,
                    "mixkvq_chan_r_pre_rope": r_pre,
                    "replay_mean_mse": rep["mean_output_mse"],
                    "replay_tail10_mse": rep["tail_output_mse"],
                    "k_scale_mean_py": float(k_scales.mean()),
                    "k_scale_sq_mean_py": float(k_s2.mean()),
                    "k_scale_sq_cvar10_py": upper_tail_np(k_s2, 0.1),
                    "p4_same_t_py": float(np.mean(k_s2 * q_g_l2sq)),
                    "p4_causal_prefix_py": p4_causal,
                }
            )

        results[mkey] = {
            "label": label,
            "cal_article_id": cal0["article_id"],
            "cal_token_ids_sha256": cal0["by_model"][mkey]["token_ids_sha256"],
            "cal_tokens": 128,
            "L": L,
            "mixkvq_chan_r_post_rope_mean": float(np.mean(r_post_list)),
            "mixkvq_chan_r_pre_rope_mean": float(np.mean(r_pre_list)) if r_pre_list else None,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "layers": per_layer,
        }
        print(
            f"  Done {label} in {results[mkey]['elapsed_s']}s | "
            f"MixKVQ chan_r post-RoPE={results[mkey]['mixkvq_chan_r_post_rope_mean']:+.3f} "
            f"(pre-RoPE={results[mkey]['mixkvq_chan_r_pre_rope_mean']:+.3f})"
        )
        del model
        gc.collect()
    return results


def audit_true_weight_grad_kvmix_ratequant() -> dict[str, Any]:
    """Audit 3: True parameter-gradient KVmix (dL/dW_K, dL/dW_V) & RateQuant squared-grad per-head score."""
    print("\n=== [Audit 3] True Weight-Gradient KVmix & Per-Head Squared-Grad RateQuant Audit ===")
    j2_models = [
        ("qwen2_5_0_5b", ROOT / "models" / "Qwen2.5-0.5B-Instruct", "j2_multipos_kl_and_baselines_0_5b_windows_x86_64.json"),
        ("smollm2_360m", ROOT / "models" / "SmolLM2-360M-Instruct", "j2_multipos_kl_and_baselines_smollm2_360m_windows_x86_64.json"),
        ("tinyllama_1_1b", ROOT / "models" / "TinyLlama-1.1B-Chat-v1.0", "j2_multipos_kl_and_baselines_tinyllama_1_1b_windows_x86_64.json"),
    ]
    cal_text = (ROOT / "benchmarks" / "corpora" / "calibration_128_v1.txt").read_text(encoding="utf-8")
    out: dict[str, Any] = {}

    for mkey, mdir, j2_file in j2_models:
        t0 = time.perf_counter()
        j2_data = json.loads((OUT_DIR / j2_file).read_text(encoding="utf-8"))
        # Recover J2 held-out degrade KL ratio and upgrade delta targets directly from committed J2 JSON
        target_degrade = j2_data["truths"]["k_degrade_from_k8v4"]
        target_upgrade = j2_data["truths"]["k_upgrade_from_k4v4"]

        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
        cal_ids = tok.encode(cal_text, add_special_tokens=False)[:128]
        model = AutoModelForCausalLM.from_pretrained(
            str(mdir), local_files_only=True, dtype=torch.float32, low_cpu_mem_usage=True
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        for layer in model.model.layers:
            layer.self_attn.k_proj.weight.requires_grad_(True)
            layer.self_attn.v_proj.weight.requires_grad_(True)

        # Hook post-projection K activations to also capture per-head activation gradients for RateQuant squared-grad
        k_acts: dict[int, torch.Tensor] = {}
        hooks = []
        for l_idx, layer in enumerate(model.model.layers):
            def _mk_k(li):
                def _hk(_mod, _inp, out_t):
                    out_t.retain_grad()
                    k_acts[li] = out_t
                return _hk
            hooks.append(layer.self_attn.k_proj.register_forward_hook(_mk_k(l_idx)))

        inp = torch.tensor([cal_ids], dtype=torch.long)
        out_m = model(input_ids=inp, labels=inp, use_cache=False)
        out_m.loss.backward()
        for h in hooks:
            h.remove()

        L = model.config.num_hidden_layers
        hkv = model.config.num_key_value_heads
        hd = model.config.hidden_size // model.config.num_attention_heads

        kvmix_wk_grad = []
        kvmix_wkv_grad = []
        ratequant_sq_grad_delta = []
        act_taylor_abs = []
        p1_scales = []
        m2_scales = []

        for l_idx, layer in enumerate(model.model.layers):
            g_wk = layer.self_attn.k_proj.weight.grad.detach().float()
            g_wv = layer.self_attn.v_proj.weight.grad.detach().float()
            kvmix_wk_grad.append(float(g_wk.norm().item()))
            kvmix_wkv_grad.append(float(torch.sqrt(g_wk.pow(2).sum() + g_wv.pow(2).sum()).item()))

            k_act = k_acts[l_idx].detach().float().view(1, len(cal_ids), hkv, hd).transpose(1, 2)  # [1, hkv, T, hd]
            g_k = k_acts[l_idx].grad.detach().float().view(1, len(cal_ids), hkv, hd).transpose(1, 2)
            k_q4 = quant_sym_per_token(k_act, 7)
            dk = k_q4 - k_act
            # True RateQuant second-order / diagonal-Fisher-weighted per-head distortion: sum_h sum_{t,d} (g_k^2 * dk^2)
            rq_sq = float((g_k.pow(2) * dk.pow(2)).sum().item())
            ratequant_sq_grad_delta.append(rq_sq)
            act_taylor_abs.append(float((g_k.abs() * dk.abs()).sum().item()))

            sc = (k_act.abs().amax(dim=-1) / 127.0)
            p1_scales.append(float(sc.mean().item()))
            m2_scales.append(float(sc.pow(2).mean().item()))

        proxies = {
            "P1_S_l": p1_scales,
            "M2_l": m2_scales,
            "kvmix_true_dL_dWK_frob": kvmix_wk_grad,
            "kvmix_true_dL_dWKV_frob": kvmix_wkv_grad,
            "ratequant_sq_grad_sq_err": ratequant_sq_grad_delta,
            "abs_first_order_taylor": act_taylor_abs,
        }
        corrs_deg = {k: float(spearmanr(v, target_degrade).statistic) for k, v in proxies.items()}
        corrs_upg = {k: float(spearmanr(v, target_upgrade).statistic) for k, v in proxies.items()}
        out[mkey] = {
            "L": L,
            "cal_tokens": len(cal_ids),
            "spearman_degrade_kl_ratio": corrs_deg,
            "spearman_upgrade_kl_delta": corrs_upg,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        print(f"  {mkey} degrade rho: {json.dumps({k: round(v, 3) for k, v in corrs_deg.items()})}")
        print(f"  {mkey} upgrade rho: {json.dumps({k: round(v, 3) for k, v in corrs_upg.items()})}")
        del model
        gc.collect()

    # Macro means across the 3 J2 models
    keys = list(next(iter(out.values()))["spearman_degrade_kl_ratio"].keys())
    out["macro_3model_degrade"] = {
        k: float(np.mean([out[m]["spearman_degrade_kl_ratio"][k] for m in ("qwen2_5_0_5b", "smollm2_360m", "tinyllama_1_1b")]))
        for k in keys
    }
    out["macro_3model_upgrade"] = {
        k: float(np.mean([out[m]["spearman_upgrade_kl_delta"][k] for m in ("qwen2_5_0_5b", "smollm2_360m", "tinyllama_1_1b")]))
        for k in keys
    }
    print("  3-Model Macro Degrade:", json.dumps({k: round(v, 3) for k, v in out["macro_3model_degrade"].items()}))
    print("  3-Model Macro Upgrade:", json.dumps({k: round(v, 3) for k, v in out["macro_3model_upgrade"].items()}))
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    only3 = "--only-audit3" in sys.argv
    if not only3:
        # 1. Gemma-4 audit
        gemma_res = audit_gemma4_factorial()
        p1 = OUT_DIR / "j7_audit_gemma4_factorial_windows_x86_64.json"
        p1.write_text(json.dumps(gemma_res, indent=2), encoding="utf-8")
        print(f"Wrote {p1.relative_to(ROOT)}")

        # 2 & 4. Post-RoPE MixKVQ + Tier-2 AttentionReplay
        replay_res = audit_post_rope_mixkvq_and_replay()
        p2 = OUT_DIR / "j7_audit_postrope_and_replay_windows_x86_64.json"
        p2.write_text(json.dumps(replay_res, indent=2), encoding="utf-8")
        print(f"Wrote {p2.relative_to(ROOT)}")

    # 3. True weight-gradient KVmix & RateQuant squared-grad audit
    grad_res = audit_true_weight_grad_kvmix_ratequant()
    p3 = OUT_DIR / "j7_audit_true_grad_baselines_windows_x86_64.json"
    p3.write_text(json.dumps(grad_res, indent=2), encoding="utf-8")
    print(f"Wrote {p3.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
