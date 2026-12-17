#!/usr/bin/env python3
"""P2-MultiPos & Baselines — Disjoint Calibration vs Multi-Position Held-Out KL + Gradient/ARKV Baselines.

Directly addresses Audit Pages 4, 5, 6, and 9:
  1. Strict calibration/evaluation split:
     - ALL proxies (metadata scales S_l, M_2(l), Key RMS, within-token & layer outlier,
       Q/V norms, ARKV causal attention stats + Eq.6 composite score, AND backward-pass
       gradient baselines: KVmix-style ||grad_K||, ||grad_KV||, RateQuant-style first-order
       Taylor |grad_K * ΔK| and second-order Fisher (grad_K * ΔK)^2) are computed STRICTLY
       on the disjoint 128-token `wiki.valid.raw` calibration prompt (`calibration_128_v1.txt`).
  2. Held-out multi-position, multi-domain KL ground truth:
     - Evaluated across 12 fresh held-out documents from 2 distinct domains
       (6 non-overlapping `wiki.test.raw` excerpts + 6 repository source/doc excerpts,
       strictly disjoint from calibration), averaging exact FP64 log-softmax KL across
       M=16 evenly-spaced positions per document (= 192 logit distributions per layer!).
  3. Measured in BOTH directions on the exact same held-out documents:
     - `k_degrade_from_k8v4`: degrade ONLY layer l from K8V4 -> K4V4 (conditional on K8V4)
     - `k_upgrade_from_k4v4`: upgrade ONLY layer l from K4V4 -> K8V4 (conditional on K4V4 —
       directly checks Audit Page 5's concern whether layer interactions invert rankings!)
     - `joint_degrade_from_k8v8`: degrade ONLY layer l from K8V8 -> K4V4
  4. Reports:
     - Spearman rho across all L layers AND interior layers only (excluding L0 & L-1)
     - Top-k overlap / recall at k = L/4 and k = L/2
     - Depth-heuristic baselines (reverse depth `-l`, edge distance)
     - Exact wall-clock calibration time for metadata-only vs attention-stats vs gradient pass!

Outputs:
  benchmarks/baselines/j2_multipos_kl_and_baselines_<model>_windows_x86_64.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
from probe_attention_proxies import _attention_stats  # noqa: E402
from probe_causal_chain import (  # noqa: E402
    CALIB_FILE,
    MODELS,
    _git_commit,
    exact_multi_pos_kl_fp64,
    quantize_per_token_per_head_sym,
    spearman,
)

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


def load_heldout_docs(n_wiki: int = 6, n_code: int = 6) -> list[dict]:
    """Load 12 strictly disjoint held-out documents across 2 domains (WikiText-2 test + Rust/docs)."""
    docs: list[dict] = []
    raw_wiki = WIKI_TEST.read_text(encoding="utf-8")
    # Take chunks starting at char 100,000 (completely disjoint from wiki.valid.raw AND segments 0..4)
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


class ScheduleCache(DynamicCache):
    """Applies per-layer (K_qmax, V_qmax) symmetric per-token, per-head quantization."""

    def __init__(self, layer_qmax: dict[int, tuple[float | None, float | None]]):
        super().__init__()
        self.layer_qmax = layer_qmax

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        kq, vq = self.layer_qmax.get(layer_idx, (None, None))
        if kq is not None:
            key_states = quantize_per_token_per_head_sym(key_states, qmax=kq)
        if vq is not None:
            value_states = quantize_per_token_per_head_sym(value_states, qmax=vq)
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)


class GradCaptureCache(DynamicCache):
    """Captures post-RoPE K and V with `retain_grad()` for backward-pass sensitivity proxies."""

    def __init__(self):
        super().__init__()
        self.k_tensors: dict[int, torch.Tensor] = {}
        self.v_tensors: dict[int, torch.Tensor] = {}

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if key_states.requires_grad:
            key_states.retain_grad()
        if value_states.requires_grad:
            value_states.retain_grad()
        self.k_tensors[layer_idx] = key_states
        self.v_tensors[layer_idx] = value_states
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)


def _zscore(vals: list[float]) -> list[float]:
    m = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
    if sd < 1e-12:
        return [0.0 for _ in vals]
    return [(v - m) / sd for v in vals]


def measure_all_proxies(model, calib_ids: torch.Tensor) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Measure metadata, activation, causal ARKV + Eq.6 composite, and gradient proxies on calib_ids."""
    L = len(model.model.layers)
    timings_ms: dict[str, float] = {}

    # 1. Forward pass with eager attentions (for ARKV + Q/V norms + metadata scales)
    q_norms = [0.0] * L
    v_norms = [0.0] * L
    attn_stats: dict[int, dict] = {}
    hooks = []

    def reg_hooks(l_idx: int):
        attn_mod = model.model.layers[l_idx].self_attn

        def h_q(_m, _i, out):
            x = out.detach().to(torch.float32)
            q_norms[l_idx] = float(torch.sqrt(torch.mean(x * x)).item())

        def h_v(_m, _i, out):
            x = out.detach().to(torch.float32)
            v_norms[l_idx] = float(torch.sqrt(torch.mean(x * x)).item())

        def h_attn(_m, _i, out):
            if isinstance(out, tuple) and len(out) >= 2 and out[1] is not None:
                attn_stats[l_idx] = _attention_stats(out[1])

        hooks.append(attn_mod.q_proj.register_forward_hook(h_q))
        hooks.append(attn_mod.v_proj.register_forward_hook(h_v))
        hooks.append(attn_mod.register_forward_hook(h_attn))

    for l_idx in range(L):
        reg_hooks(l_idx)

    t0 = time.perf_counter()
    cache = DynamicCache()
    with torch.no_grad():
        _ = model(input_ids=calib_ids, past_key_values=cache, use_cache=True, output_attentions=True)
    timings_ms["eager_attn_forward_ms"] = (time.perf_counter() - t0) * 1000.0
    for h in hooks:
        h.remove()

    # Extract post-RoPE K from cache
    s_l = []
    m2_l = []
    k_rms = []
    within_out = []
    layer_out = []
    for l_idx in range(L):
        k = cache.layers[l_idx].keys.detach().to(torch.float32) if hasattr(cache, "layers") else cache.key_cache[l_idx].detach().to(torch.float32)
        max_th = k.abs().amax(dim=-1)  # [1, H_kv, T]
        sc = torch.where(max_th > 0.0, max_th / 127.0, torch.ones_like(max_th))
        s_l.append(float(sc.mean().item()))
        m2_l.append(float((sc * sc).mean().item()))
        rms_all = float(torch.sqrt(torch.mean(k * k)).item())
        k_rms.append(rms_all)
        rms_th = torch.sqrt(torch.mean(k * k, dim=-1)).clamp(min=1e-12)
        within_out.append(float((max_th / rms_th).mean().item()))
        layer_out.append(float(k.abs().max().item() / max(rms_all, 1e-12)))

    # Causal ARKV stats + Eq. 6 composite (z-scored sum of entropy + variance + kurtosis,
    # plus entropy - variance - kurtosis since higher entropy / lower concentration corresponds to spread)
    ent_mean = [attn_stats[l]["attn_entropy_mean"] for l in range(L)]
    ent_max = [attn_stats[l]["attn_entropy_max"] for l in range(L)]
    var_mean = [attn_stats[l]["attn_variance_mean"] for l in range(L)]
    var_max = [attn_stats[l]["attn_variance_max"] for l in range(L)]
    kurt_mean = [attn_stats[l]["attn_kurtosis_mean"] for l in range(L)]
    kurt_max = [attn_stats[l]["attn_kurtosis_max"] for l in range(L)]
    arkv_comp_sum = [a + b + c for a, b, c in zip(_zscore(ent_mean), _zscore(var_mean), _zscore(kurt_mean))]
    arkv_comp_spread = [a - b - c for a, b, c in zip(_zscore(ent_mean), _zscore(var_mean), _zscore(kurt_mean))]

    # 2. Backward-pass gradient baselines (KVmix / RateQuant style) on exact same 128-tok prompt
    t_g0 = time.perf_counter()
    model.zero_grad(set_to_none=True)
    for p in model.parameters():
        p.requires_grad_(False)
    # Enable gradient on input embeddings so post-RoPE K/V carry exact LM-loss gradients!
    emb_hook_tensors = []

    def enable_emb_grad(_m, _i, out):
        out_g = out.detach().requires_grad_(True)
        emb_hook_tensors.append(out_g)
        return out_g

    h_emb = model.model.embed_tokens.register_forward_hook(enable_emb_grad)
    gcache = GradCaptureCache()
    out_g = model(input_ids=calib_ids, past_key_values=gcache, use_cache=True)
    h_emb.remove()
    logits = out_g.logits[:, :-1, :].contiguous()
    targets = calib_ids[:, 1:].contiguous()
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
    loss.backward()
    timings_ms["gradient_fwd_bwd_ms"] = (time.perf_counter() - t_g0) * 1000.0

    grad_k_norm = []
    grad_v_norm = []
    grad_kv_norm = []
    taylor_k = []
    fisher_k = []
    for l_idx in range(L):
        kt = gcache.k_tensors[l_idx]
        vt = gcache.v_tensors[l_idx]
        gk = kt.grad.detach().to(torch.float32)
        gv = vt.grad.detach().to(torch.float32)
        k_val = kt.detach().to(torch.float32)
        dk = quantize_per_token_per_head_sym(k_val, qmax=7.0) - k_val
        gnk = float(torch.linalg.vector_norm(gk).item())
        gnv = float(torch.linalg.vector_norm(gv).item())
        grad_k_norm.append(gnk)
        grad_v_norm.append(gnv)
        grad_kv_norm.append(gnk + gnv)
        taylor_k.append(float(torch.sum(torch.abs(gk * dk)).item()))
        fisher_k.append(float(torch.sum((gk * dk) ** 2).item()))

    proxies = {
        "S_l": s_l,
        "M2_l": m2_l,
        "key_rms": k_rms,
        "within_token_outlier": within_out,
        "layer_outlier": layer_out,
        "q_norm": q_norms,
        "v_norm": v_norms,
        "qk_norm_product": [q * k for q, k in zip(q_norms, k_rms)],
        "attn_entropy_mean": ent_mean,
        "attn_entropy_max": ent_max,
        "attn_variance_mean": var_mean,
        "attn_variance_max": var_max,
        "attn_kurtosis_mean": kurt_mean,
        "attn_kurtosis_max": kurt_max,
        "arkv_composite_sum": arkv_comp_sum,
        "arkv_composite_spread": arkv_comp_spread,
        "grad_k_norm_kvmix": grad_k_norm,
        "grad_v_norm": grad_v_norm,
        "grad_kv_norm": grad_kv_norm,
        "taylor_k_ratequant": taylor_k,
        "fisher_k_diag": fisher_k,
        "depth_first": [float(-l) for l in range(L)],
        "depth_edges": [float(-min(l, L - 1 - l)) for l in range(L)],
    }
    return proxies, timings_ms


def measure_heldout_multipos_kl(model, tok, docs: list[dict], doc_tokens: int, n_positions: int) -> dict:
    """Measure multi-position KL across 12 held-out docs in BOTH degrade & upgrade directions."""
    L = len(model.model.layers)
    degrade_k_given_v4_per_doc: list[list[float]] = []  # D(K4V4 at l | K8V4 elsewhere) - D(all K8V4)
    upgrade_k_from_k4v4_per_doc: list[list[float]] = []  # D(all K4V4) - D(K8V4 at l | K4V4 elsewhere)
    joint_degrade_per_doc: list[list[float]] = []        # D(K4V4 at l | K8V8 elsewhere) / D(all K8V8)
    doc_meta = []

    for d_idx, doc in enumerate(docs):
        ids = tok.encode(doc["text"], add_special_tokens=False)[:doc_tokens]
        if len(ids) < 64:
            continue
        t_len = len(ids)
        input_ids = torch.tensor([ids], dtype=torch.long)
        pos_start = min(16, t_len - 1)
        positions = sorted({
            pos_start + int(round(i * (t_len - 1 - pos_start) / max(n_positions - 1, 1)))
            for i in range(n_positions)
        })

        with torch.no_grad():
            ref_logits = model(input_ids=input_ids, use_cache=False).logits[0].detach()
            # Baselines: all K8V8, all K8V4, all K4V4
            base_k8v8 = model(
                input_ids=input_ids,
                past_key_values=ScheduleCache({i: (127.0, 127.0) for i in range(L)}),
                use_cache=True,
            ).logits[0].detach()
            base_k8v4 = model(
                input_ids=input_ids,
                past_key_values=ScheduleCache({i: (127.0, 7.0) for i in range(L)}),
                use_cache=True,
            ).logits[0].detach()
            base_k4v4 = model(
                input_ids=input_ids,
                past_key_values=ScheduleCache({i: (7.0, 7.0) for i in range(L)}),
                use_cache=True,
            ).logits[0].detach()

            kl_k8v8 = exact_multi_pos_kl_fp64(ref_logits, base_k8v8, positions)["mean_kl"]
            kl_k8v4 = exact_multi_pos_kl_fp64(ref_logits, base_k8v4, positions)["mean_kl"]
            kl_k4v4 = exact_multi_pos_kl_fp64(ref_logits, base_k4v4, positions)["mean_kl"]

            deg_k_v4 = []
            upg_k_v4 = []
            deg_joint = []
            for l in range(L):
                # 1. Degrade K at layer l (K8V4 -> K4V4 at l, rest K8V4)
                cfg_dk = {i: (7.0 if i == l else 127.0, 7.0) for i in range(L)}
                lg_dk = model(input_ids=input_ids, past_key_values=ScheduleCache(cfg_dk), use_cache=True).logits[0].detach()
                kl_dk = exact_multi_pos_kl_fp64(ref_logits, lg_dk, positions)["mean_kl"]
                deg_k_v4.append(kl_dk / max(kl_k8v4, 1e-12))

                # 2. Upgrade K at layer l (K4V4 -> K8V4 at l, rest K4V4) -> higher reduction = more valuable
                cfg_uk = {i: (127.0 if i == l else 7.0, 7.0) for i in range(L)}
                lg_uk = model(input_ids=input_ids, past_key_values=ScheduleCache(cfg_uk), use_cache=True).logits[0].detach()
                kl_uk = exact_multi_pos_kl_fp64(ref_logits, lg_uk, positions)["mean_kl"]
                upg_k_v4.append(kl_k4v4 - kl_uk)

                # 3. Joint degrade at layer l (K8V8 -> K4V4 at l, rest K8V8)
                cfg_dj = {i: ((7.0, 7.0) if i == l else (127.0, 127.0)) for i in range(L)}
                lg_dj = model(input_ids=input_ids, past_key_values=ScheduleCache(cfg_dj), use_cache=True).logits[0].detach()
                kl_dj = exact_multi_pos_kl_fp64(ref_logits, lg_dj, positions)["mean_kl"]
                deg_joint.append(kl_dj / max(kl_k8v8, 1e-12))

        degrade_k_given_v4_per_doc.append(deg_k_v4)
        upgrade_k_from_k4v4_per_doc.append(upg_k_v4)
        joint_degrade_per_doc.append(deg_joint)
        doc_meta.append({
            "id": doc["id"],
            "domain": doc["domain"],
            "tokens": t_len,
            "n_positions": len(positions),
            "kl_k8v8": kl_k8v8,
            "kl_k8v4": kl_k8v4,
            "kl_k4v4": kl_k4v4,
        })
        print(
            f"  doc {d_idx+1:2d}/{len(docs)} ({doc['id']:22s}) "
            f"KL[K8V8={kl_k8v8:.4f}, K8V4={kl_k8v4:.4f}, K4V4={kl_k4v4:.4f}]",
            flush=True,
        )

    def agg_geomean(mat: list[list[float]]) -> list[float]:
        out = []
        for l in range(L):
            vals = [max(row[l], 1e-12) for row in mat]
            out.append(math.exp(sum(math.log(v) for v in vals) / len(vals)))
        return out

    def agg_mean(mat: list[list[float]]) -> list[float]:
        return [sum(row[l] for row in mat) / len(mat) for l in range(L)]

    return {
        "docs": doc_meta,
        "k_degrade_from_k8v4": agg_geomean(degrade_k_given_v4_per_doc),
        "k_upgrade_from_k4v4": agg_mean(upgrade_k_from_k4v4_per_doc),
        "joint_degrade_from_k8v8": agg_geomean(joint_degrade_per_doc),
        "per_doc": {
            "k_degrade_from_k8v4": degrade_k_given_v4_per_doc,
            "k_upgrade_from_k4v4": upgrade_k_from_k4v4_per_doc,
            "joint_degrade_from_k8v8": joint_degrade_per_doc,
        },
    }


def topk_recall(pred: list[float], truth: list[float], k: int) -> float:
    L = len(pred)
    top_p = set(sorted(range(L), key=lambda i: (-pred[i], i))[:k])
    top_t = set(sorted(range(L), key=lambda i: (-truth[i], i))[:k])
    return len(top_p & top_t) / float(k)


def run_model(model_key: str, calib_tokens: int, doc_tokens: int, n_positions: int, n_wiki: int, n_code: int, threads: int) -> dict:
    torch.set_num_threads(threads)
    model_dir = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), torch_dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()
    L = len(model.model.layers)

    calib_text = CALIB_FILE.read_text(encoding="utf-8")
    c_ids = tok.encode(calib_text, add_special_tokens=False)[:calib_tokens]
    calib_ids = torch.tensor([c_ids], dtype=torch.long)

    print(f"  Measuring all proxies (metadata + ARKV + gradient) on disjoint 128-tok {CALIB_FILE.name}...")
    proxies, timings_ms = measure_all_proxies(model, calib_ids)

    docs = load_heldout_docs(n_wiki=n_wiki, n_code=n_code)
    print(f"  Measuring held-out multi-position KL across {len(docs)} disjoint docs ({n_positions} pos/doc)...")
    truths = measure_heldout_multipos_kl(model, tok, docs, doc_tokens=doc_tokens, n_positions=n_positions)

    # Check direction consistency: degrade from K8V4 vs upgrade from K4V4!
    rho_dir = spearman(truths["k_degrade_from_k8v4"], truths["k_upgrade_from_k4v4"])
    print(f"  Direction consistency Spearman(degrade_from_K8V4, upgrade_from_K4V4) = {rho_dir:+.3f}")

    k25 = (L + 2) // 4
    k50 = L // 2
    interior = slice(1, L - 1)
    tables: dict[str, list[dict]] = {}
    for target_name in ("k_degrade_from_k8v4", "k_upgrade_from_k4v4", "joint_degrade_from_k8v8"):
        y = truths[target_name]
        best_l = max(range(L), key=lambda i: y[i])
        rows = []
        for pname, x in proxies.items():
            pick_l = max(range(L), key=lambda i: x[i])
            rows.append({
                "proxy": pname,
                "rho_all": spearman(x, y),
                "rho_interior": spearman(x[interior], y[interior]),
                "top1_hit": pick_l == best_l,
                "recall_at_25pct": topk_recall(x, y, k25),
                "recall_at_50pct": topk_recall(x, y, k50),
                "picked_layer": pick_l,
                "truth_peak_layer": best_l,
            })
        rows.sort(key=lambda r: -r["rho_all"])
        tables[target_name] = rows
        print(f"\n  --- Target: {target_name} (top 10 proxies) ---")
        for r in rows[:10]:
            print(
                f"    {r['proxy']:24s} rho_all={r['rho_all']:+.3f} "
                f"rho_int={r['rho_interior']:+.3f} R@50%={r['recall_at_50pct']:.2f} "
                f"top1={'YES' if r['top1_hit'] else 'no '}"
            )

    doc = {
        "experiment": "J2_disjoint_multipos_kl_and_gradient_baselines",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "host": {"os": platform.platform(), "arch": platform.machine(), "python": platform.python_version()},
        "torch_version": torch.__version__,
        "model_size": model_key,
        "model_dir": str(model_dir),
        "calibration_file": str(CALIB_FILE.relative_to(ROOT)),
        "calibration_sha256": hashlib.sha256(CALIB_FILE.read_bytes()).hexdigest(),
        "calib_tokens": calib_tokens,
        "doc_tokens": doc_tokens,
        "positions_per_doc": n_positions,
        "n_docs": len(truths["docs"]),
        "timings_ms": timings_ms,
        "direction_consistency_rho": rho_dir,
        "proxies": proxies,
        "truths": truths,
        "tables": tables,
    }
    slug = model_key.replace(".", "_").replace("-", "_")
    out_path = BASELINES / f"j2_multipos_kl_and_baselines_{slug}_windows_x86_64.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")
    return doc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="0.5b,smollm2-360m")
    parser.add_argument("--calib-tokens", type=int, default=128)
    parser.add_argument("--doc-tokens", type=int, default=128)
    parser.add_argument("--positions", type=int, default=16)
    parser.add_argument("--n-wiki", type=int, default=6)
    parser.add_argument("--n-code", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    for key in [m.strip() for m in args.models.split(",") if m.strip()]:
        print(f"\n=== J2 Multi-Pos KL & Gradient/ARKV Baselines: {key} ===")
        run_model(key, args.calib_tokens, args.doc_tokens, args.positions, args.n_wiki, args.n_code, args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
