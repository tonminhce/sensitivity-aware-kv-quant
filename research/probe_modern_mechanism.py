#!/usr/bin/env python3
"""Mechanism, decomposition and baseline probes on 2025-2026 checkpoints.

Repeats, on the checkpoints of the main evaluation, the three measurements that the paper
first made on 2024 checkpoints (`probe_causal_chain.py`, `probe_gradient_and_arkv_composite.py`,
audit 3 of `audit_gemma_and_baselines_j7.py`, `probe_magnitude_vs_outlier.py`):

  proxies  scale, norm, attention-map and gradient statistics on the 128-token calibration text
  chain    S_l -> |dK| -> |d(QK/sqrt(d))| -> attention output -> KL for single-layer Key perturbations
  truths   single-layer KL on 11 held-out documents, four directions

Weights stay in BF16 (the checkpoint format); all arithmetic is FP32, so results equal an FP32
load. A perturbation of layer l cannot change layers < l, so every perturbed pass starts from
the stored input of layer l.

Rounding every cached tensor amplifies floating-point noise: relative noise of 1e-7 on the
embeddings moves the KL of a fixed all-layer schedule by about 5%. The Key targets are therefore
measured twice, the second time with that noise, and the summary reports how well the two layer
rankings agree.

Usage:
  python research/probe_modern_mechanism.py lock
  python research/probe_modern_mechanism.py run [--models qwen3-1.7b ...]
  python research/probe_modern_mechanism.py summary

`run` can be stopped at any time; finished steps are kept and the same command continues.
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
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "research"), str(ROOT / "benchmarks" / "j7_revision")]
import j7_host  # noqa: E402
from probe_attention_proxies import _attention_stats  # noqa: E402
from probe_gradient_and_arkv_composite import _zscore, topk_recall  # noqa: E402
from probe_causal_chain import quantize_per_token_per_head_sym as quant  # noqa: E402
from probe_causal_chain import repeat_kv, spearman  # noqa: E402
import probe_magnitude_vs_outlier as spike  # noqa: E402

BASELINES = ROOT / "benchmarks" / "baselines"
CALIB_FILE = ROOT / "benchmarks" / "corpora" / "calibration_128_v1.txt"
WIKI_TEST = ROOT / "benchmarks" / "corpora" / "wikitext-2-raw-v1" / "wikitext-2-raw" / "wiki.test.raw"
LOCK = ROOT / "benchmarks" / "j7_revision" / "stage5_modern_mechanism_protocol.json"
SUMMARY = j7_host.result_path(BASELINES, "j8_modern_mechanism_summary")

MODELS = {
    "qwen3-1.7b": "models/Qwen3-1.7B",
    "smollm3-3b": "models/SmolLM3-3B",
    "phi4-mini": "models/Phi-4-mini-instruct",
    "qwen3-4b": "models/Qwen3-4B-Instruct-2507",
}
# Hybrid model with 8 KV layers; measured the same way, reported apart from the four-model means.
HYBRID_MODELS = {"qwen3.5-4b": "models/Qwen3.5-4B"}
# Regression checks against the stored 2024 results; never part of the paper's new tables.
CHECK_MODELS = {"qwen2.5-0.5b": "models/Qwen2.5-0.5B-Instruct", "smollm2-360m": "models/SmolLM2-360M-Instruct"}

# Same held-out documents as the 2024 run: six WikiText-2 test excerpts and five files as of this commit.
DOC_COMMIT = "a9ea459"
CODE_DOCS = [
    ("code_0_memory.rs", "crates/mnemosyne-core/src/memory.rs"),
    ("code_1_tensor.rs", "crates/mnemosyne-core/src/tensor.rs"),
    ("code_2_range.rs", "crates/mnemosyne-nn/src/kv/range.rs"),
    ("code_3_ops.rs", "crates/mnemosyne-cpu/src/ops.rs"),
    ("code_5_README.md", "README.md"),
]
TOKENS = 128
N_POS = 16
TARGETS = {
    # name: ((K, V) bits of the other layers, (K, V) bits of the perturbed layer)
    "k_degrade_from_k8v4": ((8, 4), (4, 4)),
    "v_degrade_from_k8v8": ((8, 8), (8, 4)),
    "joint_degrade_from_k8v8": ((8, 8), (4, 4)),
    "k_upgrade_from_k4v4": ((4, 4), (8, 4)),
}
REPLICATES = {"k_degrade_from_k8v4": 2, "v_degrade_from_k8v8": 1, "joint_degrade_from_k8v8": 1, "k_upgrade_from_k4v4": 2}
NOISE = 1e-7
STEPS = ["proxies", "chain", *TARGETS, *(f"{t}#2" for t, n in REPLICATES.items() if n > 1)]
QMAX = {4: 7.0, 8: 127.0}
PROXY_TABLE = [
    "S_l", "M2_l", "key_rms", "qk_norm_product", "taylor_k_ratequant", "fisher_k_diag", "grad_k_norm_kvmix",
    "arkv_composite_spread", "attn_entropy_max", "depth_edges", "depth_first",
    "kvmix_true_dL_dWK_frob", "kvmix_true_dL_dWKV_frob",
]  # fmt: skip


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(path)


def out_path(key: str) -> Path:
    slug = key.replace(".", "_").replace("-", "_")
    folder = BASELINES if key in {**MODELS, **HYBRID_MODELS} else ROOT / "target" / "mechanism_check"
    folder.mkdir(parents=True, exist_ok=True)
    return j7_host.existing_or_own(folder, f"j8_modern_mechanism_{slug}")


def load_docs() -> list[dict[str, str]]:
    raw = WIKI_TEST.read_text(encoding="utf-8")
    docs = [{"id": f"wiki_test_{i}", "text": raw[100_000 + i * 30_000 :][:4000].strip()} for i in range(6)]
    for name, path in CODE_DOCS:
        blob = subprocess.run(["git", "show", f"{DOC_COMMIT}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout
        docs.append({"id": name, "text": blob.decode("utf-8", errors="ignore").replace("\r\n", "\n")[:4000].strip()})
    return docs


# ---------------------------------------------------------------------------
# FP32 arithmetic on BF16 weights
# ---------------------------------------------------------------------------
ROWS = 16_384
WEIGHT_GRAD_SQ: dict[tuple[int, str], float] = {}


class Bf16Linear(torch.autograd.Function):
    """`x @ W^T` in FP32 with W stored in BF16; keeps no FP32 copy of W for the backward pass."""

    @staticmethod
    def forward(ctx, x, weight, tag):
        ctx.weight, ctx.tag = weight, tag
        ctx.save_for_backward(x if tag else None)
        return torch.cat([x @ w.to(torch.float32).T for w in weight.split(ROWS)], dim=-1)

    @staticmethod
    def backward(ctx, grad):
        if ctx.tag:  # squared Frobenius norm of dL/dW for the Key and Value rows
            (x,) = ctx.saved_tensors
            gw = grad.flatten(0, -2).T @ x.flatten(0, -2)
            layer, parts = ctx.tag
            for name, a, b in parts:
                WEIGHT_GRAD_SQ[(layer, name)] = float(gw[a:b].pow(2).sum())
        gx = sum(g @ w.to(torch.float32) for g, w in zip(grad.split(ROWS, dim=-1), ctx.weight.split(ROWS)))
        return gx, None, None


def use_fp32_arithmetic(model: torch.nn.Module) -> None:
    for mod in model.modules():
        if not isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):  # norms, convolutions, gates
            for p in mod.parameters(recurse=False):
                p.data = p.data.to(torch.float32)
        if isinstance(mod, torch.nn.Linear):

            def fwd(x, mod=mod):
                out = Bf16Linear.apply(x, mod.weight, getattr(mod, "grad_tag", None))
                return out if mod.bias is None else out + mod.bias.to(torch.float32)

            mod.forward = fwd


# ---------------------------------------------------------------------------
# Attention with access to the cached tensors
# ---------------------------------------------------------------------------
class State:
    """Per-pass settings read by `probe_attention`."""

    bits: dict[int, tuple[int, int]] | None = None  # (K, V) bits per layer; None = unquantized
    replace_key: dict[int, torch.Tensor] = {}
    record: dict[int, dict[str, torch.Tensor]] | None = None
    keep_grad = False


def probe_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **_):
    layer = module.layer_idx
    if State.bits is not None and State.bits[layer] != (16, 16):
        kb, vb = State.bits[layer]
        key, value = quant(key, QMAX[kb]), quant(value, QMAX[vb])
    if layer in State.replace_key:
        key = State.replace_key[layer]
    if State.keep_grad:
        key.retain_grad()
    rep = query.shape[1] // key.shape[1]
    scores = query @ repeat_kv(key, rep).transpose(2, 3) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    out = (probs @ repeat_kv(value, rep)).transpose(1, 2).contiguous()
    if State.record is not None:
        State.record[layer] = {"q": query, "k": key, "v": value, "probs": probs, "out": out, "scaling": scaling}
    return out, probs


class Runner:
    def __init__(self, key: str):
        from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
        from transformers.masking_utils import AttentionMaskInterface, eager_mask

        AttentionInterface.register("probe", probe_attention)
        AttentionMaskInterface.register("probe", eager_mask)
        path = ROOT / {**MODELS, **HYBRID_MODELS, **CHECK_MODELS}[key]
        self.tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(path), local_files_only=True, dtype=torch.bfloat16, attn_implementation="probe", low_cpu_mem_usage=True
        ).eval()
        model.requires_grad_(False)
        use_fp32_arithmetic(model)
        self.model, self.body = model, model.model
        self.layers = list(self.body.layers)
        self.kv_layers = [i for i, m in enumerate(self.layers) if hasattr(m, "self_attn")]
        self.noise_seed: int | None = None
        self.body.embed_tokens.register_forward_hook(self._embed)
        for i in self.kv_layers:
            attn = self.layers[i].self_attn
            if hasattr(attn, "qkv_proj"):
                q = attn.config.num_attention_heads * attn.head_dim
                k = attn.num_key_value_heads * attn.head_dim
                attn.qkv_proj.grad_tag = (i, (("k", q, q + k), ("v", q + k, q + 2 * k)))
            else:
                attn.k_proj.grad_tag = (i, (("k", 0, None),))
                attn.v_proj.grad_tag = (i, (("v", 0, None),))
        self.calls: dict[int, dict[str, Any]] = {}
        for i, layer in enumerate(self.layers):
            layer.register_forward_pre_hook(self._capture(i), with_kwargs=True)
        self.capturing = False

    def _embed(self, _m, _i, out):
        out = out.to(torch.float32)
        if self.noise_seed is not None:
            gen = torch.Generator().manual_seed(self.noise_seed)
            out = out * (1.0 + NOISE * torch.randn(out.shape, generator=gen))
        return out

    def _capture(self, i: int):
        def hook(_m, args, kwargs):
            if self.capturing:
                self.calls[i] = {"h": args[0], "kwargs": {k: v for k, v in kwargs.items() if k != "hidden_states"}}

        return hook

    def full(self, ids: torch.Tensor, capture: bool = False) -> torch.Tensor:
        """Final hidden states (after the last norm); optionally stores the input of every layer."""
        self.capturing = capture
        if capture:
            self.calls = {}
        h = self.body(input_ids=ids, use_cache=False).last_hidden_state
        self.capturing = False
        return h

    def suffix(self, start: int, calls: dict[int, dict[str, Any]], batch: int | None = None) -> torch.Tensor:
        """Run layers start..L-1 from the stored input of layer `start`."""
        h = calls[start]["h"]
        if batch:
            h = h.expand(batch, -1, -1)
        for i in range(start, len(self.layers)):
            h = self.layers[i](h, **calls[i]["kwargs"])
            h = h[0] if isinstance(h, tuple) else h
        return self.body.norm(h)

    def log_probs(self, h: torch.Tensor, positions: list[int]) -> torch.Tensor:
        return torch.log_softmax(self.model.lm_head(h[:, positions]).to(torch.float64), dim=-1)

    def ids(self, texts: list[str]) -> torch.Tensor:
        rows = [self.tok.encode(t, add_special_tokens=False)[:TOKENS] for t in texts]
        assert all(len(r) == TOKENS for r in rows)
        return torch.tensor(rows, dtype=torch.long)


def positions() -> list[int]:
    return sorted({16 + int(round(i * (TOKENS - 17) / (N_POS - 1))) for i in range(N_POS)})


def kl(ref: torch.Tensor, got: torch.Tensor) -> list[float]:
    """KL(ref || got) per sequence, averaged over positions."""
    return (ref.exp() * (ref - got)).sum(-1).clamp(min=0.0).mean(-1).tolist()


def rms(x: torch.Tensor) -> float:
    return float(x.pow(2).mean().sqrt())


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def step_proxies(r: Runner) -> dict[str, Any]:
    ids, active = r.ids([CALIB_FILE.read_text(encoding="utf-8")]), r.kv_layers
    State.bits, State.replace_key, State.record = None, {}, {}
    with torch.no_grad():
        r.full(ids)
    rec, State.record = State.record, None
    p: dict[str, list[float]] = {}

    def add(name: str, value: float) -> None:
        p.setdefault(name, []).append(float(value))

    spikes = []
    for i in active:
        q, k, v = rec[i]["q"], rec[i]["k"], rec[i]["v"]
        s = k.abs().amax(-1) / 127.0
        add("S_l", s.mean())
        add("M2_l", s.pow(2).mean())
        add("key_rms", rms(k))
        add("q_norm", rms(q))
        add("v_norm", rms(v))
        for name, val in _attention_stats(rec[i]["probs"]).items():
            add(name, val)
        row = {"layer": i}
        for name, x in {"baseline": k, "spiked": spike.make_spiked(k, 4.0, 0.015625)}.items():
            row[name] = {
                "per_token": spike.relative_error(spike.quantize_per_token(x), x),
                "per_channel": spike.relative_error(spike.quantize_per_channel(x), x),
            }
        spikes.append(row)
    p["qk_norm_product"] = [a * b for a, b in zip(p["q_norm"], p["key_rms"])]
    z = [_zscore(p[f"attn_{n}_mean"]) for n in ("entropy", "variance", "kurtosis")]
    p["arkv_composite_spread"] = [a - b - c for a, b, c in zip(*z)]

    # One backward pass of the language-model loss on the same text.
    WEIGHT_GRAD_SQ.clear()
    hook = r.body.embed_tokens.register_forward_hook(lambda _m, _i, out: out.detach().requires_grad_(True))
    State.record, State.keep_grad = {}, True
    logits = r.model.lm_head(r.full(ids))[0, :-1]
    loss = F.cross_entropy(logits, ids[0, 1:])
    loss.backward()
    hook.remove()
    rec, State.record, State.keep_grad = State.record, None, False
    for i in active:
        k, g = rec[i]["k"].detach(), rec[i]["k"].grad
        dk = quant(k, 7.0) - k
        add("grad_k_norm_kvmix", g.norm())
        add("taylor_k_ratequant", (g * dk).abs().sum())
        add("fisher_k_diag", (g * dk).pow(2).sum())
        gk, gv = WEIGHT_GRAD_SQ[(i, "k")], WEIGHT_GRAD_SQ[(i, "v")]
        add("kvmix_true_dL_dWK_frob", math.sqrt(gk))
        add("kvmix_true_dL_dWKV_frob", math.sqrt(gk + gv))
    n = len(active)
    p["depth_first"] = [float(-i) for i in range(n)]
    p["depth_edges"] = [float(-min(i, n - 1 - i)) for i in range(n)]
    return {"loss": float(loss.detach()), "values": p, "spike_ablation": spikes}


def step_chain(r: Runner) -> dict[str, Any]:
    ids, pos = r.ids([CALIB_FILE.read_text(encoding="utf-8")]), positions()
    State.bits, State.replace_key, State.record = None, {}, {}
    rows = []
    with torch.no_grad():
        ref = r.log_probs(r.full(ids, capture=True), pos)
        clean, State.record, calls = State.record, None, r.calls
        mask = torch.tril(torch.ones((TOKENS, TOKENS), dtype=torch.bool))
        for i in r.kv_layers:
            k, q = clean[i]["k"], clean[i]["q"]
            err = quant(k, 7.0) - k
            gen = torch.Generator().manual_seed(2026 + i * 1009)
            noise = torch.randn(k.shape, generator=gen)
            noise *= err.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            keys = torch.cat([k + 0.5 * err, k + err, k + noise])
            State.replace_key, State.record = {i: keys}, {}
            got = r.log_probs(r.suffix(i, calls, batch=3), pos)
            rec, State.replace_key, State.record = State.record, {}, None
            kls = kl(ref.expand(3, -1, -1), got)
            row = {
                "layer": i,
                "s_l_int8": float(k.abs().amax(-1).mean() / 127.0),
                "k_rms": rms(k),
                "q_rms": rms(q),
                "incoming_residual_rms": rms(calls[i]["h"]),
                "interventions": {},
            }
            for b, tag in enumerate(("quant_a0.5", "quant_a1.0", "iso_noise_a1.0")):
                dk = keys[b : b + 1] - k
                dz = (q @ repeat_kv(dk, q.shape[1] // k.shape[1]).transpose(2, 3) * clean[i]["scaling"])[:, :, mask]
                row["interventions"][tag] = {
                    "key_abs_rms": rms(dk),
                    "qk_score_rms": rms(dz),
                    "attn_out_rms": rms(rec[i]["out"][b] - clean[i]["out"][0]),
                    "mean_multi_pos_kl": kls[b],
                }
            rows.append(row)
    a1 = [x["interventions"]["quant_a1.0"] for x in rows]
    s = [x["s_l_int8"] for x in rows]
    y = [x["mean_multi_pos_kl"] for x in a1]
    iso = [x["interventions"]["iso_noise_a1.0"]["mean_multi_pos_kl"] for x in rows]
    half = [x["interventions"]["quant_a0.5"]["mean_multi_pos_kl"] for x in rows]
    dqk = [x["qk_score_rms"] for x in a1]
    n = len(rows)
    ratios = sorted(a / b for a, b in zip(y, half) if b > 1e-12)
    # Same keys as `probe_causal_chain.py`, so one table builder reads both.
    return {
        "summary": {
            "n_layers": n,
            "chain_spearman_from_S_l": {
                "S_l_vs_q_rms": spearman(s, [x["q_rms"] for x in rows]),
                "S_l_vs_key_abs_rms": spearman(s, [x["key_abs_rms"] for x in a1]),
                "S_l_vs_qk_score_rms": spearman(s, dqk),
                "S_l_vs_attn_out_rms": spearman(s, [x["attn_out_rms"] for x in a1]),
            },
            "chain_spearman_to_kl": {
                "S_l_to_kl": spearman(s, y),
                "qk_score_rms_to_kl": spearman(dqk, y),
                "qk_rms_product_to_kl": spearman([x["q_rms"] * x["k_rms"] for x in rows], y),
                "quant_kl_vs_iso_noise_kl": spearman(y, iso),
            },
            "interior_only_1_to_L_minus_2": {"S_l_to_kl": spearman(s[1 : n - 1], y[1 : n - 1])},
            "alpha_scaling": {"median_kl_a1_over_a05": ratios[len(ratios) // 2], "min": ratios[0], "max": ratios[-1]},
        },
        "rows": rows,
    }


def step_truth(r: Runner, step: str, docs: list[dict[str, str]]) -> dict[str, Any]:
    """KL per document with one layer changed, and with none changed."""
    target, _, rep = step.partition("#")
    rest, one = TARGETS[target]
    r.noise_seed = 2026 if rep else None
    ids, pos, n = r.ids([d["text"] for d in docs]), positions(), len(r.layers)
    State.replace_key, State.record = {}, None
    with torch.no_grad():
        State.bits = None
        ref = r.log_probs(r.full(ids), pos)
        State.bits = {i: rest for i in range(n)}
        base = kl(ref, r.log_probs(r.full(ids, capture=True), pos))
        calls = r.calls
        per_layer = []
        for i in r.kv_layers:
            State.bits = {j: one if j == i else rest for j in range(n)}
            per_layer.append(kl(ref, r.log_probs(r.suffix(i, calls), pos)))
    State.bits, r.noise_seed = None, None
    return {"base_kl": base, "kl": [[row[d] for row in per_layer] for d in range(len(docs))]}


def per_doc(target: str, steps: dict[str, Any], reps: tuple[str, ...] = ("", "#2")) -> np.ndarray:
    """[document, layer] log KL ratio (degrade) or KL reduction (upgrade), averaged over replicates."""
    out = []
    for rep in reps:
        if target + rep in steps:
            t = steps[target + rep]
            k, b = np.maximum(np.array(t["kl"]), 1e-12), np.maximum(np.array(t["base_kl"]), 1e-12)[:, None]
            out.append(b - k if target.startswith("k_upgrade") else np.log(k / b))
    return np.mean(out, axis=0)


def aggregate(target: str, steps: dict[str, Any], reps: tuple[str, ...] = ("", "#2")) -> np.ndarray:
    """Per-layer sensitivity: geometric mean KL ratio (degrade) or mean KL reduction (upgrade)."""
    m = per_doc(target, steps, reps).mean(0)
    return m if target.startswith("k_upgrade") else np.exp(m)


def run(keys: list[str], threads: int) -> None:
    docs = load_docs()
    if any(k in {**MODELS, **HYBRID_MODELS} for k in keys):
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        assert lock["docs_sha256"] == _sha(json.dumps(docs).encode()), "documents changed since the lock"
        assert j7_host.matches(CALIB_FILE, lock["calibration_sha256"])
    torch.set_num_threads(threads)
    for key in keys:
        path = out_path(key)
        doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
            "schema": "j8_modern_mechanism_v1",
            "model": key,
            "lock_sha256": _sha(LOCK.read_bytes()) if key in {**MODELS, **HYBRID_MODELS} else None,
            "host": {"os": platform.platform(), "torch": torch.__version__},
            "docs": [d["id"] for d in docs],
            "steps": {},
        }
        todo = [s for s in STEPS if s not in doc["steps"]]
        if not todo:
            print(f"{key}: done, skipping", flush=True)
            continue
        runner = Runner(key)
        doc["num_layers"], doc["kv_layers"] = len(runner.layers), runner.kv_layers
        for step in todo:
            t0 = time.perf_counter()
            res = {"proxies": step_proxies, "chain": step_chain}[step](runner) if step in ("proxies", "chain") else step_truth(runner, step, docs)
            res["wall_s"] = round(time.perf_counter() - t0, 1)
            res["threads"] = threads
            doc["steps"][step] = res
            _write(path, doc)
            print(f"{key} {step}: {res['wall_s']} s", flush=True)
            gc.collect()
        del runner
        gc.collect()


def lock() -> None:
    if LOCK.exists():
        raise SystemExit(f"{LOCK.name} already exists; refusing to change a locked protocol")
    doc = {
        "schema": "j8_modern_mechanism_protocol_v1",
        "locked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "Requested by the author after the paper was drafted; fixed before any of these runs.",
        "purpose": "Replace the 2024 checkpoints (Qwen2.5-0.5B, SmolLM2-360M, TinyLlama-1.1B) in the main-text mechanism and baseline tables with the four checkpoints of the held-out evaluation.",
        "models": MODELS,
        "calibration_sha256": _sha(CALIB_FILE.read_bytes()),
        "docs": [d["id"] for d in load_docs()],
        "docs_sha256": _sha(json.dumps(load_docs()).encode()),
        "doc_commit": DOC_COMMIT,
        "tokens_per_doc": TOKENS,
        "positions_per_doc": N_POS,
        "targets": {k: {"other_layers_kv_bits": v[0], "perturbed_layer_kv_bits": v[1]} for k, v in TARGETS.items()},
        "replicates": {**REPLICATES, "second_replicate": f"relative Gaussian noise of {NOISE} on the token embeddings"},
        "replicate_reason": "A check on Qwen2.5-0.5B reproduced every proxy and the causal chain of the 2024 run, but all-layer schedules moved by about 5% in KL under FP32-level noise. Values are averaged over replicates and the Spearman correlation between replicates is reported as the reliability of each ranking.",
        "proxies": PROXY_TABLE,
        "analysis": [
            "Spearman correlation of each proxy with each target over all KV layers and over interior layers, per model and as an unweighted mean over the four models.",
            "Paired bootstrap over documents (10,000 resamples) for the macro-mean difference between M2 and absolute first-order Taylor, and between S_l and absolute first-order Taylor.",
            "Causal chain with alpha 0.5 and 1.0 and matched-norm Gaussian noise, as in the 2024 run.",
        ],
        "reporting_rule": "The new results replace the 2024 results in the main text whatever they show, for all four models. The 2024 results stay in the appendix. No model, document, layer or proxy is dropped.",
    }
    _write(LOCK, doc)
    print(f"locked {LOCK.relative_to(ROOT)} sha256={_sha(LOCK.read_bytes())}")


def summary(keys: list[str], path: Path) -> dict[str, Any]:
    docs = {k: json.loads(out_path(k).read_text(encoding="utf-8")) for k in keys}
    out: dict[str, Any] = {"schema": "j8_modern_mechanism_summary_v1", "models": {}, "macro": {}}
    for key, d in docs.items():
        p, m = d["steps"]["proxies"]["values"], {}
        for t in TARGETS:
            y = aggregate(t, d["steps"]).tolist()
            half = len(y) // 2
            m[t] = {
                name: {
                    "rho_all": spearman(p[name], y),
                    "rho_interior": spearman(p[name][1:-1], y[1:-1]),
                    "recall_at_50pct": topk_recall(p[name], y, half),
                }
                for name in PROXY_TABLE
            }
        reliability = {
            t: spearman(aggregate(t, d["steps"], ("",)).tolist(), aggregate(t, d["steps"], ("#2",)).tolist())
            for t in TARGETS
            if f"{t}#2" in d["steps"]
        }
        gm = lambda v: float(np.exp(np.mean(np.log(v))))  # noqa: E731
        sp = d["steps"]["proxies"]["spike_ablation"]
        ratio = {q: gm([x["spiked"][q] for x in sp]) / gm([x["baseline"][q] for x in sp]) for q in ("per_token", "per_channel")}
        out["models"][key] = {
            "n_kv_layers": len(d["kv_layers"]),
            "targets": m,
            "replicate_spearman": reliability,
            "chain": d["steps"]["chain"]["summary"],
            "spike": {
                **{f"{q}_inflation": v for q, v in ratio.items()},
                "channel_over_token": ratio["per_channel"] / ratio["per_token"],
                "layers_with_lower_per_channel_baseline_error": sum(x["baseline"]["per_channel"] < x["baseline"]["per_token"] for x in sp),
            },
        }
    for t in TARGETS:
        out["macro"][t] = {
            name: {s: float(np.mean([m["targets"][t][name][s] for m in out["models"].values()])) for s in ("rho_all", "rho_interior", "recall_at_50pct")}
            for name in PROXY_TABLE
        }

    from scipy.stats import rankdata

    rng, n_doc = np.random.default_rng(20261223), len(next(iter(docs.values()))["docs"])
    picks = rng.integers(0, n_doc, size=(10_000, n_doc))
    out["bootstrap"] = {"resamples": len(picks), "unit": "document", "target": "k_degrade_from_k8v4"}
    names = ("S_l", "M2_l", "taylor_k_ratequant")
    draws = {n: np.zeros(len(picks)) for n in names}
    for d in docs.values():
        logs = per_doc("k_degrade_from_k8v4", d["steps"])
        ranks = rankdata(logs[picks].mean(1), axis=1)
        ranks = (ranks - ranks.mean(1, keepdims=True)) / ranks.std(1, keepdims=True)
        for n in names:
            x = rankdata(d["steps"]["proxies"]["values"][n])
            draws[n] += (ranks @ ((x - x.mean()) / x.std())) / len(x) / len(docs)
    for n in names[:2]:
        diff = draws[n] - draws["taylor_k_ratequant"]
        est = out["macro"]["k_degrade_from_k8v4"]
        out["bootstrap"][f"{n}_minus_taylor"] = {
            "estimate": est[n]["rho_all"] - est["taylor_k_ratequant"]["rho_all"],
            "ci95": [float(v) for v in np.quantile(diff, [0.025, 0.975])],
        }
    _write(path, out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("lock", "run", "summary"))
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--threads", type=int, default=14)
    args = ap.parse_args()
    if args.command == "lock":
        lock()
    elif args.command == "run":
        if sys.platform == "win32":
            import ctypes

            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)  # below normal
        run(args.models, args.threads)
    else:
        full = set(args.models) == set(MODELS)
        res = summary(args.models, SUMMARY if full else ROOT / "target" / "mechanism_check" / "summary.json")
        print(json.dumps({"macro": {n: round(v["rho_all"], 3) for n, v in res["macro"]["k_degrade_from_k8v4"].items()}, "bootstrap": res["bootstrap"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
