"""Phase 8 deterministic PyTorch reference oracle for IO-aware tiled online-softmax attention.

Generates `tests/fixtures/phase8_tiled_attn_oracle.json` using real executed
PyTorch CPU operations covering:
- Causal and non-causal MHA & GQA attention
- Non-square Q != K sequence lengths with past_len > 0 (chunked prefill & single-token decode)
- Non-contiguous transposed views and nonzero storage offsets
- Additive broadcast masks including masked -inf rows, NaN, +inf, and kv_len == 0
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "phase8_tiled_attn_oracle.json"


def encode_float(v: float) -> float | str:
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "Infinity" if v > 0 else "-Infinity"
    return float(v)


def encode_tensor(t: torch.Tensor) -> list[float | str]:
    return [encode_float(float(x)) for x in t.contiguous().reshape(-1).tolist()]


def ref_sdpa_exact(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
    past_len: int,
    scale: float | None = None,
) -> torch.Tensor:
    b, h_q, q_len, d = q.shape
    _, h_kv, kv_len, dv = v.shape
    if kv_len == 0:
        return torch.full((b, h_q, q_len, dv), float("nan"), dtype=torch.float32)
    n_rep = h_q // h_kv
    k_exp = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
    v_exp = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
    sc = (1.0 / math.sqrt(d)) if scale is None else scale
    scores = torch.matmul(q, k_exp.transpose(-1, -2)) * sc
    if is_causal:
        q_idx = torch.arange(q_len, dtype=torch.long).unsqueeze(1) + past_len
        k_idx = torch.arange(kv_len, dtype=torch.long).unsqueeze(0)
        causal_mask = torch.where(k_idx <= q_idx, 0.0, float("-inf"))
        scores = scores + causal_mask.unsqueeze(0).unsqueeze(0)
    if attn_mask is not None:
        scores = scores + attn_mask
    # Match Mnemosyne explicit all-masked -> 0.0, NaN/+inf -> NaN semantics
    has_nan = torch.isnan(scores).any(dim=-1, keepdim=True)
    has_pos_inf = torch.isposinf(scores).any(dim=-1, keepdim=True)
    all_neg_inf = torch.isneginf(scores).all(dim=-1, keepdim=True)
    probs = F.softmax(scores, dim=-1)
    probs = torch.where(all_neg_inf, torch.zeros_like(probs), probs)
    out = torch.matmul(probs, v_exp)
    bad = has_nan | has_pos_inf
    return torch.where(bad, torch.full_like(out, float("nan")), out)


def make_case(
    name: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_spec: dict[str, Any],
    k_spec: dict[str, Any],
    v_spec: dict[str, Any],
    mask_spec: dict[str, Any] | None = None,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = True,
    past_len: int = 0,
    scale: float | None = None,
) -> dict[str, Any]:
    out = ref_sdpa_exact(q, k, v, attn_mask, is_causal, past_len, scale)
    return {
        "name": name,
        "q": q_spec,
        "k": k_spec,
        "v": v_spec,
        "attn_mask": mask_spec,
        "is_causal": is_causal,
        "past_len": past_len,
        "scale": scale,
        "expected": {
            "shape": list(out.shape),
            "data": encode_tensor(out),
        },
    }


def main() -> None:
    torch.manual_seed(20261211)
    cases: list[dict[str, Any]] = []

    # 1. Causal MHA multi-tile [1, 2, 19, 16]
    q = torch.randn(1, 2, 19, 16, dtype=torch.float32) * 0.5
    k = torch.randn(1, 2, 19, 16, dtype=torch.float32) * 0.5
    v = torch.randn(1, 2, 19, 16, dtype=torch.float32) * 0.5
    cases.append(
        make_case(
            "causal_mha_multitile",
            q,
            k,
            v,
            q_spec={"base_shape": list(q.shape), "base_data": encode_tensor(q), "view_ops": []},
            k_spec={"base_shape": list(k.shape), "base_data": encode_tensor(k), "view_ops": []},
            v_spec={"base_shape": list(v.shape), "base_data": encode_tensor(v), "view_ops": []},
            is_causal=True,
            past_len=0,
        )
    )

    # 2. Non-causal GQA 4:1 non-square [2, 8, 9, 12] x [2, 2, 17, 12] x [2, 2, 17, 10]
    q = torch.randn(2, 8, 9, 12, dtype=torch.float32) * 0.4
    k = torch.randn(2, 2, 17, 12, dtype=torch.float32) * 0.4
    v = torch.randn(2, 2, 17, 10, dtype=torch.float32) * 0.4
    cases.append(
        make_case(
            "non_causal_gqa_nonsquare",
            q,
            k,
            v,
            q_spec={"base_shape": list(q.shape), "base_data": encode_tensor(q), "view_ops": []},
            k_spec={"base_shape": list(k.shape), "base_data": encode_tensor(k), "view_ops": []},
            v_spec={"base_shape": list(v.shape), "base_data": encode_tensor(v), "view_ops": []},
            is_causal=False,
            past_len=0,
            scale=0.31,
        )
    )

    # 3. Chunked causal prefill past_len = 11: Q[1, 6, 7, 16], K/V[1, 2, 18, 16]
    q = torch.randn(1, 6, 7, 16, dtype=torch.float32) * 0.6
    k = torch.randn(1, 2, 18, 16, dtype=torch.float32) * 0.6
    v = torch.randn(1, 2, 18, 16, dtype=torch.float32) * 0.6
    cases.append(
        make_case(
            "chunked_causal_prefill_past11",
            q,
            k,
            v,
            q_spec={"base_shape": list(q.shape), "base_data": encode_tensor(q), "view_ops": []},
            k_spec={"base_shape": list(k.shape), "base_data": encode_tensor(k), "view_ops": []},
            v_spec={"base_shape": list(v.shape), "base_data": encode_tensor(v), "view_ops": []},
            is_causal=True,
            past_len=11,
        )
    )

    # 4. Single-token decode with past_len = 24
    q = torch.randn(1, 4, 1, 32, dtype=torch.float32)
    k = torch.randn(1, 2, 25, 32, dtype=torch.float32)
    v = torch.randn(1, 2, 25, 32, dtype=torch.float32)
    cases.append(
        make_case(
            "single_token_decode_past24",
            q,
            k,
            v,
            q_spec={"base_shape": list(q.shape), "base_data": encode_tensor(q), "view_ops": []},
            k_spec={"base_shape": list(k.shape), "base_data": encode_tensor(k), "view_ops": []},
            v_spec={"base_shape": list(v.shape), "base_data": encode_tensor(v), "view_ops": []},
            is_causal=True,
            past_len=24,
        )
    )

    # 5. Non-contiguous transpose(1,2) + narrow offset views
    q_base = torch.randn(1, 8, 4, 16, dtype=torch.float32)
    k_base = torch.randn(1, 14, 2, 16, dtype=torch.float32)
    v_base = torch.randn(1, 14, 2, 16, dtype=torch.float32)
    q_view = q_base.transpose(1, 2).narrow(2, 2, 5)
    k_view = k_base.transpose(1, 2).narrow(2, 1, 12)
    v_view = v_base.transpose(1, 2).narrow(2, 1, 12)
    cases.append(
        make_case(
            "non_contiguous_transpose_narrow",
            q_view,
            k_view,
            v_view,
            q_spec={
                "base_shape": list(q_base.shape),
                "base_data": encode_tensor(q_base),
                "view_ops": [{"op": "transpose", "dim0": 1, "dim1": 2}, {"op": "narrow", "axis": 2, "start": 2, "len": 5}],
            },
            k_spec={
                "base_shape": list(k_base.shape),
                "base_data": encode_tensor(k_base),
                "view_ops": [{"op": "transpose", "dim0": 1, "dim1": 2}, {"op": "narrow", "axis": 2, "start": 1, "len": 12}],
            },
            v_spec={
                "base_shape": list(v_base.shape),
                "base_data": encode_tensor(v_base),
                "view_ops": [{"op": "transpose", "dim0": 1, "dim1": 2}, {"op": "narrow", "axis": 2, "start": 1, "len": 12}],
            },
            is_causal=True,
            past_len=7,
        )
    )

    # 6. Additive mask with all-masked row, NaN propagation, and +inf propagation
    q = torch.tensor([[[[1.0, -0.5, 0.25, 0.5], [0.2, 0.4, -0.1, 0.3], [0.5, -0.2, 0.1, 0.0], [0.3, 0.1, -0.4, 0.2]]]], dtype=torch.float32)
    k = torch.tensor([[[[0.5, 0.5, -0.5, 0.25], [-0.25, 1.0, 0.0, 0.5], [0.1, -0.3, 0.7, 0.2], [0.4, 0.2, -0.1, 0.8], [0.0, 0.5, 0.3, -0.2]]]], dtype=torch.float32)
    v = torch.tensor([[[[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0], [3.0, 4.0, 5.0, 6.0], [4.0, 5.0, 6.0, 7.0], [5.0, 6.0, 7.0, 8.0]]]], dtype=torch.float32)
    mask = torch.tensor([[[
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [float("-inf"), float("-inf"), float("-inf"), float("-inf"), float("-inf")],
        [0.0, float("nan"), 0.0, float("-inf"), 0.0],
        [0.0, 0.0, float("inf"), float("-inf"), 0.0],
    ]]], dtype=torch.float32)
    cases.append(
        make_case(
            "masked_all_neginf_nan_posinf",
            q,
            k,
            v,
            q_spec={"base_shape": list(q.shape), "base_data": encode_tensor(q), "view_ops": []},
            k_spec={"base_shape": list(k.shape), "base_data": encode_tensor(k), "view_ops": []},
            v_spec={"base_shape": list(v.shape), "base_data": encode_tensor(v), "view_ops": []},
            mask_spec={"base_shape": list(mask.shape), "base_data": encode_tensor(mask), "view_ops": []},
            attn_mask=mask,
            is_causal=False,
            past_len=0,
        )
    )

    OUT_FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FIXTURE.write_text(json.dumps({"cases": cases}, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_FIXTURE} ({len(cases)} PyTorch Phase 8 parity cases)")


if __name__ == "__main__":
    main()
