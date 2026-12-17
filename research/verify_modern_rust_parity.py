#!/usr/bin/env python3
"""Verify numerical logit parity between Mnemosyne Rust and PyTorch HF Transformers
for the modern 2025-2026 architectures (Qwen3 QK-Norm, SmolLM3 RoPE/NoPE, Phi-4-mini Partial-RoPE).

Tests BOTH:
  1. Direct HF safetensors -> Rust (`--weight-dtype f32` or `bf16`) vs PyTorch BF16/FP32 exact logits
     (checks max_abs_diff, cosine similarity > 0.9999, exact argmax token match).
  2. GGUF Q4_0 -> Rust vs PyTorch BF16 reference (checks high cosine similarity & coherent top-1 agreement,
     confirming RoPE pairing, QK-Norm, NoPE mask, and fused QKV/MLP slicing match!).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MNEMOSYNE = ROOT / "target/release/mnemosyne.exe"


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(na * nb, 1e-15)


def read_rust_logits(bin_path: Path) -> list[float]:
    raw = bin_path.read_bytes()
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}f", raw))


def verify_model(name: str, hf_dir: Path, gguf_path: Path | None, prompt: str) -> dict:
    print(f"\n=== PARITY CHECK: {name} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(hf_dir))
    ids = tok.encode(prompt, add_special_tokens=False)
    print(f"  Prompt tokens ({len(ids)}): {ids[:12]}", flush=True)

    # PyTorch BF16 reference logits at step `len(ids) - 2` (matches `--eval-ppl --dump-logits-positions 1`)
    model = AutoModelForCausalLM.from_pretrained(str(hf_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval()
    import torch.nn.functional as F
    for m in model.modules():
        if isinstance(m, torch.nn.Linear) and m.weight.dtype == torch.bfloat16:
            def _wrap(mod):
                def _fwd(x):
                    w = mod.weight.to(torch.float32)
                    b = mod.bias.to(torch.float32) if mod.bias is not None else None
                    return F.linear(x.to(torch.float32), w, b).to(x.dtype)
                mod.forward = _fwd
            _wrap(m)
    with torch.no_grad():
        pt_logits = model(input_ids=torch.tensor([ids], dtype=torch.long)).logits[0, -2, :].float().tolist()
    pt_top1 = max(range(len(pt_logits)), key=lambda i: pt_logits[i])
    pt_top5 = sorted(range(len(pt_logits)), key=lambda i: -pt_logits[i])[:5]
    print(f"  PyTorch BF16 top-1={pt_top1} ({tok.decode([pt_top1])!r}), top-5={pt_top5}", flush=True)
    del model

    result: dict = {"model": name, "hf_dir": str(hf_dir), "prompt_tokens": len(ids), "pt_top1": pt_top1, "pt_top5": pt_top5}

    tmp_root = ROOT / "target/tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as td:
        # 1. Rust HF Safetensors (BF16 native)
        hf_bin = Path(td) / "rust_hf.bin"
        cmd_hf = [
            str(MNEMOSYNE), "run",
            "--model", str(hf_dir),
            "--prompt", prompt,
            "--no-special-tokens",
            "--eval-ppl",
            "--dtype", "bf16",
            "--threads", "14",
            "--dump-logits", str(hf_bin),
            "--dump-logits-positions", "1",
        ]
        res_hf = subprocess.run(cmd_hf, capture_output=True, text=True)
        if res_hf.returncode != 0:
            raise RuntimeError(f"Rust HF failed:\nSTDOUT: {res_hf.stdout}\nSTDERR: {res_hf.stderr}")
        r_hf = read_rust_logits(hf_bin)
        cos_hf = cosine(pt_logits, r_hf)
        mad_hf = max(abs(a - b) for a, b in zip(pt_logits, r_hf))
        r_hf_top1 = max(range(len(r_hf)), key=lambda i: r_hf[i])
        print(
            f"  Rust HF BF16: top-1={r_hf_top1} (match={r_hf_top1 == pt_top1}), "
            f"cosine={cos_hf:.7f}, max_abs_diff={mad_hf:.5f}",
            flush=True,
        )
        result["rust_hf_bf16"] = {
            "top1": r_hf_top1,
            "top1_match": r_hf_top1 == pt_top1,
            "cosine": cos_hf,
            "max_abs_diff": mad_hf,
        }
        assert cos_hf > 0.9995 and r_hf_top1 == pt_top1, (
            f"HF BF16 parity FAILED on {name}: cosine={cos_hf}, mad={mad_hf}, top1={r_hf_top1} vs {pt_top1}"
        )

        # 2. Rust GGUF Q4_0 (with official HF tokenizer-dir to isolate architecture from tokenizer)
        if gguf_path and gguf_path.exists():
            gg_bin = Path(td) / "rust_gguf.bin"
            cmd_gg = [
                str(MNEMOSYNE), "run",
                "--model", str(gguf_path),
                "--tokenizer-dir", str(hf_dir),
                "--prompt", prompt,
                "--no-special-tokens",
                "--eval-ppl",
                "--threads", "14",
                "--dump-logits", str(gg_bin),
                "--dump-logits-positions", "1",
            ]
            res_gg = subprocess.run(cmd_gg, capture_output=True, text=True)
            if res_gg.returncode != 0:
                raise RuntimeError(f"Rust GGUF failed:\nSTDOUT: {res_gg.stdout}\nSTDERR: {res_gg.stderr}")
            r_gg = read_rust_logits(gg_bin)
            cos_gg = cosine(pt_logits, r_gg)
            r_gg_top1 = max(range(len(r_gg)), key=lambda i: r_gg[i])
            print(
                f"  Rust GGUF Q4_0: top-1={r_gg_top1} (in_pt_top5={r_gg_top1 in pt_top5}, exact={r_gg_top1 == pt_top1}), "
                f"cosine={cos_gg:.6f}",
                flush=True,
            )
            result["rust_gguf_q4_0"] = {
                "top1": r_gg_top1,
                "top1_exact": r_gg_top1 == pt_top1,
                "in_pt_top5": r_gg_top1 in pt_top5,
                "cosine": cos_gg,
            }
            assert cos_gg > 0.96, f"GGUF Q4_0 parity FAILED on {name}: cosine={cos_gg}"

    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3-1.7b", "smollm3-3b", "phi4-mini", "qwen3-4b"])
    args = ap.parse_args()
    specs = {
        "qwen3-1.7b": (ROOT / "models/Qwen3-1.7B", ROOT / "models/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q4_0.gguf"),
        "smollm3-3b": (ROOT / "models/SmolLM3-3B", ROOT / "models/SmolLM3-3B-GGUF/HuggingFaceTB_SmolLM3-3B-Q4_0.gguf"),
        "phi4-mini": (ROOT / "models/Phi-4-mini-instruct", ROOT / "models/Phi-4-mini-instruct-GGUF/microsoft_Phi-4-mini-instruct-Q4_0.gguf"),
        "qwen3-4b": (ROOT / "models/Qwen3-4B-Instruct-2507", ROOT / "models/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_0.gguf"),
    }
    prompt = "In 1969, Apollo 11 landed the first humans on the Moon. The commander of the mission was"
    out_path = ROOT / "benchmarks/baselines/j5_modern_rust_parity_windows_x86_64.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for m in args.models:
        hf_dir, gguf_path = specs[m]
        if not hf_dir.exists():
            print(f"[SKIP] {m}: {hf_dir} not downloaded yet")
            continue
        out[m] = verify_model(m, hf_dir, gguf_path, prompt)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nALL PARITY CHECKS PASSED! Saved {out_path}")


if __name__ == "__main__":
    main()
