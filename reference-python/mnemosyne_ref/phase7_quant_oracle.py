#!/usr/bin/env python3
"""Phase 7 quantization reference check:
1. Verifies exact GGML Q8_0 (34B/blk) and Q4_0 (18B/blk) layout & dot math in Python.
2. Runs real SmolLM2-135M-Instruct & Qwen2.5-0.5B-Instruct through Mnemosyne CLI
   across `f32`, `bf16`, `q8_0`, and `q4_0`, checking logit cosine/KL & weight memory savings.
"""

from __future__ import annotations

import argparse
import struct
import subprocess
from pathlib import Path

import numpy as np


def py_quantize_q8_0(vec: np.ndarray) -> bytes:
    assert vec.size % 32 == 0
    out = bytearray()
    for blk in vec.reshape(-1, 32):
        amax = float(np.max(np.abs(blk)))
        d = np.float16(amax / 127.0)
        d_f = float(d)
        inv_d = 0.0 if d_f == 0.0 else 1.0 / d_f
        q = np.clip(np.rint(blk * inv_d), -127, 127).astype(np.int8)
        out.extend(struct.pack("<e", d))
        out.extend(q.tobytes())
    return bytes(out)


def py_dequantize_q8_0(buf: bytes) -> np.ndarray:
    assert len(buf) % 34 == 0
    vals = []
    for i in range(0, len(buf), 34):
        (d,) = struct.unpack("<e", buf[i : i + 2])
        q = np.frombuffer(buf[i + 2 : i + 34], dtype=np.int8).astype(np.float32)
        vals.append(q * float(d))
    return np.concatenate(vals)


def py_quantize_q4_0(vec: np.ndarray) -> bytes:
    assert vec.size % 32 == 0
    out = bytearray()
    for blk in vec.reshape(-1, 32):
        idx = int(np.argmax(np.abs(blk)))
        d = np.float16(float(blk[idx]) / -8.0)
        d_f = float(d)
        inv_d = 0.0 if d_f == 0.0 else 1.0 / d_f
        out.extend(struct.pack("<e", d))
        for j in range(16):
            q0 = int(np.clip(np.floor(float(blk[j]) * inv_d + 8.5), 0, 15))
            q1 = int(np.clip(np.floor(float(blk[j + 16]) * inv_d + 8.5), 0, 15))
            out.append(q0 | (q1 << 4))
    return bytes(out)


def py_dequantize_q4_0(buf: bytes) -> np.ndarray:
    assert len(buf) % 18 == 0
    vals = []
    for i in range(0, len(buf), 18):
        (d,) = struct.unpack("<e", buf[i : i + 2])
        raw = np.frombuffer(buf[i + 2 : i + 18], dtype=np.uint8)
        lo = (raw & 0x0F).astype(np.int32) - 8
        hi = (raw >> 4).astype(np.int32) - 8
        vals.append(np.concatenate([lo, hi]).astype(np.float32) * float(d))
    return np.concatenate(vals)


def check_numpy_quant_math() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.5, size=512).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=512).astype(np.float32)
    ref = float(np.dot(w, x))

    q8_bytes = py_quantize_q8_0(w)
    w_q8 = py_dequantize_q8_0(q8_bytes)
    assert len(q8_bytes) == (512 // 32) * 34
    dot_q8 = float(np.dot(w_q8, x))
    assert abs(dot_q8 - ref) < 0.1, f"Q8_0 oracle err: {dot_q8} vs {ref}"

    q4_bytes = py_quantize_q4_0(w)
    w_q4 = py_dequantize_q4_0(q4_bytes)
    assert len(q4_bytes) == (512 // 32) * 18
    dot_q4 = float(np.dot(w_q4, x))
    scale_bound = float(np.linalg.norm(w) * np.linalg.norm(x))
    assert abs(dot_q4 - ref) / scale_bound < 0.03, f"Q4_0 oracle err: {dot_q4} vs {ref}"
    print(f"PASS Python GGML layout check (ref={ref:.4f}, q8={dot_q8:.4f}, q4={dot_q4:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Phase 7 quantization math & model sweeps")
    parser.add_argument("--bin", type=Path, default=Path("target/release/mnemosyne.exe"))
    parser.add_argument("--sweep-models", action="store_true")
    args = parser.parse_args()

    check_numpy_quant_math()

    if not args.sweep_models:
        return

    for mdir in [Path("models/SmolLM2-135M-Instruct"), Path("models/Qwen2.5-0.5B-Instruct")]:
        ref = mdir / "hf_reference_m2.json"
        if not (mdir.exists() and ref.exists()):
            continue
        for dt in ["f32", "bf16", "q8_0", "q4_0"]:
            print(f"\n=== {mdir.name} --dtype {dt} ===", flush=True)
            subprocess.run(
                [
                    str(args.bin),
                    "run",
                    "--model-dir",
                    str(mdir),
                    "--dtype",
                    dt,
                    "--verify-json",
                    str(ref),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
