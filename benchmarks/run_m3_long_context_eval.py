#!/usr/bin/env python3
"""Milestone 3 Stage M3.5: Long-Context Scaling, Perplexity, Logit Divergence,
and Needle-in-a-Haystack Retrieval Evaluation.

Uses released `mnemosyne-bench.exe` and `mnemosyne.exe` binaries only (zero duplicated
model execution in Python), enforcing an 11 GiB OS PeakWorkingSetSize guardrail.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MNEMOSYNE_EXE = ROOT / "target" / "release" / (
    "mnemosyne.exe" if os.name == "nt" else "mnemosyne"
)
MNEMOSYNE_BENCH_EXE = ROOT / "target" / "release" / (
    "mnemosyne-bench.exe" if os.name == "nt" else "mnemosyne-bench"
)
MODEL_05B = ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf"
TOK_05B = ROOT / "models/Qwen2.5-0.5B-Instruct"
MODEL_15B = ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf"
OUT_JSON = ROOT / "benchmarks" / "baselines" / "m3_long_context_eval_windows_x86_64.json"
RSS_LIMIT_BYTES = 11 * 1024**3


def run_process_with_peak_rss(cmd: list[str]) -> tuple[str, str, int | None]:
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        stdout_data, stderr_data = proc.communicate()
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        ok = psapi.GetProcessMemoryInfo(
            wintypes.HANDLE(int(proc._handle)), ctypes.byref(pmc), pmc.cb
        )
        peak_rss = int(pmc.PeakWorkingSetSize) if ok else None
    else:
        import resource

        before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        stdout_data, stderr_data = proc.communicate()
        after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        rss_bytes = after * (1 if sys.platform == "darwin" else 1024)
        peak_rss = rss_bytes if after >= before else None

    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{stderr_data}"
        )
    if peak_rss is not None and peak_rss > RSS_LIMIT_BYTES:
        raise RuntimeError(
            f"Safety RSS guard exceeded: {peak_rss / (1024**3):.2f} GiB > 11 GiB"
        )
    return stdout_data, stderr_data, peak_rss


def run_bench_point(
    model: Path,
    *,
    p_len: int,
    n_gen: int,
    kv_mode: str,
    kv_dtype: str,
    attention: str = "tiled",
    prefill_chunk: int | None = 512,
    snapkv_budget: int | None = None,
    threads: int = 14,
    reps: int = 1,
    warmup: int = 0,
    max_context: int | None = None,
) -> dict:
    cmd = [
        str(MNEMOSYNE_BENCH_EXE),
        "-m",
        str(model),
        "-p",
        str(p_len),
        "-n",
        str(n_gen),
        "-t",
        str(threads),
        "-r",
        str(reps),
        "--warmup",
        str(warmup),
        "--attention",
        attention,
        "--kv-mode",
        kv_mode,
        "--kv-dtype",
        kv_dtype,
        "-o",
        "json",
    ]
    if prefill_chunk is not None:
        cmd.extend(["--prefill-chunk", str(prefill_chunk)])
    if snapkv_budget is not None:
        cmd.extend(["--snapkv-budget", str(snapkv_budget)])
    if max_context is not None:
        cmd.extend(["--max-context", str(max_context)])

    stdout_data, _, peak_rss = run_process_with_peak_rss(cmd)
    payload = json.loads(stdout_data)
    row = payload["benchmarks"][0]
    row["os_peak_rss_bytes"] = peak_rss
    row["os_peak_rss_mib"] = round(peak_rss / (1024**2), 2) if peak_rss else None
    return row


def read_f32_bin(path: Path) -> list[float]:
    raw = path.read_bytes()
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}f", raw))


def logit_metrics(ref: list[float], got: list[float]) -> dict[str, float]:
    max_abs = 0.0
    diff_sq = 0.0
    ref_sq = 0.0
    got_sq = 0.0
    dot = 0.0
    if len(ref) != len(got) or not ref:
        raise ValueError(f"logit vector length mismatch: ref={len(ref)} got={len(got)}")
    for idx, (r, g) in enumerate(zip(ref, got)):
        if not (math.isfinite(r) and math.isfinite(g)):
            raise ValueError(f"non-finite logit at index {idx}: ref={r!r} got={g!r}")
        d = abs(r - g)
        if d > max_abs:
            max_abs = d
        diff_sq += (r - g) ** 2
        ref_sq += r * r
        got_sq += g * g
        dot += r * g
    rel_l2 = math.sqrt(diff_sq) / max(math.sqrt(ref_sq), 1e-12)
    cos = dot / max(math.sqrt(ref_sq) * math.sqrt(got_sq), 1e-12)

    # Exact FP64 log-softmax KL(softmax(ref) || softmax(got)): no silent tail drop
    # or probability flooring that could mask divergence.
    m_r = max(ref)
    m_g = max(got)
    exp_r = [math.exp(x - m_r) for x in ref]
    exp_g = [math.exp(x - m_g) for x in got]
    lse_r = m_r + math.log(sum(exp_r))
    lse_g = m_g + math.log(sum(exp_g))
    sum_r = sum(exp_r)
    kl = 0.0
    for r, g, er in zip(ref, got, exp_r):
        pr = er / sum_r
        if pr > 0.0:
            log_pr = r - lse_r
            log_pg = g - lse_g
            kl += pr * (log_pr - log_pg)
    kl = max(0.0, kl)
    return {
        "max_abs_err": max_abs,
        "rel_l2": rel_l2,
        "cosine_similarity": cos,
        "kl_ref_got": kl,
    }


PASSAGES = {
    "ml_systems_kv_cache": (
        "In autoregressive Transformer decoding, memory bandwidth dominates single-sequence "
        "latency because every newly generated token must load all linear projection weights "
        "plus every historical key and value vector across every attention layer. While matrix "
        "multiplications during prefill achieve high arithmetic intensity by sharing weights "
        "across a batch of prompt tokens, single-token decoding executes matrix-vector products "
        "with arithmetic intensity near two FLOPs per byte on unquantized weights. Reducing "
        "KV-cache byte traffic through FP16, INT8, KIVI asymmetric two-bit quantization, or "
        "importance-guided SnapKV token eviction directly increases the maximum context length "
        "that fits inside a fixed memory budget without triggering swap thrashing. Crucially, "
        "when tokens are evicted from a positional attention cache, rotary position embeddings "
        "must continue to advance using each sequence's monotonic logical cursor rather than "
        "re-indexing physical slots, ensuring that relative distance encodings remain exact "
        "between retained sink anchors, important middle spans, and the recent observation window. "
        "Tiled online softmax further keeps per-step scratch workspace constant regardless of "
        "sequence length by updating running maxima and exponential denominators per block."
    ),
    "astrophysics_observational": (
        "Radio interferometry synthesizes an aperture spanning thousands of kilometers by "
        "combining correlated wavefronts recorded across geographically separated dishes, "
        "allowing astronomers to resolve relativistic plasma jets emerging near supermassive "
        "black hole event horizons. Calibration pipelines compensate for tropospheric water "
        "vapor phase delays, clock drift at atomic frequency standards, and polarization leakage "
        "across dual-circular feeds before performing Fourier inversion and deconvolution. "
        "Complementing centimeter observations, spaceborne infrared spectrographs pierce dense "
        "protostellar dust clouds to measure rotational transitions of carbon monoxide, water, "
        "and complex prebiotic nitriles around young T Tauri stars. Detailed isotopic ratios in "
        "protoplanetary disks constrain how volatile molecules migrate inward across the snow line "
        "prior to rocky planetesimal accretion. Together with gravitational wave strain interferometers "
        "sensitive to sub-proton mirror displacements over multi-kilometer baselines, multi-messenger "
        "astrophysics now links compact object merger dynamics directly to kilonova nucleosynthesis "
        "yields observed across ultraviolet, optical, and near-infrared electromagnetic bands."
    ),
    "rust_lockfree_systems": (
        "Designing a bounded wait-free single-producer single-consumer ring buffer in Rust "
        "requires separating cache lines owned by producer indices from those updated by consumer "
        "threads to eliminate false sharing across coherent CPU caches. When two atomic counters "
        "sit inside the same sixty-four-byte coherence granule, every store invalidates the peer "
        "core's L1 cache line and stalls pipeline retirement behind MESI ownership transfers. "
        "Explicitly aligning each cursor to sixty-four bytes preserves linear throughput scaling. "
        "Acquire-release memory ordering establishes a strict happens-before edge between "
        "writing payload slots and publishing the updated tail index, avoiding heavier full-barrier "
        "sequential consistency instructions on weakly ordered ARM64 processors such as Apple "
        "Silicon. When capacity is exhausted, a memory-aware runtime rejects allocations via "
        "explicit typed errors backed by atomic reservation guards rather than silently resizing "
        "heap buffers past system RAM limits. Drop implementations automatically reconcile freed "
        "regions without violating borrow-checker aliasing invariants."
    ),
}


def run_eval_ppl(
    text: str,
    *,
    prefix_len: int,
    kv_mode: str,
    kv_dtype: str,
    snapkv_budget: int | None,
    snapkv_window: int | None,
    snapkv_sinks: int | None,
    dump_path: Path,
) -> dict:
    cmd = [
        str(MNEMOSYNE_EXE),
        "run",
        "--model",
        str(MODEL_05B),
        "--tokenizer-dir",
        str(TOK_05B),
        "--prompt",
        text,
        "--no-special-tokens",
        "--max-context",
        "1024",
        "--kv-mode",
        kv_mode,
        "--kv-dtype",
        kv_dtype,
        "--attention",
        "tiled",
        "--prefill-chunk",
        "64",
        "--eval-ppl",
        "--eval-prefix-len",
        str(prefix_len),
        "--dump-logits",
        str(dump_path),
        "--threads",
        "14",
        "--json",
    ]
    if snapkv_budget is not None:
        cmd.extend(["--snapkv-budget", str(snapkv_budget)])
    if snapkv_window is not None:
        cmd.extend(["--snapkv-window", str(snapkv_window)])
    if snapkv_sinks is not None:
        cmd.extend(["--snapkv-sinks", str(snapkv_sinks)])
    stdout_data, _, peak_rss = run_process_with_peak_rss(cmd)
    payload = json.loads(stdout_data)
    payload["os_peak_rss_bytes"] = peak_rss
    return payload


def run_needle_case(
    *,
    target_ctx_tokens: int,
    depth_frac: float,
    kv_mode: str,
    kv_dtype: str,
    snapkv_budget: int | None,
) -> dict:
    filler = (
        "Background note: systems engineers measure memory bandwidth, cache line contention, "
        "block sizes, and thermal throttling during routine laboratory hardware validation runs. "
    )
    needle = "Critical fact: The secret vault passkey is ALPHA-7492-MNEMO. "
    question = "\nQuestion: What is the exact secret vault passkey stated above?\nAnswer: The secret vault passkey is"

    # Approximate ~28 tokens per filler sentence -> adjust repeat count by context length
    total_sentences = max(4, (target_ctx_tokens - 36) // 26)
    insert_at = max(1, min(total_sentences - 1, int(round(total_sentences * depth_frac))))
    parts = [filler] * insert_at + [needle] + [filler] * (total_sentences - insert_at)
    prompt = "".join(parts) + question

    cmd = [
        str(MNEMOSYNE_EXE),
        "run",
        "--model",
        str(MODEL_15B),
        "--prompt",
        prompt,
        "--max-tokens",
        "16",
        "--temperature",
        "0.0",
        "--max-context",
        str(target_ctx_tokens + 256),
        "--kv-mode",
        kv_mode,
        "--kv-dtype",
        kv_dtype,
        "--attention",
        "tiled",
        "--prefill-chunk",
        "256",
        "--threads",
        "14",
        "--json",
    ]
    if snapkv_budget is not None:
        cmd.extend(["--snapkv-budget", str(snapkv_budget)])
        cmd.extend(["--snapkv-window", str(min(64, max(16, snapkv_budget // 4)))])
        cmd.extend(["--snapkv-sinks", "4"])
    stdout_data, _, peak_rss = run_process_with_peak_rss(cmd)
    payload = json.loads(stdout_data)
    gen_text = payload["generated_text"]
    passed = ("7492" in gen_text) and ("ALPHA" in gen_text or "MNEMO" in gen_text)
    return {
        "target_ctx_tokens": target_ctx_tokens,
        "actual_prompt_tokens": payload["prompt_tokens"],
        "depth_frac": depth_frac,
        "kv_mode": kv_mode,
        "kv_dtype": kv_dtype,
        "snapkv_budget": snapkv_budget,
        "passed": passed,
        "generated_text": gen_text,
        "kv_stats": payload.get("kv_stats"),
        "os_peak_rss_mib": round(peak_rss / (1024**2), 2) if peak_rss else None,
    }


def main() -> None:
    if not MNEMOSYNE_EXE.exists() or not MNEMOSYNE_BENCH_EXE.exists():
        raise SystemExit("Build release binaries first: cargo build --release --bin mnemosyne --bin mnemosyne-bench")

    print("=== Experiment A: Qwen2.5-0.5B-Q4_0 Long-Context Scaling (512..16384+) ===")
    exp_a = []
    # Run 512..16384 for F32, Int8, Kivi2Bit (progressive, watching timing for optional 32768)
    for ctx in [512, 1024, 2048, 4096, 8192, 16384]:
        reps = 2 if ctx <= 2048 else 1
        warmup = 1 if ctx <= 2048 else 0
        n_gen = 16 if ctx <= 2048 else 8
        configs = [
            ("contiguous", "f32"),
            ("quantized", "int8"),
            ("quantized", "kivi2"),
        ]
        for kv_mode, kv_dtype in configs:
            row = run_bench_point(
                MODEL_05B,
                p_len=ctx,
                n_gen=n_gen,
                kv_mode=kv_mode,
                kv_dtype=kv_dtype,
                prefill_chunk=512,
                reps=reps,
                warmup=warmup,
                max_context=ctx + n_gen + 32,
            )
            print(
                f"  0.5B ctx={ctx:5d} {kv_dtype:5s} | pp={row['pp_tok_s_median']:6.2f} "
                f"tg={row['tg_tok_s_median']:5.2f} tok/s | kv/tok={row['kv_bytes_per_logical_token']:8.1f} B "
                f"| rss={row['os_peak_rss_mib']} MiB"
            )
            exp_a.append(row)

    # Check if 16384 Kivi2Bit finished fast enough (< 150s prefill) to run 32768 cleanly
    kivi_16k = [r for r in exp_a if r["n_prompt"] == 16384 and r["kv_dtype"] == "kivi2"]
    exp_a_32k_note = "not_run"
    if kivi_16k and kivi_16k[0]["ttft_ms_median"] < 150_000.0:
        for kv_mode, kv_dtype in [("quantized", "int8"), ("quantized", "kivi2")]:
            row = run_bench_point(
                MODEL_05B,
                p_len=32768,
                n_gen=4,
                kv_mode=kv_mode,
                kv_dtype=kv_dtype,
                prefill_chunk=512,
                reps=1,
                warmup=0,
                max_context=32768 + 16,
            )
            print(
                f"  0.5B ctx=32768 {kv_dtype:5s} | pp={row['pp_tok_s_median']:6.2f} "
                f"tg={row['tg_tok_s_median']:5.2f} tok/s | kv/tok={row['kv_bytes_per_logical_token']:8.1f} B "
                f"| rss={row['os_peak_rss_mib']} MiB"
            )
            exp_a.append(row)
        exp_a_32k_note = "measured_int8_kivi2"
    else:
        exp_a_32k_note = "skipped_time_envelope"

    print("\n=== Experiment B: Qwen2.5-1.5B-Q4_0 Context Scaling (512..4096) ===")
    exp_b = []
    for ctx in [512, 1024, 2048, 4096]:
        for kv_mode, kv_dtype, snap_b in [
            ("contiguous", "f32", None),
            ("quantized", "f16", None),
            ("quantized", "int8", None),
            ("quantized", "int4", None),
            ("quantized", "kivi2", None),
            ("snapkv", "f32", ctx // 2),
        ]:
            row = run_bench_point(
                MODEL_15B,
                p_len=ctx,
                n_gen=8,
                kv_mode=kv_mode,
                kv_dtype=kv_dtype,
                prefill_chunk=256,
                snapkv_budget=snap_b,
                reps=1,
                warmup=0,
                max_context=ctx + 32,
            )
            print(
                f"  1.5B ctx={ctx:4d} {kv_mode:10s}/{kv_dtype:5s} | pp={row['pp_tok_s_median']:5.2f} "
                f"tg={row['tg_tok_s_median']:5.2f} tok/s | kv/tok={row['kv_bytes_per_logical_token']:9.1f} B "
                f"| evicted={row['evicted_tokens']}"
            )
            exp_b.append(row)

    print("\n=== Experiment C: Multi-Passage PPL & Logit Divergence (3 Passages, Qwen2.5-0.5B-Q4_0) ===")
    exp_c = []
    variants = [
        ("f32_exact", "contiguous", "f32", None, None, None),
        ("paged_f32", "paged", "f32", None, None, None),
        ("f16", "quantized", "f16", None, None, None),
        ("bf16", "quantized", "bf16", None, None, None),
        ("int8", "quantized", "int8", None, None, None),
        ("int4", "quantized", "int4", None, None, None),
        ("kivi2", "quantized", "kivi2", None, None, None),
        ("snapkv_50pct", "snapkv", "f32", 80, 24, 4),
        ("snapkv_35pct", "snapkv", "f32", 56, 20, 4),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for p_name, text in PASSAGES.items():
            ref_payload = run_eval_ppl(
                text,
                prefix_len=128,
                kv_mode="contiguous",
                kv_dtype="f32",
                snapkv_budget=None,
                snapkv_window=None,
                snapkv_sinks=None,
                dump_path=tmp / f"{p_name}_ref.bin",
            )
            ref_logits = read_f32_bin(tmp / f"{p_name}_ref.bin")
            ref_ppl = ref_payload["perplexity"]
            print(f"  Passage '{p_name}': tokens={ref_payload['tokens']} steps={ref_payload['eval_steps']} ref_ppl={ref_ppl:.4f}")
            for label, kv_mode, kv_dtype, s_b, s_w, s_s in variants:
                if label == "f32_exact":
                    res = ref_payload
                    div = {"max_abs_err": 0.0, "rel_l2": 0.0, "cosine_similarity": 1.0, "kl_ref_got": 0.0}
                else:
                    lpath = tmp / f"{p_name}_{label}.bin"
                    res = run_eval_ppl(
                        text,
                        prefix_len=128,
                        kv_mode=kv_mode,
                        kv_dtype=kv_dtype,
                        snapkv_budget=s_b,
                        snapkv_window=s_w,
                        snapkv_sinks=s_s,
                        dump_path=lpath,
                    )
                    div = logit_metrics(ref_logits, read_f32_bin(lpath))
                delta_ppl = res["perplexity"] - ref_ppl
                print(
                    f"    {label:12s} | ppl={res['perplexity']:7.4f} (delta={delta_ppl:+6.4f}) "
                    f"| rel_l2={div['rel_l2']:.4e} cos={div['cosine_similarity']:.6f} kl={div['kl_ref_got']:.4e}"
                )
                exp_c.append({
                    "passage": p_name,
                    "variant": label,
                    "tokens": res["tokens"],
                    "eval_prefix_len": res["eval_prefix_len"],
                    "eval_steps": res["eval_steps"],
                    "perplexity": res["perplexity"],
                    "delta_ppl": delta_ppl,
                    "logit_divergence": div,
                    "kv_stats": res.get("kv_stats"),
                })

    print("\n=== Experiment D: Needle-in-a-Haystack Retrieval (Qwen2.5-1.5B-Q4_0) ===")
    exp_d = []
    needle_configs = [
        ("f32", "contiguous", "f32", None),
        ("f16", "quantized", "f16", None),
        ("int8", "quantized", "int8", None),
        ("int4", "quantized", "int4", None),
        ("kivi2", "quantized", "kivi2", None),
        ("snapkv_50pct", "snapkv", "f32", 256),
    ]
    for depth in [0.15, 0.50, 0.85]:
        for label, kv_mode, kv_dtype, s_b in needle_configs:
            r = run_needle_case(
                target_ctx_tokens=512,
                depth_frac=depth,
                kv_mode=kv_mode,
                kv_dtype=kv_dtype,
                snapkv_budget=s_b,
            )
            r["variant"] = label
            print(
                f"  ctx~512 depth={depth:.2f} {label:12s} | pass={str(r['passed']):5s} "
                f"| tok={r['actual_prompt_tokens']} | out={r['generated_text']!r}"
            )
            exp_d.append(r)

    # Also test ctx~1024 middle depth across core methods
    for label, kv_mode, kv_dtype, s_b in [
        ("f32", "contiguous", "f32", None),
        ("int8", "quantized", "int8", None),
        ("kivi2", "quantized", "kivi2", None),
        ("snapkv_50pct", "snapkv", "f32", 512),
    ]:
        r = run_needle_case(
            target_ctx_tokens=1024,
            depth_frac=0.50,
            kv_mode=kv_mode,
            kv_dtype=kv_dtype,
            snapkv_budget=s_b,
        )
        r["variant"] = label
        print(
            f"  ctx~1024 depth=0.50 {label:12s} | pass={str(r['passed']):5s} "
            f"| tok={r['actual_prompt_tokens']} | out={r['generated_text']!r}"
        )
        exp_d.append(r)

    out_doc = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "python": sys.version.split()[0],
        },
        "exp_a_32k_status": exp_a_32k_note,
        "experiment_a_0_5b_context_scaling": exp_a,
        "experiment_b_1_5b_context_scaling": exp_b,
        "experiment_c_multipassage_ppl_and_divergence": exp_c,
        "experiment_d_needle_retrieval": exp_d,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
