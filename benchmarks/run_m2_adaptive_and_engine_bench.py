#!/usr/bin/env python3
"""Milestone 2 Stage M2.5 benchmarks:

Experiment A: Intel i5-14600K hybrid P/E-core thread sweep (1..20 threads) and
split `--prefill-threads` / `--decode-threads` tuning on SmolLM2-135M (bf16/q4_0)
and Qwen2.5-0.5B-Q4_0 GGUF.

Experiment B: Reproducible comparisons between Mnemosyne, official llama.cpp
(`llama-bench.exe`), and Hugging Face Transformers (CPU) across matched GGUF and
Safetensors models up to Qwen2.5-7B-Q4_0 within the 16 GB host budget.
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
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
MNEMOSYNE_EXE = ROOT / "target" / "release" / ("mnemosyne.exe" if os.name == "nt" else "mnemosyne")
LLAMA_BENCH_EXE = ROOT / "tools" / "llama-cpp" / "llama-bench.exe"

OUT_THREADS = ROOT / "benchmarks" / "baselines" / "m2_adaptive_threads_windows_x86_64.json"
OUT_COMPARE = ROOT / "benchmarks" / "baselines" / "m2_engine_comparison_windows_x86_64.json"

PROMPT_64_BASE = (
    "In modern systems engineering, memory bandwidth often limits autoregressive "
    "language model decoding more strongly than floating point arithmetic throughput. "
    "When generating one token at a time with key value caching enabled, linear layers "
    "execute matrix vector products whose byte traffic vastly exceeds FLOP counts on CPU "
    "and unified memory architectures across consumer desktops today."
)


def run_process_with_peak_rss(cmd: list[str]) -> tuple[str, str, int | None]:
    """Run subprocess and sample exact OS PeakWorkingSetSize (Windows) / ru_maxrss."""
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

        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout_data, stderr_data = proc.communicate()
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        ok = psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(proc._handle)), ctypes.byref(pmc), pmc.cb)
        peak_rss = int(pmc.PeakWorkingSetSize) if ok else None
    else:
        import resource

        before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout_data, stderr_data = proc.communicate()
        after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        rss_bytes = after * (1 if sys.platform == "darwin" else 1024)
        peak_rss = rss_bytes if after >= before else None

    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{stderr_data}")
    return stdout_data, stderr_data, peak_rss


def run_mnemosyne_once(
    model_path: Path,
    *,
    dtype: str | None = None,
    prompt: str = PROMPT_64_BASE,
    max_tokens: int = 32,
    max_context: int = 256,
    budget_mb: int | None = None,
    threads: int | None = None,
    prefill_threads: int | None = None,
    decode_threads: int | None = None,
) -> dict:
    cmd = [
        str(MNEMOSYNE_EXE),
        "run",
        "--model",
        str(model_path),
        "--prompt",
        prompt,
        "--max-tokens",
        str(max_tokens),
        "--temperature",
        "0.0",
        "--max-context",
        str(max_context),
        "--no-special-tokens",
        "--json",
    ]
    if dtype is not None:
        cmd.extend(["--dtype", dtype])
    if budget_mb is not None:
        cmd.extend(["--budget-mb", str(budget_mb)])
    if threads is not None:
        cmd.extend(["--threads", str(threads)])
    if prefill_threads is not None:
        cmd.extend(["--prefill-threads", str(prefill_threads)])
    if decode_threads is not None:
        cmd.extend(["--decode-threads", str(decode_threads)])

    stdout_data, _, peak_rss = run_process_with_peak_rss(cmd)
    lines = [ln.strip() for ln in stdout_data.splitlines() if ln.strip().startswith("{")]
    data = json.loads(lines[-1])
    data["os_peak_rss_bytes"] = peak_rss
    return data


def percentile95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)
    return float(s[idx])


def aggregate_mnemosyne_runs(
    label: str,
    model_path: Path,
    *,
    dtype: str | None = None,
    max_tokens: int = 32,
    budget_mb: int | None = None,
    threads: int | None = None,
    prefill_threads: int | None = None,
    decode_threads: int | None = None,
    warmup: int = 1,
    repeats: int = 3,
    rss_ceiling_gb: float = 11.0,
) -> dict:
    for _ in range(warmup):
        w = run_mnemosyne_once(
            model_path,
            dtype=dtype,
            max_tokens=max_tokens,
            budget_mb=budget_mb,
            threads=threads,
            prefill_threads=prefill_threads,
            decode_threads=decode_threads,
        )
        rss = w.get("os_peak_rss_bytes") or 0
        if rss > rss_ceiling_gb * (1024**3):
            return {
                "label": label,
                "threads": threads,
                "prefill_threads": prefill_threads,
                "decode_threads": decode_threads,
                "aborted_due_to_rss_ceiling": True,
                "single_run": w,
            }

    runs = []
    for _ in range(repeats):
        r = run_mnemosyne_once(
            model_path,
            dtype=dtype,
            max_tokens=max_tokens,
            budget_mb=budget_mb,
            threads=threads,
            prefill_threads=prefill_threads,
            decode_threads=decode_threads,
        )
        runs.append(r)
        if (r.get("os_peak_rss_bytes") or 0) > rss_ceiling_gb * (1024**3):
            break

    ttfts = [r["ttft_ms"] for r in runs]
    prefills = [r["prefill_tok_per_sec"] for r in runs]
    decodes = [r["decode_tok_per_sec"] for r in runs]
    tpots = [r["tpot_ms"] for r in runs]
    loads = [r["load_ms"] for r in runs]
    rss_vals = [r["os_peak_rss_bytes"] for r in runs if r.get("os_peak_rss_bytes")]

    return {
        "label": label,
        "weights_dtype": runs[0]["weights_dtype"],
        "threads": threads,
        "prefill_threads": prefill_threads,
        "decode_threads": decode_threads,
        "warmup": warmup,
        "repeats_completed": len(runs),
        "prompt_tokens": runs[0]["prompt_tokens"],
        "generated_tokens": runs[0]["generated_tokens"],
        "load_ms_median": statistics.median(loads),
        "ttft_ms_median": statistics.median(ttfts),
        "ttft_ms_p95": percentile95(ttfts),
        "prefill_tok_s_median": statistics.median(prefills),
        "tpot_ms_median": statistics.median(tpots),
        "tpot_ms_p95": percentile95(tpots),
        "decode_tok_s_median": statistics.median(decodes),
        "weights_bytes": runs[0]["weights_bytes"],
        "kv_cache_bytes": runs[0]["kv_cache_bytes"],
        "managed_peak_bytes": max(r["peak_tracked_bytes"] for r in runs),
        "os_peak_rss_bytes": max(rss_vals) if rss_vals else None,
        "os_peak_rss_mib": round(max(rss_vals) / (1024**2), 2) if rss_vals else None,
    }


def run_llama_bench(model_path: Path, threads_list: list[int], n_prompt: int, n_gen: int, reps: int) -> list[dict]:
    if not LLAMA_BENCH_EXE.exists():
        return []
    t_arg = ",".join(str(t) for t in threads_list)
    cmd = [
        str(LLAMA_BENCH_EXE),
        "-m",
        str(model_path),
        "-p",
        str(n_prompt),
        "-n",
        str(n_gen),
        "-t",
        t_arg,
        "-r",
        str(reps),
        "-o",
        "json",
    ]
    stdout_data, _, peak_rss = run_process_with_peak_rss(cmd)
    entries = json.loads(stdout_data)
    for e in entries:
        e["llama_bench_process_peak_rss_bytes"] = peak_rss
    return entries


def run_hf_cpu_subprocess(model_dir: Path, torch_dtype_str: str, threads: int, max_tokens: int) -> dict:
    py_code = f"""
import json, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads({threads})
t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained({str(model_dir)!r})
dtype = torch.{torch_dtype_str}
model = AutoModelForCausalLM.from_pretrained({str(model_dir)!r}, dtype=dtype).eval()
load_ms = (time.perf_counter() - t0) * 1000.0
enc = tok({PROMPT_64_BASE!r}, return_tensors="pt", add_special_tokens=False)
ids = enc["input_ids"]
prompt_len = ids.shape[1]

def run_once():
    with torch.no_grad():
        tp0 = time.perf_counter()
        out = model(input_ids=ids, use_cache=True)
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        past = out.past_key_values
        ttft = (time.perf_counter() - tp0) * 1000.0
        td0 = time.perf_counter()
        for _ in range(1, {max_tokens}):
            out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            past = out.past_key_values
        decode_ms = (time.perf_counter() - td0) * 1000.0
    return ttft, decode_ms

# 1 warmup + 3 measured
run_once()
ttfts, decodes = [], []
for _ in range(3):
    t, d = run_once()
    ttfts.append(t)
    decodes.append(d)
import statistics
med_ttft = statistics.median(ttfts)
med_dec = statistics.median(decodes)
steps = max(1, {max_tokens} - 1)
print(json.dumps({{
    "engine": "hf_transformers_cpu",
    "dtype": "{torch_dtype_str}",
    "threads": {threads},
    "prompt_tokens": int(prompt_len),
    "generated_tokens": {max_tokens},
    "load_ms": load_ms,
    "ttft_ms_median": med_ttft,
    "prefill_tok_s_median": prompt_len / max(med_ttft / 1000.0, 1e-9),
    "decode_ms_median": med_dec,
    "tpot_ms_median": med_dec / steps,
    "decode_tok_s_median": steps / max(med_dec / 1000.0, 1e-9),
}}))
"""
    stdout_data, _, peak_rss = run_process_with_peak_rss([sys.executable, "-c", py_code])
    res = json.loads(stdout_data.strip().splitlines()[-1])
    res["os_peak_rss_bytes"] = peak_rss
    res["os_peak_rss_mib"] = round(peak_rss / (1024**2), 2) if peak_rss else None
    return res


def run_experiment_a() -> dict:
    print("=== Experiment A: Intel i5-14600K Hybrid Thread Sweep ===")
    sweep_threads = [1, 2, 4, 6, 8, 12, 14, 20]
    workloads = [
        ("SmolLM2-135M-bf16", ROOT / "models" / "SmolLM2-135M-Instruct", "bf16"),
        ("SmolLM2-135M-q4_0", ROOT / "models" / "SmolLM2-135M-Instruct", "q4_0"),
        ("Qwen2.5-0.5B-GGUF-q4_0", ROOT / "models" / "Qwen2.5-0.5B-Instruct-GGUF" / "qwen2.5-0.5b-instruct-q4_0.gguf", None),
    ]

    all_workloads = []
    for wlabel, wpath, wdtype in workloads:
        if not wpath.exists():
            print(f"SKIP {wlabel}")
            continue
        rows = []
        for t in sweep_threads:
            r = aggregate_mnemosyne_runs(
                f"{wlabel}_t{t}", wpath, dtype=wdtype, max_tokens=32, threads=t, warmup=1, repeats=3
            )
            rows.append(r)
            print(
                f"  {wlabel:22s} t={t:2d}: prefill={r['prefill_tok_s_median']:6.1f} tok/s | "
                f"decode={r['decode_tok_s_median']:5.2f} tok/s (tpot={r['tpot_ms_median']:5.2f} ms)"
            )
        best_p = max(rows, key=lambda x: x["prefill_tok_s_median"])["threads"]
        best_d = max(rows, key=lambda x: x["decode_tok_s_median"])["threads"]
        split_res = aggregate_mnemosyne_runs(
            f"{wlabel}_split_p{best_p}_d{best_d}",
            wpath,
            dtype=wdtype,
            max_tokens=32,
            prefill_threads=best_p,
            decode_threads=best_d,
            warmup=1,
            repeats=3,
        )
        print(
            f"  >> BEST prefill_t={best_p}, decode_t={best_d} -> split prefill={split_res['prefill_tok_s_median']:.1f} tok/s, "
            f"decode={split_res['decode_tok_s_median']:.2f} tok/s"
        )
        all_workloads.append(
            {
                "workload": wlabel,
                "uniform_sweep": rows,
                "best_uniform_prefill_threads": best_p,
                "best_uniform_decode_threads": best_d,
                "split_prefill_decode_run": split_res,
            }
        )

    payload = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "processor": platform.processor(),
            "logical_cores": os.cpu_count(),
            "notes": "Intel Core i5-14600K hybrid architecture: 6 P-cores (12 threads) + 8 E-cores (8 threads) = 14 physical cores / 20 logical threads",
        },
        "workloads": all_workloads,
    }
    OUT_THREADS.parent.mkdir(parents=True, exist_ok=True)
    OUT_THREADS.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_THREADS}")
    return payload


def run_experiment_b() -> dict:
    print("\n=== Experiment B: Engine Comparison (Mnemosyne vs llama.cpp b13171 vs HF Transformers CPU) ===")
    gguf_models = [
        ("Qwen2.5-0.5B-Q4_0", ROOT / "models" / "Qwen2.5-0.5B-Instruct-GGUF" / "qwen2.5-0.5b-instruct-q4_0.gguf", 32, 3, None),
        ("Qwen2.5-0.5B-Q8_0", ROOT / "models" / "Qwen2.5-0.5B-Instruct-GGUF" / "qwen2.5-0.5b-instruct-q8_0.gguf", 32, 3, None),
        ("Qwen2.5-1.5B-Q4_0", ROOT / "models" / "Qwen2.5-1.5B-Instruct-GGUF" / "qwen2.5-1.5b-instruct-q4_0.gguf", 32, 3, 2048),
        ("Qwen2.5-1.5B-Q8_0", ROOT / "models" / "Qwen2.5-1.5B-Instruct-GGUF" / "qwen2.5-1.5b-instruct-q8_0.gguf", 32, 3, 2560),
        ("Qwen2.5-3B-Q4_0", ROOT / "models" / "Qwen2.5-3B-Instruct-GGUF" / "qwen2.5-3b-instruct-q4_0.gguf", 32, 2, 3072),
        ("Qwen2.5-7B-Q4_0", ROOT / "models" / "Qwen2.5-7B-Instruct-GGUF" / "qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf", 16, 1, 6144),
    ]

    gguf_comparisons = []
    for label, gpath, max_tok, reps, budget_mb in gguf_models:
        if not gpath.exists():
            print(f"SKIP {label}")
            continue
        t0 = time.perf_counter()
        l_entries = run_llama_bench(gpath, [6, 14], n_prompt=64, n_gen=max_tok, reps=3)
        l_wall = time.perf_counter() - t0
        print(f"[{label}] llama-bench ({l_wall:.1f}s):")
        for e in l_entries:
            kind = "pp" if e.get("n_prompt", 0) > 0 else "tg"
            print(
                f"    llama.cpp t={e['n_threads']:2d} {kind}: avg={e['avg_ts']:7.2f} tok/s "
                f"(stddev={e['stddev_ts']:.2f}, mem={e['model_size']/(1024**2):.1f} MiB)"
            )

        m_rows = []
        for t in [6, 14]:
            m_res = aggregate_mnemosyne_runs(
                f"{label}_t{t}",
                gpath,
                max_tokens=max_tok,
                budget_mb=budget_mb,
                threads=t,
                warmup=1,
                repeats=reps,
            )
            m_rows.append(m_res)
            print(
                f"    Mnemosyne t={t:2d}: prefill={m_res['prefill_tok_s_median']:6.2f} tok/s | "
                f"decode={m_res['decode_tok_s_median']:6.2f} tok/s | "
                f"ledger={m_res['managed_peak_bytes']/(1024**2):.1f} MiB | rss={m_res['os_peak_rss_mib']} MiB"
            )

        gguf_comparisons.append(
            {
                "model_label": label,
                "gguf_file": str(gpath.relative_to(ROOT)),
                "matched_threads": [6, 14],
                "mnemosyne": m_rows,
                "llama_bench": l_entries,
            }
        )

    hf_comparisons = []
    hf_models = [
        ("SmolLM2-135M-Instruct", ROOT / "models" / "SmolLM2-135M-Instruct", "bfloat16", "bf16"),
        ("Qwen2.5-0.5B-Instruct", ROOT / "models" / "Qwen2.5-0.5B-Instruct", "bfloat16", "bf16"),
    ]
    for label, mdir, hf_dt, mn_dt in hf_models:
        if not mdir.exists():
            continue
        for t in [6, 14]:
            mn = aggregate_mnemosyne_runs(
                f"{label}_{mn_dt}_t{t}", mdir, dtype=mn_dt, max_tokens=32, threads=t, warmup=1, repeats=2
            )
            hf = run_hf_cpu_subprocess(mdir, hf_dt, threads=t, max_tokens=32)
            print(
                f"[{label} {hf_dt} t={t}] Mnemosyne decode={mn['decode_tok_s_median']:.2f} tok/s (rss={mn['os_peak_rss_mib']} MiB) "
                f"vs HF CPU decode={hf['decode_tok_s_median']:.2f} tok/s (rss={hf['os_peak_rss_mib']} MiB)"
            )
            hf_comparisons.append({"model_label": label, "threads": t, "mnemosyne": mn, "hf_transformers": hf})

    payload = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "processor": platform.processor(),
            "logical_cores": os.cpu_count(),
        },
        "timing_boundary_notes": (
            "llama-bench reports isolated synthetic token-loop pp/tg throughput excluding tokenizer & sampling; "
            "Mnemosyne measures full-process cold load + TTFT prefill (including first token sample) + full decode loop "
            "with UTF-8 decoding; HF Transformers CPU includes full model forward with torch.bfloat16 KV cache."
        ),
        "gguf_vs_llama_cpp": gguf_comparisons,
        "safetensors_vs_hf_transformers": hf_comparisons,
    }
    OUT_COMPARE.parent.mkdir(parents=True, exist_ok=True)
    OUT_COMPARE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_COMPARE}")
    return payload


def main() -> None:
    if not MNEMOSYNE_EXE.exists():
        raise SystemExit(f"Release binary missing: {MNEMOSYNE_EXE}")
    run_experiment_a()
    run_experiment_b()


if __name__ == "__main__":
    main()
