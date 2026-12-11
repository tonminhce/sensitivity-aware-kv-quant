#!/usr/bin/env python3
"""Milestone 3 Stage M3.2: Fair Engine-to-Engine Benchmark Suite.

Runs matched `mnemosyne-bench` and `tools/llama-cpp/llama-bench.exe` workloads
(load once -> synthetic prompt prefill `pp` -> single-token KV decode `tg`)
across cached Qwen2.5 GGUF models, recording:
- Throughput distributions (median, mean, stddev, p95, min, max tok/s)
- TTFT / TPOT latency
- Managed peak tracked allocations + OS PeakWorkingSetSize (`psapi`)
- Stage breakdown and operator ForwardProfile on 7B-Q4_0
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MNEMOSYNE_BENCH_EXE = ROOT / "target" / "release" / (
    "mnemosyne-bench.exe" if os.name == "nt" else "mnemosyne-bench"
)
LLAMA_BENCH_EXE = ROOT / "tools" / "llama-cpp" / "llama-bench.exe"
OUT_JSON = ROOT / "benchmarks" / "baselines" / "m3_engine_bench_windows_x86_64.json"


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
    return stdout_data, stderr_data, peak_rss


def run_mnemosyne_bench(
    model_path: Path,
    *,
    n_prompt: int,
    n_gen: int,
    threads: list[int],
    reps: int,
    warmup: int = 1,
    budget_mb: int | None = None,
    profile: bool = False,
    breakdown: bool = False,
) -> dict:
    cmd = [
        str(MNEMOSYNE_BENCH_EXE),
        "-m",
        str(model_path),
        "-p",
        str(n_prompt),
        "-n",
        str(n_gen),
        "-t",
        ",".join(str(t) for t in threads),
        "-r",
        str(reps),
        "--warmup",
        str(warmup),
        "-o",
        "json",
    ]
    if budget_mb is not None:
        cmd.extend(["--budget-mb", str(budget_mb)])
    if profile:
        cmd.append("--profile")
    if breakdown:
        cmd.append("--breakdown")
    stdout_data, _, peak_rss = run_process_with_peak_rss(cmd)
    payload = json.loads(stdout_data)
    payload["os_peak_rss_bytes"] = peak_rss
    return payload


def run_llama_bench(
    model_path: Path,
    *,
    n_prompt: int,
    n_gen: int,
    threads: list[int],
    reps: int,
) -> list[dict]:
    if not LLAMA_BENCH_EXE.exists():
        return []
    cmd = [
        str(LLAMA_BENCH_EXE),
        "-m",
        str(model_path),
        "-p",
        str(n_prompt),
        "-n",
        str(n_gen),
        "-t",
        ",".join(str(t) for t in threads),
        "-r",
        str(reps),
        "-o",
        "json",
    ]
    stdout_data, _, peak_rss = run_process_with_peak_rss(cmd)
    rows = json.loads(stdout_data)
    for row in rows:
        row["os_peak_rss_bytes"] = peak_rss
    return rows


def main() -> None:
    if not MNEMOSYNE_BENCH_EXE.exists():
        raise SystemExit(
            f"Missing {MNEMOSYNE_BENCH_EXE}. Build with cargo build --release --bin mnemosyne-bench"
        )

    workloads = [
        {
            "name": "Qwen2.5-0.5B-Q4_0",
            "path": ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf",
            "n_prompt": 64,
            "n_gen": 32,
            "threads": [6, 14],
            "reps": 3,
            "budget_mb": None,
        },
        {
            "name": "Qwen2.5-0.5B-Q8_0",
            "path": ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf",
            "n_prompt": 64,
            "n_gen": 32,
            "threads": [6, 14],
            "reps": 3,
            "budget_mb": None,
        },
        {
            "name": "Qwen2.5-1.5B-Q4_0",
            "path": ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf",
            "n_prompt": 64,
            "n_gen": 32,
            "threads": [6, 14],
            "reps": 3,
            "budget_mb": None,
        },
        {
            "name": "Qwen2.5-1.5B-Q8_0",
            "path": ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q8_0.gguf",
            "n_prompt": 64,
            "n_gen": 32,
            "threads": [6, 14],
            "reps": 3,
            "budget_mb": None,
        },
        {
            "name": "Qwen2.5-3B-Q4_0",
            "path": ROOT / "models/Qwen2.5-3B-Instruct-GGUF/qwen2.5-3b-instruct-q4_0.gguf",
            "n_prompt": 64,
            "n_gen": 32,
            "threads": [6, 14],
            "reps": 3,
            "budget_mb": 4096,
        },
        {
            "name": "Qwen2.5-7B-Q4_0",
            "path": ROOT / "models/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf",
            "n_prompt": 64,
            "n_gen": 16,
            "threads": [6, 14],
            "reps": 3,
            "budget_mb": 6144,
        },
    ]

    results = []
    for spec in workloads:
        model_path = spec["path"]
        if not model_path.exists():
            print(f"[SKIP] Missing {model_path}")
            continue
        print(f"Benchmarking {spec['name']} (p={spec['n_prompt']}, n={spec['n_gen']}, t={spec['threads']})...")
        m_res = run_mnemosyne_bench(
            model_path,
            n_prompt=spec["n_prompt"],
            n_gen=spec["n_gen"],
            threads=spec["threads"],
            reps=spec["reps"],
            warmup=1,
            budget_mb=spec["budget_mb"],
            profile=(spec["name"] == "Qwen2.5-7B-Q4_0"),
            breakdown=(spec["name"] in ("Qwen2.5-1.5B-Q4_0", "Qwen2.5-7B-Q4_0")),
        )
        l_res = run_llama_bench(
            model_path,
            n_prompt=spec["n_prompt"],
            n_gen=spec["n_gen"],
            threads=spec["threads"],
            reps=spec["reps"],
        )

        # Print compact summary per model
        for row in m_res["benchmarks"]:
            t = row["threads"]
            l_pp = [
                r for r in l_res
                if r.get("n_threads") == t and r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0
            ]
            l_tg = [
                r for r in l_res
                if r.get("n_threads") == t and r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0
            ]
            l_pp_s = f"{l_pp[0]['avg_ts']:.2f}" if l_pp else "n/a"
            l_tg_s = f"{l_tg[0]['avg_ts']:.2f}" if l_tg else "n/a"
            print(
                f"  t={t:2d} | Mnemosyne pp={row['pp_tok_s_median']:.2f} tg={row['tg_tok_s_median']:.2f} tok/s "
                f"| llama-bench pp={l_pp_s} tg={l_tg_s} tok/s"
            )

        results.append(
            {
                "name": spec["name"],
                "model_path": str(model_path.relative_to(ROOT)).replace("\\", "/"),
                "mnemosyne_bench": m_res,
                "llama_bench": l_res,
            }
        )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "os": platform.platform(),
            "arch": platform.machine(),
            "python": sys.version.split()[0],
            "mnemosyne_bench": str(MNEMOSYNE_BENCH_EXE.relative_to(ROOT)).replace("\\", "/"),
            "llama_bench": str(LLAMA_BENCH_EXE.relative_to(ROOT)).replace("\\", "/")
            if LLAMA_BENCH_EXE.exists()
            else None,
        },
        "results": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
