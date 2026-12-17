#!/usr/bin/env python3
"""Milestone 4 (Phase 12): SIMD Quantized KV Throughput, Mixed-Precision Ablation,
and Closed-Loop Adaptive Fixed-Budget Survival Evaluation.

Executes released `mnemosyne.exe` and `mnemosyne-bench.exe` binaries cleanly under
Windows `psapi` PeakWorkingSetSize tracking (11 GiB host safety guard).
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

MNEMOSYNE_EXE = ROOT / "target" / "release" / (
    "mnemosyne.exe" if os.name == "nt" else "mnemosyne"
)
MNEMOSYNE_BENCH_EXE = ROOT / "target" / "release" / (
    "mnemosyne-bench.exe" if os.name == "nt" else "mnemosyne-bench"
)
MODEL_05B = ROOT / "models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_0.gguf"
MODEL_3B = ROOT / "models/Qwen2.5-3B-Instruct-GGUF/qwen2.5-3b-instruct-q4_0.gguf"
TOK_05B = ROOT / "models/Qwen2.5-0.5B-Instruct"
MODEL_15B = ROOT / "models/Qwen2.5-1.5B-Instruct-GGUF/qwen2.5-1.5b-instruct-q4_0.gguf"
MODEL_7B = ROOT / "models/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_0-00001-of-00002.gguf"
OUT_JSON = ROOT / "benchmarks" / "baselines" / "m4_adaptive_memory_windows_x86_64.json"
# Partial runs (--only) must never overwrite a recorded full baseline; they are
# written to a separate, explicitly named artifact instead.
OUT_JSON_PARTIAL_PREFIX = "m4_adaptive_memory_"
# Raw per-run artifacts (dumped logits) are written INSIDE the workspace so the
# harness can always read them back regardless of host temp-directory policy.
# The directory is gitignored; paths are recorded in the results JSON.
WORK_DIR = ROOT / "benchmarks" / ".m4_work"
sys.path.insert(0, str(ROOT / "benchmarks"))
from host_load import HostLoadMonitor  # noqa: E402
# Offline per-model KV quality calibration (research/kv_quality_calibration.json).
# Derived from the recorded M4 baseline; see research/RESULTS.md Section 2.8.
CALIBRATION_PATH = ROOT / "research" / "kv_quality_calibration.json"
# Repetitions per throughput variant (protocol target >= 5, see A11).
EXP1_REPS = 5
# Generated tokens per repetition. 64 (not 16) so that the decode measurement
# spans a window long enough to average out per-token jitter; see the protocol
# amendment log in research/EXPERIMENT_PROTOCOL.md.
EXP1_N_GEN = 64
RSS_LIMIT_BYTES = 11 * 1024**3

from run_m3_long_context_eval import (  # noqa: E402
    PASSAGES,
    logit_metrics,
    read_f32_bin,
    run_process_with_peak_rss,
)


def run_process_allow_fail(cmd: list[str]) -> tuple[int, str, str, int | None]:
    """Runs a subprocess capturing exit code, stdout, stderr, and OS Peak RSS."""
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
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        stdout_data, stderr_data = proc.communicate()
        peak_rss = None

    if peak_rss is not None and peak_rss > RSS_LIMIT_BYTES:
        raise RuntimeError(
            f"Safety RSS guard exceeded: {peak_rss / (1024**3):.2f} GiB > 11 GiB"
        )
    return proc.returncode, stdout_data, stderr_data, peak_rss


def run_bench_variant(
    model: Path,
    *,
    p_len: int,
    n_gen: int,
    kv_mode: str,
    kv_dtype: str,
    kv_profile: str = "uniform",
    prefill_chunk: int = 256,
    threads: int = 14,
    reps: int = 2,
    warmup: int = 1,
    budget_mb: int | None = None,
    adaptive: bool = False,
    allow_lossy: bool = False,
    allow_eviction: bool = False,
    allow_extreme: bool = False,
    pressure_metric: str = "total",
    ladder_ordering: str = "compression",
    quality_calibration: str | None = None,
    require_retrieval_safe: bool = False,
    max_relative_ppl_delta: float | None = None,
    allow_fail: bool = False,
    host_load: HostLoadMonitor | None = None,
    host_load_label: str | None = None,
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
        "tiled",
        "--kv-mode",
        kv_mode,
        "--kv-dtype",
        kv_dtype,
        "--kv-profile",
        kv_profile,
        "--prefill-chunk",
        str(prefill_chunk),
        "--max-context",
        str(p_len + n_gen + 32),
        "-o",
        "json",
    ]
    if budget_mb is not None:
        cmd.extend(["--budget-mb", str(budget_mb)])
    if adaptive:
        cmd.append("--adaptive")
    if allow_lossy:
        cmd.append("--allow-lossy-kv")
    if allow_eviction:
        cmd.append("--allow-eviction")
    if allow_extreme:
        cmd.append("--allow-extreme-quant")
    cmd.extend(["--pressure-metric", pressure_metric])
    cmd.extend(["--ladder-ordering", ladder_ordering])
    if quality_calibration is not None:
        cmd.extend(["--quality-calibration", quality_calibration])
    if require_retrieval_safe:
        cmd.append("--require-retrieval-safe")
    if max_relative_ppl_delta is not None:
        cmd.extend(["--max-relative-ppl-delta", str(max_relative_ppl_delta)])

    if host_load is not None:
        host_load.measure(f"pre:{host_load_label}")
    rc, stdout_data, stderr_data, peak_rss = run_process_allow_fail(cmd)
    load_rec = (
        host_load.measure(f"post:{host_load_label}") if host_load is not None else None
    )
    if rc != 0:
        if not allow_fail:
            raise RuntimeError(f"Benchmark failed ({rc}): {' '.join(cmd)}\n{stderr_data}")
        return {
            "succeeded": False,
            "exit_code": rc,
            "error": stderr_data.strip().splitlines()[-1] if stderr_data.strip() else "unknown error",
            "budget_mb": budget_mb,
            "adaptive": adaptive,
            "allow_lossy_kv": allow_lossy,
            "pressure_metric": pressure_metric,
            "ladder_ordering": ladder_ordering,
            "quality_calibration": quality_calibration,
            "require_retrieval_safe": require_retrieval_safe,
            "max_relative_ppl_delta": max_relative_ppl_delta,
            "os_peak_rss_mib": round(peak_rss / (1024**2), 2) if peak_rss else None,
        }
    payload = json.loads(stdout_data)
    row = payload["benchmarks"][0]
    row["succeeded"] = True
    row["kv_profile"] = kv_profile
    row["budget_mb"] = budget_mb
    row["pressure_metric"] = pressure_metric
    row["ladder_ordering"] = ladder_ordering
    row["quality_calibration"] = quality_calibration
    row["require_retrieval_safe"] = require_retrieval_safe
    row["max_relative_ppl_delta"] = max_relative_ppl_delta
    row["host_busy_fraction"] = (load_rec or {}).get("busy_fraction")
    row["host_load_window_s"] = (load_rec or {}).get("window_s")
    row["os_peak_rss_bytes"] = peak_rss
    row["os_peak_rss_mib"] = round(peak_rss / (1024**2), 2) if peak_rss else None
    return row


def run_eval_ppl_profile(
    text: str,
    *,
    prefix_len: int,
    kv_mode: str,
    kv_dtype: str,
    kv_profile: str,
    dump_path: Path,
    model: Path | None = None,
) -> dict:
    cmd = [
        str(MNEMOSYNE_EXE),
        "run",
        "--model",
        str(model or MODEL_05B),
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
        "--kv-profile",
        kv_profile,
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
    stdout_data, _, peak_rss = run_process_with_peak_rss(cmd)
    payload = json.loads(stdout_data)
    payload["os_peak_rss_bytes"] = peak_rss
    return payload


def contains_full_key(passkey: str, generated: str) -> bool:
    """Case-sensitive complete code. Surrounding explanatory text is allowed."""
    if not passkey:
        raise ValueError("empty passkey")
    pattern = r"(?<![A-Za-z0-9-])" + re.escape(passkey) + r"(?![A-Za-z0-9-])"
    return re.search(pattern, generated) is not None


def run_needle_variant(
    *,
    target_ctx_tokens: int,
    depth_frac: float,
    kv_mode: str,
    kv_dtype: str,
    kv_profile: str,
    passkey: str = "ALPHA-7492-MNEMO",
) -> dict:
    """Run one needle-retrieval trial.

    `passkey` is a **backward-compatible** keyword parameter: the default keeps
    the original `ALPHA-7492-MNEMO` needle and the original pass criterion
    byte-for-byte, so the existing Exp 2B results are unchanged. The powered
    payoff experiment (`benchmarks/run_m4_needle_payoff.py`, workshop plan W1)
    uses several distinct passkeys so that a trial is not merely a different
    insertion depth of the *same* string.

    The legacy field passed checks MNEMO and either ALPHA or 7492 for
    the default key. passed_full_key requires the whole code. W1 can
    select this score with --full-key and a separate output file.
    """
    filler = (
        "Background note: systems engineers measure memory bandwidth, cache line contention, "
        "block sizes, and thermal throttling during routine laboratory hardware validation runs. "
    )
    needle = f"Critical fact: The secret vault passkey is {passkey}. "
    question = "\nQuestion: What is the exact secret vault passkey stated above?\nAnswer: The secret vault passkey is"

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
        "20",
        "--temperature",
        "0.0",
        "--max-context",
        str(target_ctx_tokens + 256),
        "--kv-mode",
        kv_mode,
        "--kv-dtype",
        kv_dtype,
        "--kv-profile",
        kv_profile,
        "--attention",
        "tiled",
        "--prefill-chunk",
        "256",
        "--threads",
        "14",
        "--json",
    ]
    stdout_data, _, peak_rss = run_process_with_peak_rss(cmd)
    payload = json.loads(stdout_data)
    gen_text = payload["generated_text"]
    key_parts = [p for p in passkey.split("-") if p]
    key_token = key_parts[-1] if key_parts else passkey
    alt_tokens = key_parts[:-1]
    passed = (key_token in gen_text) and (
        any(t in gen_text for t in alt_tokens) if alt_tokens else True
    )
    return {
        "target_ctx_tokens": target_ctx_tokens,
        "actual_prompt_tokens": payload["prompt_tokens"],
        "depth_frac": depth_frac,
        "kv_mode": kv_mode,
        "kv_dtype": kv_dtype,
        "kv_profile": kv_profile,
        "passkey": passkey,
        "passed": passed,
        "passed_full_key": contains_full_key(passkey, gen_text),
        "generated_text": gen_text,
        "ttft_ms": payload.get("ttft_ms"),
        "decode_tok_s": payload.get("decode_tok_per_sec"),
        "kv_stats": payload.get("kv_stats"),
        "os_peak_rss_mib": round(peak_rss / (1024**2), 2) if peak_rss else None,
    }


def main() -> None:
    if not MNEMOSYNE_EXE.exists() or not MNEMOSYNE_BENCH_EXE.exists():
        raise SystemExit(
            "Build release binaries first: cargo build --release --bin mnemosyne --bin mnemosyne-bench"
        )

    parser = argparse.ArgumentParser(description="Milestone 4 adaptive-memory evaluation")
    parser.add_argument(
        "--only",
        default="all",
        help="comma-separated subset of experiments to run: exp1,exp2a,exp2b,exp3 (default: all)",
    )
    args = parser.parse_args()
    selected = {part.strip().lower() for part in args.only.split(",") if part.strip()}
    run_exp1 = selected == {"all"} or "exp1" in selected
    run_exp2a = selected == {"all"} or "exp2a" in selected
    run_exp2b = selected == {"all"} or "exp2b" in selected
    run_exp3 = selected == {"all"} or "exp3" in selected
    global OUT_JSON
    if selected != {"all"}:
        OUT_JSON = (
            ROOT
            / "benchmarks"
            / "baselines"
            / f"{OUT_JSON_PARTIAL_PREFIX}{'_'.join(sorted(selected))}_windows_x86_64.json"
        )
        print(f"Partial run: writing to {OUT_JSON.name} (full baseline is not overwritten)")

    git_rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    rustc_ver = subprocess.check_output(["rustc", "--version"], cwd=ROOT, text=True).strip()
    git_status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, text=True, capture_output=True
    ).stdout.strip()

    exp1: list[dict] = []
    exp2_ppl: list[dict] = []
    exp2_needle: list[dict] = []
    exp3: list[dict] = []
    host_load = HostLoadMonitor()

    def write_results() -> None:
        """Checkpoints the aggregated result document so a later failure keeps earlier data."""
        out_doc = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_rev,
            "git_status_porcelain": git_status,
            "rustc_version": rustc_ver,
            "host": {
                "os": platform.platform(),
                "arch": platform.machine(),
                "python": sys.version.split()[0],
            },
            "raw_artifact_dir": str(WORK_DIR.relative_to(ROOT)),
            "host_load_summary": host_load.summary() if host_load is not None else {"samples": 0},
            "exp1_simd_kv_throughput": exp1,
            "exp2_ppl_and_logit_divergence": exp2_ppl,
            "exp2_needle_retrieval": exp2_needle,
            "exp3_adaptive_budget_survival": exp3,
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

    print("=== Exp 1: SIMD Quantized KV Throughput (Qwen2.5-1.5B-Q4_0, t=14, chunk=256) ===")
    exp1 = []
    throughput_variants = [
        ("f32", "contiguous", "f32", "uniform"),
        ("f16", "quantized", "f16", "uniform"),
        ("bf16", "quantized", "bf16", "uniform"),
        ("int8", "quantized", "int8", "uniform"),
        ("int8k4v", "quantized", "int8k4v", "uniform"),
        ("pyramid_int8_4v", "quantized", "int8k4v", "pyramid-int8-4v"),
        ("int4", "quantized", "int4", "uniform"),
    ]
    # Protocol target (EXPERIMENT_PROTOCOL.md section 5, A11): >=5 repetitions per
    # variant for throughput, with the host-load control recorded per window.
    for ctx in ([2048, 4096] if run_exp1 else []):
        reps = EXP1_REPS
        warmup = 1
        for label, kv_mode, kv_dtype, kv_profile in throughput_variants:
            row = run_bench_variant(
                MODEL_15B,
                p_len=ctx,
                n_gen=EXP1_N_GEN,
                kv_mode=kv_mode,
                kv_dtype=kv_dtype,
                kv_profile=kv_profile,
                prefill_chunk=256,
                reps=reps,
                warmup=warmup,
                host_load=host_load,
                host_load_label=f"exp1_ctx{ctx}_{label}",
            )
            row["label"] = label
            busy = row.get("host_busy_fraction")
            print(
                f"  1.5B ctx={ctx:4d} {label:16s} | pp={row['pp_tok_s_median']:6.2f} "
                f"tg={row['tg_tok_s_median']:5.2f} tok/s "
                f"[min {row.get('tg_tok_s_min', 0):5.2f} max {row.get('tg_tok_s_max', 0):5.2f}] "
                f"| kv/tok={row['kv_bytes_per_logical_token']:8.1f} B "
                f"| rss={row['os_peak_rss_mib']} MiB "
                f"| host_busy={busy if busy is None else round(busy, 3)}"
            )
            exp1.append(row)
            write_results()  # checkpoint after every variant so an interrupted run keeps its data

    write_results()  # checkpoint after Exp 1

    print("\n=== Exp 2A: Mixed-Precision & Pyramid PPL / Logit Divergence (Qwen2.5-0.5B-Q4_0) ===")
    exp2_ppl = []
    ppl_variants = [
        ("f32_exact", "contiguous", "f32", "uniform"),
        ("f16", "quantized", "f16", "uniform"),
        ("int8", "quantized", "int8", "uniform"),
        ("pyramid_int8_4v", "quantized", "int8k4v", "pyramid-int8-4v"),
        ("int8k4v", "quantized", "int8k4v", "uniform"),
        # Iso-byte partner of `int8k4v` (identical managed KV bytes on an
        # even-layer model): half the layers are full Int8, half are full Int4,
        # instead of every layer being Int8-keys + Int4-values.
        ("interleaved_int8_int4", "quantized", "int8", "interleaved-int8-int4"),
        ("pyramid_int8_4", "quantized", "int4", "pyramid-int8-4"),
        ("int4", "quantized", "int4", "uniform"),
        ("kivi2", "quantized", "kivi2", "uniform"),
    ]
    tmp = WORK_DIR
    tmp.mkdir(parents=True, exist_ok=True)
    # The quality axis is measured on **two** model sizes. The 0.5B is the
    # original reference; the 3B (36 layers, also even, so the interleaved
    # schedule is byte-identical to `int8k4v` there too) tests whether the
    # iso-byte conclusion depends on the model size.
    quality_models = [("0.5B", MODEL_05B)]
    if MODEL_3B.exists():
        quality_models.append(("3B", MODEL_3B))
    for model_tag, model_path in quality_models:
        for p_name, text in (PASSAGES.items() if run_exp2a else []):
            ref_payload = run_eval_ppl_profile(
                text,
                prefix_len=128,
                kv_mode="contiguous",
                kv_dtype="f32",
                kv_profile="uniform",
                dump_path=tmp / f"{model_tag}_{p_name}_ref.bin",
                model=model_path,
            )
            ref_logits = read_f32_bin(tmp / f"{model_tag}_{p_name}_ref.bin")
            ref_ppl = ref_payload["perplexity"]
            print(f"  [{model_tag}] Passage '{p_name}': ref_ppl={ref_ppl:.4f}")
            for label, kv_mode, kv_dtype, kv_profile in ppl_variants:
                if label == "f32_exact":
                    res = ref_payload
                    div = {"max_abs_err": 0.0, "rel_l2": 0.0, "cosine_similarity": 1.0, "kl_ref_got": 0.0}
                else:
                    lpath = tmp / f"{model_tag}_{p_name}_{label}.bin"
                    res = run_eval_ppl_profile(
                        text,
                        prefix_len=128,
                        kv_mode=kv_mode,
                        kv_dtype=kv_dtype,
                        kv_profile=kv_profile,
                        dump_path=lpath,
                        model=model_path,
                    )
                    div = logit_metrics(ref_logits, read_f32_bin(lpath))
                delta_ppl = res["perplexity"] - ref_ppl
                print(
                    f"    {label:16s} | ppl={res['perplexity']:7.4f} ({delta_ppl:+7.4f}) "
                    f"| cos={div['cosine_similarity']:.6f} kl={div['kl_ref_got']:.4e}"
                )
                exp2_ppl.append(
                    {
                        "model": model_tag,
                        "passage": p_name,
                        "variant": label,
                        "perplexity": res["perplexity"],
                        "delta_ppl": delta_ppl,
                        "logit_divergence": div,
                        "kv_stats": res.get("kv_stats"),
                    }
                )

    write_results()  # checkpoint after Exp 2A

    print("\n=== Exp 2B: Mixed-Precision & Pyramid Needle Retrieval (Qwen2.5-1.5B-Q4_0) ===")
    exp2_needle = []
    needle_variants = [
        ("f32", "contiguous", "f32", "uniform"),
        ("int8", "quantized", "int8", "uniform"),
        ("pyramid_int8_4v", "quantized", "int8k4v", "pyramid-int8-4v"),
        ("int8k4v", "quantized", "int8k4v", "uniform"),
        # `kivi2` is the rung the quality-ordered ladder selects for the 1.5B
        # survival scenario, so it MUST have needle coverage for the ladder
        # argument to hold (see research/RESULTS.md Sections 2.5-2.6).
        ("kivi2", "quantized", "kivi2", "uniform"),
        ("int4", "quantized", "int4", "uniform"),
        # Iso-byte partner of `int8k4v`: identical managed KV bytes on an
        # even-layer model, but the asymmetry is spread across *layers* rather
        # than across key/value within each layer.
        ("interleaved_int8_int4", "quantized", "int8", "interleaved-int8-int4"),
    ]
    for depth in ([0.15, 0.50, 0.85] if run_exp2b else []):
        for label, kv_mode, kv_dtype, kv_profile in needle_variants:
            r = run_needle_variant(
                target_ctx_tokens=512,
                depth_frac=depth,
                kv_mode=kv_mode,
                kv_dtype=kv_dtype,
                kv_profile=kv_profile,
            )
            r["variant"] = label
            print(
                f"  ctx~512 d={depth:.2f} {label:16s} | pass={str(r['passed']):5s} | out={r['generated_text']!r}"
            )
            exp2_needle.append(r)

    for label, kv_mode, kv_dtype, kv_profile in (
        [
            ("f32", "contiguous", "f32", "uniform"),
            ("int8", "quantized", "int8", "uniform"),
            ("pyramid_int8_4v", "quantized", "int8k4v", "pyramid-int8-4v"),
            ("int8k4v", "quantized", "int8k4v", "uniform"),
            ("kivi2", "quantized", "kivi2", "uniform"),
            ("interleaved_int8_int4", "quantized", "int8", "interleaved-int8-int4"),
        ]
        if run_exp2b
        else []
    ):
        r = run_needle_variant(
            target_ctx_tokens=1024,
            depth_frac=0.50,
            kv_mode=kv_mode,
            kv_dtype=kv_dtype,
            kv_profile=kv_profile,
        )
        r["variant"] = label
        print(
            f"  ctx~1024 d=0.50 {label:16s} | pass={str(r['passed']):5s} | out={r['generated_text']!r}"
        )
        exp2_needle.append(r)

    write_results()  # checkpoint after Exp 2B

    print("\n=== Exp 3: Closed-Loop Adaptive Fixed-Budget Survival Stress Tests ===")
    # Tight fixed budgets where static F32 KV fails cleanly with MemoryBudgetExceeded
    # and lossless --adaptive also refuses silent degradation, while --adaptive --allow-lossy-kv survives!
    exp3 = []
    survival_scenarios = [
        # Qwen2.5-0.5B-Q4_0 (403.20 MiB weights + 96 MiB F32 KV at 4096): 432 MiB ceiling.
        ("0.5B_ctx4096_432mb", MODEL_05B, 4096, 432, 16),
        # Qwen2.5-1.5B-Q4_0 (1011.16 MiB weights + 224 MiB F32 KV at 4096): 1056 MiB ceiling
        # (44.84 MiB headroom above weights; KIVI/Pyramid 2-bit KV ~26.5 MB at 4096 tokens).
        ("1.5B_ctx4096_1056mb", MODEL_15B, 4096, 1056, 16),
    ]
    if MODEL_7B.exists():
        # Qwen2.5-7B-Q4_0 (4220.43 MiB weights + ~112 MiB F32 KV at 1024): 4288 MiB ceiling
        # (67.57 MiB headroom above weights; compressed KV ~11-23 MiB at 1024 tokens).
        survival_scenarios.append(("7B_ctx1024_4288mb", MODEL_7B, 1024, 4288, 8))

    for name, model_path, ctx, budget_mb, n_gen in (survival_scenarios if run_exp3 else []):
        for mode_label, adaptive, allow_lossy, allow_extreme, metric, ladder, cal, retrieval_safe, ppl_delta, may_fail in [
            ("static_f32", False, False, False, "total", "compression", None, False, None, True),
            ("adaptive_lossless_only", True, False, False, "total", "compression", None, False, None, True),
            ("adaptive_lossy", True, True, False, "total", "compression", None, False, None, False),
            # Ablation A8: identical policy, but pressure is measured against the
            # growable headroom (hard limit minus fixed weight bytes) instead of the
            # total ceiling. Tests hypothesis H7.
            ("adaptive_lossy_headroom", True, True, False, "headroom", "compression", None, False, None, False),
            # Ablation A14: quality-ordered ladder (Kivi2Bit before the Pareto-
            # dominated uniform Int4 rung). See research/RESULTS.md Section 2.5.
            (
                "adaptive_lossy_quality_ladder",
                True,
                True,
                False,
                "headroom",
                "quality",
                None,
                False,
                None,
                False,
            ),
            # Ablation A15: the quality guardrail. The offline calibration marks both
            # 2-bit rungs as retrieval-unsafe, so the controller must REFUSE to
            # transcode into them instead of silently degrading quality. A refusal
            # can surface as an explicit budget failure, so this row is allowed to
            # fail and the failure is recorded rather than raised.
            # See research/RESULTS.md Section 2.8.
            (
                "adaptive_lossy_quality_guard",
                True,
                True,
                False,
                "headroom",
                "quality",
                str(CALIBRATION_PATH),
                True,
                0.20,
                True,
            ),
            # Ablation A15b: the interaction matrix of the two guardrails.
            # `guard_ppl_only` sets a LOOSE perplexity threshold (2.0) that still
            # admits `kivi2` (worst-passage relative PPL delta 1.654) and disables
            # the retrieval constraint, so it should reach the 2-bit rung.
            # `guard_retrieval_only` keeps the retrieval constraint and drops the
            # perplexity one. The contrast between the two rows isolates which
            # constraint does the work.
            (
                "adaptive_lossy_guard_ppl_only",
                True,
                True,
                False,
                "headroom",
                "quality",
                str(CALIBRATION_PATH),
                False,
                2.0,
                True,
            ),
            (
                "adaptive_lossy_guard_retrieval_only",
                True,
                True,
                False,
                "headroom",
                "quality",
                str(CALIBRATION_PATH),
                True,
                None,
                True,
            ),
        ]:
            row = run_bench_variant(
                model_path,
                p_len=ctx,
                n_gen=n_gen,
                kv_mode="contiguous",
                kv_dtype="f32",
                prefill_chunk=256,
                reps=1,
                warmup=0,
                budget_mb=budget_mb,
                adaptive=adaptive,
                allow_lossy=allow_lossy,
                allow_extreme=allow_extreme,
                pressure_metric=metric,
                ladder_ordering=ladder,
                quality_calibration=cal,
                require_retrieval_safe=retrieval_safe,
                max_relative_ppl_delta=ppl_delta,
                allow_fail=may_fail,
            )
            row["scenario"] = name
            row["mode_label"] = mode_label
            if row["succeeded"]:
                adap = row.get("adaptive") or {}
                ev_n = len(adap.get("events", []))
                print(
                    f"  {name:20s} {mode_label:22s} | PASS | pp={row['pp_tok_s_median']:5.2f} "
                    f"tg={row['tg_tok_s_median']:5.2f} | final_kv={adap.get('final_kv_precision')} "
                    f"| events={ev_n} | peak={row['peak_tracked_bytes'] / (1024**2):.1f}/{budget_mb} MiB "
                    f"| rss={row['os_peak_rss_mib']} MiB"
                )
            else:
                print(
                    f"  {name:20s} {mode_label:22s} | REJECTED ({row['error'][:80]})"
                )
            exp3.append(row)

    write_results()
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
