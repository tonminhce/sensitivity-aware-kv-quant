"""Compare an evaluator build with the stored outputs of the frozen evaluator.

    python benchmarks/j7_revision/compare_evaluators.py --bin <evaluator> --out report.json

A few stored jobs per model and precision are run again. On the machine that made
the stored outputs, every NLL and every generated token must be identical
(`--exact`). On another CPU family the report shows how far the values are apart;
it never changes a result file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import run_j7_pipeline as j7  # noqa: E402

RAW = HERE / "raw_runs"


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pick(jobs: list[dict[str, Any]], done: set[str], per_dtype: int) -> list[dict[str, Any]]:
    """First finished jobs of every precision, each with a different KV profile where possible."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for job in jobs:
        profile = (job["kv_dtype"], job["kv_profile"])
        if job["job_id"] in done and profile not in seen and len(groups[job["kv_dtype"]]) < per_dtype:
            seen.add(profile)
            groups[job["kv_dtype"]].append(job)
    return [job for group in groups.values() for job in group]


def evaluate(binary: Path, model: str, jobs: list[dict[str, Any]], threads: int) -> dict[str, dict[str, Any]]:
    spec = j7.MODEL_SPECS[model]
    with tempfile.TemporaryDirectory(dir=RAW, prefix="compare_") as tmp:
        jobs_path, out_path = Path(tmp) / "jobs.jsonl", Path(tmp) / "out.jsonl"
        jobs_path.write_text("".join(json.dumps(job) + "\n" for job in jobs), encoding="utf-8")
        cmd = [str(binary), "--model", str(ROOT / spec["gguf"]), "--tokenizer-dir", str(ROOT / spec["hf_dir"])]
        cmd += ["--jobs", str(jobs_path), "--output", str(out_path), "--threads", str(threads), "--chunk-size", "64"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        return {row["job_id"]: row for row in read_rows(out_path)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=list(j7.MODEL_SPECS), choices=list(j7.MODEL_SPECS))
    ap.add_argument("--per-dtype", type=int, default=1, help="jobs per precision in each stored file")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--exact", action="store_true", help="fail on any difference")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    report: dict[str, Any] = {
        "host": platform.platform(),
        "machine": platform.machine(),
        "binary": args.bin.name,
        "binary_sha256": hashlib.sha256(args.bin.read_bytes()).hexdigest(),
        "jobs": [],
    }
    for model in args.models:
        jobs, stored = [], {}
        for path in sorted(RAW.glob(f"stage4_*_{model}_jobs.jsonl")):
            old = {row["job_id"]: row for row in read_rows(path.with_name(path.name.replace("_jobs.jsonl", "_out.jsonl")))}
            chosen = pick(read_rows(path), set(old), args.per_dtype)
            # A job id may occur in two files with a different task, so it gets the file name.
            for job in chosen:
                new_id = f"{path.stem}/{job['job_id']}"
                stored[new_id] = old[job["job_id"]]
                jobs.append({**job, "job_id": new_id})
        new = evaluate(args.bin.resolve(), model, jobs, args.threads)
        for job in jobs:
            a, b = stored[job["job_id"]], new[job["job_id"]]
            row = {"model": model, "job": job["job_id"], "kv_dtype": job["kv_dtype"], "mode": job["mode"]}
            if job["mode"] == "ppl":
                row |= {"stored": a["nll_sum"], "new": b["nll_sum"], "same": a["nll_sum"] == b["nll_sum"], "relative": abs(b["nll_sum"] / a["nll_sum"] - 1)}
            else:
                x, y = a["generated_ids"], b["generated_ids"]
                row |= {"same": x == y, "common_prefix": next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y))), "tokens": len(x)}
            row["same_kv_stats"] = a["kv_stats"] == b["kv_stats"]
            report["jobs"].append(row)
        rows = [r for r in report["jobs"] if r["model"] == model]
        worst = max((r["relative"] for r in rows if r["mode"] == "ppl"), default=0.0)
        print(f"{model}: {sum(r['same'] and r['same_kv_stats'] for r in rows)}/{len(rows)} identical, largest NLL difference {worst:.2e}", flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    same = all(r["same"] and r["same_kv_stats"] for r in report["jobs"])
    return int(args.exact and not same)


if __name__ == "__main__":
    raise SystemExit(main())
