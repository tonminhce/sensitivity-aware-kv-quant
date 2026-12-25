"""Compare an evaluator build with the per-article NLL in the committed PC baselines.

    python benchmarks/j7_revision/compare_with_baselines.py --bin <evaluator> --out report.json

`compare_evaluators.py` needs the raw outputs of the workstation, which are not in Git.
The committed baselines hold the same NLL per article, so this check works on any clone.
The report is descriptive. Rounding every cached tensor amplifies last-bit differences: on the
Mac, adding the four partial sums of a KV dot product in another order already moves the NLL of an
article by 2.4e-3 (median of 120 jobs), as much as the distance to the workstation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import run_j7_pipeline as j7  # noqa: E402

ARMS = {
    "j7_ext_ppl": ["uniform_f16", "uniform_k8v8", "KL_sweep_key"],
    "j7_confirm_ppl": ["uniform_k8v4", "uniform_k4v4", "P1_key", "P1_joint", "P1_val_only"],
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["qwen3-1.7b", "phi4-mini", "smollm3-3b"], choices=list(j7.MODEL_SPECS))
    ap.add_argument("--articles", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    docs = {d["article_id"]: d for d in json.loads(j7.SEALED_TEST_PATH.read_text(encoding="utf-8"))["test_ppl"]}
    report = {
        "host": platform.platform(),
        "binary_sha256": hashlib.sha256(args.bin.read_bytes()).hexdigest(),
        "threads": args.threads,
        "jobs": [],
    }
    for model in args.models:
        jobs, stored = [], {}
        for stem, arms in ARMS.items():
            path = ROOT / "benchmarks" / "baselines" / f"{stem}_windows_x86_64.json"
            cell = json.loads(path.read_text(encoding="utf-8"))["cells"][f"{model}__half"]
            for name in arms:
                arm = cell["arms"][name]
                for row in cell["per_article"][name][: args.articles]:
                    doc = docs[row["article_id"]]["by_model"][model]
                    assert doc["token_ids_sha256"] == row["token_ids_sha256"], row["article_id"]
                    job_id = f"{name}__{row['article_id']}"
                    stored[job_id] = row
                    jobs.append(
                        {
                            "job_id": job_id,
                            "mode": "ppl",
                            "kv_dtype": arm["kv_dtype"],
                            "kv_profile": arm["kv_profile"],
                            "token_ids": doc["token_ids"],
                            "chunk_size": 64,
                            "expected_kv_bytes_per_token": arm["expected_bytes"],
                        }
                    )
        spec = j7.MODEL_SPECS[model]
        with tempfile.TemporaryDirectory() as tmp:
            jobs_path, out_path = Path(tmp) / "jobs.jsonl", Path(tmp) / "out.jsonl"
            jobs_path.write_text("".join(json.dumps(job) + "\n" for job in jobs), encoding="utf-8")
            cmd = [str(args.bin.resolve()), "--model", str(ROOT / spec["gguf"]), "--tokenizer-dir", str(ROOT / spec["hf_dir"])]
            cmd += ["--jobs", str(jobs_path), "--output", str(out_path), "--threads", str(args.threads), "--chunk-size", "64"]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            new = {r["job_id"]: r for r in map(json.loads, out_path.read_text(encoding="utf-8").splitlines())}
        for job in jobs:
            old, row = stored[job["job_id"]], new[job["job_id"]]
            assert row["eval_steps"] == old["eval_steps"], job["job_id"]
            relative = row["nll_sum"] / old["nll_sum"] - 1
            report["jobs"].append({"model": model, "job": job["job_id"], "stored": old["nll_sum"], "new": row["nll_sum"], "relative": relative})
            print(f"{model:12} {job['job_id']:36} {relative:+.2e}", flush=True)
    worst = max(abs(r["relative"]) for r in report["jobs"])
    print(f"{len(report['jobs'])} jobs, largest relative NLL difference {worst:.2e}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
