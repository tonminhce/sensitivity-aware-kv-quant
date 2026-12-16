"""Reproduce every experiment behind the workshop paper, in one command.

Why
---
The paper claims to be reproducible. This script is what that claim means in
practice: it reads `paper/configs/workshop_experiments.json` - the single
source of truth for the configurations - and executes exactly those commands,
in order, checking afterwards that the artifact each configuration promises
actually exists.

The configurations live in a JSON file rather than in this script on purpose:
a configuration that is not in the file cannot be run by mistake, and the
file is what a reader can diff against the paper.

Usage
-----
    python research/reproduce_workshop.py --list
    python research/reproduce_workshop.py --only mechanism_test_0.5b
    python research/reproduce_workshop.py --dry-run
    python research/reproduce_workshop.py --check-only

Note
----
The measurement steps are **long**: the task-level evaluation runs 160 needle
trials, each of which is a full prefill and decode of the model. The steps
are executed one at a time, never concurrently, because the project measures
host load and a concurrent benchmark would invalidate the timings.
"""


from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "paper" / "configs" / "workshop_experiments.json"


def load() -> list[dict]:
    if not CONFIG_PATH.exists():
        raise SystemExit(f"missing configuration file: {CONFIG_PATH}")
    doc = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return doc["configs"]


def artifact_present(artifact: str) -> bool:
    path = ROOT / artifact
    if artifact.endswith("/"):
        return path.is_dir() and any(path.iterdir())
    return path.exists()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--only", default="", help="run only these config keys (comma separated)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    configs = load()
    if args.only:
        wanted = {k.strip() for k in args.only.split(",") if k.strip()}
        configs = [c for c in configs if c["key"] in wanted]
        if not configs:
            raise SystemExit("no configuration matched " + str(sorted(wanted)))

    if args.list:
        for c in configs:
            present = artifact_present(c["artifact"])
            print("[{0}] {1:38s} {2}".format(c["status"], c["key"], "artifact present" if present else "ARTIFACT MISSING"))
            print("    $ " + " ".join(c["command"]))
        return

    if args.check_only:
        missing = [c for c in configs if not artifact_present(c["artifact"])]
        for c in missing:
            print("MISSING " + c["key"] + " -> " + c["artifact"])
        print(f"{len(configs) - len(missing)}/{len(configs)} artifact(s) present")
        raise SystemExit(1 if missing else 0)

    for c in configs:
        cmd = c["command"]
        print("=" * 72)
        print("$ " + " ".join(cmd))
        print("  -> " + c["artifact"] + "   (results section " + c["results_section"] + ")")
        if args.dry_run:
            continue
        started = time.time()
        result = subprocess.run(cmd, cwd=str(ROOT))
        elapsed = time.time() - started
        print(f"  exit={result.returncode}  elapsed={elapsed:.1f}s")
        if result.returncode != 0:
            raise SystemExit("step failed: " + c["key"])
        if not artifact_present(c["artifact"]):
            raise SystemExit("the step finished but produced no artifact: " + c["artifact"])
    print("=" * 72)
    print("all configurations executed")


if __name__ == "__main__":
    main()