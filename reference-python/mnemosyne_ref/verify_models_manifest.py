#!/usr/bin/env python3
"""Generate or verify pinned model revision + SHA-256 manifest in models.manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi

TRACKED_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def collect_local_models(models_dir: Path) -> dict:
    api = HfApi()
    repo_map = {
        "SmolLM2-135M-Instruct": ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f7736647e04a841bd1f5829064c5cb278f"),
        "SmolLM2-360M-Instruct": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eab8489c3eb913e2fb7e9045a4f7b0a"),
        "Qwen2.5-0.5B-Instruct": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
        "Qwen2.5-1.5B-Instruct": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf8bc6f802a9b08277e08f491a70c"),
        "Qwen2.5-0.5B-Instruct-GGUF": ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29932eb113cf6aa7c942a840ff196"),
        "Qwen2.5-1.5B-Instruct-GGUF": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "91cad51170dc774d2c7513ef0a5fd09d4c772e2b"),
        "Qwen2.5-3B-Instruct-GGUF": ("Qwen/Qwen2.5-3B-Instruct-GGUF", "7dabda4d13d59c90c9f9f63b6ef3c2d8a6f4b321"),
        "Qwen2.5-7B-Instruct-GGUF": ("Qwen/Qwen2.5-7B-Instruct-GGUF", "bb5d59e06d95b9ee1b8b4f417eb6e7c3e45b4f0b"),
    }
    entries = {}
    if not models_dir.exists():
        return {"schema_version": 1, "models": entries}

    for sub in sorted(models_dir.iterdir()):
        if not sub.is_dir():
            continue
        repo_id, pinned_rev = repo_map.get(sub.name, (sub.name, "unknown"))
        try:
            info = api.model_info(repo_id)
            pinned_rev = info.sha
        except Exception:
            pass
        files = {}
        for p in sorted(sub.iterdir()):
            if not p.is_file():
                continue
            if p.name.startswith("hf_reference") or p.name.endswith(".json") and p.name not in TRACKED_FILES:
                continue
            if p.suffix in {".safetensors", ".gguf"} or p.name in TRACKED_FILES:
                files[p.name] = {
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
        if files:
            entries[sub.name] = {
                "repo_id": repo_id,
                "revision": pinned_rev,
                "files": files,
            }
    return {"schema_version": 1, "models": entries}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or update models.manifest.json")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--manifest", type=Path, default=Path("models.manifest.json"))
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.write:
        manifest = collect_local_models(args.models_dir)
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.manifest} ({len(manifest['models'])} models)")
        return

    if args.check:
        if not args.manifest.exists():
            raise SystemExit(f"Missing manifest: {args.manifest}")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        for name, spec in manifest.get("models", {}).items():
            sub = args.models_dir / name
            if not sub.exists():
                print(f"SKIP {name}: not present locally")
                continue
            for fname, meta in spec["files"].items():
                fpath = sub / fname
                if not fpath.exists():
                    raise SystemExit(f"FAIL {name}/{fname}: missing")
                if fpath.stat().st_size != meta["bytes"]:
                    raise SystemExit(f"FAIL {name}/{fname}: size {fpath.stat().st_size} != {meta['bytes']}")
                got = sha256_file(fpath)
                if got != meta["sha256"]:
                    raise SystemExit(f"FAIL {name}/{fname}: sha256 {got} != {meta['sha256']}")
            print(f"PASS {name} (@ {spec['revision'][:12]}): {len(spec['files'])} files verified")


if __name__ == "__main__":
    main()
