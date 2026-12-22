#!/usr/bin/env python3
"""Build strictly disjoint, article-level 4-way splits for J7 Major Revision.

All articles are drawn exclusively from `wiki.train.raw` (608 Wikipedia articles),
guaranteed 100% disjoint from `wiki.valid.raw` and `wiki.test.raw` (used in historical
J1-J6 experiments). Every article belongs to at most ONE split:
  - calibration (5 articles -> exact 128 token IDs per model tokenizer)
  - tune        (10 articles -> Stage 1 Exploration & Budgeted Local Search)
  - validation  (24 articles -> Stage 2 Candidate Selection & Pilot Variance)
  - test_ppl    (120 articles -> Stage 3 SEALED PPL Confirmation)
  - test_ret    (40 long articles >= 4500 chars -> Stage 3 SEALED 1K/2K/4K Retrieval)
  - test_qa     (80 articles -> Stage 3 SEALED Multi-Article Fact-QA)

Zero peeking: confirmation runners only unlock `test_*` after Stage 2 writes a
signed lockfile (`stage2_locked_protocol.json`).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
WIKI_DIR = ROOT / "benchmarks" / "corpora" / "wikitext-2-raw-v1" / "wikitext-2-raw"
OUT_DIR = ROOT / "benchmarks" / "j7_revision"

MODELS: dict[str, dict[str, Any]] = {
    "qwen3-1.7b": {
        "hf_dir": "models/Qwen3-1.7B",
        "gguf": "models/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q4_0.gguf",
        "L": 28,
        "h_kv": 8,
        "head_dim": 128,
        "k_joint_half": 7,    # 14x K8V4 vs 7x K8V8 = 37,632 B/tok (50% protected)
        "k_joint_tight": 4,   # 8x K8V4 vs 4x K8V8  = 34,560 B/tok (28.6% protected)
    },
    "phi4-mini": {
        "hf_dir": "models/Phi-4-mini-instruct",
        "gguf": "models/Phi-4-mini-instruct-GGUF/Phi-4-mini-instruct-Q4_0.gguf",
        "L": 32,
        "h_kv": 8,
        "head_dim": 128,
        "k_joint_half": 8,    # 16x K8V4 vs 8x K8V8 = 43,008 B/tok
        "k_joint_tight": 4,   # 8x K8V4 vs 4x K8V8  = 38,912 B/tok
    },
    "smollm3-3b": {
        "hf_dir": "models/SmolLM3-3B",
        "gguf": "models/SmolLM3-3B-GGUF/SmolLM3-3B-Q4_0.gguf",
        "L": 36,
        "h_kv": 4,
        "head_dim": 128,
        "k_joint_half": 9,    # 18x K8V4 vs 9x K8V8 = 24,192 B/tok
        "k_joint_tight": 5,   # 10x K8V4 vs 5x K8V8 = 22,144 B/tok
    },
    "qwen3-4b": {
        "hf_dir": "models/Qwen3-4B-Instruct-2507",
        "gguf": "models/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_0.gguf",
        "L": 36,
        "h_kv": 8,
        "head_dim": 128,
        "k_joint_half": 9,    # 18x K8V4 vs 9x K8V8 = 48,384 B/tok
        "k_joint_tight": 5,   # 10x K8V4 vs 5x K8V8 = 44,288 B/tok
    },
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_ids(ids: list[int]) -> str:
    return sha256_bytes(json.dumps(ids, separators=(",", ":")).encode("utf-8"))


def parse_wiki_articles(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    parts = re.split(r"(?m)^ = ([^=].*?) = \s*$", raw)
    articles: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for i in range(1, len(parts), 2):
        title = parts[i].strip()
        body = parts[i + 1].strip()
        # Normalize whitespace cleanly while keeping natural paragraphs
        text = f"{title}\n\n{body}".strip()
        norm_title = title.lower()
        if norm_title in seen_titles:
            continue
        seen_titles.add(norm_title)
        articles.append(
            {
                "article_id": f"wt_train_{len(articles):04d}",
                "title": title,
                "char_len": len(text),
                "text": text,
                "text_sha256": sha256_bytes(text.encode("utf-8")),
            }
        )
    return articles


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Collect historical titles from valid + test to guarantee zero overlap
    hist_titles: set[str] = set()
    for fn in ("wiki.valid.raw", "wiki.test.raw"):
        for a in parse_wiki_articles(WIKI_DIR / fn):
            hist_titles.add(a["title"].lower())

    all_train = [
        a for a in parse_wiki_articles(WIKI_DIR / "wiki.train.raw")
        if a["title"].lower() not in hist_titles
    ]
    print(f"Loaded {len(all_train)} strictly non-overlapping articles from wiki.train.raw")

    # Load all tokenizers and verify minimum token counts per article
    tokenizers: dict[str, Any] = {}
    tok_meta: dict[str, Any] = {}
    for mkey, spec in MODELS.items():
        hf_dir = ROOT / spec["hf_dir"]
        tok = AutoTokenizer.from_pretrained(str(hf_dir), local_files_only=True)
        tok_json = hf_dir / "tokenizer.json"
        tokenizers[mkey] = tok
        tok_meta[mkey] = {
            "hf_dir": spec["hf_dir"],
            "gguf": spec["gguf"],
            "tokenizer_json_sha256": sha256_bytes(tok_json.read_bytes()) if tok_json.exists() else None,
            "bos_token_id": tok.bos_token_id,
            "eos_token_id": tok.eos_token_id,
            "add_special_tokens": False,
        }

    # Filter articles that have >= 540 tokens under ALL 4 tokenizers (so exact 512-token crop works everywhere)
    eligible: list[dict[str, Any]] = []
    for a in all_train:
        if a["char_len"] < 2400:
            continue
        min_toks = min(len(tok.encode(a["text"], add_special_tokens=False)) for tok in tokenizers.values())
        if min_toks >= 540:
            a["min_tokens_across_models"] = min_toks
            eligible.append(a)
    print(f"Eligible articles (>=540 tokens across all 4 tokenizers): {len(eligible)}")

    rng = random.Random(20261218)

    # First reserve 40 genuinely long articles (>= 4200 tokens across all 4 tokenizers) for 1K/2K/4K Retrieval!
    long_pool = [a for a in eligible if a["min_tokens_across_models"] >= 4200]
    print(f"Long articles (>=4200 tokens across all 4 tokenizers): {len(long_pool)}")
    if len(long_pool) < 40:
        raise RuntimeError(f"Need >=40 long articles, found {len(long_pool)}")
    rng.shuffle(long_pool)
    test_ret_arts = long_pool[:40]
    used_ids = {a["article_id"] for a in test_ret_arts}

    rem_pool = [a for a in eligible if a["article_id"] not in used_ids]
    rng.shuffle(rem_pool)

    # Allocate strictly disjoint splits
    need = 5 + 10 + 24 + 120 + 80
    if len(rem_pool) < need:
        raise RuntimeError(f"Need {need} remaining articles, found {len(rem_pool)}")

    cursor = 0
    cal_arts = rem_pool[cursor : cursor + 5]; cursor += 5
    tune_arts = rem_pool[cursor : cursor + 10]; cursor += 10
    val_arts = rem_pool[cursor : cursor + 24]; cursor += 24
    test_ppl_arts = rem_pool[cursor : cursor + 120]; cursor += 120
    test_qa_arts = rem_pool[cursor : cursor + 80]; cursor += 80

    # Assert strict pairwise disjointness
    split_sets = {
        "calibration": {a["article_id"] for a in cal_arts},
        "tune": {a["article_id"] for a in tune_arts},
        "validation": {a["article_id"] for a in val_arts},
        "test_ppl": {a["article_id"] for a in test_ppl_arts},
        "test_retrieval": {a["article_id"] for a in test_ret_arts},
        "test_qa": {a["article_id"] for a in test_qa_arts},
    }
    all_assigned: set[str] = set()
    for name, s in split_sets.items():
        overlap = all_assigned & s
        assert not overlap, f"Overlap detected in {name}: {overlap}"
        all_assigned |= s
    print(f"Strict disjointness verified across {len(all_assigned)} unique Wikipedia articles!")

    # Build exact per-model token ID tables for calibration (T=128), tune (T=512), validation (T=512), test_ppl (T=512)
    def encode_split(arts: list[dict[str, Any]], split_name: str, exact_len: int) -> list[dict[str, Any]]:
        rows = []
        for idx, a in enumerate(arts):
            by_model = {}
            for mkey, tok in tokenizers.items():
                ids = tok.encode(a["text"], add_special_tokens=False)[:exact_len]
                assert len(ids) == exact_len, f"{mkey} {a['article_id']} len {len(ids)} != {exact_len}"
                by_model[mkey] = {
                    "token_ids": ids,
                    "n_tokens": len(ids),
                    "token_ids_sha256": sha256_ids(ids),
                }
            rows.append(
                {
                    "split": split_name,
                    "idx": idx,
                    "article_id": a["article_id"],
                    "title": a["title"],
                    "text_sha256": a["text_sha256"],
                    "char_len": a["char_len"],
                    "by_model": by_model,
                }
            )
        return rows

    def pack_raw_split(arts: list[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
        return [
            {
                "split": split_name,
                "idx": idx,
                "article_id": a["article_id"],
                "title": a["title"],
                "text_sha256": a["text_sha256"],
                "char_len": a["char_len"],
                "min_tokens_across_models": a["min_tokens_across_models"],
                "text": a["text"],
            }
            for idx, a in enumerate(arts)
        ]

    manifest = {
        "schema_version": "j7_corpus_splits_v1",
        "source_corpus": "benchmarks/corpora/wikitext-2-raw-v1/wikitext-2-raw/wiki.train.raw",
        "excluded_historical_corpora": ["wiki.valid.raw", "wiki.test.raw"],
        "seed": 20261218,
        "tokenizers": tok_meta,
        "counts": {k: len(v) for k, v in split_sets.items()},
        "calibration_T": 128,
        "ppl_T": 512,
        "calibration": encode_split(cal_arts, "calibration", 128),
        "tune": encode_split(tune_arts, "tune", 512),
        "validation": encode_split(val_arts, "validation", 512),
    }
    # Store sealed test splits in a SEPARATE file so exploration/validation code never even opens test!
    sealed_test = {
        "schema_version": "j7_sealed_test_v1",
        "seed": 20261218,
        "tokenizers": tok_meta,
        "ppl_T": 512,
        "test_ppl": encode_split(test_ppl_arts, "test_ppl", 512),
        "test_retrieval": pack_raw_split(test_ret_arts, "test_retrieval"),
        "test_qa": pack_raw_split(test_qa_arts, "test_qa"),
    }

    dev_path = OUT_DIR / "dev_splits_v1.json"
    test_path = OUT_DIR / "sealed_test_splits_v1.json"
    dev_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    test_path.write_text(json.dumps(sealed_test, indent=2), encoding="utf-8")
    print(f"Wrote {dev_path.relative_to(ROOT)} (cal=5x128, tune=10x512, val=24x512)")
    print(f"Wrote {test_path.relative_to(ROOT)} (SEALED: ppl=120x512, ret=40 long, qa=80 articles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
