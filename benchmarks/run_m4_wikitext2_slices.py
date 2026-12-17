import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

WIKITEXT = ROOT / "benchmarks" / "corpora" / "wikitext-2-raw-v1" / "wikitext-2-raw" / "wiki.test.raw"
MNEMOSYNE_EXE = ROOT / "target" / "release" / "mnemosyne.exe"

# The corpus file is pinned by SHA-256 so that the evaluation is reproducible
# against a known corpus rather than against whatever was downloaded last.
CORPUS_SHA256 = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"


def corpus_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def segments(text: str, count: int, chars: int) -> list[dict]:
    """`count` non-overlapping segments of `chars` characters each.

    The segments are **non-overlapping** and taken from the held-out test
    split, so the perplexity of one segment cannot leak into another. The
    token count of each segment is reported by the engine, so the actual
    evaluation length is measured rather than estimated.
    """
    out = []
    stride = chars
    for index in range(count):
        start = index * stride
        chunk = text[start : start + chars]
        if len(chunk) < chars // 2:
            break
        out.append({"segment": index, "char_start": start, "char_end": start + len(chunk), "text": chunk})
    return out


def run_segment(
    text: str,
    dump: Path,
    kv_dtype: str,
    sched: str,
    ctx: int,
    model: Path,
    tok: Path | None,
    threads: int,
) -> dict:
    cmd = [
        str(MNEMOSYNE_EXE),
        "run",
        "--model",
        str(model),
        *(["--tokenizer-dir", str(tok)] if tok is not None else []),
        "--prompt",
        text,
        "--no-special-tokens",
        "--max-context",
        str(ctx),
        "--kv-mode",
        "quantized",
        "--kv-dtype",
        kv_dtype,
        "--kv-profile",
        sched,
        "--attention",
        "tiled",
        "--prefill-chunk",
        "64",
        "--eval-ppl",
        "--eval-prefix-len",
        str(ctx),
        "--dump-logits",
        str(dump),
        "--threads",
        str(threads),
        "--json",
    ]
    started = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8")
    elapsed = time.time() - started
    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr.strip()[-300:], "elapsed_s": elapsed}
    try:
        doc = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"bad json: {exc}", "elapsed_s": elapsed}
    doc["ok"] = True
    doc["elapsed_s"] = elapsed
    return doc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-size", default="0.5b")
    parser.add_argument("--segments", type=int, default=6)
    parser.add_argument("--chars", type=int, default=16000)
    parser.add_argument("--ctx", type=int, default=2048)
    # A run whose evaluation window is shorter than this is a broken
    # measurement, not a result. The first version of this harness used a
    # 6000-character segment against a 2048-token prefix, which left NO
    # window: every row recorded eval_steps = 1, a perplexity computed from
    # a single token. The guard turns that failure into a visible error.
    parser.add_argument("--min-eval-steps", type=int, default=128)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--threads", type=int, default=14)
    args = parser.parse_args()

    import run_m4_layer_sensitivity as sens
    import run_m4_predicted_schedule as ps

    model, tok_dir, num_layers = sens.MODELS[args.model_size]
    k = args.k if args.k is not None else max(1, num_layers // 2)
    work = ROOT / "benchmarks" / ".m4_wikitext2_work"
    work.mkdir(parents=True, exist_ok=True)

    if not WIKITEXT.exists():
        raise SystemExit("missing corpus: " + str(WIKITEXT))
    digest = corpus_sha256(WIKITEXT)
    if digest != CORPUS_SHA256:
        raise SystemExit(
            "the corpus does not match the pinned SHA-256: " + digest + " != " + CORPUS_SHA256
        )
    text = WIKITEXT.read_text(encoding="utf-8", errors="replace")

    scales = ps.load_scales(args.model_size)
    ranked = sorted(scales, key=lambda layer: -scales[layer])
    top_k = sorted(ranked[:k])
    bottom_k = sorted(ranked[-k:])

    def layer_list(layers: list[int]) -> str:
        return "layers-" + ",".join("int8" if i in layers else "int4" for i in range(num_layers))

    def edge_list() -> str:
        half = k // 2
        protect = set(range(half)) | set(range(num_layers - (k - half), num_layers))
        return "layers-" + ",".join("int8" if i in protect else "int4" for i in range(num_layers))

    variants = [
        ("uniform_int8k4v", "int8k4v", "uniform"),
        ("uniform_int8", "int8", "uniform"),
        ("uniform_int4", "int4", "uniform"),
        (f"predicted_top{k}", "int4", layer_list(top_k)),
        (f"predicted_bottom{k}", "int4", layer_list(bottom_k)),
        (f"pyramid_edges{k}", "int4", edge_list()),
    ]

    doc = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {"os": platform.platform(), "arch": platform.machine(), "python": sys.version.split()[0]},
        "model": str(model),
        "model_size": args.model_size,
        "num_layers": num_layers,
        "k": k,
        "context_tokens": args.ctx,
        "corpus": "WikiText-2 (raw, held-out test split)",
        "corpus_path": str(WIKITEXT.relative_to(ROOT)),
        "corpus_sha256": digest,
        "segment_chars": args.chars,
        "segments": [],
        "rows": [],
    }

    segs = segments(text, args.segments, args.chars)
    doc["segments"] = [
        {k: v for k, v in s.items() if k != "text"} for s in segs
    ]
    failures = 0
    print(f"{len(segs)} non-overlapping segments of {args.chars} characters")

    for seg in segs:
        for label, kv_dtype, sched in variants:
            dump = work / f"seg{seg['segment']}_{label}.bin"
            res = run_segment(
                seg["text"], dump, kv_dtype, sched, args.ctx, model, tok_dir, args.threads
            )
            if not res.get("ok"):
                print(f"  segment {seg['segment']} {label}: FAILED {res.get('error')}")
                failures += 1
                continue
            steps = res.get("eval_steps")
            if not isinstance(steps, int) or steps < args.min_eval_steps:
                print(
                    f"  segment {seg['segment']} {label}: DEGENERATE WINDOW "
                    f"(eval_steps={steps}, need >= {args.min_eval_steps}) -- NOT RECORDED"
                )
                failures += 1
                continue
            doc["rows"].append(
                {
                    "segment": seg["segment"],
                    "variant": label,
                    "perplexity": res["perplexity"],
                    "eval_steps": res.get("eval_steps"),
                    "kv_bytes_per_logical_token": (res.get("kv_stats") or {}).get("kv_bytes_per_logical_token"),
                    "elapsed_s": res.get("elapsed_s"),
                }
            )
            print(
                "  segment {0} {1:22s} ppl={2:.4f} steps={3} B/tok={4}".format(
                    seg["segment"],
                    label,
                    res["perplexity"],
                    res.get("eval_steps"),
                    (res.get("kv_stats") or {}).get("kv_bytes_per_logical_token"),
                ),
                flush=True,
            )

    suffix = args.model_size.replace("-", "_")
    out = (
        ROOT / "benchmarks" / "baselines" / f"m4_wikitext2_slices_{suffix}_windows_x86_64.json"
    )
    out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print("Saved " + str(out))
    if failures:
        raise SystemExit(
            f"{failures} arm(s) failed or had a degenerate evaluation window; "
            "the artifact above is NOT a valid measurement"
        )


if __name__ == "__main__":
    main()