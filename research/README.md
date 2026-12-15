# Research Program — Project Mnemosyne

> **Status:** Working research package, 2026-12-15. Not a manuscript. Nothing here claims a publication-ready result.
> **Research direction:** Budget-constrained adaptive LLM inference on commodity hardware.

## Files

| File | Purpose |
| :--- | :--- |
| [`LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md) | Verified prior work on adaptive KV quantization, eviction, mixed precision, tiered/on-device memory management, plus candidate gaps. |
| [`RESEARCH_QUESTIONS.md`](RESEARCH_QUESTIONS.md) | Eight falsifiable research questions (RQ1–RQ8) mapped to experiments. |
| [`NOVELTY_ANALYSIS.md`](NOVELTY_ANALYSIS.md) | Which parts are engineering vs candidate scientific contributions; explicit non-claims; prior-art gaps to close. |
| [`HYPOTHESES.md`](HYPOTHESES.md) | Ten hypotheses (H1–H10) with operationalization, predictions, falsification criteria, and current evidence status. |
| [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md) | Experimental protocol: environment/provenance record, metrics, controls, statistics, artifact retention, amendment log. |
| [`BASELINES.md`](BASELINES.md) | Baseline registry: models/hashes, internal static & adaptive baselines, external comparison context, reproduction commands. |
| [`ABLATION_PLAN.md`](ABLATION_PLAN.md) | Ablation matrix (A1–A16) with implementation status and prioritization. |
| [`RESULTS.md`](RESULTS.md) | Observed results with provenance; exploratory vs confirmatory labeling; negative results. |
| [`LIMITATIONS.md`](LIMITATIONS.md) | Limitations register across hardware, models, measurement, controller policy, statistics, and research process. |
| [`AI_USAGE_DISCLOSURE.md`](AI_USAGE_DISCLOSURE.md) | Record of AI-assisted development/research activities and required disclosure practice. |
| [`references.bib`](references.bib) | BibTeX entries with metadata verified against arXiv/proceedings on 2026-12-15. |
| [`kv_quality_calibration.json`](kv_quality_calibration.json) | **Measured** offline KV quality calibration (per-precision relative PPL delta, worst-passage delta, needle-retrieval verdict) consumed by the runtime quality guardrail via `--quality-calibration`. Model-specific; re-measure before reuse. |

## Ground Rules

1. No fabricated experiments, citations, findings, or claims. Every number traces to an executed command with a retained artifact.
2. Rust is an implementation choice, not a scientific contribution.
3. Negative results are valid outcomes and are reported with equal prominence.
4. Exploratory and confirmatory analyses are labeled; protocol amendments are logged.
5. No paper claiming success before measurement and independent review.
6. Engineering contributions and scientific claims stay separated (see NOVELTY_ANALYSIS.md).

## Current State (2026-12-15)

- Phase 12 implementation complete on Windows x86-64; full workspace gates green (fmt, clippy `-D warnings`, `cargo test --workspace`).
- Milestone 4 evaluation executed and **re-executed** (`benchmarks/run_m4_adaptive_eval.py`); the full baseline was refreshed twice. Superseded baselines are retained, never overwritten. Results and provenance in [`RESULTS.md`](RESULTS.md) §1.0.
- Three controller mechanisms are implemented and measured: a selectable **pressure metric** (A8), a selectable **ladder ordering** (A16), and an **offline-calibrated quality guardrail** (A15) that refuses to degrade quality silently.
- Three findings are recorded as **negative or partially negative**: the decode-throughput ranking is not reproducible at n=1 (H4 inconclusive), the headroom metric's throughput gain replicated only for the 0.5B scenario, and **both** 2-bit KV schemes fail exact needle retrieval on small GQA models.
- ARM64 NEON and Metal measurement remain **Pending (macOS ARM64 / Mac mini M4)**; no cross-platform performance claim is made.

