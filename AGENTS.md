# AGENTS.md — Operational Guide for Coding Agents

This file enables any coding agent on either the **Work PC (Windows x86-64)** or
**Home Mac (macOS ARM64 / Apple Silicon)** to resume Project Mnemosyne seamlessly
without conversation history.

## 1. Session Startup Protocol (Mandatory)

Before proposing or writing code in a new session:
1. Read `DEVLOG.md` (latest session entries) to learn current state, known caveats, and the next recommended task.
2. Read `ROADMAP.md` and `ARCHITECTURE.md` to confirm phase boundaries and crate ownership.
3. Check `docs/adr/` for architectural decisions that constrain your changes.
4. Check `docs/methodology.md` for numerical tolerance and benchmarking requirements.
5. Inspect the local host hardware/toolchain if switching machines.
6. Read `research/WORKSHOP_PLAN.md` (active scope lock and DO-NOT-DO guardrails), `research/RESEARCH_QUESTIONS.md`, `research/HYPOTHESES.md`, `research/EXPERIMENT_PROTOCOL.md`, `research/RESULTS.md`, `research/LIMITATIONS.md`, and `research/AI_USAGE_DISCLOSURE.md` before planning experiments or interpreting results.

## 2. Environment & Build Commands

### Windows 11 (Work Machine — PowerShell 5.1)
- Rust is installed in `$env:USERPROFILE\.cargo\bin`, which may not be in the default non-login shell `PATH`. Always prepend it:
  ```powershell
  $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
  ```
- Do NOT use `&&` or `||` in PowerShell 5.1; use `;` and check `$LASTEXITCODE`.
- Standard verification commands:
  ```powershell
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo test --workspace
  cargo run -p mnemosyne-cli -- info
  cargo run -p mnemosyne-cli -- self-check
  python reference-python/mnemosyne_ref/verify_env.py
  ```

### macOS (Home Mac mini M4 — zsh)
```zsh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -p mnemosyne-cli -- info
cargo run -p mnemosyne-cli -- self-check
python3 reference-python/mnemosyne_ref/verify_env.py
```

## 3. Non-Negotiable Engineering Rules

1. **No shortcut engines:** Never link `llama.cpp`, `libtorch`, or wrap an existing inference runtime as Mnemosyne's core engine.
2. **Scalar before SIMD/GPU:** Every mathematical kernel must have a clean scalar Rust reference verified against `reference-python/` (PyTorch) BEFORE adding AVX2/NEON/Metal implementations.
3. **No silent errors:** Propagate explicit `MnemosyneError` results for shape/stride mismatches, integer overflow, unsupported devices, and budget violations. Never silently cast or ignore NaNs/Infs.
4. **Dual-platform compilation:** Every PR/session must keep x86-64 Windows/Linux and ARM64 macOS compiling cleanly. Gate Metal-only code behind `#[cfg(all(target_os = "macos", feature = "metal"))]`.
5. **No fabricated data:** Never invent benchmark numbers, test outputs, or hardware measurements. Only record observed outputs in `DEVLOG.md`.
6. **Respect phase gates:** Do not skip ahead to advanced optimizations (e.g., KV quantization, speculative decoding) before the active phase's correctness gate passes.
7. **Pedagogical requirement:** Whenever introducing a major algorithm, add or update its learning guide in `docs/learning/` covering all 8 required dimensions (math, dimensions, memory layout, numerical stability, FLOP complexity, memory bandwidth, hardware optimization, and speed/memory/accuracy trade-offs).
8. **Git safety:** Never push to remotes, force-push, rewrite shared history, or publish releases without explicit user approval.
9. **Research integrity:** No fabricated experiments, citations, findings, or claims. Verify bibliographic metadata against primary sources; mark uncertain venues as unverified. Distinguish exploratory from confirmatory results, log protocol amendments before/after analysis, report negative results, and do not claim novelty merely because the implementation is in Rust. Keep raw outputs, exact commands, commit state, model hashes, and environment metadata. Do not write a paper claiming success before measurement and independent review.
10. **Research artifacts:** Preserve raw benchmark JSON/logs without overwriting prior baselines; update `research/RESULTS.md`, `research/LIMITATIONS.md`, and `research/AI_USAGE_DISCLOSURE.md` when experiments, claims, or AI-assisted work change. Engineering contributions and scientific claims must remain explicitly separated (`research/NOVELTY_ANALYSIS.md`).
11. **Measurement hygiene:** A throughput or latency claim requires (a) >=5 repetitions per configuration, (b) the **raw per-repetition samples** preserved in the artifact, (c) a recorded system-wide host-load control over each measurement window (`benchmarks/host_load.py`), and (d) an interval estimate, not a bare median. Single-repetition measurements are labelled as anecdotes. Do not compare throughput across different runs of a protocol; comparisons must be **within** a run (paired) or carry an interval. The protocol requires a matched-byte grid before any confirmatory claim. `python research/verify_results_consistency.py` must pass before a results document is published or committed.

## 4. End-of-Session Protocol (Mandatory)

At the end of every development session, append a new dated session entry to `DEVLOG.md` documenting:
- Completed work (with exact file paths and crate/symbol names)
- Important decisions (and any new ADRs)
- Exact tests executed and observed results
- Verified benchmark results (or explicit statement if none were run)
- Known bugs and environment caveats
- Technical debt
- Next recommended task (concrete, actionable starting point for the next machine/agent)
- Research updates: hypotheses tested or amended, raw artifact paths and commands, protocol amendments, negative results, citation verification status, and whether any AI-assisted research text/analysis was added (update `research/` and `AI_USAGE_DISCLOSURE.md` as applicable).
