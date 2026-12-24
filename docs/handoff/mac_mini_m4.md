# Handoff to the Mac mini M4 (2026-12-24)

## Cho tác giả: làm theo thứ tự này

1. Cắm ổ USB hoặc SSD định dạng **exFAT** (có file 5,3 GB nên FAT32 không chép được), còn trống ít nhất 18 GB.
2. Trên PC, mở PowerShell trong thư mục dự án và chạy, đổi `E:` thành ổ của bạn:

   ```powershell
   python target/mac_transfer/copy_to_drive.py E:\mnemosyne
   ```

3. Trên Mac, cài [Claude Code](https://claude.com/claude-code), [Rust](https://rustup.rs) và Python 3.14. Chép thư mục `mnemosyne` từ ổ vào máy, mở Terminal trong thư mục đó rồi chạy:

   ```zsh
   shasum -a 256 -c sha256.txt
   tar -xzf mnemosyne_repo.tar.gz
   cp -R models llm/
   cd llm
   ```

4. Mở Claude Code trong thư mục `llm` và gõ: **"Đọc docs/handoff/mac_mini_m4.md rồi làm tiếp"**.
5. Khi chạy thí nghiệm, tắt bớt ứng dụng. Phần Qwen3.5-4B cần khoảng 11 GB RAM.

Từ lúc này chỉ sửa code trên Mac. Nếu sửa ở cả hai máy, hai bản sẽ lệch nhau.

---

## For the agent on the Mac

Answer the author in Vietnamese, in simple words. Read `AGENTS.md` first, then the last two entries of `DEVLOG.md`, `benchmarks/j7_revision/stage4_amendment_second_host.md` and `paper/revision_notes_vi.md`.

### State of the tree

- Everything is committed on `main` and was pushed to `origin` on 2026-12-24 at the author's request. Commit or push again only when the author asks.
- A clone from GitHub has the code but not the ignored files the runs need: `benchmarks/j7_revision/raw_runs/` and the models with their tokenizers. The archive on the drive has all of them except the large model files, which are next to it.
- `output/`, `paper/reviews/`, `research/reviews/`, `RESULTS.md` 11.5 and `LIMITATIONS.md` 11.1 come from a review by another agent. Do not rewrite them.
- The refactor (KV cache, CLI, loaders, generation loop) passed on the workstation: clippy clean, 147 tests, and 26 of 26 stored jobs identical in NLL, token ids and KV statistics.
- **No part of this project has ever been verified on Apple Silicon.** The NEON kernels exist but are untested here. Treat every step below as a first run. The GitHub build of `1967bff` on `macos-latest` stopped at Clippy, before any test, so expect lint errors in the ARM-only code first.

### 1. Set up and test

```zsh
python3 -m venv .venv && source .venv/bin/activate
pip install -r reference-python/requirements.lock.txt
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cargo run --release -p mnemosyne-cli -- info
cargo run --release -p mnemosyne-cli -- self-check
```

The Python pins were written for x86-64. If a pin has no macOS wheel, record the version used instead. `info` must report the tier `aarch64-neon`. Fix failures before going on. The gate for Milestones 2 and 3 in `DEVLOG.md` is waiting for exactly this run.

### 2. Speed, before any result

Missing on ARM, so these fall back to one row at a time or to scalar code: the multi-row Q4_0 / Q8_0 / Q6_K kernels (`try_gemm_*`, `*_4rows`, `*_8rows`), `try_quantize_row_q8_act`, the F16 kernels (`dot_f32_f16`, `axpy_f32_f16`), and `dot_f32_tile` / `axpy_f32_tile`. Compare `crates/mnemosyne-quant/src/simd_x86.rs` with `simd_arm.rs`, and the two files of the same names in `crates/mnemosyne-cpu/src/kernels/`.

Time a few jobs first (`compare_evaluators.py --per-dtype 1`). If the queue below would take days, add the missing NEON kernels, each with a test against the scalar reference. The M4 has performance and efficiency cores, so measure several thread counts. Do not assume more is faster.

### 3. Freeze the evaluator

```zsh
cargo build --release -p mnemosyne-cli --bin mnemosyne-batch-eval
mkdir -p target/ext_bin
cp target/release/mnemosyne-batch-eval target/ext_bin/mnemosyne-batch-eval-ext
python benchmarks/j7_revision/compare_evaluators.py --bin target/ext_bin/mnemosyne-batch-eval-ext --out benchmarks/baselines/j7_host_comparison_macos_arm64.json
```

Values may differ from the workstation in the last digits. A relative NLL difference above 1e-3 on any job points to a kernel bug: find the cause first. After this step do not rebuild over the frozen file and do not run `cargo clean`.

### 4. Remaining locked runs

Stop with Ctrl-C at any time. The same command continues with the first missing job.

```zsh
caffeinate -i python -u benchmarks/j7_revision/run_j7_extension.py tasks --threads 8 --parts ret:1024 ret:2048 ret:4096 qa:phi4-mini qa:smollm3-3b
caffeinate -i python -u research/probe_hybrid_qwen35.py run --threads 8
caffeinate -i python -u research/probe_modern_mechanism.py run --models qwen3.5-4b --threads 8
```

The first command has 3,096 generation jobs. **Do not use the stages `all` or `probes` here**: they also visit finished workstation work. On the workstation the second command used up to 11 GB of memory, and its first two of twelve blocks took 494 s and 1,754 s. Run it alone.

Results go to `j7_ext_tasks_macos_arm64.json`, `j8_hybrid_qwen3_5_4b_macos_arm64.json` and `j8_modern_mechanism_qwen3_5_4b_macos_arm64.json` in `benchmarks/baselines/`.

### 5. New experiments (requested by the author)

Lock each protocol before its first held-out value, log it in `research/EXPERIMENT_PROTOCOL.md` section 8, and report it whatever the outcome.

**A. A second quantizer.** The paper tests one: symmetric, one scale per token and head. Reviewers will ask whether "spend the extra bits on Keys" holds for others. Proposal:

1. *Block-wise*: symmetric 8-bit and 4-bit with one scale per 32 values, the layout of `Q8_0` and `Q4_0`. Keys and Values have equal overhead, so Key-only on `2k` layers and Joint on `k` layers still use the same bytes.
2. *Per-channel Keys* in the style of KIVI, at 8 and 4 bits. `kv/quantized/kivi.rs` has only the 2-bit format with an FP32 tail. Count the bytes of the tail.

Same cells, articles, contrasts and tests as `stage2_locked_protocol.json`: Key-only against Joint and Value-only at equal bytes. Scalar reference first, then NEON.
Per-channel scales remove the outlier channels that make Keys fragile, so the advantage of Key-only may shrink or vanish. That would limit the claim of the paper and must be reported.

**B. Do better layer scores give better perplexity?** Schedules from RateQuant and first-order Taylor scores against P1 and RRF, at equal bytes. The scores are already in `benchmarks/baselines/j8_modern_mechanism_<model>_windows_x86_64.json` under `steps.proxies.values`. Names: `fisher_k_diag` is squared-gradient **RateQuant**, `taylor_k_ratequant` is **first-order Taylor**. They come from `calibration_128_v1.txt`, while the main evaluation calibrates P1 on other passages, so compute P1 from the same text for a fair contrast.
All arms of a contrast must run on the Mac, including the Key-only, Joint and P1 arms that already exist from the workstation.

### 6. Then the paper

- The task results now sit in two files. `build_j7_ext_tasks`, `build_j8_hybrid` and the claim gate still read the `_windows_x86_64` names and must be adapted. State in the paper which machine made which result.
- Show `paper/revision_notes_vi.md` with the final numbers to the author. **Do not rewrite the abstract, contributions or takeaways before the author has reviewed it.**
- `python research/verify_results_consistency.py` must pass before results are committed. Log the session in `DEVLOG.md` and AI use in `research/AI_USAGE_DISCLOSURE.md`.
