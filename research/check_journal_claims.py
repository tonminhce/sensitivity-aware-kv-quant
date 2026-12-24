#!/usr/bin/env python3
"""Automated Journal Claim Consistency Gate (`paper/journal_draft.tex`).

Verifies that every headline number, sample denominator, metric definition,
matched layer subset, and generated table in `paper/journal_draft.tex` agrees
strictly with the committed raw JSON baselines under `benchmarks/baselines/`
and `benchmarks/j7_revision/`, and blocks known legacy misstatements.

Exit code 0 = PASS; non-zero = FAIL with line-level diagnostics.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "benchmarks" / "baselines"
J7_DIR = ROOT / "benchmarks" / "j7_revision"
PAPER = ROOT / "paper"
TEX = PAPER / "journal_draft.tex"
TABS = PAPER / "tables" / "journal"


def _load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Required artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


class Gate:
    def __init__(self) -> None:
        self.passed = 0
        self.failures: list[str] = []

    def check(self, cond: bool, msg: str) -> None:
        if cond:
            self.passed += 1
        else:
            self.failures.append(msg)


def main() -> int:
    g = Gate()
    tex = TEX.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # 1. Forbidden legacy phrases & Unicode heading checks
    # ------------------------------------------------------------------
    forbidden = [
        (r"two exact(?:,\s*observable)? failure boundaries", "Legacy overclaim 'two exact failure boundaries' found"),
        (r"statistically crushing", "Informal hype phrase 'statistically crushing' found"),
        (r"(?:capturing\s+)?94\.8%|95%\s+of\s+(?:full-backward\s+)?\\texttt\{RateQuant\}", "Legacy '95% of RateQuant' equivalence claim found"),
        (r"95\.0\\%\s*EM|85\\%\s*EM", "Mislabeled legacy QA EM percentage found (must be Answer Containment)"),
        (r"K\{?=\}?V\s+tying", "False 'K=V tying' claim for Gemma-4 found (config has attention_k_eq_v=false)"),
        (r"\\texttt\{V-Norm\}\s*\+\s*\$K\{?=\}?V\$", "False Gemma-4 K=V attribution found"),
        (r"global\s+\$K\{?=\}?V\$", "False global K=V attribution found"),
    ]
    for pat, err in forbidden:
        m = re.search(pat, tex, flags=re.IGNORECASE)
        g.check(m is None, f"{err}: matched {m.group(0)!r}" if m else err)

    # Check raw Unicode em/en-dash anywhere in journal_draft.tex (T1 ec-lmr drops U+2014/U+2013 silently!)
    tex_no_comments = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.splitlines())
    raw_dashes = re.findall(r".{0,18}[\u2013\u2014].{0,18}", tex_no_comments)
    g.check(len(raw_dashes) == 0, f"Raw Unicode en/em-dash found in journal_draft.tex (use '--' or '---'): {raw_dashes[:3]}")

    # ------------------------------------------------------------------
    # 2. Verify all \includegraphics and \input files exist
    # ------------------------------------------------------------------
    for fig in sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex))):
        g.check((PAPER / fig).exists(), f"Missing figure referenced in journal_draft.tex: {fig}")
    for inp in sorted(set(re.findall(r"\\input\{([^}]+)\}", tex))):
        rel = inp if inp.endswith(".tex") else f"{inp}.tex"
        g.check((PAPER / rel).exists(), f"Missing \\input file referenced in journal_draft.tex: {rel}")

    # ------------------------------------------------------------------
    # 3. Audit 1: Gemma-4 config truth + 2x2 factorial numbers
    # ------------------------------------------------------------------
    g4 = _load(BASELINES / "j7_audit_gemma4_factorial_windows_x86_64.json")
    g.check(g4["text_config_key_fields"]["attention_k_eq_v"] is False, "Gemma-4 audit JSON must record attention_k_eq_v=false")
    all15 = g4["matched_subset_summary"]["all_15_active"]
    glob3 = g4["matched_subset_summary"]["global_3"]
    ratio_all = all15["mean_dV"] / all15["mean_dK"]
    ratio_glob = glob3["mean_dV"] / glob3["mean_dK"]
    g.check(f"{ratio_all:.2f}" in tex, f"Expected Gemma-4 2x2 factorial all-15 dV/dK ratio {ratio_all:.2f} in journal_draft.tex")
    g.check(f"{ratio_glob:.2f}" in tex, f"Expected Gemma-4 2x2 factorial global-3 dV/dK ratio {ratio_glob:.2f} in journal_draft.tex")
    g.check(
        re.search(r"untied\s+Key\s+and\s+Value\s+projections", tex) is not None,
        "Must explicitly state untied Key and Value projections for Gemma-4",
    )

    # ------------------------------------------------------------------
    # 4. Audit 3: True projection-weight gradient baselines & directional asymmetry
    # ------------------------------------------------------------------
    g3 = _load(BASELINES / "j7_audit_true_grad_baselines_windows_x86_64.json")
    t_grad = (TABS / "jtab_j7_audit_grad_and_asym.tex").read_text(encoding="utf-8")
    for key in ("P1_S_l", "M2_l", "kvmix_true_dL_dWK_frob", "ratequant_sq_grad_sq_err", "abs_first_order_taylor"):
        vd = g3["macro_3model_degrade"][key]
        vu = g3["macro_3model_upgrade"][key]
        g.check(f"{vd:+.3f}" in t_grad, f"Audit 3 degrade macro {key}={vd:+.3f} missing from jtab_j7_audit_grad_and_asym.tex")
        g.check(f"{vu:+.3f}" in t_grad, f"Audit 3 upgrade macro {key}={vu:+.3f} missing from jtab_j7_audit_grad_and_asym.tex")
    g.check("-0.122" in tex and "+0.011" in tex, "Expected 10k-resample M2 vs Taylor CI [-0.122, +0.011] in journal_draft.tex")

    # ------------------------------------------------------------------
    # 5. Stage 0 exact-128 calibration & multi-prompt stability
    # ------------------------------------------------------------------
    s0 = _load(J7_DIR / "stage0_calibration_exact128.json")
    for m in ("qwen3-1.7b", "phi4-mini", "smollm3-3b", "qwen3-4b"):
        ov = 100.0 * s0["models"][m]["multi_prompt_top50_overlap_mean"]
        g.check(f"{ov:.1f}" in tex, f"Stage 0 5-prompt overlap {m}={ov:.1f}% missing from journal_draft.tex")

    # ------------------------------------------------------------------
    # 6. Stage 3A Locked Sealed PPL Confirmation (5 cells, 220 article-cell pairs over 60 articles)
    # ------------------------------------------------------------------
    s3 = _load(BASELINES / "j7_confirm_ppl_windows_x86_64.json")
    t_ppl = (TABS / "jtab_j7_confirm_ppl.tex").read_text(encoding="utf-8")
    total_articles = sum(c["n_articles"] for c in s3["cells"].values())
    g.check(total_articles == 220, f"Expected 220 sealed PPL article-cell pairs, got {total_articles}")
    g.check("220" in tex, "Expected sealed PPL article-cell pair count 220 in journal_draft.tex")
    # The five cells reuse the same articles, so 220 counts article-cell pairs, not independent articles.
    unique_articles = {a["article_id"] for c in s3["cells"].values() for arm in c["per_article"].values() for a in arm}
    g.check(len(unique_articles) == 60, f"Expected 60 distinct sealed PPL articles, got {len(unique_articles)}")
    for where, src in (("journal_draft.tex", tex), ("jtab_j7_confirm_ppl.tex", t_ppl)):
        flat = re.sub(r"\s+", " ", src)
        g.check("$60$ distinct" in flat, f"{where} must state that the 220 pairs cover $60$ distinct articles")
        m = re.search(r"N ?= ?220|220\$?[ -]+(?:\w+[ -]+)?articles?\b(?!--)", flat)
        g.check(m is None, f"{where} counts 220 article-cell pairs as articles: {m.group(0)!r}" if m else where)

    key_vs_joint_wins = 0
    key_vs_val_wins = 0
    for cn, cell in s3["cells"].items():
        sm = cell["summaries"]
        if sm["P1_key"]["pooled_ppl"] < sm["P1_joint"]["pooled_ppl"] and sm["First_key"]["pooled_ppl"] < sm["First_joint"]["pooled_ppl"]:
            key_vs_joint_wins += 1
        if sm["P1_key"]["pooled_ppl"] < sm["P1_val_only"]["pooled_ppl"]:
            key_vs_val_wins += 1
        # Check key headline PPL numbers appear verbatim in jtab_j7_confirm_ppl.tex
        for arm in ("P1_key", "RRF_key", "P4_causal_key", "First_key", "P1_joint", "First_joint"):
            v = sm[arm]["pooled_ppl"]
            tok = f"{v/1000.0:.1f}k" if v >= 1000 else f"{v:.2f}"
            g.check(tok in t_ppl, f"Stage 3A {cn} {arm}={tok} missing from jtab_j7_confirm_ppl.tex")
    g.check(key_vs_joint_wins == 5, f"Expected Key-only < Joint on 5/5 sealed cells, got {key_vs_joint_wins}/5")
    g.check(key_vs_val_wins == 5, f"Expected Key-only < Val-only on 5/5 sealed cells, got {key_vs_val_wins}/5")

    # ------------------------------------------------------------------
    # 7. Stage 3B Locked Sealed Downstream Tasks (80-article QA + Retrieval)
    # ------------------------------------------------------------------
    t3 = _load(BASELINES / "j7_confirm_tasks_qwen3_1_7b_windows_x86_64.json")
    t_tasks = (TABS / "jtab_j7_confirm_tasks.tex").read_text(encoding="utf-8")
    qa_s = t3["qa_80_articles"]["summary"]
    for arm in ("uniform_k8v4", "RRF_key", "P1_key", "First_key", "P1_joint", "P1_val_only"):
        c_cnt = qa_s[arm]["answer_containment_count"]
        e_cnt = qa_s[arm]["exact_match_count"]
        f1 = qa_s[arm]["mean_f1_untruncated"]
        g.check(f"{c_cnt}/80" in t_tasks, f"Stage 3B QA containment {arm}={c_cnt}/80 missing from jtab_j7_confirm_tasks.tex")
        g.check(f"{e_cnt}/80" in t_tasks, f"Stage 3B QA whole-line EM {arm}={e_cnt}/80 missing from jtab_j7_confirm_tasks.tex")
        g.check(f"{f1:.3f}" in t_tasks, f"Stage 3B QA full F1 {arm}={f1:.3f} missing from jtab_j7_confirm_tasks.tex")
    for ctx_k, cd in t3["retrieval_long_context"].items():
        rs = cd["summary"]
        for arm in ("uniform_k8v4", "P1_key", "RRF_key", "First_key", "P1_joint", "P1_val_only"):
            hits = rs[arm]["hits"]
            nt = rs[arm]["n_trials"]
            g.check(f"{hits}/{nt}" in t_tasks, f"Stage 3B Ret ctx={ctx_k} {arm}={hits}/{nt} missing from jtab_j7_confirm_tasks.tex")

    # ------------------------------------------------------------------
    # 8. Legacy J3/J6 QA table uses Answer Containment + Whole-Line EM + Full F1
    # ------------------------------------------------------------------
    t4 = (TABS / "jtab4_fresh_retrieval_qa.tex").read_text(encoding="utf-8")
    g.check("QA Contain." in t4 and "Whole-Line EM" in t4 and "Full F1" in t4, "jtab4 must separate QA Contain., Whole-Line EM, and Full F1")
    g.check("19/20 & 2/20" in t4, "jtab4 must show Qwen3 P1 Key 19/20 Contain. and 2/20 Whole-Line EM")

    # ------------------------------------------------------------------
    # 9. Fair calibration speedups (J4 + J6)
    # ------------------------------------------------------------------
    c_old = _load(BASELINES / "j4_fair_calibration_bench_windows_x86_64.json")["models"]
    c_mod = _load(BASELINES / "j6_modern_calib_bench_windows_x86_64.json")["models"]
    all_sp = [v["matched_speedup_sweep_over_auto_fast"] for v in (*c_old.values(), *c_mod.values())]
    min_sp, max_sp = min(all_sp), max(all_sp)
    g.check(f"{min_sp:.2f}" in tex and f"{max_sp:.2f}" in tex, f"Expected exact calibration speedup range {min_sp:.2f}--{max_sp:.2f}x in journal_draft.tex")

    # ------------------------------------------------------------------
    # 10. Figure 1a matched-subset code verification & [M6] Prose/CLI Fidelity
    # ------------------------------------------------------------------
    mja = (ROOT / "research" / "make_journal_artifacts.py").read_text(encoding="utf-8")
    g.check("rho_slide = float(spearmanr(sl_s, kl_s).statistic)" in mja, "Figure 1a must compute matched 12-sliding Spearman rho (no axis mismatch)")

    stale_patterns = [
        (r"kv-select", "Non-existent CLI flag '--kv-select' found (use '--kv-auto-statistic')"),
        (r"scale-squared", "Invalid CLI statistic 'scale-squared' found (use 'scale-sq')"),
        (r"Recall@50\\%\s*\$?=\s*80\\%", "Stale 6-model Recall@50% = 80% found (actual is 76.7% / 77%)"),
        (r"-0\.088", "Stale 6-model Edges macro mean -0.088 found (actual is -0.169)"),
        (r"\+0\.223", "Stale 6-model P_2 macro mean +0.223 found (actual is +0.219)"),
        (r"\+0\.695|\+0\.708|\+0\.748", "Stale Table jtab3 macro mean (+0.695/+0.708/+0.748) found"),
        (r"249\{,\}825\$\s+validation", "Stage-1 tune ReplayMSE 249,825 mislabeled as Stage-2 validation"),
        (r"52\{,\}706\$\s+validation", "Stage-1 tune P1_val_only 52,706 mislabeled as Stage-2 validation"),
        (r"p\s*\\ge\s*0\.73", "Inaccurate 1K retrieval p >= 0.73 lower bound found (actual p >= 0.63)"),
    ]
    for pat, err in stale_patterns:
        m = re.search(pat, tex)
        g.check(m is None, f"{err}: matched {m.group(0)!r}" if m else err)

    g.check("76.7\\%" in tex and "-0.169" in tex and "+0.219" in tex, "Must match Table jtab_rq1_rq2_8models 6-model macro means")
    g.check("+0.698" in tex and "+0.713" in tex, "Must match Table jtab3_proxy_baselines 3-model macro means")
    g.check("118{,}650" in tex and "0.63" in tex, "Must report Stage-2 tight validation ReplayMSE 118,650 and 1K p >= 0.63")

    # ------------------------------------------------------------------
    # 11. Top-Venue arXiv Cleanliness & Zero-Source / Zero-Mnemosyne Gate
    # ------------------------------------------------------------------
    def _strip_meta(src: str) -> str:
        # Remove LaTeX comments, \label{...}, \ref{...}, \includegraphics{...}, \input{...}
        out = re.sub(r"(?<!\\)%.*", "", src)
        out = re.sub(r"\\(?:label|ref|eqref|includegraphics(?:\[[^\]]*\])?|input)\{[^}]*\}", "", out)
        return out

    prose_tex = _strip_meta(tex)
    prose_without_author = re.sub(r"\\author\{[^}]*(?:\{[^}]*\}[^}]*)*\}", "", prose_tex)
    all_tabs_txt = "\n".join(_strip_meta(p.read_text(encoding="utf-8")) for p in sorted(TABS.glob("jtab*.tex")))
    combined_visible = prose_without_author + "\n" + all_tabs_txt

    jargon_patterns = [
        (r"mnemosyne|\\sysname", "Project codename 'Mnemosyne' leaked into manuscript"),
        (r"github\.com|tonminhce|\\url\{|\\path\{", "Source repository URL or file \\path{} leaked into manuscript"),
        (r"\\texttt\{", "Typewriter source-code token \\texttt{} leaked into manuscript body/tables"),
        (r"\.(?:py|rs|json|raw|md)\b", "Raw source/data filename (.py/.rs/.json/.raw/.md) leaked into manuscript"),
        (r"auto\\_?fast|auto\\_?query|auto\\_?full|offline\\_?kl|f32::|Vec<", "Internal source identifier leaked into manuscript"),
        (r"\bJ[1-7]\b", "Internal milestone tag J1..J7 leaked into visible prose/tables"),
        (r"\bStage[\s~-]*(?:0|1|2|3[AB]?)\b", "Internal pipeline tag 'Stage 0..3B' leaked into visible prose/tables"),
        (r"\bAudit[\s~-]*[123]\b", "Internal revision tag 'Audit 1..3' leaked into visible prose/tables"),
        (r"earlier\s+(?:draft|diagnostic)", "Defensive revision meta-comment ('earlier draft/diagnostic') leaked"),
        (r"\b(?:P1|RRF|First|Edges)\\_key\b|\bP1\\_(?:joint|val\\_only|swap|cal5)\b", "Raw snake_case arm variable leaked"),
        (r"rand\\_(?:keep|drop)L0|cal\\_[0-4]|full\\_key\\_v1|k\\_degrade\\_from\\_k8v4", "Raw JSON identifier leaked"),
    ]
    for pat, err in jargon_patterns:
        m = re.search(pat, combined_visible, flags=re.IGNORECASE)
        g.check(m is None, f"{err}: matched {m.group(0)!r}" if m else err)

    # All corpora are WikiText-2 (benchmarks/j7_revision/build_corpus_splits.py reads wikitext-2-raw-v1).
    g.check("WikiText-103" not in combined_visible, "Corpus is WikiText-2 raw; 'WikiText-103' is a wrong dataset name")
    # The calibration benchmark timed ScaleSqQuerySq (same-token P4), never CausalPrefixQuery.
    for sent in re.split(r"(?<=[.;])\s+", combined_visible):
        if re.search(r"\+2\.20?\\%\$--|31\.09\\times", sent):
            g.check("same-token" in sent, f"P4 timing must be attributed to same-token P4: {' '.join(sent.split())[:140]!r}")

    raw_tab_dashes = re.findall(r".{0,18}[\u2013\u2014].{0,18}", all_tabs_txt)
    g.check(len(raw_tab_dashes) == 0, f"Raw Unicode en/em-dash found in jtab*.tex (use '--' or '---'): {raw_tab_dashes[:3]}")
    g.check("jfig0_teaser_overview.pdf" in tex, "Page-2 Overview Teaser Figure (jfig0_teaser_overview.pdf) must be included")
    g.check("\\usepackage[preprint,nonatbib]{neurips_2024}" in tex, "Must use official neurips_2024 preprint style")

    # ------------------------------------------------------------------
    # 12. Scope of the claims: K8V4 reference, output caps, Value-only, P4 forms
    # ------------------------------------------------------------------
    flat_tex = re.sub(r"\s+", " ", _strip_meta(tex))
    flat_visible = re.sub(r"\s+", " ", combined_visible)
    overclaims = [
        (r"(?:match(?:es)?|equals?)(?: or |/)exceeds? (?:the )?uniform (?:\$\\mathrm\{)?K8V4", "No task supports 'matches or exceeds uniform K8V4'"),
        (r"completely (?:untouched|held-out)|checkpoints untouched|models untouched", "SmolLM3-3B and Qwen3-4B were run before the protocol lock, so no model is 'untouched'"),
        (r"zero-leakage", "'Zero-leakage' is not supported: two models were run before the protocol lock"),
        (r"retrieval (?:layers|heads)", "No layer or head ablation supports 'retrieval layers/heads'"),
        (r"mask(?:s)? (?:retrieval )?fragility", "The 16-token cap rules out a context-length trend in retrieval"),
        (r"-1\.000\$", "rho = -1.000 on three Gemma-4 layers is not a usable correlation"),
        (r"pre-registered", "The protocol was locked in the repository, not pre-registered"),
        (r"zero-shot", "'Zero-shot' replication is not supported for models run earlier"),
        (r"(?:is|are) the first to", "Unverified priority claim ('the first to')"),
        (r"\\#1", "Rank claims must say they are among byte-matched schedules"),
    ]
    for pat, err in overclaims:
        m = re.search(pat, flat_visible, flags=re.IGNORECASE)
        g.check(m is None, f"{err}: matched {m.group(0)!r}" if m else err)

    # Value-only was run in the five held-out cells only, never on the nine WikiText-2 cells.
    for sent in re.split(r"(?<=[.;])\s+", flat_tex):
        if "9/9" in sent and re.search(r"Value-only", sent):
            g.check("did not run Value-only" in sent, f"9/9 cells must not be credited to Value-only: {sent[:140]!r}")

    # Best Key-only selector against uniform K8V4, cell by cell.
    n_close = 0
    for cn, cell in s3["cells"].items():
        sm = cell["summaries"]
        ref = sm["uniform_k8v4"]["pooled_ppl"]
        best = min(sm[a]["pooled_ppl"] for a in ("P1_key", "RRF_key", "P4_causal_key", "First_key", "P1_swap_key") if a in sm)
        gap = 100.0 * (best / ref - 1.0)
        if gap < 0.5:
            n_close += 1
        else:
            g.check(f"${gap:.1f}\\%$" in flat_tex, f"{cn}: best Key-only selector is {gap:.1f}% above uniform K8V4, which journal_draft.tex must state")
    g.check(n_close == 1, f"Expected exactly one cell where Key-only matches uniform K8V4, got {n_close}")

    # ------------------------------------------------------------------
    # 13. Reference arms added after the confirmation: FP16, K8V8, offline KL sweep
    # ------------------------------------------------------------------
    ext_file = BASELINES / "j7_ext_ppl_windows_x86_64.json"
    ext = _load(ext_file)
    lock_sha = hashlib.sha256((J7_DIR / "stage4_extension_ppl_protocol.json").read_bytes()).hexdigest()
    g.check(ext["lock_sha256"] == lock_sha, "PPL extension was not run under the locked protocol file")
    g.check(set(ext["cells"]) == set(s3["cells"]), "PPL extension must cover the same five cells")
    t_anchor = (TABS / "jtab_j7_ext_anchors.tex").read_text(encoding="utf-8")
    anchors_txt = flat_tex.split("Against an unquantized cache, 8-bit storage", 1)[-1].split("Interior scale ranking helps", 1)[0]
    pct: dict[str, dict[str, float]] = {}
    sweep_p: dict[str, dict[str, float]] = {a: {} for a in ("P1_key", "RRF_key", "P4_causal_key", "First_key")}
    best_arm: dict[str, str] = {}
    for cn, cell in ext["cells"].items():
        es, bs = cell["summaries"], s3["cells"][cn]["summaries"]
        f16 = es["uniform_f16"]["pooled_ppl"]
        best_arm[cn] = min(("P1_key", "RRF_key", "P4_causal_key"), key=lambda a: bs[a]["pooled_ppl"])
        vals = {
            "uniform_k8v8": es["uniform_k8v8"]["pooled_ppl"],
            "uniform_k8v4": bs["uniform_k8v4"]["pooled_ppl"],
            "best": bs[best_arm[cn]]["pooled_ppl"],
            "sweep": es["KL_sweep_key"]["pooled_ppl"],
            "joint": bs["P1_joint"]["pooled_ppl"],
        }
        pct[cn] = {k: 100.0 * (v / f16 - 1.0) for k, v in vals.items()}
        for v in (f16, *(vals[k] for k in ("uniform_k8v8", "uniform_k8v4", "best", "sweep"))):
            g.check(f"{v:.2f}" in t_anchor, f"{cn}: {v:.2f} missing from jtab_j7_ext_anchors.tex")
        for a in sweep_p:
            sweep_p[a][cn] = cell["contrasts"][f"KL_sweep_key_vs_{a}"]["perm_p_two_sided"]

    def _holm(ps: dict[str, float]) -> dict[str, float]:
        out, running = {}, 0.0
        for i, (k, v) in enumerate(sorted(ps.items(), key=lambda x: x[1])):
            running = max(running, min(1.0, (len(ps) - i) * v))
            out[k] = running
        return out

    holm = {a: _holm(ps) for a, ps in sweep_p.items()}
    q17 = [c for c in pct if c.startswith("qwen3-1.7b")]
    others = [c for c in pct if c not in q17]
    halves = [c for c in pct if c.endswith("__half")]
    g.check(max(abs(pct[c]["uniform_k8v8"]) for c in others) < 0.15 and "within $0.1\\%$" in anchors_txt, "K8V8 vs FP16 on the three other models must be within 0.1%")
    for key, cells_, fmt in (("uniform_k8v8", q17, "${:.1f}\\%$--${:.1f}\\%$"), ("best", halves, "${:.1f}\\%$--${:.1f}\\%$"), ("joint", halves, "${:.1f}\\%$--${:.1f}\\%$")):
        want = fmt.format(min(pct[c][key] for c in cells_), max(pct[c][key] for c in cells_))
        g.check(want in anchors_txt, f"{key} vs FP16 range {want} missing from Section 5.2")
    for key in ("best", "joint"):
        want = f"${pct['qwen3-1.7b__tight'][key]:.1f}\\%$"
        g.check(want in anchors_txt, f"Tight-budget {key} vs FP16 {want} missing from Section 5.2")
    g.check(f"at most ${max(pct[c]['uniform_k8v4'] for c in pct):.1f}\\%$" in anchors_txt, "K8V4 maximum loss vs FP16 missing from Section 5.2")
    p_4b = ext["cells"]["qwen3-4b__half"]["contrasts"]["uniform_k8v4_vs_uniform_f16"]["perm_p_two_sided"]
    g.check(f"$p = {p_4b:.2f}$" in anchors_txt, f"Qwen3-4B K8V4 vs FP16 p = {p_4b:.2f} missing from Section 5.2")
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    n_sig = {a: sum(holm[a][c] < 0.01 and ext["cells"][c]["contrasts"][f"KL_sweep_key_vs_{a}"]["delta_nll_a_minus_b"] < 0 for c in pct) for a in holm}
    sig_txt = f"than $P_1$ in {words[n_sig['P1_key']]} of five cells, RRF in {words[n_sig['RRF_key']]}, $P_4^{{\\mathrm{{causal}}}}$ in {words[n_sig['P4_causal_key']]}, and Early-Layer in {words[n_sig['First_key']]}"
    g.check(sig_txt in anchors_txt, f"Sweep win counts must read: {sig_txt}")
    worse = [(a, c) for a in holm for c in pct if holm[a][c] < 0.05 and ext["cells"][c]["contrasts"][f"KL_sweep_key_vs_{a}"]["delta_nll_a_minus_b"] > 0]
    g.check(not worse, f"Text says the sweep is never significantly worse, but: {worse}")
    p_best = min(holm[best_arm[c]][c] for c in pct)
    g.check(math.floor(100 * p_best) / 100 >= 0.12 and "p_{\\mathrm{Holm}} \\ge 0.12" in anchors_txt, f"Sweep vs best one-pass: smallest p_Holm is {p_best:.4f}")
    n_sweep_low = sum(ext["cells"][c]["contrasts"]["KL_sweep_key_vs_P4_causal_key"]["delta_nll_a_minus_b"] < 0 for c in pct if not c.startswith("phi4"))
    g.check(n_sweep_low == 2 and "is lower in two of them, but not significantly" in flat_tex, f"Sweep is below P4 in {n_sweep_low} high-spread cells")
    for bad in ("lowest perplexity among byte-matched schedules", "lowest byte-matched perplexity", "tied-lowest perplexity of the byte-matched schedules"):
        g.check(bad not in flat_visible, f"The offline sweep is also byte-matched, so {bad!r} is wrong")
    n_onepass = sum(ext["cells"][c]["contrasts"][f"KL_sweep_key_vs_{best_arm[c]}"]["delta_nll_a_minus_b"] > 0 for c in pct)
    g.check(n_onepass == 3 and "three of the five favor the one-pass schedule" in anchors_txt, f"One-pass is ahead of the sweep in {n_onepass} cells")

    # Same-token and causal-prefix P4 choose the same layers wherever the scale spread is high.
    for cn, cell in s3["cells"].items():
        layers = s0["models"][cell["model"]]["per_prompt"][0]["layers"]
        causal = cell["arms"]["P4_causal_key"]["protected"]
        def _top(stat: str) -> list[int]:
            return sorted(sorted(range(len(layers)), key=lambda i: (-layers[i][stat], i))[: len(causal)])
        g.check(_top("scale_sq_q_sq_causal_mean") == causal, f"{cn}: causal P4 schedule does not follow from the calibration scores")
        differ = len(set(_top("scale_sq_q_sq_mean")) - set(causal))
        want = 1 if cell["model"] == "phi4-mini" else 0
        g.check(differ == want, f"{cn}: same-token and causal P4 differ by {differ} layers, text says {want}")

    # QA: exact McNemar tests quoted in the text and table.
    qa_items = t3["qa_80_articles"]["items"]
    def _mcnemar(a: str, b: str) -> float:
        only_a = sum(x["contains_gold"] and not y["contains_gold"] for x, y in zip(qa_items[a], qa_items[b]))
        only_b = sum(y["contains_gold"] and not x["contains_gold"] for x, y in zip(qa_items[a], qa_items[b]))
        n = only_a + only_b
        return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2.0**n)
    for a, b, fmt in (("P1_key", "uniform_k8v4", ".4f"), ("RRF_key", "uniform_k8v4", ".4f"), ("RRF_key", "P1_key", ".2f")):
        pv = format(_mcnemar(a, b), fmt)
        g.check(f"p = {pv}" in flat_tex, f"QA McNemar {a} vs {b}: p = {pv} missing from journal_draft.tex")
    k8v4_qa = qa_s["uniform_k8v4"]["answer_containment_count"]
    k8v4_pct = f"${100.0 * k8v4_qa / 80:.1f}\\%$"
    for where, start, end in (
        ("abstract", r"\begin{abstract}", r"\end{abstract}"),
        ("teaser caption", r"\caption{Overview of one-pass", r"\end{figure}"),
        ("Takeaway 2", r"\takeaway{Takeaway 2", r"\subsection"),
    ):
        part = flat_tex.split(start, 1)[-1].split(end, 1)[0] if start in flat_tex else ""
        g.check(k8v4_pct in part, f"Uniform K8V4 QA score {k8v4_pct} must appear in the {where}")

    # Retrieval: misses that stop partway through the correct key at the output cap.
    def _cut(text: str, key: str) -> bool:
        word, digits, suffix = key.upper().split("-")
        tail = re.escape(suffix)
        partial = "|".join([re.escape(digits[:i]) for i in range(1, 5)] + [re.escape(digits + "-" + suffix[:i]) for i in range(len(suffix))])
        out = text.rstrip().upper()
        return re.search(rf"{re.escape(word)}-(?:{partial})$", out) is not None and not re.search(rf"{tail}$", out)
    for ctx_k, cd in t3["retrieval_long_context"].items():
        for arm, trials in cd["trials"].items():
            hits = sum(x["full_key_match"] for x in trials)
            cut = sum(not x["full_key_match"] and _cut(x["generated_text"], x["passkey"]) for x in trials)
            g.check(f"{hits}/{len(trials)} $+{cut}$" in t_tasks, f"Retrieval ctx={ctx_k} {arm}: '{hits}/{len(trials)} $+{cut}$' missing from jtab_j7_confirm_tasks.tex")
            if arm == "uniform_k8v4":
                misses = rf"\${cut}/{len(trials) - hits}\$ at \${int(ctx_k) // 1000}\{{,\}}{int(ctx_k) % 1000:03d}\$"
                g.check(re.search(misses, flat_tex) is not None, f"K8V4 cut-off misses {cut}/{len(trials) - hits} at ctx={ctx_k} missing from journal_draft.tex")
    g.check("capped at $20$ new tokens for QA and $16$ for retrieval" in flat_tex, "Setup must state the output caps")
    g.check("chat template" in flat_tex, "Setup must state that no chat template was applied")

    if g.failures:
        print(f"JOURNAL CLAIM GATE FAILED: {len(g.failures)} failures ({g.passed} passed):")
        for f in g.failures:
            print(f"  [FAIL] {f}")
        return 1
    print(f"JOURNAL CLAIM GATE PASSED: {g.passed}/{g.passed} checks verified against raw JSON baselines.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
