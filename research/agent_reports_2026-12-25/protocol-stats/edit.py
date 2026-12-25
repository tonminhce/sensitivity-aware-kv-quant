from pathlib import Path
p=Path(__file__).with_name("new.py"); t=p.read_text()
def sub(a,b):
    global t
    assert t.count(a)==1,(t.count(a),a); t=t.replace(a,b)
# --- R1 crash safety, invalid values, provenance
sub("import math\nimport sys\n","import math\nimport platform\nimport subprocess\nimport sys\n")
sub('''            out.write_text(json.dumps(result), encoding="utf-8")
''','''            tmp = out.with_suffix(".tmp")  # a crash during the write must not destroy the finished arms
            tmp.write_text(json.dumps(result), encoding="utf-8")
            tmp.replace(out)
''')
sub('''    fitted = None
    for name, arm''','''    digest = hashlib.sha256(b"".join(row[x].numpy().tobytes() for row in stats.values() for x in "qkv")).hexdigest()
    result.setdefault("sessions", []).append({**environment(), "calibration_statistics_sha256": digest})  # one entry per start or resume
    fitted = None
    for name, arm''')
sub('''# --------------------------------------------------------------------------- lock
''','''def environment() -> dict:
    git = lambda *a: subprocess.run(("git", *a), cwd=ROOT, capture_output=True, text=True).stdout  # noqa: E731
    return {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "platform": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "torch": ex.torch.__version__, "commit": git("rev-parse", "HEAD").strip(), "dirty": git("status", "--porcelain").splitlines(),
    }  # fmt: skip


# --------------------------------------------------------------------------- lock
''')
sub('''    n, mean, se = len(d), float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
''','''    assert np.isfinite(d).all(), "a loss is not finite"  # comparisons with NaN are false, which would give p = 1e-5
    n, mean, se = len(d), float(d.mean()), max(float(d.std(ddof=1) / math.sqrt(len(d))), 1e-12)  # identical arms: se 0
''')
# --- R2 same budget and same codes before and after the map
sub('''if q == DIAG else ())):
            add(f"{LABEL[q]}_u{budget}"''','''if q in (MID, DIAG) else ())):
            add(f"{LABEL[q]}_u{budget}"''')
sub('''    "C2_after":''','''    "C1_matched": "mid_dp3.5 < mid_u3.5 (superiority, Holm over the 4 models): same bits as C2_3.5 and same codes as diag, so only the map differs. Prediction: holds on all 4 models.",
    "C2_after":''')
sub('''"C1_4bit": ("paper_dp4", "paper_u4"),''','''"C1_4bit": ("paper_dp4", "paper_u4"), "C1_matched": ("mid_dp3.5", "mid_u3.5"),''')
sub('''        res[m]["contrasts"]["C2_removed"] = contrast(nll["diag_u3"] - nll["diag_dp3"] - 0.1 * (nll["paper_u3"] - nll["paper_dp3"]))
''','''        for k, q in (("C2_removed", "paper"), ("C2_removed_mid", "mid")):
            res[m]["contrasts"][k] = contrast(nll["diag_u3"] - nll["diag_dp3"] - 0.1 * (nll[f"{q}_u3"] - nll[f"{q}_dp3"]))
''')
sub('''(diag_u3 - diag_dp3) < 0.1 (paper_u3 - paper_dp3) (superiority, Holm over the 4 models).''','''(diag_u3 - diag_dp3) < 0.1 (paper_u3 - paper_dp3), and the same with mid in place of paper (superiority, Holm over the 4 models). This follows in part from the smaller total loss after conditioning, so the text gives the remaining loss diag_u3 - f16 next to it and does not call it evidence for the mechanism.''')
# --- R3 decision rule, in text and in code
sub('''"C2_after": "|diag_dp4 - diag_u4| < 0.01 and |diag_dp3.5 - diag_u3.5| < 0.01, and the same with allocation per KV head (diag_hp4, diag_hp3.5) (two one-sided tests, 5% each). Prediction: holds on all 4 models.",
    "C2_removed"''','''"C2_after": "Allocation gains less than 0.01: diag_dp4 - diag_u4 > -0.01 and diag_dp3.5 - diag_u3.5 > -0.01, and the same with allocation per KV head (diag_hp4, diag_hp3.5) (the lower limit of the 95% t interval is above -0.01, i.e. one-sided at 2.5%). An allocation that is worse than the uniform split does not count against this. Layers and heads are separate claims. Prediction: holds on SmolLM3-3B, Phi-4-mini and Qwen3-4B; on Qwen3-1.7B the interval at 3.5 bits is probably too wide to decide. 3 and 2.5 bits are not in this test because the development data show gains there (diag_dp3 on Qwen3-1.7B, diag_dp2.5 on Phi-4-mini).",
    "C2_removed"''')
sub('''"C3_paper_claim": "paper_key < paper_joint (superiority, Holm over the 4 models) and |diag_key - diag_joint| < 0.01 (two one-sided tests). Prediction: both."''','''"C3_paper_claim": "paper_key < paper_joint (superiority, Holm over the 4 models) and |diag_key - diag_joint| < 0.01 (95% t interval inside the margin). Prediction: the second part on all 4 models, the first on at least 3 (on 8 development articles SmolLM3-3B showed no difference)."''')
a=t.index('    "Superiority: one-sided sign-flip'); b=t.index('    "All arms, models and articles are reported whatever')
t=t[:a]+'''    "Superiority: one-sided sign-flip test on the mean difference, 100000 draws, seed 20261225; it assumes differences symmetric around 0 under the null, so the t interval is reported beside it. C2_after, C3 (second part) and C5 (first part): the paired 95% t interval lies on the required side of the margin.",
    "Error control is per hypothesis over the 4 models, not over the hypotheses C1 to C5.",
    "Claim for layers: a model passes if C1_before, C1_matched, both C2_removed contrasts (each p < 0.025 before Holm) and the two layer contrasts of C2_after hold together. The claim 'at 3.5 and 4 bits, layer-wise allocation made up for a weak quantizer' needs at least 3 passing models. At 2.5% per model the chance of a false 'at least 3 of 4' is at most 5%. Claim for KV heads: the same with diag_hp4 and diag_hp3.5; it stands or falls on its own.",
    "Each C2 contrast gets one of three labels from its 95% interval: 'no gain' (entirely above -0.01), 'gain' (entirely below -0.01: allocation still helps, said by model), 'inconclusive' (contains -0.01; never written as 'no gain' or as 'a gain').",
    "If a claim does not pass: with the label gain on 2 or more models it is refuted and the remaining gain is the result; otherwise it is not shown, and only the intervals are reported. If C1_before or C1_matched fails on 2 or more models, the allocator itself failed its positive control and no claim about allocation is made.",
    "Room: where the upper 95% limit of diag_u4 - f16 (or diag_u3.5 - f16) is below 0.01, no allocation could have gained more than the margin; the text then says that nothing was left to recover at that budget.",
    "The claims name their budgets. The gain at 3 and 2.5 bits with diag is reported in the same sentence or table, whatever it is.",
    "Margin 0.01: about 1% of perplexity, and more than twice the largest mean difference between the Rust and PyTorch engines on the 24 development articles at 4 bits (0.004). It is NOT small against published gains of allocation on top of rotation at 4 bits (RateQuant, arXiv 2605.06675v2, Table 3, QuaRot: 0.9 to 1.0% of perplexity). Therefore the mean over the 4 models per article is also tested against 0.005, half of that gain; only if this holds does the text say that the gain is smaller than the published one.",
    "An arm that cannot be finished or gives a loss that is not finite makes its model fail every claim that uses it. No arm is repeated because of its value.",
'''+t[b:]
sub('''MARGIN = 0.01  # nats per token, 1% of perplexity
''','''MARGIN, POOLED_MARGIN = 0.01, 0.005  # nats per token, 1% and 0.5% of perplexity
LEVEL = 0.025  # per model: two false models can add up to 5% for "at least 3 of 4"
''')
sub('"margin_nats": MARGIN,','"margin_nats": MARGIN, "pooled_margin_nats": POOLED_MARGIN, "level_per_model": LEVEL, "claims": CLAIMS, "pooled": POOLED, "environment": environment(),')
sub('''

def lock() -> None:''','''
BEFORE = ("C1", "C1_matched", "C2_removed", "C2_removed_mid")
CLAIMS = {"layers": (*BEFORE, "C2_4", "C2_3.5"), "heads": (*BEFORE, "C2_4_heads", "C2_3.5_heads")}
POOLED = ("C2_4", "C2_3.5", "C2_4_heads", "C2_3.5_heads", "S_3bit_diag", "S_2.5bit_diag", "S_3bit_heads", "S_2.5bit_heads")


def lock() -> None:''')
sub('def contrast(d: np.ndarray) -> dict:','def contrast(d: np.ndarray, margin: float = MARGIN) -> dict:')
sub('t_cdf((mean - MARGIN) / se','t_cdf((mean - margin) / se'); sub('t_cdf((mean + MARGIN) / se','t_cdf((mean + margin) / se')
sub('''def analyze() -> None:
''','''def label(c: dict, margin: float = MARGIN) -> str:
    lo, hi = c["ci95"]
    return "no gain" if lo > -margin else "gain" if hi < -margin else "inconclusive"


def verdict(res: dict) -> dict:
    """The locked rule: `res` maps model -> {"contrasts": ...}."""
    out = {}
    for claim, names in CLAIMS.items():
        ok = {m: {k: (label(c[k]) == "no gain") if k in POOLED else c[k]["p_less"] < LEVEL for k in names} for m, c in ((m, r["contrasts"]) for m, r in res.items())}
        after = {m: {k: label(res[m]["contrasts"][k]) for k in names if k in POOLED} for m in res}
        control = sum(ok[m]["C1"] and ok[m]["C1_matched"] for m in res) >= 3
        passed = [m for m in res if all(ok[m].values())]
        gains = [m for m in res if "gain" in after[m].values()]
        out[claim] = {"passed": passed, "after": after, "result": "no claim, positive control failed" if not control else "supported" if len(passed) >= 3 else "refuted" if len(gains) >= 2 else "not shown"}
    return out


def analyze() -> None:
''')
# --- R4 contrasts that need no further run, pooled contrast
sub('''"S_wush_u4": ("wush_u4", "diag_u4"),''','''"S_diag_rot_u4": ("diag_u4", "rot_u4"), "S_diag_rot_u3": ("diag_u3", "rot_u3"), "S_rot_paper_key": ("rot_u4", "paper_key"), "S_rot_k8v4": ("rot_u4", "paper_k8v4"),
        "S_wush_u4": ("wush_u4", "diag_u4"),''')
sub('''    res = {}
    for m in MODELS:
''','''    res, diff = {}, {}
    for m in MODELS:
''')
sub('''        res[m] = {
            "ppl"''','''        diff[m] = {k: nll[pairs[k][0]] - nll[pairs[k][1]] for k in POOLED}
        res[m] = {
            "ppl"''')
sub('for k in ("C1", "C1_4bit", "C2_removed", "C3_before", "C4", "C5"):','for k in ("C1", "C1_4bit", "C1_matched", "C2_removed", "C2_removed_mid", "C3_before", "C4", "C5"):')
sub('''json.dumps({"protocol_sha256": sha(LOCK), "models": res}, indent=1)''','''json.dumps({"protocol_sha256": sha(LOCK), "verdict": verdict(res), "pooled": pooled, "models": res}, indent=1)''')
sub('''    (OUT / "j9_conditioning_analysis''','''    pooled = {k: contrast(np.mean([diff[m][k] for m in MODELS], 0), POOLED_MARGIN) for k in POOLED}  # the models share their articles
    (OUT / "j9_conditioning_analysis''')
sub('for k in (*pairs, "C2_removed"):','for k in (*pairs, "C2_removed", "C2_removed_mid"):')
sub('''equiv {eq:.4f}")
''','''equiv {eq:.4f}  {label(c)}")
    for k, c in pooled.items():
        print(f"pooled {k:14} {100 * c['mean']:+7.2f} [{100 * c['ci95'][0]:+7.2f},{100 * c['ci95'][1]:+7.2f}]  margin 0.5: {label(c, POOLED_MARGIN)}")
    print(json.dumps(verdict(res), indent=1))
''')
sub('''"Every arm against f16.",''','''"Every arm against f16.",
    "diag against rot at 4 and 3 bits, and rot_u4 against paper_key and paper_k8v4: what the scaling adds to a rotation alone, which is known (QuaRot).",
    "Mean over the 4 models per article for the diag contrasts, against a margin of 0.005.",''')
# --- R5 statements that are not true as written
sub('''`run` scores the locked arms on 60 articles of the sealed split that no earlier run has used.''','''`run` scores the locked arms on 60 articles of the sealed split on which no loss has been computed before.
Stage 8 uses the same 60 articles as text of its retrieval documents.''')
sub('''articles below was computed.",''','''articles below was computed. The retrieval study of stage 8 (no losses) uses text of the same articles and may have finished before this lock.",''')
p.write_text(t)
