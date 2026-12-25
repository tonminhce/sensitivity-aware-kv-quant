#!/usr/bin/env python3
"""Stage 7: is layer-wise KV bit allocation still useful once the quantizer is conditioned?

`lock` fixes arms, schedules, contrasts and decision rules from development data only.
`run` scores the locked arms on 60 articles of the sealed split on which no loss has been computed before.
Stage 8 uses the same 60 articles as text of its retrieval documents.
`analyze` computes exactly the locked contrasts.

    python research/run_stage7_conditioning.py lock
    python research/run_stage7_conditioning.py run --model qwen3-1.7b
    python research/run_stage7_conditioning.py analyze
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explore_kv_transforms as ex  # noqa: E402

ROOT = ex.ROOT
J7 = ROOT / "benchmarks" / "j7_revision"
LOCK = J7 / "stage7_conditioning_protocol.json"
SEALED = J7 / "sealed_test_splits_v1.json"
EXPLORATORY = ROOT / "benchmarks" / "exploratory"
OUT = ROOT / "benchmarks" / "baselines"
ARTICLES = slice(60, 120)  # articles 0-59 were used by stages 3-6
MODELS = ("qwen3-1.7b", "smollm3-3b", "phi4-mini", "qwen3-4b")
MARGIN, POOLED_MARGIN = 0.01, 0.005  # nats per token, 1% and 0.5% of perplexity
LEVEL = 0.025  # per model: two false models can add up to 5% for "at least 3 of 4"
CONSTANTS = (1.0, 1.1, 0.9, 1.3)  # neutral rescalings of the maps: same arithmetic, other rounding
PAPER, MID, ROT, DIAG, KIVI, FULL = ("none,none", "none,none:mid+clip", "rot,rot:mid+clip", "diag,diag:mid+clip", "none,none:kivi", "full,full:mid+clip")
LABEL = {PAPER: "paper", MID: "mid", ROT: "rot", DIAG: "diag", KIVI: "kivi", FULL: "wush"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def environment() -> dict:
    git = lambda *a: subprocess.run(("git", *a), cwd=ROOT, capture_output=True, text=True).stdout  # noqa: E731
    return {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "platform": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "torch": ex.torch.__version__, "commit": git("rev-parse", "HEAD").strip(), "dirty": git("status", "--porcelain").splitlines(),
    }  # fmt: skip


# --------------------------------------------------------------------------- lock
def build_arms(model: str) -> tuple[dict, dict]:
    """Arms of one model. Allocations and the best layer-uniform split come from development articles."""
    dev = [json.loads((EXPLORATORY / f"{s}_{model}.json").read_text()) for s in ("ex6", "ex7", "ex8")]
    score = {k: float(np.mean(v)) for d in dev for k, v in d["arms"].items()}
    dp = {k: v for d in dev for k, v in d["allocations"].items()}
    ppl = json.loads((OUT / "j7_confirm_ppl_windows_x86_64.json").read_text())["cells"][f"{model}__half"]["arms"]
    n = len(dp[f"dp4:{DIAG}"])
    arms = {}

    def add(name, bits, quantizer, constants=(1.0,)):
        bits = [list(bits)] * n if isinstance(bits, tuple) else [list(b) for b in bits]
        arms[name] = {"bits": bits, "quantizer": quantizer, "constants": list(constants), "mean_bits": float(np.mean([np.mean(b) for pair in bits for b in pair]))}

    def layers(arm, hi):  # the schedule that the paper locked for this model
        return [hi if i in set(ppl[arm]["protected"]) else (4, 4) for i in range(n)]

    add("f16", (16, 16), PAPER)
    add("paper_k8v4", (8, 4), PAPER)
    for q, const in ((PAPER, (1.0,)), (DIAG, CONSTANTS)):
        add(f"{LABEL[q]}_key", layers("P1_key", (8, 4)), q, const)
        add(f"{LABEL[q]}_joint", layers("P1_joint", (8, 8)), q, const)
    split = {}
    for q in (PAPER, MID, ROT, KIVI, DIAG):
        const = CONSTANTS if q == DIAG else (1.0,)
        three = min(("3,3", "4,2"), key=lambda s: score[f"{s}:{q}"])
        half = min(("4,3", "3,4"), key=lambda s: score[f"{s}:{q}"])
        split[LABEL[q]] = {"3": three, "3.5": half}
        for budget, uniform in (("4", "4,4"), ("3", three), *((("3.5", half),) if q in (MID, DIAG) else ())):
            add(f"{LABEL[q]}_u{budget}", tuple(map(int, uniform.split(","))), q, const)
            add(f"{LABEL[q]}_dp{budget}", dp[f"dp{budget}:{q}"], q, const)
    add("diag_dp2.5", dp[f"dp2.5:{DIAG}"], DIAG)
    for q, budgets in ((DIAG, ("2.5", "3", "3.5", "4")), (ROT, ("3", "4"))):  # per KV head
        for budget in budgets:
            add(f"{LABEL[q]}_hp{budget}", dp[f"hp{budget}:{q}"], q, CONSTANTS if q == DIAG and budget != "2.5" else (1.0,))
    for k, v in ((3, 2), (2, 3), (3, 4), (4, 3)):
        add(f"diag_k{k}v{v}", (k, v), DIAG)
    add("wush_u4", (4, 4), FULL)
    add("wush_u3", (3, 3), FULL)
    return arms, split


HYPOTHESES = {
    "C1_before": "paper_dp3 < paper_u3 (superiority, Holm over the 4 models). Prediction: holds on all 4 models. At 4 bits (paper_dp4 < paper_u4, reported next to it) the development data show a gain on the two Qwen3 models only.",
    "C1_matched": "mid_dp3.5 < mid_u3.5 (superiority, Holm over the 4 models): same bits as C2_3.5 and same codes as diag, so only the map differs. Prediction: holds on all 4 models.",
    "C2_after": "Allocation gains less than 0.01: diag_dp4 - diag_u4 > -0.01 and diag_dp3.5 - diag_u3.5 > -0.01, and the same with allocation per KV head (diag_hp4, diag_hp3.5) (the lower limit of the 95% t interval is above -0.01, i.e. one-sided at 2.5%). An allocation that is worse than the uniform split does not count against this. Layers and heads are separate claims. Prediction: holds on SmolLM3-3B, Phi-4-mini and Qwen3-4B; on Qwen3-1.7B the interval at 3.5 bits is probably too wide to decide. 3 and 2.5 bits are not in this test because the development data show gains there (diag_dp3 on Qwen3-1.7B, diag_dp2.5 on Phi-4-mini).",
    "C2_removed": "At 3 bits, conditioning removes at least 90% of the gain in nats: (diag_u3 - diag_dp3) < 0.1 (paper_u3 - paper_dp3), and the same with mid in place of paper (superiority, Holm over the 4 models). This follows in part from the smaller total loss after conditioning, so the text gives the remaining loss diag_u3 - f16 next to it and does not call it evidence for the mechanism. Prediction: holds on all 4 models, although a gain above the margin may remain on Qwen3-1.7B.",
    "C3_paper_claim": "paper_key < paper_joint (superiority, Holm over the 4 models) and |diag_key - diag_joint| < 0.01 (95% t interval inside the margin). Prediction: the second part on all 4 models, the first on at least 3 (on 8 development articles SmolLM3-3B showed no difference).",
    "C4_paper_method": "diag_u4 < paper_key (superiority, Holm over the 4 models) although diag_u4 uses 4 instead of 5 bits per value. Prediction: holds on at least 3 models.",
    "C5_k8v4": "diag_u4 - paper_k8v4 < 0.01 (non-inferiority, 5%), then < 0 (superiority, Holm over the 4 models), at 4 instead of 6 bits per value. Prediction: non-inferior on all 4.",
}
SECONDARY = [
    "Layer-wise minus best layer-uniform split at 3 bits for every quantizer (paper, mid, rot, kivi, diag), and at 2.5 bits for diag against diag_k3v2.",
    "The same per KV head for diag (3 and 2.5 bits) and rot (3 and 4 bits). RateQuant (arXiv 2605.06675, Table 3) reports a gain of allocation per head on top of rotation alone.",
    "diag_k3v2 against diag_k2v3 and diag_k4v3 against diag_k3v4. Keys needing more bits than Values after rotation is known from QuaRot (arXiv 2404.00456, Table 6).",
    "wush_u4 against diag_u4 and wush_u3 against diag_u3 (the best split at 3 bits may differ from 3,3).",
    "Every arm against f16.",
    "diag against rot at 4 and 3 bits, and rot_u4 against paper_key and paper_k8v4: what the scaling adds to a rotation alone, which is known (QuaRot).",
    "Mean over the 4 models per article for the diag contrasts, against a margin of 0.005.",
    "Spread of the measured sensitivities, 0.5 log2(arithmetic mean / geometric mean), per quantizer; computed from development data.",
]
RULE = [
    "Unit: article. Score: mean NLL per token; with several constants, their mean per article. Differences are paired.",
    "Superiority: one-sided sign-flip test on the mean difference, 100000 draws, seed 20261225; it assumes differences symmetric around 0 under the null, so the t interval is reported beside it. C2_after, C3 (second part) and C5 (first part): the paired 95% t interval lies on the required side of the margin.",
    "Error control is per hypothesis over the 4 models, not over the hypotheses C1 to C5.",
    "Claim for layers: a model passes if C1_before, C1_matched, both C2_removed contrasts (each p < 0.025 before Holm) and the two layer contrasts of C2_after hold together. The claim 'at 3.5 and 4 bits, layer-wise allocation made up for a weak quantizer' needs at least 3 passing models. At 2.5% per model the chance of a false 'at least 3 of 4' is at most 5%. Claim for KV heads: the same with diag_hp4 and diag_hp3.5; it stands or falls on its own.",
    "Each C2 contrast gets one of three labels from its 95% interval: 'no gain' (entirely above -0.01), 'gain' (entirely below -0.01: allocation still helps, said by model), 'inconclusive' (contains -0.01; never written as 'no gain' or as 'a gain').",
    "If a claim does not pass: with the label gain on 2 or more models it is refuted and the remaining gain is the result; otherwise it is not shown, and only the intervals are reported. If C1_before or C1_matched fails on 2 or more models, the allocator itself failed its positive control and no claim about allocation is made.",
    "Room: where the upper 95% limit of diag_u4 - f16 (or diag_u3.5 - f16) is below 0.01, no allocation could have gained more than the margin; the text then says that nothing was left to recover at that budget.",
    "The claims name their budgets. The gain at 3 and 2.5 bits with diag is reported in the same sentence or table, whatever it is.",
    "Margin 0.01: about 1% of perplexity, and more than twice the largest mean difference between the Rust and PyTorch engines on the 24 development articles at 4 bits (0.004). It is NOT small against published gains of allocation on top of rotation at 4 bits (RateQuant, arXiv 2605.06675v2, Table 3, QuaRot: 0.9 to 1.0% of perplexity). Therefore the mean over the 4 models per article is also tested against 0.005, half of that gain; only if this holds does the text say that the gain is smaller than the published one.",
    "An arm that cannot be finished or gives a loss that is not finite makes its model fail every claim that uses it. No arm is repeated because of its value.",
    "All arms, models and articles are reported whatever the outcome.",
]

BEFORE = ("C1", "C1_matched", "C2_removed", "C2_removed_mid")
CLAIMS = {"layers": (*BEFORE, "C2_4", "C2_3.5"), "heads": (*BEFORE, "C2_4_heads", "C2_3.5_heads")}
POOLED = ("C2_4", "C2_3.5", "C2_4_heads", "C2_3.5_heads", "S_3bit_diag", "S_2.5bit_diag", "S_3bit_heads", "S_2.5bit_heads")


def lock() -> None:
    assert not LOCK.exists(), "already locked"
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))["test_ppl"][ARTICLES]
    models = {}
    for m in MODELS:
        arms, split = build_arms(m)
        tokens = [a["by_model"][m]["token_ids"] for a in sealed]
        models[m] = {
            "gguf": ex.MODELS[m][1], "gguf_sha256": sha(ROOT / ex.MODELS[m][1]),
            "token_ids_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
            "best_uniform_split_on_development": split, "arms": arms,
        }  # fmt: skip
    LOCK.write_text(json.dumps({
        "schema": "j9_conditioning_protocol_v1",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "Locked after the exploratory runs ex2-ex8 on development articles and before any loss on the articles below was computed. The retrieval study of stage 8 (no losses) uses text of the same articles and may have finished before this lock.",
        "question": "How much of the gain of layer-wise bit allocation is left once Keys and Values are conditioned before quantization?",
        "engine": "PyTorch on Apple MPS with the weights of the GGUF files (research/explore_kv_transforms.py). Losses are compared only within this engine.",
        "code": {rel(p): sha(p) for p in (Path(__file__).resolve(), Path(ex.__file__).resolve())},
        "data": {rel(p): sha(p) for p in (SEALED, ex.DEV, *(EXPLORATORY / f"{s}_{m}.json" for m in MODELS for s in ("ex6", "ex7", "ex8")))},
        "maps": "Fitted on the calibration and tune articles of dev_splits_v1.json, eps 0.01.",
        "articles": [a["article_id"] for a in sealed],
        "margin_nats": MARGIN, "pooled_margin_nats": POOLED_MARGIN, "level_per_model": LEVEL, "claims": CLAIMS, "pooled": POOLED, "environment": environment(), "primary": HYPOTHESES, "secondary": SECONDARY, "rules": RULE,
        "models": models,
    }, indent=1), encoding="utf-8")  # fmt: skip
    print(f"locked {rel(LOCK)} sha256 {sha(LOCK)}")


# --------------------------------------------------------------------------- run
def run(model_key: str, dev_articles: int, out: Path | None) -> None:
    protocol = json.loads(LOCK.read_text(encoding="utf-8")) if not dev_articles else None
    if protocol:
        for name, digest in {**protocol["code"], **protocol["data"]}.items():
            assert sha(ROOT / name) == digest, f"{name} changed after the lock"
        cell = protocol["models"][model_key]
        assert sha(ROOT / cell["gguf"]) == cell["gguf_sha256"], "weights changed after the lock"
        arms = cell["arms"]
        docs = [a["by_model"][model_key]["token_ids"] for a in json.loads(SEALED.read_text(encoding="utf-8"))["test_ppl"][ARTICLES]]
        assert hashlib.sha256(json.dumps(docs).encode()).hexdigest() == cell["token_ids_sha256"]
        out = OUT / f"j9_conditioning_{model_key}_macos_arm64.json"
    else:  # rehearsal on development articles
        arms, _ = build_arms(model_key)
        docs = [a["by_model"][model_key]["token_ids"] for a in json.loads(ex.DEV.read_text(encoding="utf-8"))["validation"][:dev_articles]]
    result = json.loads(out.read_text()) if out.exists() else {"model": model_key, "protocol_sha256": sha(LOCK) if protocol else None, "nll": {}}
    assert result["protocol_sha256"] == (sha(LOCK) if protocol else None)
    model, cfg = ex.load(model_key, "mps")
    dev = json.loads(ex.DEV.read_text(encoding="utf-8"))
    ex.S.stats = {}
    ex.nll(model, [a["by_model"][model_key]["token_ids"] for s in ("calibration", "tune") for a in dev[s]], "mps")
    stats, ex.S.stats = ex.S.stats, None
    digest = hashlib.sha256(b"".join(row[x].numpy().tobytes() for row in stats.values() for x in "qkv")).hexdigest()
    result.setdefault("sessions", []).append({**environment(), "calibration_statistics_sha256": digest})  # one entry per start or resume
    fitted = None
    for name, arm in arms.items():
        kinds, *code = arm["quantizer"].split(":")
        if fitted != kinds:
            ex.fit(model, cfg, stats, kinds.split(","), 1e-2, "mps")
            fitted, maps = kinds, (dict(ex.S.mk), dict(ex.S.mv))
        ex.S.code = next((c for c in ("mid", "kivi") if c in "".join(code)), "max")
        ex.S.clip = "clip" in "".join(code)
        ex.S.bits = [tuple(b) for b in arm["bits"]]
        for c in arm["constants"]:
            key = f"{name}:x{c}"
            if key in result["nll"]:
                continue
            for store, saved in zip((ex.S.mk, ex.S.mv), maps):
                store.update({i: (m * c, inv / c) for i, (m, inv) in saved.items()})
            t0 = time.time()
            result["nll"][key] = ex.nll(model, docs, "mps")
            tmp = out.with_suffix(".tmp")  # a crash during the write must not destroy the finished arms
            tmp.write_text(json.dumps(result), encoding="utf-8")
            tmp.replace(out)
            print(f"{model_key} {key:22} {arm['mean_bits']:5.2f} bits  ppl {math.exp(np.mean(result['nll'][key])):12.3f}  ({time.time() - t0:.0f}s)", flush=True)


# --------------------------------------------------------------------------- analyze
def holm(ps: dict[str, float]) -> dict[str, float]:
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda kv: kv[1])):
        prev = max(prev, min(1.0, (len(ps) - i) * p))
        out[k] = prev
    return out


def t_cdf(x: float, df: int) -> float:
    """Student t distribution function, by the trapezoid rule on [0, |x|]."""
    u = np.linspace(0.0, min(abs(x), 60.0), 200_001)
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    half = float(np.trapezoid(c * (1 + u * u / df) ** (-(df + 1) / 2), u))
    return 0.5 + math.copysign(half, x)


def contrast(d: np.ndarray, margin: float = MARGIN) -> dict:
    """Paired differences: mean, 95% t interval, one-sided p values for < 0, < margin and > -margin."""
    assert np.isfinite(d).all(), "a loss is not finite"  # comparisons with NaN are false, which would give p = 1e-5
    n, mean, se = len(d), float(d.mean()), max(float(d.std(ddof=1) / math.sqrt(len(d))), 1e-12)  # identical arms: se 0
    signs = np.random.default_rng(20261225).choice((-1.0, 1.0), size=(100_000, n))
    lo, hi = 0.0, 60.0  # 97.5% point by bisection
    while hi - lo > 1e-6:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, n - 1) < 0.975 else (lo, mid)
    h = hi * se
    return {
        "mean": mean, "ci95": [mean - h, mean + h],
        "p_less": float((1 + (signs @ d / n <= mean + 1e-15).sum()) / 100_001),
        "p_below_margin": t_cdf((mean - margin) / se, n - 1),
        "p_above_minus_margin": 1.0 - t_cdf((mean + margin) / se, n - 1),
    }  # fmt: skip


def label(c: dict, margin: float = MARGIN) -> str:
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
    protocol = json.loads(LOCK.read_text(encoding="utf-8"))
    pairs = {
        "C1": ("paper_dp3", "paper_u3"), "C1_4bit": ("paper_dp4", "paper_u4"), "C1_matched": ("mid_dp3.5", "mid_u3.5"), "C2_4": ("diag_dp4", "diag_u4"), "C2_3.5": ("diag_dp3.5", "diag_u3.5"),
        "C2_4_heads": ("diag_hp4", "diag_u4"), "C2_3.5_heads": ("diag_hp3.5", "diag_u3.5"),
        "C3_before": ("paper_key", "paper_joint"), "C3_after": ("diag_key", "diag_joint"),
        "C4": ("diag_u4", "paper_key"), "C5": ("diag_u4", "paper_k8v4"),
        **{f"S_3bit_{q}": (f"{q}_dp3", f"{q}_u3") for q in LABEL.values() if q not in ("wush", "paper")},
        **{f"S_4bit_{q}": (f"{q}_dp4", f"{q}_u4") for q in ("mid", "rot", "kivi")},
        "S_3bit_heads": ("diag_hp3", "diag_u3"), "S_2.5bit_heads": ("diag_hp2.5", "diag_k3v2"),
        "S_3bit_rot_heads": ("rot_hp3", "rot_u3"), "S_4bit_rot_heads": ("rot_hp4", "rot_u4"),
        "S_2.5bit_diag": ("diag_dp2.5", "diag_k3v2"), "S_k3v2_k2v3": ("diag_k3v2", "diag_k2v3"), "S_k4v3_k3v4": ("diag_k4v3", "diag_k3v4"),
        "S_diag_rot_u4": ("diag_u4", "rot_u4"), "S_diag_rot_u3": ("diag_u3", "rot_u3"), "S_rot_paper_key": ("rot_u4", "paper_key"), "S_rot_k8v4": ("rot_u4", "paper_k8v4"),
        "S_wush_u4": ("wush_u4", "diag_u4"), "S_wush_u3": ("wush_u3", "diag_u3"),
    }  # fmt: skip
    res, diff = {}, {}
    for m in MODELS:
        raw = json.loads((OUT / f"j9_conditioning_{m}_macos_arm64.json").read_text())
        assert raw["protocol_sha256"] == sha(LOCK)
        arms = protocol["models"][m]["arms"]
        nll = {a: np.mean([raw["nll"][f"{a}:x{c}"] for c in arms[a]["constants"]], 0) for a in arms}
        assert all(len(v) == len(protocol["articles"]) for v in nll.values())
        diff[m] = {k: nll[pairs[k][0]] - nll[pairs[k][1]] for k in POOLED}
        res[m] = {
            "ppl": {a: math.exp(v.mean()) for a, v in nll.items()},
            "minus_f16": {a: contrast(v - nll["f16"]) for a, v in nll.items() if a != "f16"},
            "contrasts": {k: contrast(nll[a] - nll[b]) for k, (a, b) in pairs.items()},
        }
        for k, q in (("C2_removed", "paper"), ("C2_removed_mid", "mid")):
            res[m]["contrasts"][k] = contrast(nll["diag_u3"] - nll["diag_dp3"] - 0.1 * (nll[f"{q}_u3"] - nll[f"{q}_dp3"]))
    for k in ("C1", "C1_4bit", "C1_matched", "C2_removed", "C2_removed_mid", "C3_before", "C4", "C5"):
        for m, p in holm({m: res[m]["contrasts"][k]["p_less"] for m in MODELS}).items():
            res[m]["contrasts"][k]["p_less_holm"] = p
    pooled = {k: contrast(np.mean([diff[m][k] for m in MODELS], 0), POOLED_MARGIN) for k in POOLED}  # the models share their articles
    (OUT / "j9_conditioning_analysis_macos_arm64.json").write_text(json.dumps({"protocol_sha256": sha(LOCK), "verdict": verdict(res), "pooled": pooled, "models": res}, indent=1), encoding="utf-8")
    for k in (*pairs, "C2_removed", "C2_removed_mid"):
        for m in MODELS:
            c = res[m]["contrasts"][k]
            eq = max(c["p_below_margin"], c["p_above_minus_margin"])
            print(f"{k:14} {m:11} {100 * c['mean']:+9.2f} [{100 * c['ci95'][0]:+9.2f},{100 * c['ci95'][1]:+9.2f}]  p< {c.get('p_less_holm', c['p_less']):.4f}  non-inf {c['p_below_margin']:.4f}  equiv {eq:.4f}  {label(c)}")
    for k, c in pooled.items():
        print(f"pooled {k:14} {100 * c['mean']:+7.2f} [{100 * c['ci95'][0]:+7.2f},{100 * c['ci95'][1]:+7.2f}]  margin 0.5: {label(c, POOLED_MARGIN)}")
    print(json.dumps(verdict(res), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("lock", "run", "analyze"))
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--dev-articles", type=int, default=0, help="rehearse on development articles, no lock needed")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    {"lock": lock, "run": lambda: run(a.model, a.dev_articles, a.out), "analyze": analyze}[a.step]()
