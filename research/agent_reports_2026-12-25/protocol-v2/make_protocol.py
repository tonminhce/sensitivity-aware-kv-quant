"""Writes protocol.json. Every primary test is a contrast of ln KL per article, so analysis_v2.py needs no other source of decisions.
A null is a value the lock script has to fill; analysis_v2.py refuses confirmatory data while one is left."""
import json
from pathlib import Path

ARTICLES, CAP, BEAT, STACK, KEEP = 60, 0.25, 0.10, 0.20, 0.5  # owner's decisions: see report.md, section 9
FAMILIES = 3
SPLITS = {3: ("3,3", "4,2"), 4: ("4,4", "5,3", "6,2")}  # every layer-uniform split of the budget that is scored
ALLOC = ("kl", "dp")
MODELS = {"qwen3-1.7b": 28, "smollm3-3b": 36, "phi4-mini": 32, "qwen3-4b": 36}


def test(name, role, side, bound, num, den, minus=None):
    """Mean over articles of [ln KL(num) - ln KL(den)] / ln 4, minus KEEP times the same of `minus`."""
    w = {num: 1.0, den: -1.0}
    for arm, s in zip(minus or (), (-KEEP, KEEP)):
        w[arm] = s
    return {"name": name, "role": role, "side": side, "bound": bound, "weights": w}


def step_a(b, old="paper"):
    u, out = f"{b},{b}", []
    for s in SPLITS[b]:
        out.append(test(f"many: {old} {s} -> layers", "control", ">", CAP, f"{old}_{s}", f"{old}_L{b}_kl"))
    for a in ALLOC:
        out.append(test(f"few: diag {u} -> layers ({a})", "claim", "<", CAP, f"diag_{u}", f"diag_L{b}_{a}"))
        for s in SPLITS[b]:
            out.append(test(f"less than half of {old} {s} ({a})", "claim", "<", 0.0, f"diag_{u}", f"diag_L{b}_{a}", (f"{old}_{s}", f"{old}_L{b}_kl")))
    return out


def step_b(b):
    out = [test(f"token beats uniform {s}{t}", "control", ">", BEAT, f"diag{t}_{s}", f"diag+u_T{b}") for s in SPLITS[b] for t in ("", "+u")]
    for a in ALLOC:
        for t in ("", "+u", "+n+u"):  # own codes; own codes with the length correction; the nested codes of the token arm
            out.append(test(f"token beats layers ({a}) diag{t}", "claim", ">", BEAT, f"diag{t}_L{b}_{a}", f"diag+u_T{b}"))
    return out


def step_c():
    return [test(f"stack beats {q} {b} bits, {where}", "claim", ">", STACK, f"{q}_{b},{b}@{o}", f"stack_{b},{b}@{o}") for b in (3, 4) for o, where in ((0, "near"), (3584, "far")) for q in ("diag", "diag_skip1")]


def mean_bits(arm):
    """Payload bits per value that the runner has to report for the arm. An exact first token costs 16 bits and is counted."""
    name = arm.split("@")[0].split("_")[-1]
    b = sum(map(int, name.split(","))) / 2 if "," in name else float(next(c for c in arm.split("_")[1] if c.isdigit()))
    return b + (16 - b) / 512 if arm.startswith(("stack", "diag_skip1")) else b


def main():
    tests = {"A3": step_a(3), "A4": step_a(4), "B4": step_b(4), "B3": step_b(3), "BH4": [test(f"token beats heads 4 ({t or 'own codes'})", "claim", ">", 0.0, f"diag{t}_H4_dp", "diag+u_T4") for t in ("", "+u")],
             "C": step_c()}
    second = []
    S = lambda name, num, den, minus=None: second.append({k: v for k, v in test(name, "secondary", None, None, num, den, minus).items() if k not in ("side", "bound")})  # noqa: E731
    for b in (3, 4):
        u = f"{b},{b}"
        for q in ("paper", "mid", "rot", "diag"):
            S(f"{b} bits, {q}: layers and K/V against K=V", f"{q}_{u}", f"{q}_L{b}_kl")
            for s in SPLITS[b][1:]:
                S(f"{b} bits, {q}: split {s} against K=V", f"{q}_{u}", f"{q}_{s}")
        for q in ("mid", "rot"):  # `mid` has the codes of `diag` and no map: needed for the sentence that the MAP is the reason
            for s in SPLITS[b]:
                S(f"{b} bits, half against {q} {s}: diag gain - {KEEP} x {q} gain", f"diag_{u}", f"diag_L{b}_kl", (f"{q}_{s}", f"{q}_L{b}_kl"))
        S(f"{b} bits, diag: per KV head", f"diag_{u}", f"diag_H{b}_dp")
        S(f"{b} bits: token against heads", f"diag_H{b}_dp", f"diag+u_T{b}")
        S(f"{b} bits: nested codes against own codes, uniform", f"diag+u_{u}", f"diag+n+u_{u}")
        S(f"{b} bits: fixed age ladder of ex11 against the ladder of this protocol", f"diag+u_Tfixed{b}", f"diag+u_T{b}")
        S(f"{b} bits: layers and tokens together against tokens", f"diag+u_T{b}", f"diag+u_TL{b}")
    for j in range(5):
        S(f"3 bits, diag: layers shuffled, draw {j}", "diag_3,3", f"diag_L3_shuffled{j}")
    for q in ("diag", "diag_skip1"):
        for o in (0, 3584):
            S(f"2 bits: stack against {q}, position {o}", f"{q}_2,2@{o}", f"stack_2,2@{o}")
    arms = sorted({a for t in (*sum(tests.values(), []), *second) for a in t["weights"]} | {f"{q}_{b},{b}" for q in ("paper", "mid", "diag") for b in (2, 5, 6, 8)} | {"diag_16,16"})
    fams = [
        {"id": "A", "title": "Allocation over layers and K/V saves many bits with the old quantizer and few with the conditioned one", "steps": ["A3", "A4"]},
        {"id": "B", "title": "With the conditioned quantizer the token axis saves more bits than the layer axis at equal bytes", "steps": ["B4", "B3", "BH4"]},
        {"id": "C", "title": "The combined quantizer beats diag, near and far", "steps": ["C"], "optional": True},
    ]
    where = "on running text of 512 tokens"
    sentences = {
        "A3": {"supported": f"At 3 bits, allocating bits over layers and K/V removes most of the loss of the old quantizer and less than {CAP} bit-equivalents (30% of the KL) with the conditioned one, less than half of what it saved before, on {{pass}} ({where}).",
               "refuted": f"With the conditioned quantizer allocation over layers still saves more than {CAP} bit-equivalents, or more than half of what it saved before, on {{against}}. The remaining gain is the result.",
               "control failed": "The allocator did not gain at 3 bits with the old quantizer on {control}; this experiment says nothing about conditioning there.",
               "not shown": "Whether conditioning removes most of the gain of layer allocation is not shown; the intervals are in the table."},
        "A4": {"supported": "The same holds at 4 bits on {pass}.", "refuted": "At 4 bits allocation over layers still matters with the conditioned quantizer on {against}.",
               "control failed": "At 4 bits the old quantizer gains little from allocation on {control}, so the contrast before and after exists only on the other models.", "not shown": "At 4 bits the claim is not shown."},
        "B4": {"supported": f"At a mean of 4 bits and equal bytes at every step, widths chosen by token age save at least {BEAT} bit-equivalents more than widths chosen by layer and K/V on {{pass}} ({where}).",
               "refuted": f"The token axis does not save {BEAT} bit-equivalents more than the layer axis at 4 bits on {{against}}. The headline 'bits belong to tokens, not to layers' is dropped.",
               "control failed": "The token rule did not beat uniform widths at 4 bits on {control}; the axes cannot be compared there.", "not shown": "At 4 bits no order of the two axes is shown."},
        "B3": {"supported": "The same holds at 3 bits on {pass}.", "refuted": f"At 3 bits the token axis is not {BEAT} bit-equivalents better on {{against}}; the headline names 4 bits only.",
               "control failed": "At 3 bits the token rule did not beat uniform widths on {control}; the headline names 4 bits only.", "not shown": "At 3 bits no order of the two axes is shown; the headline names 4 bits only."},
        "BH4": {"supported": "At 4 bits the token axis also saves more than per-head allocation on {pass}.", "refuted": "Per-head allocation is at least as good as the token axis at 4 bits on {against}; the text says 'not to layers' and never 'only to tokens'.",
                "not shown": "Tokens against heads: not shown; the text says 'not to layers' and never 'only to tokens'."},
        "C": {"supported": f"The combined quantizer saves at least {STACK} bit-equivalents over diag with the same bytes, at positions 0-511 and 3584-4095, at 3 and at 4 bits, on {{pass}}.",
              "refuted": f"The combined quantizer does not reach {STACK} bit-equivalents everywhere on {{against}}; the text names the cells.", "not shown": "The advantage of the combined quantizer is reported per cell with intervals, without a general sentence."},
    }
    gated = "Not tested: the step before it was not supported. Intervals only, no claim."
    p = {
        "schema": "kv_axes_protocol_v2", "status": "DRAFT, not locked", "locked_at_utc": None,
        "question": "Which allocation axis of KV bits is still worth bytes once the quantizer is conditioned?",
        "code_sha256": {"runner": None, "harness": None, "analysis_v2.py": None},
        "data_sha256": {"sealed_test_splits_v1.json": None, "dev_splits_v1.json": None, "allocation_tables": None},
        "articles": {"split": "test_ppl", "first": 60, "count": ARTICLES, "tokens": 512, "ids": None, "status": "Used before only as retrieval documents (stage 8). No loss or KL on them was ever computed."},
        "models": {m: {"layers": n, "gguf_sha256": None, "token_ids_sha256": None, "schedules": None, "age_weights": None} for m, n in MODELS.items()},
        "score": "KL(p_unquantized || p_arm) per token, mean over the 511 predicted positions of an article; same engine and same precision for every arm.",
        "unit": "bit-equivalent = ln(KL ratio) / ln 4; 0.10 = 13%, 0.25 = 29%, 0.5 = 50% of the KL removed",
        "bytes": {"rule": "Payload bits of the whole cache at every step at most mean_bits x values present (first token included); 16-bit scale per vector in every arm; an arm may stay up to 0.01 bit per value below its budget (whole bits), none above.", "tolerance_bits": 0.01,
                  "every_arm_reports": ["mean payload bits per step", "max over steps", "side information bits per value"]},
        "menu": [2, 3, 4, 5, 6, 8], "allocators": {"kl": "KL of one cell alone on the same 3 tune articles, exact dynamic program; the same for paper, mid, rot, diag and for the age weights", "dp": "gradient sensitivities (exact dynamic program) on all 34 development articles, tune and validation; only on the diag side, where a stronger layer allocator makes both claims harder"},
        "arms": arms, "mean_bits": {a: mean_bits(a) for a in arms},
        "statistics": {"alpha_study": 0.05, "families": FAMILIES, "models_needed": 3, "alpha_model_one_sided": 0.05 / (2 * FAMILIES),
                       "why": "A false 'at least 3 of 4' needs one of at most two false models to pass: at most 2 alpha per family, 6 alpha = 5% for the study, under any dependence. Tests joined by 'and' and steps in fixed order need no correction.",
                       "missing": "A model or arm that did not run, or a KL that is zero, negative or not finite, counts as not passed. No arm is repeated because of its value.", "secondary": "95% t intervals, no verdict"},
        "families": fams, "tests": tests, "secondary": second, "sentences": sentences, "gated": gated,
        "always_write": ["What is still saved with diag, per model, with its interval, also when A3 is supported.", "What per-head allocation saves with diag.", "Texts of 512 tokens; the token rule was not tested here on retrieval or generation.", "Two of the four models are Qwen3; the models are fixed, not sampled.",
                         "The intervals cover articles, not the choice of tuning articles."],
        "never_write": ["'layer-wise allocation is unnecessary', 'useless' or 'gives no gain'", "'not significant, therefore equal'", "'saves x bits' without the ladder reading next to it", "'bits belong to tokens' without '" + where + "'", "'the map is the reason' unless every secondary contrast 'half against mid' has its upper 95% limit below 0 on 3 models",
                        "'at every budget' or a mean over budgets in place of the budget that was tested", "'first' for age ladders, position-averaged moments, Query-aware codes or 'weak quantizers gain more from allocation'"],
        "outcome_missing_rule": "Results are published whatever the verdict.",
    }
    Path(__file__).with_name("protocol.json").write_text(json.dumps(p, indent=1), encoding="utf-8")
    print(len(arms), "arms,", {k: len(v) for k, v in tests.items()}, "tests,", len(second), "secondary contrasts")


if __name__ == "__main__":
    main()
