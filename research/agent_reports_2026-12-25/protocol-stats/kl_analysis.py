"""Analysis core for a KL-based confirmation: every primary test is a paired t test on a per-article linear contrast of ln KL.

data[model][arm] = KL per article. lock[model] = {"uniform": {quantizer: {budget: arm}}, "alloc": {quantizer: {budget: arm}},
"heads": {budget: arm}, "best": {budget: arm}, "shuffled": {budget: [arms]}}; every arm is fixed before the run.
Run the file for its self-check and the operating characteristics.
"""
import math
import numpy as np

LN4, LEVEL, CAP, KEEP = 2 * math.log(2), 0.025, 0.25, 0.5  # nats of ln KL per bit; one-sided level; cap in bits; largest kept part
T975 = {60: 2.000995}  # t quantile for 59 degrees of freedom; one-sided 2.5% and two-sided 95% use the same value


def interval(d):
    """Mean and 95% t interval of a per-article contrast."""
    d = np.asarray(d, float)
    assert np.isfinite(d).all(), "KL is zero, negative or not finite"
    h = T975[len(d)] * d.std(ddof=1) / math.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h


def bits(kl, reference, arms):
    """Bits saved per article: mean over the budgets of ln(KL of the reference / KL of the arm), in bits at 4^-b."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.mean([np.log(kl[reference[b]] / kl[arms[b]]) for b in arms], 0) / LN4


def fieller(a, b):
    """95% interval for mean(a) / mean(b): all c for which the t test of a - c b does not reject. None: b is not clearly above 0."""
    n = len(a); t2 = T975[n] ** 2 / n; c = np.cov(a, b)
    A, B, C = b.mean() ** 2 - t2 * c[1, 1], a.mean() * b.mean() - t2 * c[0, 1], a.mean() ** 2 - t2 * c[0, 0]
    return None if A <= 0 or b.mean() <= 0 else ((B - math.sqrt(B * B - A * C)) / A, (B + math.sqrt(B * B - A * C)) / A)


def model_result(kl, lock, before="mid", after="diag"):
    gb, ga = (bits(kl, lock["uniform"][q], lock["alloc"][q]) for q in (before, after))
    heads = bits(kl, lock["uniform"][after], lock["heads"])
    out = {"before": interval(gb), "after": interval(ga), "heads": interval(heads), "kept": fieller(ga, gb), "half": interval(ga - KEEP * gb)}
    out["control"] = out["before"][1] > 0             # P0: the allocator gains where it should
    out["mostly"] = out["half"][2] < 0                # P1: less than half of the bits is left
    out["small"] = out["after"][2] < CAP              # P2: less than a quarter of a bit is left
    out["large"] = out["after"][1] > CAP              # the opposite of P2, shown
    out["remains"] = out["after"][1] > 0              # something is left; must be written in the text
    out["heads_small"], out["heads_large"] = out["heads"][2] < CAP, out["heads"][1] > CAP
    return out


def verdict(res):
    count = lambda k: sum(r[k] for r in res.values())  # noqa: E731
    if count("control") < 3:
        main = "no claim: positive control failed"
    elif sum(r["control"] and r["mostly"] and r["small"] for r in res.values()) >= 3:
        main = "supported"
    elif count("large") >= 2:
        main = "refuted"
    elif sum(r["control"] and r["small"] for r in res.values()) >= 3:
        main = "only the cap: little is left, but not shown to be the map"
    else:
        main = "not shown"
    return {"main": main, "heads": "no claim: positive control failed" if count("control") < 3 else "supported" if count("heads_small") >= 3 else "refuted" if count("heads_large") >= 2 else "not shown",
            "models where a gain remains": [m for m, r in res.items() if r["remains"]]}


def simulate(truth, sd, sims=2000, seed=0, corr=0.0, budgets=(2.5, 3, 3.5, 4)):
    """truth[model] = (bits before, bits after, bits per head); sd = SD per article and budget of ln ratios."""
    rng, tally = np.random.default_rng(seed), {}
    for _ in range(sims):
        res = {}
        for m, (gb, ga, gh) in truth.items():
            kl, lock = {}, {"uniform": {"mid": {}, "diag": {}}, "alloc": {"mid": {}, "diag": {}}, "heads": {}}
            art = 0.5 * rng.standard_normal(60); own = {k: rng.standard_normal(60) for k in ("mid", "diag", "h")}
            for b in budgets:
                e = lambda k: sd * (math.sqrt(corr) * own[k] + math.sqrt(1 - corr) * rng.standard_normal(60))  # noqa: E731
                for q in ("mid", "diag"):
                    kl[f"{q}_u{b}"] = np.exp(art - LN4 * b); lock["uniform"][q][b] = f"{q}_u{b}"; lock["alloc"][q][b] = f"{q}_dp{b}"
                kl[f"mid_dp{b}"] = kl[f"mid_u{b}"] * np.exp(-LN4 * gb + e("mid")); kl[f"diag_dp{b}"] = kl[f"diag_u{b}"] * np.exp(-LN4 * ga + e("diag"))
                kl[f"diag_h{b}"] = kl[f"diag_u{b}"] * np.exp(-LN4 * gh + e("h")); lock["heads"][b] = f"diag_h{b}"
            res[m] = model_result(kl, lock)
        v = verdict(res); tally[v["main"]] = tally.get(v["main"], 0) + 1 / sims; tally["heads " + v["heads"]] = tally.get("heads " + v["heads"], 0) + 1 / sims
    return {k: round(x, 3) for k, x in sorted(tally.items())}


if __name__ == "__main__":
    one = {f"{a}{b}": np.full(60, 4.0**-b) * np.linspace(0.5, 2, 60) for a in "ud" for b in (3, 4)}
    half = {k: v * (0.5 if k[0] == "d" else 1) for k, v in one.items()}
    assert abs(bits(half, {3: "u3", 4: "u4"}, {3: "d3", 4: "d4"}) - 0.5).max() < 1e-12  # half the KL is half a bit
    r = np.random.default_rng(1); a, b = 0.2 + 0.1 * r.standard_normal(60), 0.8 + 0.2 * r.standard_normal(60); lo, hi = fieller(a, b)
    assert abs(interval(a - lo * b)[1]) < 1e-9 and abs(interval(a - hi * b)[2]) < 1e-9  # the ends are where the t test turns
    try: interval([0.0, float("nan")] * 30); raise SystemExit("NaN accepted")
    except AssertionError: pass
    print("self-check passed")
    M = ("qwen3-1.7b", "smollm3-3b", "phi4-mini", "qwen3-4b")
    cases = {
        "development KL tables: mid -> diag, bits 2-6 and 8 (s8)": dict(zip(M, ((1.63, .14, .20), (.50, .17, .23), (.35, .36, .42), (.69, .08, .14)))),
        "the same, Phi-4-mini as realised in NLL at 2.5 and 3 bits": dict(zip(M, ((1.63, .14, .20), (.50, .17, .23), (.33, .03, .09), (.69, .08, .14)))),
        "clear: 1.0 -> 0.10 on all models": {m: (1.0, .10, .15) for m in M},
        "small before: 0.4 -> 0.15 on all": {m: (.4, .15, .20) for m in M},
        "null edge of P1: 0.4 -> 0.20 on two, clear on two": {m: ((1.0, .1, .25) if i < 2 else (.4, .2, .25)) for i, m in enumerate(M)},
        "null edge of P2: 1.0 -> 0.25 on two, clear on two": {m: (1.0, .1 if i < 2 else .25, .25 if i > 1 else .1) for i, m in enumerate(M)},
        "refuting: 1.0 -> 0.40 on all": {m: (1.0, .4, .5) for m in M},
        "allocator useless: 0 -> 0": {m: (0., 0., 0.) for m in M},
        "Qwen only: 1.0 -> .1 and 0.2 -> 0.2": dict(zip(M, ((1., .1, .15), (.2, .2, .25), (.2, .3, .35), (1., .1, .15)))),
    }
    for name, truth in cases.items():
        for sd in (.2, .4):
            print(f"{name:58} sd {sd}: {simulate(truth, sd, corr=.5)}")
