#!/usr/bin/env python3
"""Gives every number and verdict of protocol.json from KL per article.

    python analysis_v2.py RESULTS_DIR           confirmatory: RESULTS_DIR/<model>.json = {"protocol_sha256", "mean_bits": {arm: x}, "rows": [{arm: [kl, nll]}]}
    python analysis_v2.py --exploratory REPO    the development files ex9, ex11, ex13; arms that were not measured are named
    python analysis_v2.py --self-check          known truth, false alarm rates
    python analysis_v2.py --power REPO          simulated studies with the spread of the development files
"""
import argparse, hashlib, json, math, tempfile
from pathlib import Path

import numpy as np

HERE, LN4 = Path(__file__).resolve().parent, math.log(4)


def quantile(alpha, df):
    """Upper alpha point of Student's t, by bisection on a trapezoid sum (no scipy in the environment)."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    lo, hi = 0.0, 60.0
    for _ in range(50):
        x = (lo + hi) / 2
        u = np.linspace(0, x, 20001)
        lo, hi = (lo, x) if 0.5 - np.trapezoid(c * (1 + u * u / df) ** (-(df + 1) / 2), u) < alpha else (x, hi)
    return hi


def limits(d, alpha, axis=-1):
    """Mean and the two one-sided limits at level alpha of the mean over articles."""
    n = d.shape[axis]
    h = quantile(alpha, n - 1) * d.std(axis=axis, ddof=1) / math.sqrt(n)
    m = d.mean(axis)
    return m, m - h, m + h


def contrast(kl, t):
    """Values per article in bit-equivalents, or None if an arm is missing or a KL is not a positive number."""
    rows = [np.asarray(kl.get(a, [np.nan]), float) for a in t["weights"]]
    if not all((np.isfinite(r) & (r > 0)).all() for r in rows):
        return None
    return sum(w * np.log(r) for w, r in zip(t["weights"].values(), rows)) / LN4


def decide(d, tests, alpha):
    """d [..., articles, tests] -> passed, and shown to be on the wrong side of the bound, for each test.

    All tests have to pass, so `passed` needs no correction. One wrong side is enough to refute, so that level is divided by their number."""
    up, b = np.array([t["side"] == ">" for t in tests]), np.array([t["bound"] for t in tests])
    (_, lo, hi), (_, lo2, hi2) = limits(d, alpha, -2), limits(d, alpha / len(tests), -2)
    return np.where(up, lo > b, hi < b), np.where(up, hi2 < b, lo2 > b)


def outcome(passed, against, tests, need, ran=None):
    """[..., models, tests] -> supported, refuted, control failed (the first that holds counts; else not shown). ran = models with all arms."""
    control, spare = np.array([t["role"] == "control" for t in tests]), passed.shape[-2] - need
    ran = np.ones(passed.shape[:-1], bool) if ran is None else ran
    c = passed[..., control].all(-1)
    return (passed.all(-1) & ran).sum(-1) >= need, (against[..., ~control].any(-1) & c & ran).sum(-1) > spare, (~c & ran).sum(-1) > spare


def study(results, protocol):
    s, models = protocol["statistics"], list(protocol["models"])
    out = {"steps": {}, "secondary": {}}
    for family in protocol["families"]:
        open_gate = True
        for step in family["steps"]:
            tests = protocol["tests"][step]
            passed, against, table = np.zeros((len(models), len(tests)), bool), np.zeros((len(models), len(tests)), bool), {}
            ran = np.ones(len(models), bool)
            for i, m in enumerate(models):
                for j, t in enumerate(tests):
                    d = contrast(results.get(m, {}), t)
                    if d is None:
                        table.setdefault(m, {})[t["name"]], ran[i] = None, False
                        continue
                    v = limits(d, s["alpha_model_one_sided"])
                    a, b = decide(np.repeat(d[:, None], len(tests), 1), tests, s["alpha_model_one_sided"])
                    passed[i, j], against[i, j] = a[j], b[j]
                    table.setdefault(m, {})[t["name"]] = {"mean": float(v[0]), "limits": [float(v[1]), float(v[2])], "sd": float(d.std(ddof=1)), "ratio of mean KL": float(sum(w * math.log(np.mean(results[m][a])) for a, w in t["weights"].items()) / LN4), "passed": bool(a[j]), "against": bool(b[j])}
            yes, no, dead = outcome(passed, against, tests, s["models_needed"], ran)
            word = "supported" if yes else "control failed" if dead else "refuted" if no else "not shown" if ran.all() else "incomplete"
            control = np.array([t["role"] == "control" for t in tests])
            names = lambda mask: ", ".join(m for m, x in zip(models, mask) if x) or "no model"  # noqa: E731
            text = "" if word == "incomplete" else protocol["sentences"][step][word].format(**{"pass": names(passed.all(-1) & ran), "against": names(against[:, ~control].any(-1) & ran), "control": names(~passed[:, control].all(-1) & ran)})
            text += "" if ran.all() else f" Not run or not usable, counted as not passed: {names(~ran)}."
            out["steps"][step] = {"verdict": word if open_gate else "not tested", "sentence": text if open_gate else protocol["gated"], "ignoring the gate": word, "models passed": names(passed.all(-1) & ran), "table": table}
            open_gate &= bool(yes)
    for t in protocol["secondary"]:
        for m in models:
            d = contrast(results.get(m, {}), t)
            out["secondary"].setdefault(t["name"], {})[m] = None if d is None else [float(x) for x in limits(d, 0.025)]
    out["ladder"] = {m: ladder(results[m]) for m in models if m in results}
    return out


def ladder(kl):
    """Bits saved without the 4^-b law: the uniform K=V width at which the KL per article first falls to that of the allocated arm, minus the budget."""
    out = {}
    for q in ("paper", "mid", "diag"):
        steps = [b for b in range(2, 9) if f"{q}_{b},{b}" in kl]
        for a in [a for a in kl if a.startswith((f"{q}_L3_kl", f"{q}_L4_kl", f"{q}+u_T3", f"{q}+u_T4"))]:
            if not {2, 3, 4, 5, 6, 8} <= set(steps):
                out[a] = None  # the exploratory files have no 5, 6 and 8 bit widths
                continue
            y, u, got = np.log(kl[a]), np.log([kl[f"{q}_{b},{b}"] for b in steps]), []
            for i, target in enumerate(y):
                at = next((j for j in range(len(steps)) if u[j, i] <= target), None)
                got.append(8.0 if at is None else 2.0 if at == 0 else steps[at - 1] + (steps[at] - steps[at - 1]) * (u[at - 1, i] - target) / (u[at - 1, i] - u[at, i]))
            out[a] = [float(x) for x in limits(np.array(got) - float(a.split("_")[1][1]), 0.025)]
    return out


def show(res):
    for step, r in res["steps"].items():
        print(f"\n{step}: {r['verdict'].upper()}" + (f" (alone it would be: {r['ignoring the gate']})" if r["verdict"] == "not tested" else "") + f"; passed: {r['models passed']}\n   {r['sentence']}")
        for m, rows in r["table"].items():
            gone = [n for n, x in rows.items() if x is None]
            for n, x in rows.items():
                if x:
                    print(f"   {m:11} {n:46} {x['mean']:+.3f} [{x['limits'][0]:+.3f}, {x['limits'][1]:+.3f}] sd {x['sd']:.3f} of means {x['ratio of mean KL']:+.3f} {'pass' if x['passed'] else 'AGAINST' if x['against'] else '-'}")
            if gone:
                print(f"   {m:11} not measured: {len(gone)} of {len(rows)} tests")
    print("\nSecondary, 95% t intervals, no verdict")
    for n, row in res["secondary"].items():
        got = [f"{m} {x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]" for m, x in row.items() if x]
        if got:
            print(f"   {n}: " + "; ".join(got))
    print("\nLadder reading, bits:", json.dumps({m: {a: x and [round(v, 2) for v in x] for a, x in r.items()} for m, r in res["ladder"].items()}))


# --------------------------------------------------------------------------- inputs
def load(folder, protocol, path):
    """Confirmatory data. Any gap stops the analysis: a verdict must not come from a protocol that was still open."""
    def nulls(x, at=""):
        return [at] if x is None else [n for k, v in (x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else ()) for n in nulls(v, f"{at}/{k}")]
    assert not nulls(protocol), f"the protocol is not locked, open fields: {nulls(protocol)[:8]}"
    digest, out = hashlib.sha256(path.read_bytes()).hexdigest(), {}
    assert protocol["code_sha256"]["analysis_v2.py"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "this script changed after the lock"
    for m in protocol["models"]:
        f = folder / f"{m}.json"
        if not f.exists():
            print("missing model, counts as not passed:", m)
            continue
        r = json.loads(f.read_text())
        assert r["protocol_sha256"] == digest and len(r["rows"]) == protocol["articles"]["count"], f"{m}: other protocol or unfinished run"
        for a, x in r["mean_bits"].items():
            b = protocol["mean_bits"][a]
            assert b - protocol["bytes"]["tolerance_bits"] <= x <= b + 1e-9, f"{m} {a}: {x} bits per value, budget {b}"
        out[m] = {a: np.array([row[a][0] for row in r["rows"]]) for a in protocol["arms"] if a in r["rows"][0]}
    return out


def exploratory(repo, extra=None):
    """Development files under the names of the protocol. +u on layer arms and nested layer arms do not exist there: a stand-in with the uniform ratio."""
    d, out = Path(repo) / "benchmarks" / "exploratory", {}
    read = lambda f: {k: np.array([r[k][0] for r in rows]) for rows in [json.loads(f.read_text())["rows"]] for k in rows[0]}  # noqa: E731
    for m in ("qwen3-1.7b", "smollm3-3b", "phi4-mini", "qwen3-4b"):
        kl = {}
        for o in (0, 3584):
            f = d / f"ex13_stack_p{o}_{m}.json"
            if f.exists():
                for k, v in read(f).items():
                    name = k.replace("tdiag_shape", "stack") if k.startswith("tdiag_shape") and k.endswith("_skip1") else k
                    name = name.removesuffix("_skip1").replace("diag_", "diag_skip1_") if k.startswith("diag_") and k.endswith("_skip1") and "shape" not in k else name.removesuffix("_skip1")
                    if name.startswith(("diag_2", "diag_3", "diag_4", "diag_skip1", "stack")):
                        kl[f"{name}@{o}"] = v
        f = d / f"ex9_allocation_{m}.json"
        if f.exists():
            for k, v in read(f).items():
                q, _, rest = k.partition("_")
                for old, new in (("kl", "kl"), ("dp", "dp"), ("best", "insample")):
                    if rest in (old + "3", old + "4"):
                        kl[f"{q}_L{rest[-1]}_{new}"] = v
                if rest in ("head3", "head4"):
                    kl[f"{q}_H{rest[-1]}_dp"] = v
                if rest.startswith("shuffled3_"):
                    kl[f"{q}_L3_shuffled{rest[-1]}"] = v
                if "," in rest and "skip" not in rest and "layer0" not in rest:
                    kl[k] = v
        f = next((p for p in (d / f"ex11_tokens_{m}.json", Path(extra or ".") / f"tokens_{m}.json") if p.exists()), None)
        if f:
            t = read(f)
            for k, v in t.items():
                if "," in k:
                    kl["diag+u_" + k[:-2] if k.endswith("+u") else "diag_" + k] = v
            for b in (3, 4):
                u = f"{b},{b}"
                kl[f"diag+u_T{b}"] = t[f"tk{b}-pos+u"]
                nested = t["tk3-one+u"] / t["3,3"]  # measured at 3 bits only
                for a in (f"L{b}_kl", f"L{b}_dp", f"H{b}_dp"):
                    if f"diag_{a}" in kl:
                        kl[f"diag+u_{a}"], kl[f"diag+n+u_{a}"] = kl[f"diag_{a}"] * t[u + "+u"] / t[u], kl[f"diag_{a}"] * nested
        if kl:
            out[m] = kl
    return out


# --------------------------------------------------------------------------- simulation
def draw(rng, mean, residual, sims, n, heavy):
    """Studies [sims, n, tests]: normal with the observed covariance of the tests, or Student t with 5 df and the same variance."""
    k = residual.shape[1]
    w = rng.standard_normal((sims, n, k)) / math.sqrt(k - 1)
    if heavy:
        w *= np.sqrt(3 / rng.chisquare(5, (sims, n, 1)))
    return mean + w @ residual.T


def operating(models, protocol, step, n, sims=4000, spread=1.0, keep=1.0, heavy=False, seed=0):
    """models = list of {test index: values per article}. keep = share of the observed distance to the bound that is real.
    Returns the pass rate per model and the rates of the verdicts for the study."""
    s, tests = protocol["statistics"], protocol["tests"][step]
    rng, P, G = np.random.default_rng(seed), [], []
    use = [j for j in range(len(tests)) if all(j in d for d in models)]
    tests = [tests[j] for j in use]
    for d in models:
        x = np.stack([d[j] for j in use])
        b = np.array([t["bound"] for t in tests])
        mean = b + keep * (x.mean(1) - b)
        p, g = decide(draw(rng, mean, spread * (x - x.mean(1, keepdims=True)), sims, n, heavy), tests, s["alpha_model_one_sided"])
        P.append(p); G.append(g)
    P, G = np.stack(P, 1), np.stack(G, 1)
    yes, no, dead = outcome(P, G, tests, s["models_needed"])
    return P.all(-1).mean(0), yes.mean(), (no & ~yes & ~dead).mean(), (dead & ~yes).mean()


def values(kl, protocol, step):
    return {j: d for j, t in enumerate(protocol["tests"][step]) if (d := contrast(kl, t)) is not None}


def power(repo, protocol, extra):
    real, step = exploratory(repo, extra), None
    v = {m: {s: values(kl, protocol, s) for s in protocol["tests"]} for m, kl in real.items()}
    Q, S, P, B = "qwen3-1.7b", "smollm3-3b", "phi4-mini", "qwen3-4b"
    # SmolLM3-3B: tokens against uniform is measured (extra), its layer arms are not. Stand-in: layer gain g over uniform, with the article noise of Phi-4-mini
    for g in (0.05, 0.10, 0.15):
        if "diag+u_T3" in real.get(S, {}):
            kl = dict(real[S])
            for b in (3, 4):
                for a in ("kl", "dp"):
                    e = np.log(real[P][f"diag_L{b}_{a}"] / real[P][f"diag_{b},{b}"])
                    for t in ("", "+u"):
                        kl[f"diag{t}_L{b}_{a}"] = kl[f"diag{t}_{b},{b}"] * np.exp(e - e.mean() - LN4 * g)
                    kl[f"diag+n+u_L{b}_{a}"] = kl[f"diag_L{b}_{a}"]
            v[f"{S} g={g}"] = {s: values(kl, protocol, s) for s in protocol["tests"]}
    line = lambda name, step, ms, **k: print(f"{step:4}{name:58}" + "  ".join(f"n={n}: " + "/".join(f"{x:.2f}" for x in r[0]) + f" | {r[1]:.2f} ref {r[2]:.2f} ctl {r[3]:.2f}" for n in (20, 30, 40, 60) for r in [operating([v[m][step] for m in ms], protocol, step, n, **k)]))  # noqa: E731
    print("pass rate per model | supported on at least 3 of 4, refuted, control failed")
    for step in ("A3", "A4"):
        for name, ms in (("Qwen1.7, Phi; others alike (Smol=Phi, Q4B=Q1.7)", (Q, P, P, Q)), ("others both like Phi", (Q, P, P, P))):
            line(name, step, ms)
            line("  spread x1.5, half of the distance real, t5", step, ms, spread=1.5, keep=0.5, heavy=True)
    for step in ("B4", "B3", "BH4"):
        for g in (0.05, 0.10, 0.15) if step != "BH4" else ("",):
            smol = f"{S} g={g}" if g else P
            for name, last in (("Q4B like Qwen1.7", Q), ("Q4B like Phi", P), ("Q4B like Smol", smol)):
                if smol in v:
                    line(f"Q1.7, Smol (layer gain {g or 'as Phi'}), Phi, {name}", step, (Q, smol, P, last))
        line("  half of the distance real, spread x1.5, t5; Smol=Phi", step, (Q, P, P, Q), spread=1.5, keep=0.5, heavy=True)
    line("all four measured", "C", (Q, S, P, B))
    line("  spread x1.5, half of the distance real, t5", "C", (Q, S, P, B), spread=1.5, keep=0.5, heavy=True)


def self_check(protocol):
    s = protocol["statistics"]
    assert abs(quantile(0.025, 59) - 2.000995) < 1e-4 and abs(quantile(0.025, 11) - 2.200985) < 1e-4
    rng = np.random.default_rng(0)
    # 1. known truth through the whole path, from KL per article to the sentence
    def world(old, new, token, stack, models=4, noise=0.1):
        res = {}
        for m in list(protocol["models"])[:models]:
            art, kl = rng.normal(0, 0.5, 60), {}
            for a in protocol["arms"]:
                b = 3 if any(x in a for x in ("3,3", "4,2", "L3", "H3", "T3", "TL3", "fixed3")) else 4
                g = old if a.startswith(("paper_L", "mid_L", "rot_L")) else token if "_T" in a else stack if a.startswith("stack") else new if "_L" in a or "_H" in a else 0
                kl[a] = np.exp(art - LN4 * (b + g + rng.normal(0, noise, 60)))
            for q in ("paper", "mid", "diag"):
                for b in (2, 5, 6, 8):
                    kl[f"{q}_{b},{b}"] = np.exp(art - LN4 * b)
            res[m] = kl
        return study(res, protocol)
    word = lambda r: {k: x["verdict"] for k, x in r["steps"].items()}  # noqa: E731
    good = world(1.0, 0.1, 0.5, 0.5)
    assert set(word(good).values()) == {"supported"}, word(good)
    assert abs(good["ladder"]["phi4-mini"]["paper_L3_kl"][0] - 1.0) < 0.08 and abs(good["ladder"]["phi4-mini"]["diag+u_T3"][0] - 0.5) < 0.08
    bad = word(world(1.0, 0.6, 0.6, 0.0))
    assert bad == {"A3": "refuted", "A4": "not tested", "B4": "refuted", "B3": "not tested", "BH4": "not tested", "C": "refuted"}, bad
    assert word(world(0.0, 0.0, 0.0, 0.5))["A3"] == word(world(0.0, 0.0, 0.0, 0.5))["B4"] == "control failed"
    two = word(world(1.0, 0.1, 0.5, 0.5, models=2))
    assert "supported" not in two.values(), two  # two models that did not run count as not passed
    kl = {"paper_3,3": np.array([1.0, np.nan])}
    assert contrast(kl, {"weights": {"paper_3,3": 1.0}}) is None and contrast({"x": np.array([1.0, 0.0])}, {"weights": {"x": 1.0}}) is None
    try:
        load(HERE, {**protocol, "locked_at_utc": None}, HERE / "protocol.json"); raise SystemExit("an open protocol was accepted")
    except AssertionError as e:
        assert "not locked" in str(e)
    # the confirmatory path: a locked protocol, files on disk, a run that spent more bits than its budget
    fill = lambda x: {k: fill(v) for k, v in x.items()} if isinstance(x, dict) else [fill(v) for v in x] if isinstance(x, list) else "filled" if x is None else x  # noqa: E731
    locked = fill(protocol); locked["code_sha256"]["analysis_v2.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        lock, tmp = Path(tmp) / "lock.json", Path(tmp)
        lock.write_text(json.dumps(locked))
        run = {"protocol_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(), "mean_bits": dict(protocol["mean_bits"]), "rows": [{a: [4.0 ** -b * (1 + 0.01 * i), 1.0] for a, b in protocol["mean_bits"].items()} for i in range(protocol["articles"]["count"])]}
        (tmp / "phi4-mini.json").write_text(json.dumps(run))
        got = load(tmp, locked, lock)
        assert list(got) == ["phi4-mini"] and study(got, locked)["steps"]["A3"]["verdict"] == "incomplete"
        run["mean_bits"]["diag+u_T3"] = 3.01
        (tmp / "phi4-mini.json").write_text(json.dumps(run))
        try:
            load(tmp, locked, lock); raise SystemExit("a token arm above its budget was accepted")
        except AssertionError as e:
            assert "T3" in str(e)
    # 2. false alarms on the worst edge: two models clearly true, two exactly on one bound
    for step in protocol["tests"]:
        T = protocol["tests"][step]; worst = 0.0
        for j in range(len(T)):
            ms = []
            for edge in (False, False, True, True):
                away = np.array([(0.3 if t["side"] == ">" else -0.3) for t in T])
                if edge: away[j] = 0.0
                ms.append({i: t["bound"] + away[i] + e for i, (t, e) in enumerate(zip(T, 0.2 * np.random.default_rng(j).standard_normal((len(T), 12))))})
                ms[-1] = {i: x - x.mean() + T[i]["bound"] + away[i] for i, x in ms[-1].items()}
            worst = max(worst, operating(ms, protocol, step, 60, sims=6000, seed=j)[1])
        limit = 2 * s["alpha_model_one_sided"]
        print(f"{step}: largest false 'supported' over {len(T)} edges {worst:.4f}, allowed {limit:.4f}")
        assert worst < limit + 4 * math.sqrt(limit / 6000), (step, worst)
    print("self-check passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", type=Path)
    ap.add_argument("--protocol", type=Path, default=HERE / "protocol.json")
    ap.add_argument("--exploratory", metavar="REPO"); ap.add_argument("--power", metavar="REPO"); ap.add_argument("--extra", help="folder with further tokens_<model>.json")
    ap.add_argument("--self-check", action="store_true"); ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    P = json.loads(a.protocol.read_text())
    if a.self_check:
        self_check(P)
    elif a.power:
        power(a.power, P, a.extra)
    else:
        if a.exploratory:
            data = exploratory(a.exploratory, a.extra)
            gone = {x for t in sum(P["tests"].values(), []) for x in t["weights"]} - {x for kl in data.values() for x in kl}
            P["tests"] = {k: [t for t in v if not gone & set(t["weights"])] for k, v in P["tests"].items()}
            print(f"EXPLORATORY DATA, 12 development articles. The verdicts below only test the code. Tests left out, arms never measured: {sorted(gone)}")
        r = study(data if a.exploratory else load(a.results, P, a.protocol), P)
        show(r)
        if a.json:
            a.json.write_text(json.dumps(r, indent=1), encoding="utf-8")
