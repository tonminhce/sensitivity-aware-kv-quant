#!/usr/bin/env python3
"""Axes x quantizers (ex16): gain at equal bits and at equal damage. Written before the first ex16 value.

Gain of an arm = mean over articles of ln(KL uniform / KL arm) / (2 ln 2), in bits; uniform = the better split by mean KL at that budget.
Damage = mean KL of that uniform cache. At equal damage: the gain is interpolated linearly in log damage between the budgets of one
quantizer and averaged over the part of [0.03, 0.5] nats that BOTH quantizers of a comparison cover (no extrapolation; no overlap, no score).
Prediction fixed in DEVLOG: |gain(weak) - gain(diag)| < 0.15 bit on at least 3 of 4 models, axis `layer`, weak = mean of paper and mid.

    python report16.py DIR        python report16.py --check
"""
import json, sys
from pathlib import Path

import numpy as np

WEAK, STRONG, AXES, LO, HI = ("paper", "mid"), ("rot", "diag", "shape"), ("layer", "head", "kl"), 0.03, 0.5
SPLITS = {2.5: ("3,2",), 3: ("3,3", "4,2"), 4: ("4,4", "5,3"), 5: ("5,5", "6,4"), 6: ("6,6", "8,4")}
bits = lambda u, a: np.log(u / a) / (2 * np.log(2))  # noqa: E731


def curve(k, q, axis, pick):
    """[(damage, gain, budget)] over the budgets of one quantizer, on the articles `pick`."""
    out = []
    for m, splits in SPLITS.items():
        us = [k[f"{q}_{s}"][pick] for s in splits if f"{q}_{s}" in k]
        if us and f"{q}_{axis}{m}" in k:
            u = min(us, key=lambda v: v.mean())
            out.append((u.mean(), bits(u, k[f"{q}_{axis}{m}"][pick]).mean(), m))
    return sorted(out)


def matched(a, b):
    """Mean gain of a minus mean gain of b over the common damage range, and that range."""
    lo, hi = max(LO, a[0][0], b[0][0]), min(HI, a[-1][0], b[-1][0])
    if len(a) < 2 or len(b) < 2 or lo >= hi:
        return None
    x = np.linspace(np.log(lo), np.log(hi), 200)
    at = lambda c: np.interp(x, np.log([p[0] for p in c]), [p[1] for p in c]).mean()  # noqa: E731
    return at(a) - at(b), lo, hi


def compare(k, axis, qs, base, n, draws=2000):
    def one(pick):
        d = [matched(curve(k, q, axis, pick), curve(k, base, axis, pick)) for q in qs if curve(k, q, axis, pick)]
        d = [x for x in d if x]
        return (np.mean([x[0] for x in d]), len(d)) if d else (np.nan, 0)
    rng, (mean, used) = np.random.default_rng(0), one(np.arange(n))
    boot = [one(rng.integers(0, n, n))[0] for _ in range(draws)] if used else [np.nan]
    return mean, *np.nanpercentile(boot, [2.5, 97.5]), used


def report(folder):
    hits = total = 0
    for p in sorted(Path(folder).glob("*/*.json")):
        rows = json.loads(p.read_text()).get("rows", [])
        if len(rows) < 2:
            continue
        n, k = len(rows), {a: np.array([r[a][0] for r in rows]) for a in rows[0]}
        print(f"\n{p.parent.name}: {n} articles. budget: damage x1000 -> gain in bits (layer | head | kl)")
        for q in WEAK + STRONG:
            cs = {a: {m: (d, g) for d, g, m in curve(k, q, a, np.arange(n))} for a in AXES}
            print(f"  {q:6}", "   ".join(f"{m}b {1000*cs['layer'][m][0]:.0f} -> " + " | ".join(f"{cs[a][m][1]:+.2f}" if m in cs[a] else "-" for a in AXES) for m in cs["layer"]))
        for rule in ("first", "recent", "age", "fixed"):
            print(f"  {rule:7}", "   ".join(f"{q} {m}b {bits(k[f'{q}_{m},{m}'], k[f'{q}_{rule}{m}']).mean():+.2f}" for q in WEAK + STRONG for m in (3, 4)))
        for axis in AXES:
            for name, qs in (("weak", WEAK), ("rot", ("rot",)), ("shape", ("shape",))):
                m, lo, hi, used = compare(k, axis, qs, "diag", n)
                print(f"  equal damage, {axis:5} {name:5} minus diag: " + (f"{m:+.2f} [{lo:+.2f},{hi:+.2f}] ({used} of {len(qs)} quantizers overlap)" if used else "no common damage range"))
                if axis == "layer" and name == "weak" and used:
                    total, hits = total + 1, hits + (abs(m) < 0.15)
    print(f"\nprediction |weak - diag| < 0.15: {hits} of {total} models scored")


def check():
    rng, n = np.random.default_rng(1), 12
    def fake(rule):  # uniform KL halves per bit times article noise; gain is a function of damage or of the quantizer
        k = {}
        for q, start in (("paper", 4.0), ("mid", 2.0), ("diag", 0.6)):
            for m, splits in SPLITS.items():
                u = start * 4.0 ** -(m - 2.5) * np.exp(rng.normal(0, 0.1, n))
                for s in splits:
                    k[f"{q}_{s}"] = u
                k[f"{q}_layer{m}"] = u * 2.0 ** (-2 * rule(q, u.mean()))
        return k
    same = compare(fake(lambda q, d: 0.3 + 0.1 * np.log(d)), "layer", WEAK, "diag", n, 200)
    diff = compare(fake(lambda q, d: 0.1 if q == "diag" else 0.6), "layer", WEAK, "diag", n, 200)
    assert abs(same[0]) < 0.05 and same[3] == 2, same
    assert abs(diff[0] - 0.5) < 1e-6 and diff[1] > 0.15, diff
    assert matched([(1, 0, 3), (2, 0, 4)], [(0.03, 0, 3), (0.1, 0, 4)]) is None
    print("self-check passed", [round(float(x), 3) for x in same], [round(float(x), 3) for x in diff])


check() if "--check" in sys.argv else report(sys.argv[1])
