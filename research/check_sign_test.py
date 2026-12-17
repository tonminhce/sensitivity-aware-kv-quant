#!/usr/bin/env python3
"""Regression test for the exact sign test.

The one-sided p-value is P(X >= wins) for X ~ Binomial(wins + losses, 1/2).
An earlier version of `sign_test` returned 0.0 for any non-unanimous
comparison, so a 5-against-3 result printed as "p = 0.000". Every value
below is checked against the closed form and against a hand-worked case.

Run: python research/check_sign_test.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_needle_payoff import sign_test  # noqa: E402


def _expect(wins: int, losses: int, one: float, two: float) -> list[str]:
    problems: list[str] = []
    got_one, got_two = sign_test(wins, losses)
    if abs(got_one - one) > 1e-12:
        problems.append(f"({wins},{losses}) one-sided {got_one!r} != {one!r}")
    if abs(got_two - two) > 1e-12:
        problems.append(f"({wins},{losses}) two-sided {got_two!r} != {two!r}")
    return problems


def main() -> int:
    problems: list[str] = []

    # Closed form: P(X >= w) for X ~ Binomial(n, 1/2).
    for wins, losses in ((26, 0), (15, 3), (5, 3), (9, 1), (23, 0), (18, 1), (8, 8), (0, 0), (3, 7)):
        n = wins + losses
        want_one = sum(math.comb(n, i) for i in range(wins, n + 1)) / (2.0**n) if n else 1.0
        k = min(wins, losses)
        want_two = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0**n)) if n else 1.0
        problems += _expect(wins, losses, want_one, want_two)

    # Hand-worked values.
    problems += _expect(26, 0, 2.0**-26, 2.0**-25)
    problems += _expect(15, 3, 988 / 262144, 2 * 988 / 262144)
    problems += _expect(5, 3, 93 / 256, 2 * 93 / 256)
    problems += _expect(9, 1, 11 / 1024, 2 * 11 / 1024)
    # An 8-8 tie is NOT a one-sided p of 0.5: the test asks how often a coin
    # is at least as lopsided, which is 39203/65536 = 0.598.
    problems += _expect(8, 8, 39203 / 65536, 1.0)

    # The specific defect: a NON-unanimous comparison must not report zero.
    one, _two = sign_test(5, 3)
    if one == 0.0:
        problems.append("a 5-against-3 comparison reported a one-sided p of 0.0")

    if problems:
        for line in problems:
            print("FAIL: " + line)
        return 1
    print("PASS: the exact sign test matches the closed form on every case.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())