"""allocate() copied unchanged from benchmarks/exploratory/code/explore_allocation.py"""
import numpy as np


def allocate(cost, bits, mean_bits):
    """Exact dynamic program: one bit width per row of cost [cells, bits] with the given mean, smallest sum."""
    n = len(cost)
    budget = round(mean_bits * n)
    best, back = np.full(budget + 1, np.inf), []
    best[0] = 0.0
    for row in cost:
        options = np.full((len(bits), budget + 1), np.inf)
        for a, b in enumerate(bits):
            options[a, b:] = best[: budget + 1 - b] + row[a]
        back.append(options.argmin(0))
        best = options.min(0)
    used, picks = budget, []
    assert np.isfinite(best[used])
    for choice in reversed(back):
        a = choice[used]
        picks.append(bits[a])
        used -= bits[a]
    return picks[::-1]
