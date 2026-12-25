import torch, numpy as np
torch.set_num_threads(1)
# relative MSE of the cuttable code (one scale 0.9 * max-abs, centroid decoding), embed.txt; 1..8 bits
DB = torch.tensor([3.71e-1, 1.33e-1, 3.63e-2, 9.52e-3, 2.60e-3, 8.08e-4, 3.32e-4, 2.00e-4], dtype=torch.float64)
DIRECT = torch.tensor([3.61e-1, 1.16e-1, 3.51e-2, 1.00e-2, 2.65e-3, 6.63e-4, 1.66e-4, 4.14e-5], dtype=torch.float64)
def equiv(d): return float(np.interp(np.log2(d), np.log2(DIRECT.numpy())[::-1], np.arange(1, 9)[::-1]))
def alloc(w, bits, lo=2, hi=8, cap=None):
    """bits per unit with sum <= bits*n: best marginal gains first (optimal, DB is convex); cap: largest bits still stored"""
    n = w.numel(); left = int(bits * n + 1e-9) - lo * n; b = torch.full((n,), lo)
    g = w[:, None].clamp(min=1e-300) * (DB[lo - 1:hi - 1] - DB[lo:hi])
    if cap is not None: g = torch.where(torch.arange(lo + 1, hi + 1)[None] <= cap[:, None], g, torch.zeros(()).double())
    if left > 0:
        v, i = g.flatten().topk(min(left, g.numel())); i = i[v > 0]
        b.index_add_(0, i // (hi - lo), torch.ones(len(i), dtype=torch.long))
    return b
