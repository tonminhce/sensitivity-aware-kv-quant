from bench import *
INF = math.inf
def quant_s(x, bits):
    """B.quant for mid+clip, also returning the step."""
    n = 2 ** (bits - 1); top = x.abs().amax(-1, keepdim=True); top = torch.where(top == 0, torch.ones_like(top), top)
    best = err = step = None
    for c in B.CLIPS:
        s = top * c / n; y = (torch.clamp(torch.floor(x / s), -n, n - 1) + 0.5) * s; e = (y - x).pow(2).sum(-1, keepdim=True)
        if best is None: best, err, step = y, e, s
        else: step = torch.where(e < err, s, step); best = torch.where(e < err, y, best); err = torch.minimum(e, err)
    return best, step
def shape(x, y, s, W, bits, iters):
    """Coordinate descent on e' W e, moving one code by one step at a time (same codes, same scale, no extra bytes)."""
    lim = (2 ** (bits - 1) - 0.25) * s; g = (y - x) @ W; diag = W.diagonal(dim1=-2, dim2=-1)[:, None]
    y = y.clone(); flips = 0
    for _ in range(iters):
        d = -torch.sign(g) * s
        dj = 2 * d * g + s * s * diag
        dj = torch.where((y + d).abs() > lim, torch.full_like(dj, INF), dj)
        best, c = dj.min(-1, keepdim=True)
        step = torch.where(best < 0, d.gather(-1, c), torch.zeros_like(best))
        flips += int((best < 0).sum())
        if not (best < 0).any(): break
        y.scatter_add_(-1, c, step)
        g += step * torch.stack([W[h][c[h, :, 0]] for h in range(len(W))])
    return y, flips
def refit(x, y, W=None):
    """Least-squares scale in the metric W: free, the scale is stored anyway."""
    wy = y if W is None else y @ W
    return y * (x * wy).sum(-1, keepdim=True) / (y * wy).sum(-1, keepdim=True)
