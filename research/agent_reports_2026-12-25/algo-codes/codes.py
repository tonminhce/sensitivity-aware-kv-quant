"""Quantization codes for 128-dim conditioned vectors at an exact byte budget. Everything on CPU, float32.

Byte budget per vector: 36 (nominal 2 bits) or 52 (nominal 3 bits), i.e. what `mid` uses with a 4-byte scale.
Codes with a 1-byte logarithmic scale have 3 spare bytes: the last 24 dimensions get one bit more.
"""
import math
import torch

torch.set_num_threads(1)
D, X = 128, 24  # dimensions, dimensions with one extra bit
GEN = torch.Generator().manual_seed(1)


def log8(s):  # 1-byte scale, steps of 2^(1/16) (4.4 %), 16 octaves
    return torch.exp2(torch.round(torch.log2(s.clamp(min=1e-30)) * 16) / 16)


def rms(x):
    r = x.pow(2).mean(-1, keepdim=True).sqrt()
    return torch.where(r == 0, torch.ones_like(r), r)


# ---------------------------------------------------------------- scalar codes of the harness
CLIPS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4)


def mid(x, b, clips=CLIPS, half=0.5):
    n = 2 ** (b - 1)
    top = x.abs().amax(-1, keepdim=True)
    top = torch.where(top == 0, torch.ones_like(top), top)
    best = err = None
    for c in clips:
        s = top * c / n
        y = (torch.clamp(torch.floor(x / s), -n, n - 1) + half) * s
        e = (y - x).pow(2).sum(-1, keepdim=True)
        best, err = (y, e) if best is None else (torch.where(e < err, y, best), torch.minimum(e, err))
    return best


def maxcode(x, b, clips=(1.0,)):
    n = 2 ** (b - 1) - 1
    top = rms(x) * 0 + x.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    best = err = None
    for c in clips:
        s = top * c / n
        y = torch.clamp(torch.round(x / s), -n, n) * s
        e = (y - x).pow(2).sum(-1, keepdim=True)
        best, err = (y, e) if best is None else (torch.where(e < err, y, best), torch.minimum(e, err))
    return best


# ---------------------------------------------------------------- trellis code; m = 0 is a plain table of levels (Lloyd-Max)
def viterbi(x, bits, tables, m):
    """Best path through a shift-register trellis with 2^m states. x [N, d]; bits [d]; tables[b] has 2^(m+b) levels.
    The window at step j is (last m stored bits, b_j new bits): level = tables[b_j][window]. Start state 0."""
    n = x.shape[0]
    cost = torch.full((n, 1 << m), 1e30)
    cost[:, 0] = 0
    back = []
    for j, b in enumerate(bits):
        w = cost.repeat_interleave(1 << b, 1) + (x[:, j : j + 1] - tables[b]).square()
        cost, h = w.view(n, 1 << b, 1 << m).min(1)  # window = h * 2^m + new state
        back.append(h)
    s = cost.argmin(1, keepdim=True)
    out = torch.empty(n, len(bits), dtype=torch.long)
    for j in range(len(bits) - 1, -1, -1):
        w = (back[j].gather(1, s) << m) + s
        out[:, j : j + 1] = w
        s = w >> bits[j]
    return out


def levels(win, bits, tables):
    return torch.stack([tables[b][win[:, j]] for j, b in enumerate(bits)], 1)


def train_tables(m, bs, iters=30, n=3000, tries=4, d=D, seed=0):
    """Generalized Lloyd on Gaussian vectors scaled to rms 1. Start: spread subsets (Ungerboeck style) or random order."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for b in bs:
        x = torch.randn(n, d, generator=g)
        x = x / rms(x)
        size, best = 1 << (m + b), (9e9, None)
        q = torch.special.ndtri((torch.arange(size) + 0.5) / size) * (1.0 if size > 64 else 0.98)
        for t in range(tries if m else 1):
            if m == 0:
                tab = q.clone()
            else:
                w = torch.arange(size)
                c, h = w & ((1 << b) - 1), w >> m  # bits that enter, bits that leave
                if t % 2 == 0:  # coarse cell from both, so that branches out of and into a state are far apart
                    coarse = (c + h * (1 if t % 4 == 0 else 2 ** (b - 1))) % (1 << b) if m >= b else c
                    sub = torch.zeros(size, dtype=torch.long)
                    rank = torch.randperm(size, generator=g)
                    for k in range(1 << b):
                        at = (coarse == k).nonzero()[:, 0]
                        at = at[rank[at].argsort()]
                        sub[at] = torch.arange(len(at))
                    order = coarse * (size >> b) + sub if m >= b else None
                    if order is None:
                        order = torch.randperm(size, generator=g)
                else:
                    order = torch.randperm(size, generator=g)
                tab = q[order]
            for i in range(iters):
                sub_x = x[: n // 3] if i < iters - 5 else x
                win = viterbi(sub_x, [b] * d, {b: tab}, m)
                cnt = torch.zeros(size).index_add_(0, win.flatten(), torch.ones(win.numel()))
                tot = torch.zeros(size).index_add_(0, win.flatten(), sub_x.flatten())
                tab = torch.where(cnt > 0, tot / cnt.clamp(min=1), tab)
            e = float((tab[win] - x).square().mean())
            if e < best[0]:
                best = (e, tab)
        out[b] = best[1]
        print(f"  m={m} b={b}: train mse {best[0]:.4f} ({10 * math.log10(best[0]) + 6.0206 * b:.2f} dB above the bound at {b} bits)", flush=True)
    return out


def tcq(x, b, tables, m, scales=(1.0,), fix="ls", store=log8, extra=None):
    """1-byte scale; of the 3 bytes that this saves, m bits hold the start state and 24 - m dimensions get one bit more."""
    extra = X - m if extra is None else extra
    bits = [b] * (x.shape[-1] - extra) + [b + 1] * extra
    best = err = None
    for c in scales:
        s = store(rms(x) * c)
        lev = levels(viterbi1(x / s, bits, tables, m) if m else torch.stack([torch.bucketize(x[:, j].contiguous() / s[:, 0], (tables[b][1:] + tables[b][:-1]) / 2) for j, b in enumerate(bits)], 1), bits, tables)
        y = rescale(x, lev, s, fix, store)
        e = (y - x).square().sum(-1, keepdim=True)
        best, err = (y, e) if best is None else (torch.where(e < err, y, best), torch.minimum(e, err))
    return best


def rescale(x, lev, s, fix="ls", store=log8):
    num = (lev * x).sum(-1, keepdim=True)
    top = lev * 0 + (num if fix == "ls" else x.square().sum(-1, keepdim=True))
    low = lev.square().sum(-1, keepdim=True) if fix == "ls" else num
    return lev * store(torch.where(num > 0, top[:, :1] / torch.where(num > 0, low, torch.ones_like(low)), s))


def mid8(x, b, extra=X):
    """`mid` with uniform levels, but with the byte layout of `tcq`: isolates the gain of the 1-byte scale."""
    w = torch.ones(x.shape[-1])
    w[-extra:] = 0.5  # half the step for the dimensions with one bit more
    lim = torch.full_like(w, 2 ** (b - 1))
    lim[-extra:] = 2**b
    best = err = None
    r = rms(x)
    for c in {2: (0.8, 0.9, 1.0, 1.1, 1.25), 3: (0.45, 0.52, 0.59, 0.67, 0.76), 4: (0.25, 0.3, 0.335, 0.38, 0.45)}[b]:
        s = log8(r * c)
        y = (torch.clamp(torch.floor(x / (s * w)), -lim, lim - 1) + 0.5) * s * w
        e = (y - x).square().sum(-1, keepdim=True)
        best, err = (y, e) if best is None else (torch.where(e < err, y, best), torch.minimum(e, err))
    return best


def feedback(x, b, tables, W, lam, extra=X):
    """Lloyd-Max levels, codes chosen one after the other so that e^T (W + lam tr(W)/d I) e stays small (nearest plane, as GPTQ and SQuat)."""
    d = x.shape[-1]
    W = W.double() + lam * W.diagonal().mean() * torch.eye(d, dtype=torch.float64)
    R = torch.linalg.cholesky(W, upper=True)
    R = (R / R.diagonal()[:, None]).float()
    s, err, lev = log8(rms(x)), torch.zeros_like(x), torch.zeros_like(x)
    for j in range(d - 1, -1, -1):
        t = tables[b + 1 if j >= d - extra else b]
        target = x[:, j] + err[:, j + 1 :] @ R[j, j + 1 :]
        lev[:, j] = t[torch.bucketize(target / s[:, 0], (t[1:] + t[:-1]) / 2)]
        err[:, j] = x[:, j] - lev[:, j] * s[:, 0]
    return lev * s


def dbgap(x, y, bytes_):
    """dB above the Gaussian distortion-rate bound at the full byte count, each vector relative to its own energy."""
    d = ((y - x).square().sum(-1) / x.square().sum(-1)).mean()
    return 10 * math.log10(float(d)) + 6.0206 * 8 * bytes_ / x.shape[-1], float(d)


# ---------------------------------------------------------------- classical trellis: one coded bit per symbol goes to the state
POLY = {2: (0o5, 0o2), 3: (0o13, 0o4), 4: (0o23, 0o4), 5: (0o45, 0o10), 6: (0o103, 0o24)}  # Ungerboeck, one-dimensional


def viterbi1(x, bits, tables, m, free=True):
    """As `viterbi`; window = (last m coded bits, current symbol), the coded bit is the lowest bit of the symbol."""
    n, S = x.shape[0], 1 << m
    cost = torch.full((n, S), 1e30)
    cost[:, : S if free else 1] = 0
    back = []
    for j, b in enumerate(bits):
        e = (x[:, j : j + 1] - tables[b]).square().view(n, S, 1 << (b - 1), 2)
        e, sym = e.min(2)  # parallel branches: the best uncoded bits for every (state, coded bit)
        w = (cost[:, :, None] + e).view(n, 2, S)  # (oldest bit of the state, new state)
        cost, h = w.min(1)
        back.append((h, sym.view(n, 2, S)))
    s = cost.argmin(1, keepdim=True)
    out = torch.empty(n, len(bits), dtype=torch.long)
    for j in range(len(bits) - 1, -1, -1):
        h, sym = back[j]
        full = (h.gather(1, s) << m) + s  # m + 1 coded bits, newest lowest
        u = sym.view(n, -1).gather(1, full)
        out[:, j : j + 1] = ((full >> 1) << bits[j]) + 2 * u + (full & 1)
        s = full >> 1
    return out


def start1(m, b, wide=1.02):
    w = torch.arange(1 << (m + b))
    reg = (w >> b << 1) + (w & 1)
    par = lambda p: sum((reg >> i & 1) * (p >> i & 1) for i in range(m + 1)) % 2  # noqa: E731
    h0, h1 = POLY[m]
    lev = 4 * ((w & ((1 << b) - 1)) >> 1) + 2 * par(h0) + par(h1)
    n = 1 << (b + 1)
    return torch.special.ndtri((lev + 0.5) / n) * wide


def lloyd1(m, b, iters=30, n=2000, d=D, seed=0, wide=1.02):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    x = x / rms(x)
    tab = start1(m, b, wide)
    for i in range(iters):
        win = viterbi1(x, [b] * d, {b: tab}, m)
        cnt = torch.zeros(len(tab)).index_add_(0, win.flatten(), torch.ones(win.numel()))
        tot = torch.zeros(len(tab)).index_add_(0, win.flatten(), x.flatten())
        tab = torch.where(cnt > 0, tot / cnt.clamp(min=1), tab)
    y = torch.randn(n, d, generator=g)
    y = y / rms(y)
    e = float((levels(viterbi1(y, [b] * d, {b: tab}, m), [b] * d, {b: tab}) - y).square().mean())
    print(f"  one coded bit, m={m} b={b}: test mse {e:.4f} ({10 * math.log10(e) + 6.0206 * b:.2f} dB above the bound at {b} bits)", flush=True)
    return tab


# ---------------------------------------------------------------- tied trellis: 2^(b+1) levels shared by all states
POLY.update({7: (0o235, 0o126), 8: (0o515, 0o362)})


def lev_index(m, b):
    """Window (m old coded bits, b-bit symbol) -> index into the 2^(b+1) sorted levels."""
    w = torch.arange(1 << (m + b))
    reg = (w >> b << 1) + (w & 1)
    par = lambda p: sum((reg >> i & 1) * (p >> i & 1) for i in range(m + 1)) % 2  # noqa: E731
    h0, h1 = POLY[m]
    return 4 * ((w & ((1 << b) - 1)) >> 1) + 2 * par(h0) + par(h1)


def lloyd_tied(m, b, iters=12, n=1200, seed=0, wide=1.02):
    g = torch.Generator().manual_seed(seed)
    x, y = (lambda t: t / rms(t))(torch.randn(n, D, generator=g)), (lambda t: t / rms(t))(torch.randn(n, D, generator=g))
    idx, N = lev_index(m, b), 1 << (b + 1)
    lv = torch.special.ndtri((torch.arange(N) + 0.5) / N) * wide
    for i in range(iters):
        win = idx[viterbi1(x, [b] * D, {b: lv[idx]}, m)].flatten()
        cnt = torch.zeros(N).index_add_(0, win, torch.ones(win.numel()))
        tot = torch.zeros(N).index_add_(0, win, x.flatten())
        lv = torch.where(cnt > 0, tot / cnt.clamp(min=1), lv)
        lv = (lv - lv.flip(0)) / 2
    e = float((levels(viterbi1(y, [b] * D, {b: lv[idx]}, m), [b] * D, {b: lv[idx]}) - y).square().mean())
    print(f"  tied, states={1 << m} b={b}: test mse {e:.4f} ({10 * math.log10(e) + 6.0206 * b:.2f} dB above the bound at {b} bits)", flush=True)
    return lv
