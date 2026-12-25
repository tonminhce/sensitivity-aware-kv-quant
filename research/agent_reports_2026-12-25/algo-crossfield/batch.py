"""Second screen. Token 0 is stored exactly for EVERY method (it draws about half of the attention and is an outlier).
Its cost, (16 - b) / T bits per value, is the same for all methods."""
from gtd import *
from mean import mlin, mgtd, meanof, wien

def exact0(f):
    def g(c, side, b):
        y = f(c, side, b).clone(); y[:, 0] = (c["k"] if side == "K" else c["v"])[:, 0]
        return y
    return g

def ls(kind, mode):                                  # decode scale: least squares, or RaBitQ-style unbiased
    def f(c, side, b):
        m, inv = maps(c, side, kind); x = (c["k"] if side == "K" else c["v"]) @ m.transpose(-1, -2)
        y = quant(x, b); xy = (x * y).sum(-1, keepdim=True)
        y = y * (xy / (y * y).sum(-1, keepdim=True) if mode == "ls" else (x * x).sum(-1, keepdim=True) / xy)
        return y @ inv.transpose(-1, -2)
    return f

def fine(x, b):                                       # 40 scales instead of 7, i.e. a log-coded 8-bit scale
    n = 2 ** (b - 1); top = x.abs().amax(-1, keepdim=True).clamp(min=1e-20); best = err = None
    e0 = torch.ceil(torch.log2(top) * 16)
    for i in range(0, 28):
        s = 2 ** ((e0 - i) / 16) / n
        y = (torch.clamp(torch.floor(x / s), -n, n - 1) + 0.5) * s; e = (y - x).pow(2).sum(-1, keepdim=True)
        best, err = (y, e) if best is None else (torch.where(e < err, y, best), torch.minimum(e, err))
    return best

def feedback(beta, along):                            # sigma-delta: push the last token's error into the next one
    def f(c, side, b):
        m, inv = maps(c, side, "diag"); x = (c["k"] if side == "K" else c["v"]) @ m.transpose(-1, -2)
        y = torch.zeros_like(x); e = torch.zeros_like(x[:, :1])
        for t in range(x.shape[1]):
            u = x[:, t:t + 1] - beta * e if along == "noise" else x[:, t:t + 1] - (beta * y[:, t - 1:t] if t else 0)
            qv = quant(u, b)
            if along == "noise": e = qv - u; y[:, t:t + 1] = qv
            else: y[:, t:t + 1] = qv + (beta * y[:, t - 1:t] if t else 0)
        return y @ inv.transpose(-1, -2)
    return f

def persign(c, side, b):                              # another random rotation for every token
    m, inv = maps(c, side, "diag"); x = c["k"] if side == "K" else c["v"]; T = x.shape[1]
    g = torch.Generator().manual_seed(1); sg = (torch.randint(0, 2, (T, 128), generator=g) * 2 - 1).float()
    H = X.hadamard(128).float(); y = (x @ m.transpose(-1, -2) * sg) @ H.T
    return (quant(y, b) @ H * sg) @ inv.transpose(-1, -2)

def pca(keep):                                        # half of the eigen channels at twice the bits
    def f(c, side, b):
        cv, wt = (c["sk"], c["sq"]) if side == "K" else (c["sv"], c["ww"]); x = c["k"] if side == "K" else c["v"]
        wt = X.shrink(wt, 1e-3); r, ri = X.spd_power(wt, .5), X.spd_power(wt, -.5); u = torch.linalg.eigh(r @ cv @ r)[1][..., -keep:]
        H = X.hadamard(keep); E = (H @ u.transpose(-1, -2) @ r).float(); B = (ri @ u @ H.T).float()
        return quant(x @ E.transpose(-1, -2), b * 128 // keep) @ B.transpose(-1, -2)
    return f

STEP = [0, 1.596, .9957, .586, .3352, .1881, .1041, .0569, .0308]; DIST = [1, .3634, .1188, .03744, .01154, .00349, .00104, .000304, .0000877]
def eigalloc(c, side, b, eps=1e-3):                   # KVTC-like reference: eigen channels, integer bits per channel, no entropy coding
    cv, wt = (c["sk"], c["sq"]) if side == "K" else (c["sv"], c["ww"]); x = c["k"] if side == "K" else c["v"]
    wt = X.shrink(wt, eps); r, ri = X.spd_power(wt, .5), X.spd_power(wt, -.5); lam, u = torch.linalg.eigh(r @ cv @ r); lam = lam.clamp(min=1e-12)
    out_ = []
    for h in range(8):
        bits = np.zeros(128, int); L = lam[h].numpy()
        for _ in range(b * 128):
            gain = [L[i] * (DIST[bits[i]] - DIST[bits[i] + 1]) if bits[i] < 8 else -1 for i in range(128)]; bits[int(np.argmax(gain))] += 1
        z = (x[h].double() @ (u[h].T @ r[h]).T) / lam[h].sqrt(); st = torch.tensor([STEP[i] for i in bits]); n = torch.tensor([2.0 ** (i - 1) for i in bits]); on = torch.tensor(bits > 0)
        base = (z ** 2).mean(-1, keepdim=True).sqrt(); best = err = None
        for g in (.7, .85, 1, 1.2, 1.45, 1.75, 2.1):
            s = base * g * st.clamp(min=1e-9); y = torch.where(on, (torch.clamp(torch.floor(z / s), -n, n - 1) + .5) * s, 0.0)
            e = ((y - z) ** 2 * lam[h]).sum(-1, keepdim=True); best, err = (y, e) if best is None else (torch.where(e < err, y, best), torch.minimum(e, err))
        out_.append((best * lam[h].sqrt()) @ (ri[h] @ u[h]).T)
    return torch.stack(out_).float()

def rot(x, off, theta=1e6):                           # rotary embedding by `off` positions
    a = off * theta ** (-torch.arange(0, 64).double() / 64); co, si = a.cos().float(), a.sin().float()
    x1, x2 = x[..., :64], x[..., 64:]; return torch.cat([x1 * co - x2 * si, x2 * co + x1 * si], -1)

def shifted(f, off):                                  # same text at positions off .. off+T, maps fitted on 0 .. 512
    def g(c, side, b):
        if side == "V": return f(c, side, b)
        c2 = dict(c); c2["k"] = rot(c["k"], off); return rot(f(c2, side, b), -off)
    return g

if __name__ == "__main__":
    M = {"diag": lin("diag"), "rot": lin("rot"), "full": lin("full"), "gtd": gtd(1e-3), "eigen+bit alloc": eigalloc, "mean+diag": mlin("diag"), "mean+gtd": mgtd(), "full+wiener": wien("full", 0)}
    if sys.argv[1] == "b":
        M = {"diag": lin("diag"), "28 log scales (8 bit)": lin("diag", fine), "LS decode scale": ls("diag", "ls"), "RaBitQ decode scale": ls("diag", "rq"), "noise feedback b=.1": feedback(.1, "noise"),
             "token DPCM b=.5": feedback(.5, "pred"), "rotation per token": persign, "64 eigen dims, 2x bits": pca(64),
             "diag @pos 4096": shifted(lin("diag"), 4096), "gtd @pos 4096": shifted(gtd(1e-3), 4096), "gtd @pos 32768": shifted(gtd(1e-3), 32768)}
    M = {n: exact0(f) for n, f in M.items()}
    run(M, layers=range(28) if sys.argv[1] == "a" else range(0, 28, 3), bits=(2, 3, 4) if sys.argv[1] == "a" else (2, 4), sides=("K", "V"))
