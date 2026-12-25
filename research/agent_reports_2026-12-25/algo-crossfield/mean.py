from gtd import *
def other(c): return ["calibration0", "calibration1", "tune1" if c["doc"] == "tune0" else "tune0"]
def meanof(c, side, skip=1):
    key = ("mean", side)
    if key not in c:
        xs = [load(d, c["l"])["KV".index(side) + 1][:, skip:] for d in other(c)]
        c[key] = torch.cat(xs, 1).mean(1, keepdim=True)
    return c[key]
def cmap(c, side, kind):                       # maps from centred moments
    key = ("cmap", side, kind)
    if key not in c:
        mu = meanof(c, side).double(); cv, wt = (c["sk"], c["sq"]) if side == "K" else (c["sv"], c["ww"])
        cc = cv - mu.transpose(-1, -2) @ mu
        w, u = torch.linalg.eigh(cc); cc = (u * w.clamp(min=0)[..., None, :]) @ u.transpose(-1, -2)
        c[key] = cc, wt, tuple(x.float() for x in X.transform(kind, cc, wt, 1e-2)) if kind else None
    return c[key]
def mlin(kind):
    def f(c, side, b):
        x = c["k"] if side == "K" else c["v"]; mu = meanof(c, side); m, inv = cmap(c, side, kind)[2]
        return quant((x - mu) @ m.transpose(-1, -2), b) @ inv.transpose(-1, -2) + mu
    return f
def mgtd(eps=1e-3):
    def f(c, side, b):
        x = c["k"] if side == "K" else c["v"]; mu = meanof(c, side); cc, wt, _ = cmap(c, side, None)
        E, A, B = design(cc, wt, eps, b)
        return encode(x - mu, E, A, b) @ B.transpose(-1, -2) + mu
    return f
def wien(kind, mean):                              # decoder-only: linear MMSE read-out of the codes of `kind`
    def f(c, side, b):
        x = c["k"] if side == "K" else c["v"]; mu = meanof(c, side) if mean else 0.0
        if mean: cc, _, (m, inv) = cmap(c, side, kind)
        else: cc, (m, inv) = (c["sk"] if side == "K" else c["sv"]), maps(c, side, kind)
        y = m.double() @ cc @ m.double().transpose(-1, -2); d = 128
        D = NOISE[b] * y.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
        G = torch.linalg.solve(y + D * torch.eye(d), y)     # (Y + D)^-1 Y ; symmetric product order handled by transpose
        return quant((x - mu) @ m.transpose(-1, -2), b) @ (G @ inv.double().transpose(-1, -2)).float() + mu
    return f
if __name__ == "__main__":
    run({"diag": lin("diag"), "full": lin("full"), "mean+rot": mlin("rot"), "mean+diag": mlin("diag"), "mean+full": mlin("full"), "diag+wiener": wien("diag", 0), "full+wiener": wien("full", 0),
         "mean+diag+wiener": wien("diag", 1), "mean+full+wiener": wien("full", 1), "gtd": gtd(1e-3), "mean+gtd": mgtd()}, layers=range(1, 28, 4), bits=(2, 3, 4), sides=("K", "V"))
