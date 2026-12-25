"""c: combinations and position shift. s: survivors, all 28 layers. Token 0 exact for every method unless the name says so."""
from batch import *

def unbias(y, yq):                                    # RaBitQ: <yq, y> = <y, y>
    xy = (y * yq).sum(-1, keepdim=True); return (y * y).sum(-1, keepdim=True) / torch.where(xy.abs() < 1e-12, torch.ones_like(xy), xy)

def dmap(c, side, tied):
    key = ("dmap", side, tied)
    if key not in c:
        cv, wt = (c["sk"], c["sq"]) if side == "K" else (c["sv"], c["ww"])
        a, b = cv.diagonal(dim1=1, dim2=2), wt.diagonal(dim1=1, dim2=2)
        if tied: a, b = ((t[:, :64] + t[:, 64:]).repeat(1, 2) for t in (a, b))
        c[key] = tuple(x.float() for x in X.transform("diag", torch.diag_embed(a), torch.diag_embed(b), 1e-2))
    return c[key]

def dg(tied=False, rq=False, beta=0.0):
    def f(c, side, b):
        m, inv = dmap(c, side, tied); x = (c["k"] if side == "K" else c["v"]) @ m.mT
        if not beta: y = quant(x, b); y = y * unbias(x, y) if rq else y
        else:
            y = torch.zeros_like(x); y[:, 0] = x[:, 0]
            for t in range(1, x.shape[1]):
                p = beta * y[:, t - 1:t]; u = x[:, t:t + 1] - p; z = quant(u, b)
                if rq:                                # scale of the residual such that <yhat, x> = <x, x>
                    xz = (x[:, t:t + 1] * z).sum(-1, keepdim=True); g = ((x[:, t:t + 1] * u).sum(-1, keepdim=True) / torch.where(xz.abs() < 1e-9, torch.ones_like(xz), xz)).clamp(.8, 1.25); z = z * g
                y[:, t:t + 1] = z + p
        return y @ inv.mT
    return f

def gt(rq=False, off=0, base=0):
    def f(c, side, b):
        key = ("gt", side, b)
        if key not in c: c[key] = design(*((c["sk"], c["sq"]) if side == "K" else (c["sv"], c["ww"])), 1e-3, b)
        E, A, B = c[key]; x = c["k"] if side == "K" else c["v"]
        if base:
            st = torch.arange(x.shape[1]) // base * base; x = rotv(x, -st)
        r = encode(x, E, A, b); y = r @ B.mT
        if rq: y = y * unbias(x @ E.mT, y @ E.mT)
        return rotv(y, st) if base else y
    return f

def rotv(x, off, theta=1e6):
    a = off[:, None].double() * theta ** (-torch.arange(0, 64).double() / 64); co, si = a.cos().float(), a.sin().float()
    x1, x2 = x[..., :64], x[..., 64:]; return torch.cat([x1 * co - x2 * si, x2 * co + x1 * si], -1)

if __name__ == "__main__":
    b = int(sys.argv[2]); L = range(0, 28, 3)
    if sys.argv[1] == "c":
        M = {"diag": dg(), "diag+rq": dg(rq=True), "tied diag": dg(True), "tied diag+rq": dg(True, True), "diag @4096": shifted(dg(), 4096), "diag+rq @4096": shifted(dg(rq=True), 4096),
             "tied diag @4096": shifted(dg(True), 4096), "tied diag+rq @4096": shifted(dg(True, True), 4096), "dpcm .7": dg(beta=.7), "dpcm .7+rq": dg(rq=True, beta=.7), "dpcm .9": dg(beta=.9),
             "eigen+bit alloc": eigalloc, "full": lin("full"), "gtd": gt(), "gtd+rq": gt(True), "gtd rebase128": gt(base=128)}
        run({n: exact0(f) for n, f in M.items()}, layers=L, bits=(b,), sides=("K",))
        run({"diag, token 0 coded": dg(), "diag+rq, token 0 coded": dg(rq=True), "gtd, token 0 coded": gt(), "gtd+rq, token 0 coded": gt(True)}, layers=L, bits=(b,), sides=("K",))
    else:
        g, d = gt(), dg(); gr, dr = gt(True), dg(rq=True)
        pick = lambda k, v: (lambda c, side, b: (k if side == "K" else v)(c, side, b))
        M = {"diag": d, "Keys rq": pick(dr, d), "Keys and Values rq": dr, "Keys gtd": pick(g, d), "Keys gtd+rq": pick(gr, d), "both gtd": g}
        run({n: exact0(f) for n, f in M.items()}, layers=range(28), bits=(b,), sides=("K", "KV"))
