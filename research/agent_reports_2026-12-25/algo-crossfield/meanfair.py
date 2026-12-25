"""Is the gain of #1 only the mean Key? Token 0 exact for all; the mean and centred moments come from other articles."""
from final import *
def mdg(rq=False, beta=0.0):
    def f(c, side, b):
        x = c["k"] if side == "K" else c["v"]; mu = meanof(c, side); m, inv = __import__("mean").cmap(c, side, "diag")[2]
        y = (x - mu) @ m.mT; q = quant(y, b); q = q * unbias(y, q) if rq else q
        return q @ inv.mT + mu
    return f
b = int(sys.argv[1])
M = {"diag": dg(), "mean+diag": mdg(), "mean+diag+rq": mdg(True), "mean+full": mlin("full"), "gtd": gt(), "gtd+rq": gt(True), "mean+gtd": mgtd()}
run({n: exact0(f) for n, f in M.items()}, layers=range(0, 28, 3), bits=(b,), sides=("K",))
