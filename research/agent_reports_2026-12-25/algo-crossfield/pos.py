from final import *
M = {"diag": dg(), "rot": lin("rot"), "diag+rq": dg(rq=True), "dpcm .7+rq": dg(rq=True, beta=.7)}
for o in (1024, 4096, 16384): M[f"diag @{o}"] = shifted(dg(), o); M[f"gtd+rq @{o}"] = shifted(gt(True), o)
M["rot @4096"] = shifted(lin("rot"), 4096); M["dpcm .7+rq @4096"] = shifted(dg(rq=True, beta=.7), 4096)
run({n: exact0(f) for n, f in M.items()}, layers=range(1, 28, 3), bits=(3,), sides=("K",))
