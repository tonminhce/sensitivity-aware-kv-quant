"regime s1n1 offline: is a head budget from reads without the own read better than one with it?"
import sys, heads_arm as ha, offline_real_lib as R, torch
from lib2 import *
M = np.load(DATA / "moments.npz"); L = (0, 9, 14, 18, 23, 27); drop = torch.Tensor.zero_; res = {}
for fold in (0, 1):
    for i in L:
        for own in ("without", "with"):
            torch.Tensor.zero_ = drop if own == "without" else (lambda self: self)
            R.NAMES = FOLDS[fold]; fake = R.Layer(i); model = NS(model=fake)
            stats = pa.statistics(model, [[0], [1], [2]], "cpu"); torch.Tensor.zero_ = drop
            pa.fit_maps(model, None, stats, 512, "cpu"); text = torch.tensor([[3]]); ref = fake(text)[256:]
            ha.state["v"][i] = torch.from_numpy(M[f"L{i:02d}_v"]).double(); ha.plan.clear()
            for bits in (2, 3):
                for name in ("tcqw", "veig", "vheads"):
                    pa.P.arm = (name, "s1n1", bits); e = float((fake(text)[256:] - ref).pow(2).sum() / ref.pow(2).sum()); pa.P.arm = None
                    res.setdefault((fold, bits, name + " " + own), []).append(e)
for (f, b, n), e in res.items():
    if n == "tcqw with": continue
    print(f, b, f"{n:16}", " ".join(f"{1e3 * x:6.1f}" for x in e), " ratio %.2f" % np.exp(np.mean(np.log(np.array(e) / np.array(res[f, b, "tcqw without"])))))
