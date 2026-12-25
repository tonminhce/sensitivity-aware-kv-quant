"""CPU self-check of survivor1_channel_prediction.patch (v9_gtd.py = explore_v8.py + patch)."""
import math, sys, time
import torch
torch.set_num_threads(1)
import v9_gtd as N
import gtd as G
g = torch.Generator().manual_seed(0); d, h = 32, 2
# 1. synthetic Gaussian Keys and Queries with spread spectra: measured gain over `diag` and `full`
def spd(k): 
    a = torch.randn(h, d, d, generator=g, dtype=torch.float64); u = torch.linalg.qr(a)[0]
    return (u * torch.logspace(0, -k, d, dtype=torch.float64)) @ u.mT
sk, sq = spd(3), spd(2)
x = (torch.randn(h, 2000, d, generator=g, dtype=torch.float64) @ torch.linalg.cholesky(sk).mT).float()[None]
def loss(y): e = (y - x).double()[0]; return float(((e @ sq) * e).sum(-1).mean())
N.S.code, N.S.clip = "mid", True
for b in (2, 3, 4):
    r = {k: loss(N.coded(x, b, tuple(t.float() for t in N.transform(k, sk, sq, 1e-2)), 0)) for k in ("diag", "full", "gtd")}
    print(b, "bits, weighted error relative to diag:", {k: round(v / r["diag"], 3) for k, v in r.items()})
    assert r["gtd"] < r["full"] < r["diag"]
# 2. the constant residual variance and the code range
r_, p_ = N.gmd(torch.linalg.cholesky(sk[0]).numpy()); import numpy as np
assert np.allclose(np.diag(r_), np.diag(r_)[0]) and np.allclose(p_.T @ p_, np.eye(d))
e, a, back = (t.float()[:, 2] for t in N.transform("gtd", sk, sq, 1e-2))
c = N.predictive_codes(x @ e.mT, a, 4); z = c / c.abs().amin(-1, keepdim=True)
assert len(torch.unique((c[0, 0, 0] / c[0, 0, 0].abs().min()).round())) <= 16
# 3. per-head bits and one real Key tensor agree with the reference implementation
pair = tuple(t.float() for t in N.transform("gtd", sk, sq, 1e-2))
y = N.coded(x, [3, 4], pair, 0)
assert torch.equal(y[:, :1], N.coded(x[:, :1], 3, tuple(t[:1] for t in pair), 0))
c_ = dict(k=G.load("tune0", 13)[1]); c_["sq"], c_["sk"], c_["sv"] = G.cov(13)
t0 = time.time(); pr = tuple(t.float() for t in N.transform("gtd", c_["sk"], c_["sq"], 1e-2)); t1 = time.time()
new = N.coded(c_["k"][None], 4, pr, 0)[0]; print(f"design {t1 - t0:.2f}s, encode {time.time() - t1:.2f}s for 8 heads x 512 tokens")
old = G.gtd(1e-3)(c_, "K", 4); rel = float((new - old).norm() / (old - c_["k"]).norm()); print("difference to the reference / quantization error:", rel)
assert rel < 0.02
print("self-check passed")
