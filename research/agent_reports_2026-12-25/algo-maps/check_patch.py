"""CPU self-check of the patched harness on real tensors of one layer: python check_patch.py [layer]"""
import sys, types; sys.dont_write_bytecode = True
import torch, numpy as np, explore_kv_transforms as ex
from common import ten, Layer
torch.set_num_threads(1); torch.set_grad_enabled(False)
l = int(sys.argv[1]) if len(sys.argv) > 1 else 14; S = ex.S
class P:  # stands for the packed output matrix
    def rows(self, at): return ten(f"L{l:02d}_wo.npy")[at]
att = types.SimpleNamespace(layer_idx=0, o_proj=types.SimpleNamespace(packed=P()))
model = types.SimpleNamespace(model=types.SimpleNamespace(layers=[types.SimpleNamespace(self_attn=att)]))
S.freq = 1e6 ** (-torch.arange(64) / 64); S.code, S.clip = "mid", True
mask = lambda T: torch.triu(torch.full((T, T), float("-inf")), 1)[None, None]
docs = {d: Layer(d, l) for d in ("calibration0", "calibration1", "tune0", "tune1")}
def run(L): return ex.attention(att, L.q[None], L.k[None], L.v[None], mask(L.T), 128**-0.5)[0][0]
def fitted(kinds, test):
    S.stats, S.weighted, S.bits = {}, True, None
    for d, L in docs.items():
        if d != test: run(L)
    st, S.stats = S.stats, None
    ex.fit(model, None, st, kinds, 1e-2, "cpu")
    for p in (S.mk[0], S.mv[0]):
        for t in (x for q in (p.values() if isinstance(p, dict) else [p]) for x in q): assert t.dtype == torch.float32 and t.isfinite().all()
    return st
err = lambda L, kb, vb: (setattr(S, "bits", [(kb, vb)]), run(L))[1]
E = {}
for test in ("tune0", "tune1"):
    L = docs[test]; W = L.w.T
    for kind in ("diag", "full", "wdiag", "wdiagr", "wgroup", "wgroupr"):
        fitted((kind, kind), test); ref = err(L, 16, 16) .reshape(L.T, -1) @ W
        assert torch.allclose(ref, L.out, atol=1e-3 * float(L.out.abs().max()))
        e = lambda kb, vb: float((err(L, kb, vb).reshape(L.T, -1) @ W - ref)[16:].pow(2).sum() / L.nrm.sum())
        for b in (2, 3, 4): E.setdefault((kind, b), []).append((e(b, 16), e(16, b), e(b, b)))
        assert torch.equal(err(L, 3, 3), err(L, [3] * 8, [3] * 8)), "bits per head"
        if kind == "wgroup": 
            assert all(float(t[3].mean()) == b for b, t in S.mk[0].items()), "mean width"
            m, inv = S.mk[0][3][:2]; assert (m @ inv - torch.eye(128)).abs().max() < 1e-3
            print("widths at 3 bits, head x group:", S.mk[0][3][3][:, 0, ::32].int().tolist())
for b in (2, 3, 4):
    for i, n in enumerate(("K", "V", "K+V")):
        print(b, "bits", n, "ratio to diag:", {k: round(float(np.exp(np.mean([np.log(x[i] / y[i]) for x, y in zip(E[k, b], E["diag", b])]))), 3) for k in ("full", "wdiag", "wdiagr", "wgroup", "wgroupr")})
assert all(sum(x[2] for x in E["wgroup", b]) < sum(x[2] for x in E["wdiag", b]) < sum(x[2] for x in E["diag", b]) for b in (2, 3, 4))
print("check passed, layer", l)
