"""CPU self-check of values_evq.patch (about 1 minute, 1 thread): python selfcheck_values.py <patched explore file>"""
import importlib.util, sys, numpy as np, torch
torch.set_num_threads(1); torch.set_grad_enabled(False)
sp = importlib.util.spec_from_file_location("pv", sys.argv[1]); pv = importlib.util.module_from_spec(sp); sp.loader.exec_module(pv)
R = "../realdata/"; l = 13; H, d = 8, 128
W = torch.from_numpy(np.load(f"{R}L{l:02d}_wo.npy").astype(np.float64)).reshape(-1, H, 2, d); G = torch.einsum("ohgc,ohge->hce", W, W)
C = torch.from_numpy(np.load(R + "moments.npz")[f"L{l:02d}_v"]).double(); v = torch.from_numpy(np.load(f"{R}tune0_L{l:02d}_v.npy").astype(np.float32))[None]
S = pv.S; S.code, S.clip = "mid", True
S.mv = {l: tuple(x.float() for x in pv.transform("evq", C, G, 1e-2))}; diag = tuple(x.float() for x in pv.transform("diag", C, G, 1e-2))
err = lambda x: float(torch.einsum("bhtc,hce,bhte->", (x - v)[:, :, 1:], G.float(), (x - v)[:, :, 1:]) / torch.einsum("bhtc,hce,bhte->", v[:, :, 1:], G.float(), v[:, :, 1:]))
e = {b: err(pv.coded(v, b, S.mv[l], 1)) for b in (1, 1.5, 2, 3, 4, 8)}; print({b: round(x, 5) for b, x in e.items()}, "diag 2 bits", err(pv.coded(v, 2, diag, 1)))
assert all(a > b for a, b in zip(list(e.values()), list(e.values())[1:])) and e[2] < 0.85 * err(pv.coded(v, 2, diag, 1)) and e[8] < 1e-3
lam = tuple(S.mv[l][2].double().mean(0).tolist())
for b in (1, 1.5, 2, 4, 8): sizes = pv.layout(lam, round(b * d / 8)); assert len(sizes) == b * d / 8 and sum(sizes) <= d, "size of the code"
y = pv.coded(v, 2, S.mv[l], 1); assert y.dtype == torch.float32 and y.shape == v.shape and torch.isfinite(y).all()
assert torch.allclose(pv.coded(v[:, :, 5:9], 2, S.mv[l], 1), y[:, :, 5:9], atol=1e-5), "causal: a token must not depend on others"
assert torch.isfinite(pv.coded(v * 0, 2, S.mv[l], 1)).all()
assert torch.equal(pv.coded(v, [16] * H, S.mv[l], 1), v)
# the whole attention function: Keys exact, first token exact
class M: layer_idx = l
q, k = (torch.from_numpy(np.load(f"{R}tune0_L{l:02d}_{n}.npy").astype(np.float32))[None] for n in "qk"); T = q.shape[2]; mask = torch.full((T, T), -1e9).triu(1)
S.bits = None; f = pv.attention(M, q, k, v, mask, d**-0.5)[0]
S.bits, S.skip = {l: (16, 2)}, 1; a = pv.attention(M, q, k, v, mask, d**-0.5)[0]; assert torch.allclose(a[:, 0], f[:, 0], atol=1e-5); print("attention output error", float((a - f).pow(2).sum() / f.pow(2).sum()))
assert pv.schedule("3,1.5", None, 2) == [(3, 1.5)] * 2 and not any(x.dtype == torch.float64 for x in S.mv[l])
print("ok")
