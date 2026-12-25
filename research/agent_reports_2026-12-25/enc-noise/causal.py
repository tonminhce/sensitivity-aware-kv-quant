"Self-check: codes of tokens < 300 must not change when all later Queries, Keys and Values change."
from run4 import *
lay = Lay("tune1", 18); T = [Text(lay, n, 18) for n in FOLDS["tune1"]]; te = T.pop(); prof = fitV(lay, T, None); rt = lay.m.root
G, f0 = headmetric(lay, T, True); a, B, _ = roots(G); B = dense(B); bk, _ = regress(lay, T, prof, "K"); fk = f0K(T); bz = fitz(lay, T, [feed(t.uk, 2, R=rt) for t in T], prof, 2); s = torch.full((8,), 0.3)
def enc(t):
    k = feed(t.uk, 2, *planK(t, bk, prof, True, fk), s, rt); ph = rows(t.q, k @ lay.m.ik.transpose(-1, -2)); return k, feed(t.uv, 2, *planV(t, ph, bz, prof, True, f0), s, a, B)
k, v = enc(te); g = torch.Generator().manual_seed(0); keep = tensors
def other(name, i):
    q, x, y = keep(name, i); q, x, y = q.clone(), x.clone(), y.clone()
    for z in (q, x, y): z[:, 300:] = z[:, 300:][:, torch.randperm(212, generator=g)] * 1.3
    return q, x, y
import feed as fe; fe.tensors = other; t2 = Text(lay, "tune1", 18); k2, v2 = enc(t2)
print("max change before 300: K %.2e V %.2e; share of tokens changed after: %.2f" % ((k - k2)[:, :300].abs().max(), (v - v2)[:, :300].abs().max(), ((v - v2)[:, 300:].abs().amax((0, 2)) > 1e-3).float().mean()))
