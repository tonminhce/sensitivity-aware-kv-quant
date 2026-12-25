"""Chain rule of the spread over side > layer > head > token, per quantizer; what the map changes; factors of the head and layer part."""
import numpy as np
from axis import E, B, sp
R = "/private/tmp/claude-501/s/395372284326/scratchpad/swarm/realdata/"
z = np.load("damage.npz"); dam = z["dam"].astype(float); names = [str(x) for x in z["names"]]; NL, H = 28, 8
f = np.load(E + "ex9_fisher_tune_qwen3-1.7b.npz"); FQ = [str(x) for x in f["quantizers"]]; fz = np.concatenate([f["z"], np.load(E + "ex9_fisher_validation_qwen3-1.7b.npz")["z"]])
F = (fz ** 2).mean((0, 1)) / 2                                       # [layer, side, head, quantizer, bits]
tot = {b: z[f"tot{b}"].mean(1) for b in (3, 4, 8)}                   # [quantizer, layer, side, head]
l2 = np.log2; cor = lambda a, b: np.corrcoef(a.ravel(), b.ravel())[0, 1]
def dkl(x):  # half relative entropy (storage || damage) in bits, along the last axis
    return .5 * (l2(x.mean(-1)) - l2(x).mean(-1))
print("== 1. network factor g = KL(Fisher)/damage(real error): is it the same for every quantizer? log2, per head (28x8), Key | Value")
g = {(q, b): F[..., FQ.index(q), B.index(b)] / tot[b][names.index(q)] for q in ("paper", "rot", "diag") for b in (3, 4, 8)}
ref = l2(g["diag", 8])
for k, x in g.items():
    d = l2(x) - ref; print("  ", k, *(f"{'KV'[s]}: mean {d[:, s].mean():+.2f} sd {d[:, s].std():.2f}  sd of the KL ratio itself {(l2(F[:, s, :, FQ.index(k[0]), B.index(k[1])]) - l2(F[:, s, :, FQ.index('diag'), 5])).std():.2f}" for s in (0, 1)))
# split-half noise of the Fisher table
h1, h2 = ((fz[s::2] ** 2).mean((0, 1)) / 2 for s in (0, 1)); print("   split-half sd of log2 F, diag 4 bits (noise of the full table is half of it):", round(float((l2(h1[..., 5, 2]) - l2(h2[..., 5, 2])).std()), 2))
print("== 2. chain rule of the spread, 4 bits, damage x network factor of diag@8 (same g for all quantizers); bits")
G = g["diag", 8]                                                     # [layer, side, head]
print("   quantizer | side  layer  head | token|head(static, all 512) | token main effect | total   K: token|head  V: token|head")
for qi, n in enumerate(names):
    S = dam[qi].mean(0) * G[..., None, None] ; s = S.sum(-2)         # [layer, side, head, token]; tokens 0..511, last is seen by one query only
    hd = s.sum(-1); side = sp(hd.mean((0, 2))); lay = np.mean([sp(hd.mean(2)[:, c]) for c in (0, 1)]); head = dkl(hd).mean(); tok = dkl(s[..., :448]).mean((0, 2)); mt = dkl(s.sum((0, 1, 2))[:448])
    print(f"   {n:6} | {side:.3f} {lay:.3f} {head:.3f} | {tok.mean():.3f} | {mt:.3f} | {side+lay+head+tok.mean():.3f}   {tok[0]:.3f} {tok[1]:.3f}")
print("   log2 token share, token within head: correlation and sd of the difference with diag (tokens 1..447)")
s = dam.mean(1).sum(-2)[..., 1:448]; lt = l2(s) - l2(s).mean(-1, keepdims=True)
for qi, n in enumerate(names[:3]): print("  ", n, *(f"{'KV'[c]}: r {cor(lt[qi, :, c], lt[3, :, c]):.3f}  sd diff {(lt[qi, :, c]-lt[3, :, c]).std():.2f}  sd itself {lt[qi, :, c].std():.2f}" for c in (0, 1)))
print("== 3. channels: spread within a vector of s_c = E[x_c^2] w_c (half log2), what each map leaves; moments.npz + W_O")
mom = np.load(R + "moments.npz"); C = {}
for i in range(NL):
    o = np.load(R + f"L{i:02d}_wo.npy", mmap_mode="r").astype(np.float32).reshape(2048, H, 2, 128); wo = np.einsum("ohgc,ohgc->hc", o, o).astype(float)
    di = lambda n: np.einsum("hcc->hc", mom[f"L{i:02d}_{n}"]).astype(float)
    for s, (a, w) in enumerate(((di("k"), di("q")), (di("v"), wo))):
        a, w = a / 1, w / 1; C[i, s] = np.stack([l2(a.mean(-1) * w.mean(-1)), l2(np.sqrt(a * w).mean(-1) ** 2), l2(a * w).mean(-1), l2((a * w).mean(-1))], -1)
C = np.stack([[C[i, s] for s in (0, 1)] for i in range(NL)])         # [layer, side, head, (rot, diag, geometric, channel-wise scales)]
for s in (0, 1): print("  ", "KV"[s], "bits above per-channel bit allocation: rot %.2f, per-channel scale without weighting %.2f, diag %.2f" % tuple(.5 * (C[:, s, :, j] - C[:, s, :, 2]).mean() for j in (0, 3, 1)))
print("== 4. what the layer and head part of diag consists of: covariance shares of log2 sensitivity (sum = 1)")
fac = z["fac"].mean(0)                                                # [layer, head, (participation sum p^2, distance)]
for s in (0, 1):
    Y = l2(F[:, s, :, FQ.index("diag"), 2]); parts = {"energy after diag": C[:, s, :, 1], "sum p^2": l2(fac[..., 0])}
    if s == 0: parts["value distance"] = l2(fac[..., 1])
    known = sum(parts.values()); parts["rest (gradient, crest, correlation)"] = Y - known
    for tag, w in (("between layers", lambda x: x.mean(1, keepdims=True) - x.mean()), ("heads within layer", lambda x: x - x.mean(1, keepdims=True))):
        y = w(Y); v = (y ** 2).mean(); print("  ", "KV"[s], f"{tag:19} sd {v**.5:.2f} log2, lognormal spread {np.log(2)/4*v:.3f} bits (exact: {np.mean([sp(2**Y.mean(1))]) if 'between' in tag else dkl(2**Y).mean():.3f}) |", "  ".join(f"{k}: {(w(p)*y).mean()/v:+.2f}" for k, p in parts.items()))
