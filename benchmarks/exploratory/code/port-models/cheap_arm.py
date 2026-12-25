"""Shared Value code with cheap reads, on top of split_arm.py; the basis is fitted here by band_fit.py, for any model. BAND="2048_256_14_768:4096" READ=0.001
BAND: R _ global numbers _ blocks _ numbers that a layer reads : bits per token. Every layer reads a global part and the blocks of its neighbours; bits per
number follow its variance, 16-state trellis, scales from the fitting windows (text the basis has not seen).
READ: the shared numbers are read only where p >= READ; the other cached tokens get (their total weight) x (running mean of z). Codes per layer are read everywhere."""
import math, os
import numpy as np, torch
import split_arm as s, band_fit
pa, L = s.pa, s.L; SPEC, BITS = os.environ["BAND"].split(":"); BITS, R, READ = int(BITS), int(SPEC.split("_")[0]), float(os.environ.get("READ", 0)); SHAPE, ROUNDS, LOADED = SPEC, 6, os.environ.get("BASIS")  # BASIS: folder with the files of S/swarm/cheap-read (Qwen3-1.7B only)
G = torch.tensor([.8, 1, 1.25, 1.6, 2, 2.6, 3.5]); TOPB = 5; old = {n: getattr(s, n) for n in ("predicted", "basis", "stored")}
class Z: D = {}; lam = None; cal = None; key = None; hat = None; seen = [0.0, 0.0]  # noqa: E701,E702
for ab in "22 21 11 12 32 31 20 33".split():  # ckAvB: the same arm under a name that does not depend on the model
    for n in (f"s{R}k{ab[0]}v{ab[1]}", f"ck{ab[0]}v{ab[1]}"): s.ARMS[n] = R, int(ab[0]), int(ab[1]); pa.OURS[n], pa.ARMS[n] = (f"white_res{R}", "tcqw", "tcqw"), ("ours", 128)  # noqa: E701,E702
def tcq(z, w, weight=None):
    at = s.trellis.fastpath.run(s.trellis, z, list(w), 4, weight=weight); return torch.stack([s.trellis.levels(4, int(b), torch.device("cpu"))[at[:, c]] for c, b in enumerate(w)], 1)
def calibrate():
    z = torch.cat([w[1:, :R] for w in L.windows]).cpu(); sd = z.square().mean(0).sqrt(); z = (z / sd)[::3]; e, g = torch.ones(TOPB + 1, R), torch.ones(TOPB + 1, R)
    for b in range(1, TOPB + 1):
        n = torch.stack([torch.cat([(tcq(z[:, a : a + 128] / c, [b] * min(128, R - a)) * c - z[:, a : a + 128]).square().mean(0) for a in range(0, R, 128)]) for c in G]); k = n.argmin(0); g[b], e[b] = G[k], torch.minimum(n.min(0).values, e[b - 1] * .98)
    w = Z.lam * sd.square(); drop = torch.cat([(e[b] - e[b + 1]) * w for b in range(TOPB)]); bits = torch.bincount(drop.argsort(descending=True)[:BITS] % R, minlength=R); order = Z.lam.argsort(descending=True); used = order[bits[order] > 0]
    scale = g[bits, torch.arange(R)] * sd; Z.cal = used, bits, scale, Z.lam * scale.square(); print(f"shared code: {len(used)} of {R} numbers used, {int(bits.sum())} bits per token, at most {int(bits.max())}, modelled noise {float((e[bits, torch.arange(R)] * w).sum() / w.sum()):.3f}", flush=True)
def coded(z):
    if Z.key is not z:
        if Z.cal is None: calibrate()
        (used, bits, scale, weight), x, y = Z.cal, z[:, :R].cpu(), torch.zeros(len(z), R)
        for a in range(0, len(used), 128): j = used[a : a + 128]; y[:, j] = tcq(x[:, j] / scale[j], bits[j].tolist(), (weight[j] / weight[j].mean()).float()) * scale[j]
        Z.key, Z.hat = z, y.to(z.device)
    return Z.hat
def predicted(r, side, i, n):
    if side == 0 or not r: return old["predicted"](0, side, i, n)
    return L.mv[i][None] + (coded(L.z) @ Z.D[i].T).unflatten(-1, (L.mv[i].shape[0], -1)).transpose(0, 1)[None]
def loaded(device):
    p, name = np.load(LOADED + "/prep.npz"), f"{LOADED}/band_{SPEC}_fit_rot_"; get = lambda f: torch.from_numpy(np.load(f)).float()  # noqa: E731
    return {i: (torch.from_numpy(p[f"m{i}"]), torch.from_numpy(p[f"A{i}"])) for i in range(28)}, [get(f"{name}B{i:02d}.npy") for i in range(28)], get(name + "E.npy"), get(name + "lam.npy")
def weighted(v, o):
    "Mean Value, root of the output weight and weighted Values (float16, energy 1 per token) of one layer; v [tokens, heads x d], o [hidden, Query heads x d]."
    d = 128; h = v.shape[1] // d; o = o.unflatten(1, (h, -1, d)).permute(1, 0, 2, 3).flatten(1, 2); M = torch.zeros(h, d, d, dtype=torch.float64)
    for j in range(h): x = o[j].float(); M[j] = (x.T @ x).double()
    e, U = torch.linalg.eigh(M); a = ((U * e.clamp(min=0).sqrt()[:, None]) @ U.mT).float(); m = v.mean(0); x = ((v - m).unflatten(1, (h, d)).transpose(0, 1) @ a).transpose(0, 1).flatten(1); c = (len(v) / x.square().sum()).sqrt()
    return m.view(h, d), a * c, (x * c).half()
def basis(model, device):
    Z.cal, Z.key, n = None, None, sum(len(v) for v in L.v[0]); X, A = {}, {}
    for i in list(L.v):
        v = torch.cat(L.v.pop(i)); L.mk[i] = L.k[i] / n
        if not LOADED: m, a, X[i] = weighted(v.float(), model.model.layers[i].self_attn.o_proj.packed.rows(slice(None)).cpu()); A[i] = m, a
    if LOADED: A, B, E, Z.lam = loaded(device)
    else: B, E, Z.lam = band_fit.fit(lambda i: X[i].to(device).float(), SHAPE, len(X), device, ROUNDS)
    X.clear()
    for i, (m, a) in A.items():
        h, d = m.shape; b, B[i] = B[i].cpu(), None
        L.mv[i], L.w[i] = m[:, None].to(device), torch.ones(h, 1, d, device=device); L.B[i] = (a @ (b @ E).view(h, d, R)).flatten(0, 1).to(device); Z.D[i] = torch.linalg.solve(a.double(), b.view(h, d, R).double()).float().flatten(0, 1).to(device)
def stored(name, regime, bits, n, heads=1, d=128, kept=None):
    x = old["stored"](name, regime, bits, n, heads, d, kept); return [v + (BITS + 4 * -(-R // 128) - 4 * R) / (len(L.B) * heads * 2 * d) for v in x] if name in s.ARMS and s.ARMS[name][0] == R else x
inner = s.old["attention"]
def attention(module, query, key, value, mask, scaling, dropout=0.0, **kw):
    arm = pa.P.arm
    if not (arm and READ and arm[0] in s.ARMS and s.ARMS[arm[0]][0] == R): return inner(module, query, key, value, mask, scaling, dropout, **kw)
    assert arm[1] == "s1n1"; name, regime, bits = arm; i, n, kv = module.layer_idx, key.shape[2], key.shape[1]; pos = torch.arange(1, n, device=key.device)
    k, v = (torch.cat([x[:, :, :1], pa.quantized(name, x[:, :, 1:], bits, side, i, pos, query)], 2)[0] for side, x in enumerate((key, value)))
    c = predicted(R, 1, i, n)[0].clone(); c[:, 0] = 0; run = torch.cat([torch.zeros_like(c[:, :1]), c.cumsum(1)[:, :-1]], 1) / (torch.arange(n, device=c.device) - 1).clamp(min=1)[:, None]; q, out = query[0].unflatten(0, (kv, -1)), []
    for a in range(0, n, pa.ROWS):
        b = min(n, a + pa.ROWS); now, t, j = q[:, :, a:b], torch.arange(a, b, device=key.device)[:, None], torch.arange(b, device=key.device); w = now @ k[:, None, :b].transpose(-1, -2) * scaling
        w = torch.where(j == t, now @ key[0, :, None, :b].transpose(-1, -2) * scaling, w).masked_fill(j > t, -math.inf); p = torch.softmax(w, -1); own = p * (j == t); low = p * ((p < READ) & (j > 0) & (j < t))
        out.append(p @ v[:, None, :b] + own @ (value[0] - v)[:, None, :b] - low @ c[:, None, :b] + low.sum(-1, keepdim=True) * run[:, None, a:b]); Z.seen[0] += float((low > 0).sum()); Z.seen[1] += float(((j > 0) & (j < t)).sum() * p.shape[0] * p.shape[1])
    return torch.cat(out, 2).flatten(0, 1)[None].transpose(1, 2).contiguous(), None
s.predicted, s.basis, s.stored, pa.stored, s.old["attention"] = predicted, basis, stored, stored, attention
