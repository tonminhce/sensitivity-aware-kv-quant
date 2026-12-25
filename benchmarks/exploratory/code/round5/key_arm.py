#!/usr/bin/env python3
"""split_arm.py plus one more code per token for the Keys: N blocks of layers, R numbers of 4 bits each. KEYS="B N R" (default "256 1 256"). It changes the
arms sRkAvB with a shared Value code (R > 0); s0kAvB stay as they are. Use a new --out folder for every KEYS.

The numbers live in a frame where RoPE is undone up to the centre c of the token's chunk of B positions. The reader turns the Query back by c once per
chunk: score = q'rest + q'mean + (V' S^-1 R(c)' q)'z, so no Key is rebuilt. Cost per cached token and Query head: R (z) + 128 R / B (Query) + 128 (rest).
Whatever the frame misses is in `rest`, which the encoder computes against exactly this reader. PCA in the metric of the Queries of each head.

    python key_arm.py --test      # small check on dumped tensors, CPU
"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../round5"))
import split_arm as s
pa, L = s.pa, s.L; old = {n: getattr(s, n) for n in ("predicted", "attention", "basis", "stored")}
B, N, R = map(int, os.environ.get("KEYS", "256 1 256").split())
class K: on = False; k = {}; q = {}; V = {}; S = {}; Si = {}; rms = {}; z = None; layers = 0  # noqa: E701,E702
for _r in s.GRID:  # Keys from the shared code alone
    for _b in (1, 2) if _r else ():
        _n = f"s{_r}k0v{_b}"; s.ARMS[_n] = (_r, 0, _b); pa.OURS[_n], pa.ARMS[_n] = (f"white_res{_r}", "tcqw", "tcqw"), ("ours", 128)
block = lambda i: i * N // K.layers  # noqa: E731
centre = lambda n: torch.arange(n) // B * B + B // 2  # noqa: E731
def frame(key, i):  # Keys after RoPE -> weighted coordinates of the shared code, [tokens, heads * d]
    n = key.shape[2]; x = pa.turn(key - old["predicted"](0, 0, i, n), i, centre(n), back=True)[0]
    return x if K.on else (x @ K.S[i]).transpose(0, 1).flatten(1)
def predicted(r, side, i, n):
    p = old["predicted"](r, side, i, n)
    if side or not r or not K.V: return p
    st = K.rms[block(i)] * s.STEP; z = (torch.clamp(torch.floor(L.z[:, -N * R:].unflatten(1, (N, R))[:, block(i)] / st), -8, 7) + .5) * st
    return p + pa.turn(((z @ K.V[i].T).unflatten(-1, (p.shape[1], -1)).transpose(0, 1) @ K.Si[i])[None], i, centre(n))
def attention(module, query, key, value, mask, scaling, dropout=0.0, **kw):
    i, n = module.layer_idx, key.shape[2]; out = old["attention"](module, query, key, value, mask, scaling)
    if K.on:
        K.k.setdefault(i, []).append(frame(key, i)[:, 1:].half().cpu()); u = pa.turn(query, i, torch.arange(n), back=True)[0].reshape(key.shape[1], -1, key.shape[-1])
        K.q[i] = K.q.get(i, 0) + (u.mT @ u / u.shape[1]).cpu().double()
    elif K.V and L.mode is None and pa.P.phase is None and pa.P.arm is None:
        if i == 0: K.z = torch.zeros(n, N, R, device=key.device)
        K.z[:, block(i)] += frame(key, i) @ K.V[i]
        if i == K.layers - 1: L.z = torch.cat([L.z, K.z.flatten(1)], 1)
    return out
def basis(model, device):
    old["basis"](model, device); K.layers = len(model.model.layers); [x.clear() for x in (K.k, K.q, K.V, K.S, K.Si, K.rms)]; K.on = True
    for ids in L.text: model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    K.on, V = False, {}
    for b in range(N):
        X = {}
        for i in [i for i in range(K.layers) if block(i) == b]:
            x = torch.cat(K.k.pop(i), 1).float(); cos, sin = (c.double() for c in pa.ex.S.rotary(i, torch.arange(pa.FIT), "cpu"))
            e, U = torch.linalg.eigh(pa.es.average(K.q[i] / len(L.text), cos, sin)); e = e.clamp(min=e.amax(-1, keepdim=True) * 1e-6).sqrt(); S = ((U * e[:, None]) @ U.mT).float()
            x = (x @ S).transpose(0, 1).flatten(1); n = len(x); c = (n / x.pow(2).sum()).sqrt()  # every layer gets the same energy
            X[i] = (x * c).half(); K.S[i], K.Si[i] = (S * c).to(device), (((U / e[:, None]) @ U.mT).float() / c).to(device)
        Q = torch.linalg.qr(torch.randn(n, min(R + R // 8, n), generator=torch.Generator().manual_seed(b)))[0].to(device)
        for _ in range(4):
            Z = 0
            for x in X.values(): x = x.to(device).float(); Z = Z + x @ (x.T @ Q)  # noqa: E702
            Q = torch.linalg.qr(Z.cpu())[0].to(device)
        W = {i: x.to(device).float().T @ Q for i, x in X.items()}; e, U = torch.linalg.eigh(sum(w.T @ w for w in W.values()).cpu().double()); e, U = e.flip(0)[:R].clamp(min=1e-9), U.flip(1)[:, :R]
        K.rms[b] = (e / n).sqrt().float().to(device); V |= {i: w @ (U / e.sqrt()).float().to(device) for i, w in W.items()}
        print(f"Keys, layers {min(X)}..{max(X)}: energy left on the fitting text {1 - float(e.sum()) / n / len(X):.3f}", flush=True)
    K.V.update(V)
def stored(name, regime, bits, n, heads=1, d=128, kept=None):
    x = old["stored"](name, regime, bits, n, heads, d, kept)
    return [v + N * R * 4 / (len(L.B) * heads * 2 * d) for v in x] if name in s.ARMS and s.ARMS[name][0] else x
s.predicted, s.basis, pa.stored, pa.attention, pa.ex.attention = predicted, basis, stored, attention, attention
def test():
    "Four layers of dumped tensors: the reader's formula gives the scores of the rebuilt Keys, and the shared code lowers the error at equal rest."
    import numpy as np; from types import SimpleNamespace as NS
    global N, R; torch.set_num_threads(1); s.trellis.fastpath.POOL, s.trellis.fastpath.THREADS = __import__("concurrent.futures").futures.ThreadPoolExecutor(1), 1; N, R, s.GRID, s.TOP = 2, 64, {0: "21", 256: "21"}, 256; D, at, f = "../bigdata/", [12, 13, 14, 15], 1e6 ** (-np.arange(64) / 64)
    pa.ex.S.rotary = lambda i, pos, device: tuple(torch.tensor(g(np.outer(pos.numpy(), f))).float() for g in (np.cos, np.sin))
    load = lambda c, l, w: torch.from_numpy(np.load(f"{D}test_{c}_L{l:02d}.npy", mmap_mode="r")[w].astype(np.float32))[None]  # noqa: E731
    wo = [torch.from_numpy(np.load(f"{D}../realdata/L{l:02d}_wo.npy").astype(np.float32)) for l in at]; seen = {}
    def run(input_ids, use_cache=False):
        for i, l in enumerate(at): seen[i] = pa.ex.attention(NS(layer_idx=i), *(load(c, l, int(input_ids[0, 0])) for c in "qkv"), None, 128 ** -.5)[0][0].flatten(1) @ wo[i].T
    run.layers = [NS(self_attn=NS(o_proj=NS(packed=NS(rows=lambda a, i=i: wo[i][a])))) for i in range(4)]; model = NS(model=run); L.text = [[w] for w in range(6)]
    with torch.no_grad():
        stats = pa.statistics(model, [[6], [7]], "cpu"); pa.fit_maps(model, None, stats, 512, "cpu"); err = {}
        run(torch.tensor([[8]])); ref = dict(seen)
        q, k = load("q", at[2], 8)[0], load("k", at[2], 8); hat = pa.ours("s256k2v1", k, 2, 0, 2); rest = hat - predicted(256, 0, 2, 512); st = K.rms[1] * s.STEP
        z = (torch.clamp(torch.floor(L.z[:, -R:] / st), -8, 7) + .5) * st; V = K.V[2].view(8, 128, -1); score = q @ (rest + old["predicted"](0, 0, 2, 512))[0].repeat_interleave(2, 0).mT
        for c in range(0, 512, B): score[:, :, c : c + B] += torch.einsum("hqd,hdr,tr->hqt", pa.turn(q[None], 2, torch.full((512,), c + B // 2), back=True)[0] @ K.Si[2].repeat_interleave(2, 0), V.repeat_interleave(2, 0), z[c : c + B])
        full = q @ hat[0].repeat_interleave(2, 0).mT; print("reader against rebuilt Keys, largest relative difference", float((score - full).abs().max() / full.abs().max())); assert torch.allclose(score, full, atol=2e-4 * float(full.abs().max()))
        for a in ("s0k2v1", "s256k2v1", "s256k0v1"): pa.P.arm = (a, "s1n1", 2); run(torch.tensor([[8]])); pa.P.arm = None; err[a] = [round(float((seen[i] - ref[i]).pow(2).sum() / ref[i].pow(2).sum()), 4) for i in range(4)]
        print("attention output error of four layers", err, "stored bits per value", {a: round(pa.stored(a, "s1n1", 2, 512, 8)[1], 3) for a in err}); assert sum(err["s256k2v1"]) < sum(err["s0k2v1"])
if __name__ == "__main__":
    if "--test" in sys.argv: test()
    else: L.text = s.text(sys.argv[sys.argv.index("--model") + 1]); pa.main()
