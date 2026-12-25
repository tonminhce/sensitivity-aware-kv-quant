"""Real tensors of Qwen3-1.7B (S/swarm/bigdata), CPU, one layer at a time. python offline.py aqua ARM:BITS ... | joint"""
import sys, time; import numpy as np, torch; import strong_arms as sa
pa, F, P = sa.pa, sa.F, sa.P; torch.set_num_threads(1); D = "../bigdata/"; t0 = time.time()
def rotary(i, pos, device): a = pos[:, None].double() * 1e6 ** (-torch.arange(64).double() / 64); return a.cos().float(), a.sin().float()
pa.ex.S.rotary = rotary; load = lambda s, c, i, w: torch.from_numpy(np.load(f"{D}{s}_{c}_L{i:02d}.npy", mmap_mode="r")[w].astype(np.float16))
class Lazy:
    def __init__(self, c, i, back=False): self.c, self.i, self.back = c, i, back
    def __len__(self): return 26
    def __getitem__(self, m):
        if m >= 26: raise IndexError
        x = load("fit", self.c, self.i, slice(m, m + 1)); return pa.turn(x.float(), self.i, torch.arange(512), back=True).half() if self.back else x
err = lambda e, c: float(((e[0] @ c.float()) * e[0]).sum())
if sys.argv[1] == "aqua":
    arms = [(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[2:]]; W, NFIT, TEST = 26, 21, 2; state = {a: [None] * W for a in arms}; run = {a: [None] * TEST for a in arms}; tot = {a: np.zeros((28, 2)) for a in arms}; ev = np.zeros((28, 2))
    for i in range(28):
        keys, values = Lazy("k", i), Lazy("v", i); tk, tv = ([x[None].float() for x in load("test", c, i, slice(0, TEST))] for c in "kv"); pos = torch.arange(512)
        q2 = torch.from_numpy(np.load(f"{D}q2_L{i:02d}.npy")).double().view(8, 2, 128, 128).mean(1); P.raw[i] = {"q": q2}; cos, sin = (x.double() for x in rotary(i, pos, "cpu")); cq = pa.es.average(q2, cos, sin)
        o = torch.from_numpy(np.load(f"../realdata/L{i:02d}_wo.npy").astype(np.float64)).view(-1, 8, 2, 128); wo = torch.einsum("ohgc,ohge->hce", o, o)
        back = Lazy("k", i, True); mean = [(sum(xs[m][0, :, 1:].float().mean(1) for m in range(W)) / W)[:, None] for xs in (back, values)]
        for a in arms:
            sa.fit_chain(*a, i, keys, values, back, NFIT, state[a], wo, 512)
            for m in range(TEST):
                cur = [None, None]
                for side, x in enumerate((tk[m], tv[m])):
                    y, cur[side] = sa.aqua(*a[:1], x, a[1], side, i, pos, run[a][m], cur); base = pa.turn(mean[0].expand(-1, 512, -1)[None], i, pos) if side == 0 else mean[1]
                    c = (cq, wo)[side]; tot[a][i, side] += err((y - x)[:, :, 1:], c) / err((x - base)[:, :, 1:], c) / TEST
                    if a[0] in ("aqua", "aquat") and i:
                        w, b = F.chain[a][i][side]; u = sa.flat(x if side else pa.turn(x, i, pos, back=True)); p = (run[a][m][0] if side == 0 else torch.cat([run[a][m][1], cur[0]], 1)) @ w + b; ev[i, side] += float(1 - (u - p)[1:].pow(2).sum() / (u - sa.flat(mean[side].expand(-1, 512, -1)[None]))[1:].pow(2).sum()) / TEST / sum(b[0] in ("aqua", "aquat") for b in arms)
                run[a][m] = cur
        F.chain = {a: {i: F.chain[a][i]} for a in arms}; P.maps, sa.A.weight, P.vweight, P.root = {}, {}, {}, {}
        if i % 9 == 0 or i == 27: print(i, f"{time.time() - t0:.0f}s", {f"{a[0]}:{a[1]}": tot[a][i].round(4).tolist() for a in arms}, "explained", ev[i].round(3).tolist(), flush=True)
    print("mean over layers, error / energy around the mean, Keys weighted by Queries, Values by the output map:", {f"{a[0]}:{a[1]}": [x.round(4) for x in tot[a].mean(0)] for a in arms}, "explained by the predictor, layers 1-27:", ev[1:].mean(0).round(3), "layers 1-27 only:", {f"{a[0]}:{a[1]}": [x.round(4) for x in tot[a][1:].mean(0)] for a in arms})
else:
    sa.RANK = 512; pick = torch.randperm(32 * 511, generator=torch.Generator().manual_seed(0))[:1536].sort().values
    for side, c in ((1, "v"), (0, "k"))[int(sys.argv[2]):][:1]:
        parts, held = [], []
        for i in range(28):
            for name, w, store, at in (("fit", 32, parts, pick), ("test", 10, held, torch.arange(0, 5110, 32))):
                x = load(name, c, i, slice(0, w)); x = torch.cat([sa.flat((y[None].float() if side else pa.turn(y[None].float(), i, torch.arange(512), back=True)))[1:].half() for y in x]); store.append(x[at].clone())
        t = sa.fit_joint(parts, held, 8, "cpu"); parts.clear(); print("KV"[side], f"{time.time() - t0:.0f}s, energy left by 512 shared numbers {t['left']:.4f}", flush=True)
        for bits in map(float, sys.argv[3:]):
            for name in ("kvtc", "kvtcx"):
                full, extra = sa.JOINT[name]; blocks, left = sa.plan(t["all"][:, t["order"]] if full else t["all"][:, :sa.RANK], (bits + .25) * 28672, extra); kinds = {}
                for _, s, k in blocks: kinds[k] = kinds.get(k, 0) + s * 16
                print(f"  {name}:{bits} {sum(sa.price(s, k) for _, s, k in blocks) / 28672:.3f} bits, error / energy {left if full else left * (1 - t['left']) + t['left']:.4f}", kinds, f"{time.time() - t0:.0f}s", flush=True)
                if True:
                    x = t["all"][:, t["order"]] if full else t["all"]; raw = np.concatenate([sa.to_bytes(x[:, a * 16:(a + s) * 16], k) for a, s, k in blocks], 1); print("    DEFLATE gain, token order and component order:", [round(raw.size / len(sa.zlib.compress(np.ascontiguousarray(o).tobytes(), 6)), 3) for o in (raw, raw.T)])
