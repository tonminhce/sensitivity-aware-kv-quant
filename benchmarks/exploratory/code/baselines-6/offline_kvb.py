"""KVBits without training on real tensors of Qwen3-1.7B (S/swarm/bigdata), CPU: energy left in the frame of section 2.1 on held-out windows.
MallocLargeCache=0 python offline_kvb.py WINDOWS joint,layer NAME:KiB ..."""
import relief, os, resource, sys, time, tempfile; from pathlib import Path; import numpy as np, torch
import closest_arms as ca
pa, C = ca.pa, ca.C; torch.set_num_threads(2); torch.set_grad_enabled(False); D = "../bigdata/"; t0 = time.time(); ca.INV = float(os.environ.get('INV', ca.INV)); W = int(sys.argv[1]); LAYERS = int(os.environ.get('LAYERS', 28))
def rotary(i, pos, device): a = pos[:, None].double() * 1e6 ** (-torch.arange(64).double() / 64); return a.cos().float(), a.sin().float()
pa.ex.S.rotary = rotary; load = lambda s, c, i, w: torch.from_numpy(np.load(f"{D}{s}_{c}_L{i:02d}.npy", mmap_mode="r")[w].astype("f4"))[None]
pos = torch.arange(1, 512); say = lambda *a: print(*a, f"[{time.time() - t0:.0f}s, {resource.getrusage(0).ru_maxrss >> 20} MB]", flush=True)
with tempfile.TemporaryDirectory(dir=".") as folder:
    raw = ca.Raw(folder)
    for w in range(W):
        raw.add({i: tuple(load("fit", c, i, w * 32 // W).half() for c in "kv") for i in range(LAYERS)})
    ys, held = [Path(folder) / f"y_{i}" for i in range(LAYERS)], []
    for i in range(LAYERS):
        q2 = torch.from_numpy(np.load(f"{D}q2_L{i:02d}.npy")).double().view(8, 2, 128, 128).mean(1); q2 = pa.es.average(q2, *(x.double() for x in rotary(i, torch.arange(512), "cpu")))
        o = torch.from_numpy(np.load(f"../realdata/L{i:02d}_wo.npy").astype("f4")).view(-1, 8, 2, 128).permute(1, 0, 2, 3).flatten(1, 2); ca.fit_frame(i, raw, q2.float(), o.mT @ o, ys[i])
        k, v = (load("test", c, i, 0)[:, :, 1:] for c in "kv"); y = ca.normal(i, k, v, pos)
        if i == 0: a, b = ca.denormal(i, y, pos); say("frame undone:", float((b - v).abs().max() / v.abs().max()), float((a - k).abs().max() / k.abs().max()))
        held.append(torch.cat([y[::4], ca.normal(i, load("test", "k", i, 5)[:, :, 1:], load("test", "v", i, 5)[:, :, 1:], pos)[1::4]]).half().clone())
    say("loaded")
    for enc in sys.argv[2].split(","):
        ca.ENCODER = enc
        for a in sys.argv[3:]:
            name, kib = a.split(":"); kib = int(kib); ca.fit_kvbits(name, kib, ys, raw.count, "cpu")
            for label, xs in (("held", [x[::3] for x in held]), ("held, not as rounded", [x[::3].float() * (1 + 2e-4 * torch.randn(x[::3].shape)) for x in held])):
                z = ca.encode(name, kib, (x.float() for x in xs)); e = np.zeros((LAYERS, 4))
                for i, x in enumerate(xs): x = x.float(); r = ca.decode(name, kib, z, i) - x; e[i] = [float(p.pow(2).sum()) for t in (r, x) for p in t.chunk(2, 1)]
                k, v = e[:, 0] / e[:, 2], e[:, 1] / e[:, 3]; say(f"{enc} {name}:{kib} {label}: energy left Keys {k.mean():.3f} Values {v.mean():.3f}, codes at the end {float((z.abs() == 15).float().mean()):.3f}, spread {float(z.std()):.2f}, every ninth layer K {k[::9].round(2)} V {v[::9].round(2)}")
