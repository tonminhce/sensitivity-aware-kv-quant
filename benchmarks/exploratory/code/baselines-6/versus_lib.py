"seal and sealw of closest_arms.py against our earlier code (stack-max/lib.py), one layer of real tensors, CPU"
import sys, resource; import numpy as np, torch
torch.set_num_threads(1); torch.set_grad_enabled(False)
import closest_arms as ca
pa = ca.pa; pa.trellis.fastpath.POOL = __import__("concurrent.futures").futures.ThreadPoolExecutor(2); D = "../bigdata/"
def rotary(i, pos, device): a = pos[:, None].double() * 1e6 ** (-torch.arange(64).double() / 64); return a.cos().float(), a.sin().float()
pa.ex.S.rotary, pa.ex.S.context = rotary, 512; load = lambda s, c, i, w: torch.from_numpy(np.load(f"{D}{s}_{c}_L{i:02d}.npy", mmap_mode="r")[w].astype("f4"))
i = 9; q2 = torch.from_numpy(np.load(f"{D}q2_L{i:02d}.npy")).double().view(8, 2, 128, 128).mean(1); ca.P.raw[i] = {"q": q2}; Q = pa.es.average(q2, *(x.double() for x in rotary(i, torch.arange(512), "cpu")))
mine = {}
for c, side in (("k", 0), ("v", 1)):
    x = load("test", c, i, 0)
    for name in ("seal", "sealw", "sealc"): mine[c, name] = ca.seal(name, x[None, :, 1:], 2, side, i, torch.arange(1, 512))[0]
err = lambda e, c: float((((e @ Q.float()) * e).sum() if c == "k" else e.square().sum()))
for (c, name), y in mine.items(): x = load("test", c, i, 0)[:, 1:]; print(f"new  {name:6s} {c}: plain error {float((y - x).square().sum() / x.square().sum()):.4f}, weighted {err(y - x, c) / err(x, c):.4f}")
sys.path.append("../stack-max"); import lib, p1
for c in "kv":
    s = lib.Side(i, c, [load("fit", c, i, w) for w in (0, 10, 20)], load("test", c, i, 0), Q if c == "k" else torch.eye(128).double().expand(8, 128, 128)); x = s.x[:, 1:]
    for name, o in (("seal", p1.S0), ("sealw", p1.SW)):
        out = s(2, o); y = (out[0] if isinstance(out, tuple) else out)[:, -511:]; print(f"old  {name:6s} {c}: plain error {float((y - x).square().sum() / x.square().sum()):.4f}, weighted {err(y - x, c) / err(x, c):.4f}   {o}")
