"""Q1: error of a stored vector that is cut, against writing the lower width from the original. Also the damage by age (profile.npz).
Keys: e'We / x'Wx with W = mapped Query second moment. Values: e'e / x'x. Tokens 1..511; geometric mean over 28 layers x 2 articles."""
from common import *
import trellis
sys.path.insert(0, str(SW / "algo-tokens"))
P = Path(__file__).parent
spec = __import__("importlib.util").util.spec_from_file_location("v9", SW / "algo-tokens/explore_v9.py")
v9 = __import__("importlib.util").util.module_from_spec(spec); spec.loader.exec_module(v9)

LAG = [0, 1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512]; TB = [64, 128, 256, 512]
paths = [(4,3),(5,3),(6,3),(8,3),(3,2),(4,2),(5,2),(8,2),(5,4),(8,4),(8,5,3),(5,4,3),(8,5,3,2),(5,4,3,2),(5,3,2)]
res, prof = {}, {}
lagi = (torch.arange(T)[:, None] - torch.arange(T)[None])
t0 = time.time()
for i in range(NL):
    o = wo(i); mk, mv, W = maps(i, o)
    oh = o.reshape(2048, 16, D); G = torch.einsum("onc,one->nce", oh, oh)
    for doc in ("tune0", "tune1"):
        q, k, v = tensors(i, doc)
        uk, uv = k @ mk[0].transpose(1, 2), v @ mv[0].transpose(1, 2)
        sh = lambda x, b: al.shaped(x, b, W, 32)
        def put(name, y, side):
            x = uk if side == 0 else uv
            e, x = (y - x)[0, :, 1:], x[0, :, 1:]
            r = float(((e @ W) * e).sum() / ((x @ W) * x).sum()) if side == 0 else float(e.pow(2).sum() / x.pow(2).sum())
            res.setdefault(("K " if side == 0 else "V ") + name, []).append(r)
            if side == 0: res.setdefault("Kplain " + name, []).append(float(e.pow(2).sum() / x.pow(2).sum()))
        dk, dv = {b: sh(uk, b) for b in (2, 3, 4, 5, 6, 8)}, {b: ex.quant(uv, b) for b in (2, 3, 4, 5, 6, 8)}
        for b in dk:
            put(f"direct {b}", dk[b], 0); put(f"direct {b}", dv[b], 1); put(f"plain mid {b}", ex.quant(uk, b), 0)
        for p in paths:
            yk, yv = dk[p[0]], dv[p[0]]
            for b in p[1:]: yk, yv = sh(yk, b), ex.quant(yv, b)
            n = ">".join(map(str, p)); put("cut " + n, yk, 0); put("cut " + n, yv, 1)
        for b in (2, 3, 4):   # written plain at 5 or 8 bits, shaped only at the cut
            put(f"cut plain8>{b}", sh(ex.quant(uk, 8), b), 0)
        v9.S.unb = False
        nk, nv = v9.cuttable(uk, True), v9.cuttable(uv, False)   # [T, 8, H, d]
        for b in (2, 3, 4): put(f"nested planes {b}", nk[:, b - 1].transpose(0, 1)[None], 0); put(f"nested planes {b}", nv[:, b - 1].transpose(0, 1)[None], 1)
        for b in (2, 3):      # base + residual: the base is the direct code
            for r in (1, 2, 3, 5):
                put(f"base {b}+{r}", dk[b] + sh(uk - dk[b], r), 0); put(f"base {b}+{r}", dv[b] + ex.quant(uv - dv[b], r), 1)
        if doc == "tune0" and i % 9 == 0:
            w = ex.shrink(W.double(), 0.1).flip(-1, -2); root = torch.linalg.cholesky(w).flip(-1, -2).transpose(-1, -2).float()
            sel = slice(0, 129); x4 = uk[:, :, sel]
            c = lambda x, b: trellis.compact(x, b, 4, root)
            f = lambda y: float((((y - x4)[0, :, 1:] @ W) * (y - x4)[0, :, 1:]).sum() / ((x4[0, :, 1:] @ W) * x4[0, :, 1:]).sum())
            tk = {b: c(x4, b) for b in (2, 3, 4)}; s5 = dk[5][:, :, sel]
            for n, y in {"direct 2": tk[2], "direct 3": tk[3], "direct 4": tk[4], "cut 4>3": c(tk[4], 3), "cut shaped5>3": c(s5, 3), "cut 3>2": c(tk[3], 2), "cut shaped5>2": c(s5, 2), "cut 4>2": c(tk[4], 2), "shaped 2": dk[2][:, :, sel], "shaped 3": dk[3][:, :, sel], "base 3+2 shaped residual": tk[3] + sh(x4 - tk[3], 2)}.items():
                res.setdefault("trellis " + n, []).append(f(y))
        # damage by age, 3 bits
        s = q[0] @ k[0].repeat_interleave(2, 0).transpose(1, 2) / math.sqrt(D)
        p = torch.softmax(s + torch.full((T, T), -torch.inf).triu(1), -1); vv = v[0].repeat_interleave(2, 0)
        out = p @ vv; N = (out.transpose(0, 1).reshape(T, 2048) @ o.T).pow(2).sum(-1)
        vG = vv @ G; dist = ((vG * vv).sum(-1)[:, None] - 2 * out @ vG.transpose(1, 2) + ((out @ G) * out).sum(-1)[:, :, None]).clamp(min=0)
        dm = {}
        for name, y in (("mid", ex.quant(uk, 3)), ("shape", dk[3])):
            ds = q[0] @ ((y - uk) @ mk[1].transpose(1, 2))[0].repeat_interleave(2, 0).transpose(1, 2) / math.sqrt(D)
            dm[name] = (p * p * ds * ds * dist).sum(0) / N[:, None]
        ev = ((dv[3] - uv) @ mv[1].transpose(1, 2))[0].repeat_interleave(2, 0)
        dm["value"] = (p * p * ((ev @ G) * ev).sum(-1)[:, None]).sum(0) / N[:, None]
        for name, m in dm.items():
            prof.setdefault("first_" + name, []).append([float(m[a:b, 0].mean()) for a, b in zip(TB, TB[1:])])
            tab = [[float(m[a:b, 1:][(lagi[a:b, 1:] >= l0) & (lagi[a:b, 1:] < l1)].sum()) / (b - a) for l0, l1 in zip(LAG, LAG[1:])] for a, b in zip(TB, TB[1:])]
            prof.setdefault("age_" + name, []).append(tab)
        blk = lambda m: torch.stack([m[a:a + 64].sum(0) for a in range(0, T, 64)]).numpy()
        prof.setdefault("tok_dmg", []).append(blk(dm["shape"] + dm["value"])); prof.setdefault("tok_att", []).append(blk(p.sum(0)))
        prof.setdefault("tok_sharp", []).append(blk(((p > 0.3) & (lagi >= 128)).float().sum(0)))
        prof.setdefault("tok_maxold", []).append(blk((p * (lagi >= 128)).amax(0)))
    print(i, f"{time.time()-t0:.0f}s", flush=True)
np.savez(P / "profile.npz", pairs=np.array([[int(((lagi[a:b, 1:] >= l0) & (lagi[a:b, 1:] < l1)).sum()) / (b - a) for l0, l1 in zip(LAG, LAG[1:])] for a, b in zip(TB, TB[1:])]), **{k: np.array(v, dtype=np.float32) for k, v in prof.items()})
json.dump(res, open(P / "cuts.json", "w"))
