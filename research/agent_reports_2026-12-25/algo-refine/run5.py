"""Baselines with the harness decode (cell midpoints); error against context length; plane scan plus a second row copy of the Keys."""
from run3 import *
import run2
res = run2.res; BIN = [(67, 128), (128, 256), (256, 512)]; bins = {}
def by_bin(name, L, o):
    d = (L.o(o) - L.ref).pow(2).sum(-1); n = L.ref.pow(2).sum(-1)
    bins.setdefault(name, []).append([float(d[(RI >= a) & (RI < b)].sum() / n[(RI >= a) & (RI < b)].sum()) for a, b in BIN])
def main():
    t0 = time.time(); H = ex.hadamard(D).float()
    for l in range(28):
        for a in ("tune0", "tune1"):
            L = Lay(l, a); _, mk, mv = maps(l); muk, _m = centred(L, l, a, mk, mv); k = L.k - muk; V = {}
            for b in (2, 3, 4, 5, 6):
                j, sv = encode(L.v, b); V[b] = decode(j, sv, b, b, False)
                for nm, x in (("", L.k), (" centred", k)):
                    i, s = encode(x, b); o = L.soft(L.sc(decode(i, s, b, b, False))) @ V[b][:, None]; add(f"uniform {b},{b}{nm}", L, o, D * b / 4 + 8)
                    if b == 4: by_bin(f"uniform 4{nm}", L, o)
            i, s = encode(k, 4); f, c = L.sc(decode(i, s, 4, 4, False)), L.sc(decode(i, s, 4, 2))
            def go(first, name, e, scan, row):
                p0 = L.soft(first); sel = (p0 > 2.**-e).any(1, keepdim=True); S = sel.expand_as(p0); p = L.soft(torch.where(S, f, first)); n = sel[:, 0].sum(-1)
                o = (p * S) @ V[4][:, None] + (p * ~S).sum(-1, keepdim=True) * tailmean(L, sel)
                add(f"{name}|{e}", L, o, float(((scan + n * row + 512) / T).mean()), float((n / T).mean()), float((scan / T).mean())); return o
            for e in (6, 7, 8, 9): by_bin(f"K2+2c V4|{e}", L, go(c, "K2+2c V4", e, T * 36, 100))
            qx = L.qr @ H; kx = k @ H; mx = (muk @ H).squeeze(1); N, Ni = (H.T @ mk[0]).double(), (H.T @ mk[1].transpose(-1, -2)).double()
            dg = lambda N, n: torch.einsum("hij,hjk,hik->hi", N, torch.from_numpy(MOM[f"L{l:02d}_{n}"]).double(), N).float()
            S2 = dg(N, "k"); var = torch.maximum(S2 - mx**2, .05 * S2); order = (var * dg(Ni, "q")).argsort(-1, descending=True)
            g = lambda x: x.gather(-1, order.view(8, *([1] * (x.dim() - 2)), D).expand(x.shape))
            qx, kx, var = g(qx), g(kx), g(var); x = kx / var.sqrt()[:, None]; ts = x.square().mean(-1, keepdim=True).sqrt(); x = x / ts
            st, cen, di = fixed(4); idx = torch.clamp(torch.floor(x / st), -8, 7).long() + 8; kt = [None] + [cen[t][idx >> (4 - t)] * ts * var.sqrt()[:, None] for t in range(1, 5)]
            imp = (qx.square().sum(1) * var[:, None]).unflatten(-1, (32, 4)).sum(-1) * SC**2
            for q in (5, 6, 7, 8):
                t = sum(((imp * (di[z - 1] - di[z])) > 4 * 2.**-q).float() for z in range(1, 5)); tt = t.repeat_interleave(4, -1)[:, None]
                sc = sum(L.sc2(qx * (tt == z), kt[z]) for z in range(1, 5)); sc[..., 0] = L.s[..., 0] - (L.qr * muk[:, None]).sum(-1) * SC
                for e in (7, 8, 9): go(sc, f"plane scan th{q} + row copy", e, T * (t.sum(-1) / 2 + SB) + 256, 136)
        print(l, round(time.time() - t0), flush=True); (HERE / "run5.json").write_text(json.dumps(res)); (HERE / "run5_bins.json").write_text(json.dumps(bins))
if __name__ == "__main__": main()
