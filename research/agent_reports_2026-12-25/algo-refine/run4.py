"""Keys centred, Values not. Token 0 exact in the plane arms (fixed channel ranges clip the sink). Block means for the tail."""
from run3 import *
import run2
res = run2.res
def blockmean(L, sel, p, B=64):
    """tail mass per block of 64 tokens times the plain mean of the Values of that block (stored once per block)"""
    n = 512 // B; vb = L.v.reshape(8, n, B, D); cum = vb.cumsum(2); cnt = torch.arange(1, B + 1).view(1, 1, B, 1)
    w = (p * ~sel).reshape(8, 2, NR, n, B).sum(-1); last = RI // B
    m = vb.mean(2)[:, None].expand(8, NR, n, D).clone()
    for r in range(NR): m[:, r, last[r]] = cum[:, last[r], RI[r] % B] / (RI[r] % B + 1)
    return torch.einsum("hgrn,hrnd->hgrd", w, m)
def main():
    t0 = time.time(); H = ex.hadamard(D).float()
    for l in range(28):
        for a in ("tune0", "tune1"):
            L = Lay(l, a); _, mk, mv = maps(l); muk, _m = centred(L, l, a, mk, mv)
            j, sv = encode(L.v, 4); V4 = decode(j, sv, 4, 4); j, sv = encode(L.v, 5); V5 = decode(j, sv, 5, 5); k = L.k - muk
            sc = {}
            for b in (2, 3, 4, 5):
                i, s = encode(k, b); sc[b, b] = L.sc(decode(i, s, b, b))
                if b == 4:
                    for c in (1, 2, 3): sc[4, c] = L.sc(decode(i, s, 4, c))
                i, s = encode(L.k, b); sc["raw", b] = L.sc(decode(i, s, b, b))
            add("K3 V5", L, L.soft(sc["raw", 3]) @ V5[:, None], 136); add("K3c V5", L, L.soft(sc[3, 3]) @ V5[:, None], 136)
            add("K4 V4", L, L.soft(sc["raw", 4]) @ V4[:, None], 136); add("K4c V4", L, L.soft(sc[4, 4]) @ V4[:, None], 136)
            for c in (1, 2, 3, 4):
                p0 = L.soft(sc[4, c])
                for e in (5, 6, 7, 8, 9, 10):
                    if c != 2 and e not in (7, 8, 9): continue
                    sel = (p0 > 2.**-e).any(1, keepdim=True); S = sel.expand_as(p0); p = L.soft(torch.where(S, sc[4, 4], sc[4, c])); n = sel[:, 0].sum(-1)
                    by = T * (D * c / 8 + SB) + n * (D * (4 - c) / 8 + 68) + 512; fr = float((n / T).mean()); hd = (p * S) @ V4[:, None]
                    add(f"K{c}+{4-c}c V4|{e}", L, hd + (p * ~S).sum(-1, keepdim=True) * tailmean(L, sel), float((by / T).mean()), fr, D * c / 8 + SB)
                    if c == 2: add(f"K2+2c V4 blockmean|{e}", L, hd + blockmean(L, sel, p), float(((by - 512) / T).mean()) + 4, fr, 36.)
                    if c == 2 and e in (7, 8): add(f"K2+2c V4 no refine|{e}", L, (p0 * S) @ V4[:, None] + (p0 * ~S).sum(-1, keepdim=True) * tailmean(L, sel), float(((by - n * 32) / T).mean()), fr, 36.)
            qx = L.qr @ H; kx = k @ H; mx = (muk @ H).squeeze(1); N, Ni = (H.T @ mk[0]).double(), (H.T @ mk[1].transpose(-1, -2)).double()
            dg = lambda N, n: torch.einsum("hij,hjk,hik->hi", N, torch.from_numpy(MOM[f"L{l:02d}_{n}"]).double(), N).float()
            S2 = dg(N, "k"); var = torch.maximum(S2 - mx**2, .05 * S2); lam = var * dg(Ni, "q"); order = lam.argsort(-1, descending=True)
            g = lambda x: x.gather(-1, order.view(8, *([1] * (x.dim() - 2)), D).expand(x.shape))
            qx, kx, var, lam = g(qx), g(kx), g(var), g(lam); x = kx / var.sqrt()[:, None]; ts = x.square().mean(-1, keepdim=True).sqrt(); x = x / ts
            LL = lam.unflatten(-1, (32, 4)).sum(-1); full = torch.tensor([fixed(b)[2][b] for b in range(9)])
            for mean in (3, 4):
                bits = pick(LL, full.expand(32, 9), budget_theta(LL, full.expand(32, 9), mean)).long(); kt = torch.zeros(9, 8, 512, D); dis = torch.zeros(8, 32, 9)
                for b in range(9):
                    st, cen, di = fixed(b); h = 2 ** max(b - 1, 0); idx = torch.clamp(torch.floor(x / st), -h, h - 1).long() + h
                    w = (bits == b).repeat_interleave(4, -1)[:, None]; dis += (bits == b)[..., None] * torch.tensor([di[min(t, b)] for t in range(9)])
                    for t in range(1, 9):
                        u = min(t, b)
                        if u: kt[t] += w * cen[u][idx >> (b - u)]
                kt = kt * ts * var.sqrt()[:, None]
                def scores(tt):
                    s = sum(L.sc2(qx * (tt == z), kt[z]) for z in range(1, 9)); s[..., 0] = L.s[..., 0] - (L.qr * muk[:, None]).sum(-1) * SC; return s
                kb = D * float(bits.float().mean()) / 8 + SB
                add(f"channel bits K{mean} V4 (tok0 exact)", L, L.soft(scores(torch.full((8, 1, 1, D), 8))) @ V4[:, None], kb + 68)
                imp = (qx.square().sum(1) * var[:, None]).unflatten(-1, (32, 4)).sum(-1) * SC**2
                for q, es in ((5, (6, 7)), (6, (7,)), (7, (7, 8)), (8, (8,)), (9, (8, 9)), (10, (9,))):
                    t = torch.zeros_like(imp)
                    for z in range(1, 9): t = t + (imp * (dis[:, None, :, z - 1] - dis[:, None, :, z]) > 4 * 2.**-q)
                    p = L.soft(scores(t.repeat_interleave(4, -1)[:, None])); byk = T * (t.sum(-1) / 2 + SB) + 256
                    for e in es:
                        sel = (p > 2.**-e).any(1, keepdim=True); o = (p * sel) @ V4[:, None] + (p * ~sel).sum(-1, keepdim=True) * tailmean(L, sel); n = sel[:, 0].sum(-1)
                        add(f"planes K{mean} V4 th{q}|{e}", L, o, float(((byk + n * 68 + 512) / T).mean()), float((n / T).mean()), float((byk / T).mean()))
        print(l, round(time.time() - t0), flush=True); (HERE / "run4.json").write_text(json.dumps(res))
if __name__ == "__main__": main()
