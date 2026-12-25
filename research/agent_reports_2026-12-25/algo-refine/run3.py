"""One threshold tau: S = {tokens with coarse probability > tau for a Query head of the group}. Centring, plane scans, bound checks, growth of |S|."""
from run2 import *
import run2
res = run2.res; stat = {}
OTHER = {"tune0": "tune1", "tune1": "tune0"}
_CAL = torch.randn(1)
def centred(L, l, a, mk, mv):
    _, k, v = load(l, OTHER[a]); return (k @ mk[0].transpose(-1, -2))[:, 1:].mean(1, keepdim=True), (v @ mv[0].transpose(-1, -2))[:, 1:].mean(1, keepdim=True)
def main():
    t0 = time.time(); H = ex.hadamard(D).float()
    for l in range(28):
        for a in ("tune0", "tune1"):
            L = Lay(l, a); _, mk, mv = maps(l); muk, muv = centred(L, l, a, mk, mv); tag = f"{l},{a}"
            sc, C, V, sg = {}, {}, {}, {}
            for name, k, v in (("", L.k, L.v), ("c", L.k - muk, L.v - muv)):
                for b in (2, 3, 4, 6):
                    i, s = encode(k, b); j, sv = encode(v, b); V[b, name] = decode(j, sv, b, b) + (muv if name else 0)
                    sc[b, b, name] = L.sc(decode(i, s, b, b))
                    if b >= 4: sc[b, 2, name] = L.sc(decode(i, s, b, 2)); sg[b, name] = SC * (L.q2 * table(b, 2)[1]).sqrt() * s[:, None].transpose(-1, -2)
                    add(f"uniform {b}{name}", L, L.soft(sc[b, b, name]) @ V[b, name][:, None], D * b / 4 + 2 * SB)
                    if name: add(f"uniform {b} Kc", L, L.soft(sc[b, b, name]) @ V[b, ""][:, None], D * b / 4 + 2 * SB)
                for b in (4, 6):
                    p0 = L.soft(sc[b, 2, name])
                    for e in (5, 6, 7, 8, 9, 10):
                        sel = (p0 > 2.**-e).any(1, keepdim=True); S = sel.expand_as(p0); p = L.soft(torch.where(S, sc[b, b, name], sc[b, 2, name]))
                        n = sel[:, 0].sum(-1); by = T * 36 + n * (D * (b - 2) / 8 + D * b / 8 + SB) + 512
                        head = (p * S) @ V[b, name][:, None]; pt = (p * ~S).sum(-1, keepdim=True); run = tailmean(L, sel)
                        fr = float((n / T).mean()); o = head + pt * run
                        add(f"K2+{b-2} V{b} S{name}|{e}", L, o, float((by / T).mean()), fr, 36.)
                        if name and b == 4: add(f"K2+2 V4 Sc static mean|{e}", L, head + pt * muv[:, None], float(((by - 512) / T).mean()), fr, 36.)
                        if name == "c" and b == 4:
                            r = stat.setdefault(e, {"n": {}, "miss": [], "ratio": [], "ptail": []})
                            r["n"][tag] = n.tolist(); r["ptail"].append(float(pt.mean()))
                            if e == 8:
                                g2 = sg[4, name].square(); r["miss"].append([float((L.p * ((L.p > 2 * 2.**-e) & ~(p0 * torch.exp(z * g2.sqrt()) > 2.**-e))).sum(-1).mean()) for z in (0, 1, 2)] + [float(((p0 * torch.exp(z * g2.sqrt()) > 2.**-e) & ~L.m).float().sum(-1).div(T).mean()) for z in (0, 1, 2)])
                                op = L.p @ L.v[:, None]; v2 = L.v.square().sum(-1)[:, None, None]; dv = v2 - 2 * op @ L.v[:, None].transpose(-1, -2) + op.square().sum(-1, keepdim=True)
                                f2 = g2 * table(4, 4)[1] / table(4, 2)[1]; dq = (V[4, name] - L.v).square().sum(-1)[:, None, None]
                                dm = v2 - 2 * run @ L.v[:, None].transpose(-1, -2) + run.square().sum(-1, keepdim=True)
                                pred = (p.square() * torch.where(S, f2 * dv + dq, dm + g2 * dv)).masked_fill(L.m, 0).sum(-1); act = (o - op).square().sum(-1)
                                x = (act / pred).sqrt().flatten(); r["ratio"].append([float((act.sum() / pred.sum()).sqrt())] + [float(x.quantile(y)) for y in (.5, .95)])
            # plane scan: raw diag channels (Hadamard undone), static bits per group of 4 channels, planes read per query
            qx = L.qr @ H; kx = (L.k - muk) @ H; mx = (muk @ H).squeeze(1)
            S2 = torch.einsum("hij,hjk,hik->hi", (H.T @ mk[0]).double(), torch.from_numpy(MOM[f"L{l:02d}_k"]).double(), (H.T @ mk[0]).double()).float()
            Q2 = torch.einsum("hij,hjk,hik->hi", (H.T @ mk[1].transpose(-1, -2)).double(), torch.from_numpy(MOM[f"L{l:02d}_q"]).double(), (H.T @ mk[1].transpose(-1, -2)).double()).float()
            var = torch.maximum(S2 - mx**2, .05 * S2); lam = var * Q2; order = lam.argsort(-1, descending=True)
            g = lambda x: x.gather(-1, order.view(8, *([1] * (x.dim() - 2)), D).expand(x.shape))
            qx, kx, var, lam = g(qx), g(kx), g(var), g(lam); x = kx / var.sqrt()[:, None]; ts = x.square().mean(-1, keepdim=True).sqrt(); x = x / ts
            LL = lam.unflatten(-1, (32, 4)).sum(-1); full = torch.tensor([fixed(b)[2][b] for b in range(9)])
            for mean in (2, 3, 4):
                bits = pick(LL, full.expand(32, 9), budget_theta(LL, full.expand(32, 9), mean)).long()
                kt = torch.zeros(9, 8, 512, D); dis = torch.zeros(8, 32, 9)
                for b in range(9):
                    st, cen, di = fixed(b); idx = torch.clamp(torch.floor(x / st), -2 ** max(b - 1, 0), 2 ** max(b - 1, 0) - 1).long() + 2 ** max(b - 1, 0)
                    w = (bits == b).repeat_interleave(4, -1)[:, None]; dis += (bits == b)[..., None] * torch.tensor([di[min(t, b)] for t in range(9)])
                    for t in range(1, 9):
                        u = min(t, b)
                        if u: kt[t] += w * cen[u][idx >> (b - u)]
                kt = kt * ts * var.sqrt()[:, None]
                byv = D * mean / 8 + SB; p = L.soft(L.sc2(qx, kt[8])); add(f"channel bits K{mean}, V{mean}c", L, p @ V[mean, "c"][:, None], D * float(bits.float().mean()) / 8 + SB + byv)
                add(f"channel bits K{mean}, V4c", L, p @ V[4, "c"][:, None], D * float(bits.float().mean()) / 8 + SB + 68)
                if mean == 2: continue
                imp = (qx.square().sum(1) * var[:, None]).unflatten(-1, (32, 4)).sum(-1) * SC**2     # [8, rows, 32]
                for q in (5, 7, 9, 11):
                    t = torch.zeros_like(imp)
                    for z in range(1, 9): t = t + (imp * (dis[:, None, :, z - 1] - dis[:, None, :, z]) > 4 * 2.**-q)
                    tt = t.repeat_interleave(4, -1)[:, None]; p = L.soft(sum(L.sc2(qx * (tt == z), kt[z]) for z in range(1, 9))); byk = T * (t.sum(-1) / 2 + SB)
                    for e in (6, 8, 10):
                        if (q, e) not in ((5, 6), (7, 6), (7, 8), (9, 8), (9, 10), (11, 10), (11, 8)): continue
                        sel = (p > 2.**-e).any(1, keepdim=True); o = (p * sel) @ V[4, "c"][:, None] + (p * ~sel).sum(-1, keepdim=True) * tailmean(L, sel)
                        n = sel[:, 0].sum(-1); add(f"planes K{mean} V4 th{q}|{e}", L, o, float(((byk + n * 68 + 512) / T).mean()), float((n / T).mean()), float((byk / T).mean()))
        print(l, round(time.time() - t0), flush=True); (HERE / "run3.json").write_text(json.dumps(res)); (HERE / "run3_stat.json").write_text(json.dumps(stat))
Lay.sc2 = lambda self, q, k: (q @ k[:, None].transpose(-1, -2)) * SC
if __name__ == "__main__": main()
