"""All layers, both tune articles, every 4th query row from 67 on. Frontier: output error against bytes read per token and KV head."""
from core import *
import time
RI = torch.arange(67, 512, 4); NR = len(RI); T = (RI + 1).float()
SB = 4
# relative distortion of a b-bit mid-rise code after t planes, unit-variance Gaussian, fixed range
CR = {1: .8*2, 2: 1.0*2, 3: 1.46*2/1.25, 4: 2.68, 5: 3.0, 6: 3.4, 7: 3.7, 8: 4.0}  # half range in sigmas: near the optimal uniform quantizer
_G = torch.randn(1 << 18, generator=torch.Generator().manual_seed(2))
_F = {}
def fixed(b):
    """(step, list over t of centroids, list over t of distortions) of the fixed-range code with b bits"""
    if b not in _F:
        if b == 0: _F[b] = (1., [torch.zeros(1)], [1.]); return _F[b]
        s = CR[b] / 2 ** (b - 1); i = torch.clamp(torch.floor(_G / s), -2 ** (b - 1), 2 ** (b - 1) - 1).long() + 2 ** (b - 1)
        cen, dis = [torch.zeros(1)], [1.]
        for t in range(1, b + 1):
            j = i >> (b - t); n = torch.zeros(2 ** t).index_add_(0, j, torch.ones_like(_G)); m = torch.zeros(2 ** t).index_add_(0, j, _G) / n.clamp(min=1)
            m = (m - m.flip(0)) / 2; cen.append(m); dis.append(float((_G - m[j]).pow(2).mean()))
        _F[b] = (s, cen, dis)
    return _F[b]

class Lay(Layer):
    def __init__(self, l, a):
        super().__init__(l, a); self.id = [l, a]
        self.s = self.s[:, :, RI]; self.p = self.p[:, :, RI]; self.m = self.mask[RI]; self.qr = self.q[:, :, RI]; self.q2 = self.qn2[:, :, RI]
        self.ref = self.o(self.p @ self.v[:, None]); self.n = float(self.ref.pow(2).sum())
        self.hn = None
    def o(self, x): return (x @ self.winv.transpose(-1, -2)[:, None]).permute(2, 0, 1, 3).reshape(NR, 2048) @ self.wo.T
    def soft(self, s): return torch.softmax(s.masked_fill(self.mask if s.shape[2] == 512 else self.m, -torch.inf), -1)
    def sc(self, k): return (self.qr @ k[:, None].transpose(-1, -2)) * SC
    def rel(self, x): return float((self.o(x) - self.ref).pow(2).sum()) / self.n

res = {}
def add(name, L, o, by, frac=None, kb=None):
    res.setdefault(name, []).append([*L.id, L.rel(o), by, frac, kb])

def tailmean(L, sel):
    u = sel.float(); cum = L.v.cumsum(1)[:, RI][:, None]; rest = (T[None, None, :, None] - u.sum(-1, keepdim=True)).clamp(min=1)
    return (cum - u @ L.v[:, None]) / rest

def vread(L, p, V, thr, tiers, by_k, name, bv=4, w=None):
    """Values: depth t per token with p^2 (D(prev) - D(t)) / bits > thr; tail mass times the running mean of the unread tokens"""
    imp = p.pow(2).amax(1, keepdim=True) if w is None else p.pow(2).amax(1, keepdim=True) * w
    depth, last = torch.zeros_like(imp), (0, 1.)
    for t in tiers:
        d = V["d"][t]; depth = torch.where(imp * (last[1] - d) / (t - last[0]) > thr, torch.full_like(imp, t), depth); last = (t, d)
    depth = depth.masked_fill(L.m, 0); sel = depth > 0
    o = sum((p * (depth == t)) @ V[t][:, None] for t in tiers)
    o = o + (p * ~sel).sum(-1, keepdim=True) * tailmean(L, sel)
    vb = (depth * D / 8 + SB * sel).sum(-1)[:, 0]
    add(name, L, o, float(((by_k + vb + 512) / T).mean()), float((sel.sum(-1)[:, 0] / T).mean()), float((by_k / T).mean()))

def pick(a, dis, theta):
    """planes per channel: a [...,C], dis [C][t]; plane t is read while its gain exceeds theta"""
    t = torch.zeros_like(a)
    for k in range(1, dis.shape[1]): t = t + ((a * (dis[:, k - 1] - dis[:, k])) > theta)
    return t

def budget_theta(a, dis, mean):
    lo, hi = torch.full(a.shape[:-1] + (1,), -60.), torch.full(a.shape[:-1] + (1,), 20.)
    for _ in range(30):
        m = (lo + hi) / 2; over = pick(a, dis, m.exp()).mean(-1, keepdim=True) > mean; lo = torch.where(over, m, lo); hi = torch.where(over, hi, m)
    return hi.exp()

def planes(L, k, q, b, group=0):
    """per-channel fixed-range code with b[h,c] bits and one scale per token. Returns prefix decodes k_t, distortion table"""
    sig = L.sig if q is None else None
def main():
    t0 = time.time(); H = ex.hadamard(D).float(); out = HERE / "run2.json"
    for l in range(28):
        for a in ("tune0", "tune1"):
            L = Lay(l, a); V = {}
            i, s = encode(L.v, 4)
            for t in (1, 2, 3, 4): V[t] = decode(i, s, 4, t); 
            V["d"] = {t: table(4, t)[1] * 0.1122 for t in (1, 2, 3, 4)}  # step^2 -> relative (0.0098/0.0875)
            K = {}
            for b in (2, 3, 4, 5, 6):
                i, s = encode(L.k, b); K[b] = L.sc(decode(i, s, b, b)); j, sv = encode(L.v, b); vb = decode(j, sv, b, b)
                add(f"uniform {b}", L, L.soft(K[b]) @ vb[:, None], D * b / 4 + 2 * SB)
                if b == 4:
                    K[4, 2] = L.sc(decode(i, s, 4, 2)); K[4, 1] = L.sc(decode(i, s, 4, 1)); K[4, 3] = L.sc(decode(i, s, 4, 3))
            THR = [4.**-e for e in (4, 5, 6, 7, 8, 9, 10)]
            for thr in THR:
                e = round(-math.log(thr, 4)); byk = T * (D / 2 + SB)
                vread(L, L.soft(K[4]), V, thr, (4,), byk.expand(8, NR), f"K4 all, V4 selected|{e}")
                vread(L, L.soft(K[4]), V, thr, (2, 4), byk.expand(8, NR), f"K4 all, V 0/2/4|{e}")
                for c in (1, 2, 3):
                    p0 = L.soft(K[4, c]); sel = (p0.pow(2).amax(1, keepdim=True) * .1 > thr).expand_as(p0) & ~L.m   # refine Keys at the point where V reaches full depth
                    p = L.soft(torch.where(sel, K[4], K[4, c])); by = T * (D * c / 8 + SB) + sel[:, 0].sum(-1) * D * (4 - c) / 8
                    vread(L, p, V, thr, (4,), by, f"K{c}+{4-c}, V4 selected|{e}")
                    if c == 2: vread(L, p, V, thr, (2, 4), by, f"K2+2, V 0/2/4|{e}")
            # ReadKV-like at W=4: Hadamard basis, planes per channel by (q_c)^2 (equal variances), Values per token by p^2, fixed budgets
            i, s = encode(L.k, 4); dis = torch.tensor([1.] + [V["d"][t] for t in (1, 2, 3, 4)]).expand(D, 5)
            imp = L.qr.pow(2).sum(1)
            for R in (.5, 1, 1.5, 2, 3):
                t = pick(imp, dis, budget_theta(imp, dis, R)); sc = sum((L.qr * (t == d)[:, None]) @ decode(i, s, 4, d)[:, None].transpose(-1, -2) for d in (1, 2, 3, 4)) * SC
                p = L.soft(sc); av = p.pow(2).sum(1).masked_fill(L.m, 0)
                dv = torch.zeros_like(av); lo, hi = torch.full((8, NR, 1), -60.), torch.zeros(8, NR, 1)
                for _ in range(30):
                    m = (lo + hi) / 2; x = pick(av, dis[:1].expand(512, 5), m.exp()).sum(-1, keepdim=True) > R * T[None, :, None]; lo = torch.where(x, m, lo); hi = torch.where(x, hi, m)
                dv = pick(av, dis[:1].expand(512, 5), hi.exp())[:, None]; sel = dv > 0
                o = sum((p * (dv == d)) @ V[d][:, None] for d in (1, 2, 3, 4)) + (p * ~sel).sum(-1, keepdim=True) * tailmean(L, sel)
                byk = T * (t.sum(-1) / 8 + SB); by = byk + (dv * D / 8 + sel * SB).sum(-1)[:, 0] + 512
                add(f"ReadKV-like W4|{R}", L, o, float((by / T).mean()), float((sel.sum(-1)[:, 0] / T).mean()), float((byk / T).mean()))
        print(l, round(time.time() - t0), flush=True); out.write_text(json.dumps(res))
if __name__ == "__main__": main()
