"What survives when (a) the encoder remembers only the errors of the last B tokens, (b) the reader keeps the newest W tokens exact."
from run3 import *
import feed as fe, joint as jo
BUF = (4, 16, 64)
def score(t, uk, uv, W):
    k, v = uk @ t.lay.m.ik.transpose(-1, -2), uv @ t.lay.m.iv.transpose(-1, -2); k, v = k.clone(), v.clone(); k[:, 0], v[:, 0] = t.k[:, 0], t.v[:, 0]
    q = t.q.unflatten(0, (8, 2)); new = (torch.arange(t.n)[:, None] - torch.arange(t.n)) < W
    x = torch.where(new, q @ t.k[:, None].transpose(-1, -2), q @ k[:, None].transpose(-1, -2)) / math.sqrt(128)
    p = torch.softmax(x.masked_fill(MASK[:t.n, :t.n], -math.inf), -1); y = (p * ~new) @ v[:, None] + (p * new) @ t.v[:, None]
    y = y.flatten(0, 1).transpose(0, 1).flatten(1)[256:] @ t.lay.o.T; r = t.ref[256:]
    return float((y - r).square().sum() / r.square().sum())
def band(p, B): return p * ((torch.arange(p.shape[-1])[:, None] - torch.arange(p.shape[-1])) <= B)
def planVB(t, ph, beta, prof, own, f0, B):
    "planV with every weight on tokens older than B set to zero"
    g = t.lay.g[..., None, None]; x = t.uv; f = feats(t, prof, "V", ph)
    S = band(torch.einsum("hk,hkts->hts", beta[:, :5], f), B); Q, C = S, S @ x
    dh, dx = ph.diagonal(dim1=-2, dim2=-1), t.p.diagonal(dim1=-2, dim2=-1); al = (dh * dh * g[..., 0]).sum(1); rho = ((dh - dx) * dh * g[..., 0]).sum(1) / al.clamp(min=1e-9)
    pl, xl = band(ph.tril(-1), B), band(t.p.tril(-1), B)
    Q = Q + beta[:, 5, None, None] * (pl * g).sum(1); C = C + beta[:, 5, None, None] * ((xl * g).sum(1) @ x) - beta[:, 6, None, None] * rho[..., None] * x
    if own:
        gg = g * dh[..., None] / al.clamp(min=1e-9)[:, None, :, None]; w = (al / (al + f0[:, None]))[..., None]
        Q = w * (pl * gg).sum(1) + (1 - w) * Q; C = w * ((xl * gg).sum(1) @ x - rho[..., None] * x) + (1 - w) * C
    return Q, C
def main4():
    fold = sys.argv[1]; LAY = [(9 * j) % 28 for j in range(28)] if len(sys.argv) < 3 else list(map(int, sys.argv[2].split(","))); f = HERE / f"run4_{fold}.json"; data = json.loads(f.read_text()) if f.exists() else {}
    caps = json.loads((HERE / f"run3_{fold}.json").read_text())
    for i in LAY:
        if str(i) in data or str(i) not in caps: continue
        t0 = time.time(); lay = Lay(fold, i); T = [Text(lay, n, i) for n in FOLDS[fold]]; te = T.pop(); r = {}; rt = lay.m.root
        prof = fitV(lay, T, None); G, f0 = headmetric(lay, T, False); Ga, _ = headmetric(lay, T, True); bk, _ = regress(lay, T, prof, "K"); fk = f0K(T)
        met = {o: (lambda z: (z[0], dense(z[1])))(roots(M)) for o, M in ((0, G), (1, Ga))}
        for b in (2, 3):
            kq = [feed(t.uk, b, R=rt) for t in T]; k0, v0 = feed(te.uk, b, R=rt), feed(te.uv, b); fit = T[-1]
            wt = lambda t, u: rows(t.q, u @ lay.m.ik.transpose(-1, -2)); sg = lambda y, u: ((y - u)[:, 1:].square().sum((1, 2)) / u[:, 1:].square().sum((1, 2))).sqrt()
            sv, sk = sg(feed(fit.uv, b), fit.uv), sg(kq[-1], fit.uk); bz = fitz(lay, T, kq, prof, b)
            A = {"KV": (k0, v0)}
            for own, rd in ((0, "own"), (1, "all")):
                Rh, Bk = met[own]; cv, ck = caps[str(i)][f"cap@{b}_{rd}"]; S, _ = planK(te, bk, prof, own, fk)
                for B in (*BUF, 512):
                    Sb = band(S, B); k1 = feed(te.uk, b, Sb, Sb @ te.uk, ck * sk, rt)
                    A[f"KVall-{rd}-{B}"] = k1, feed(te.uv, b, *planVB(te, wt(te, k1), bz, prof, own, f0, B), cv * sv, Rh, Bk)
            for n, a in A.items():
                for W in (0, 1, 16, 64): r[f"{n}@{b}_W{W}"] = score(te, *a, W)
        data[str(i)] = r; f.write_text(json.dumps(data)); print(i, "%.0fs" % (time.time() - t0), json.dumps({k: round(v * 1e3, 2) for k, v in r.items()}), flush=True)
if __name__ == "__main__": main4()
