from joint import *
A_ = lambda a: None if a is None else np.ascontiguousarray(a.numpy().astype(np.float32))
def feed(x, bits, Q=None, C=None, cap=None, R=None, B=None):
    a = A_(x); y = np.empty_like(a); arr = [A_(z) for z in (R, B, C, Q, cap)]; r, b, c, q, k = [None if z is None else fp(z) for z in arr]
    SO.feed(a.shape[0], a.shape[1], 128, bits, r, b, fp(table(bits)), fp(table(bits + 1)), fp(a), c, q, k, fp(y)); return torch.from_numpy(y)
def dense(Bk):
    B = torch.zeros(1024, 1024)
    for h in range(1, 8): B[128 * h:128 * h + 128, :128 * h] = Bk[h]
    return B
def planV(t, ph, beta, prof, own, f0):
    "Q, C of the feedback for Values; own: the reader uses the code of the newest token for its own Query"
    g = t.lay.g[..., None, None]; x = t.uv
    S = torch.einsum("hk,hkts->hts", beta[:, :5], feats(t, prof, "V", ph)); Q, C = S, S @ x
    dh, dx = ph.diagonal(dim1=-2, dim2=-1), t.p.diagonal(dim1=-2, dim2=-1); al = (dh * dh * g[..., 0]).sum(1); rho = ((dh - dx) * dh * g[..., 0]).sum(1) / al.clamp(min=1e-9)
    if beta.shape[1] > 5:
        Q = Q + beta[:, 5, None, None] * (ph.tril(-1) * g).sum(1); C = C + beta[:, 5, None, None] * ((t.p.tril(-1) * g).sum(1) @ x) - beta[:, 6, None, None] * rho[..., None] * x
    if own:
        gg = g * dh[..., None] / al.clamp(min=1e-9)[:, None, :, None]; w = (al / (al + f0[:, None]))[..., None]
        Q = w * (ph.tril(-1) * gg).sum(1) + (1 - w) * Q; C = w * ((t.p.tril(-1) * gg).sum(1) @ x - rho[..., None] * x) + (1 - w) * C
    return Q, C
def planK(t, beta, prof, own, f0):
    S = torch.einsum("hk,hkts->hts", beta, feats(t, prof, "K"))
    if own:
        o = 0; oo = 0
        for h in range(2):
            v, m = t.vt[:, h], t.ot[:, h]; a = t.p[:, h]; d = a.diagonal(dim1=-2, dim2=-1)
            x = v @ v.transpose(-1, -2) - (v @ m.transpose(-1, -2)).transpose(-1, -2) - (v * m).sum(-1)[..., None] + m.square().sum(-1)[..., None]
            o = o + d[..., None] * a.tril(-1) * x; oo = oo + d * d * (v - m).square().sum(-1)
        w = (oo / (oo + f0[:, None]))[..., None]; S = w * o / oo.clamp(min=1e-12)[..., None] + (1 - w) * S
    return S, S @ t.uk
def f0K(texts): return sum(((far(t.p).square().sum(-2) * (t.vt - t.ot).square().sum(-1)).sum(1)[:, 1:].mean(1) for t in texts)) / len(texts)
def main():
    fold = sys.argv[1]; LAY = [(9 * j) % 28 for j in range(28)] if len(sys.argv) < 3 else list(map(int, sys.argv[2].split(","))); f = HERE / f"run3_{fold}.json"; data = json.loads(f.read_text()) if f.exists() else {}
    for i in LAY:
        if str(i) in data: continue
        t0 = time.time(); lay = Lay(fold, i); T = [Text(lay, n, i) for n in FOLDS[fold]]; te = T.pop(); r = {}
        prof = fitV(lay, T, None); G, f0 = headmetric(lay, T, False); Ga, _ = headmetric(lay, T, True); bk, _ = regress(lay, T, prof, "K"); fk = f0K(T)
        met = {}
        for own, M in ((0, G), (1, Ga)): a, b_, c = roots(M); met[own] = a, dense(b_), c
        for b in (2, 3):
            rt = lay.m.root; kq = [feed(t.uk, b, R=rt) for t in T]; k0 = feed(te.uk, b, R=rt); v0 = feed(te.uv, b)
            wt = lambda t, u: rows(t.q, u @ lay.m.ik.transpose(-1, -2)); ph = wt(te, k0); fit = T[-1]; pf = wt(fit, kq[-1])
            sg = lambda t, y, u: ((y - u)[:, 1:].square().sum((1, 2)) / u[:, 1:].square().sum((1, 2))).sqrt()
            sv, sk = sg(fit, feed(fit.uv, b), fit.uv), sg(fit, kq[-1], fit.uk)
            b0, bs, bz = fitz(lay, T, [None] * len(T), prof, b, False), fitz(lay, T, kq, prof, b, False), fitz(lay, T, kq, prof, b)
            A = dict(K=(k0, None), V=(None, v0), KV=(k0, v0))
            for own, rd in ((0, "own"), (1, "all")):
                Rh, B, Ra = met[own]; best = lambda fn: min((0.5, 1.0, 2.0, 4.0), key=lambda c: fn(c)[rd])
                q, c = planV(fit, pf, bz, prof, own, f0); cv = best(lambda z: fit.score(kq[-1], feed(fit.uv, b, q, c, z * sv, Rh, B)))
                q, c = planK(fit, bk, prof, own, fk); ck = best(lambda z: fit.score(feed(fit.uk, b, q, c, z * sk, rt), None)); r[f"cap@{b}_{rd}"] = [cv, ck]
                P0, Ps, Pz = planV(te, te.p, b0, prof, own, f0), planV(te, ph, bs, prof, own, f0), planV(te, ph, bz, prof, own, f0); s = cv * sv
                FULL = fold == "tune1"
                if FULL: A[f"Vm {rd}"] = None, feed(te.uv, b, R=Ra); A[f"Vj {rd}"] = None, feed(te.uv, b, R=Rh, B=B)
                A[f"Vs {rd}"] = None, feed(te.uv, b, *P0, s); A[f"Vjs {rd}"] = None, feed(te.uv, b, *P0, s, Rh, B)
                k1 = feed(te.uk, b, *planK(te, bk, prof, own, fk), ck * sk, rt); A[f"Ks {rd}"] = k1, None
                
                if FULL: A[f"KVj {rd}"] = k0, A[f"Vj {rd}"][1]; A[f"KVs {rd}"] = k0, feed(te.uv, b, *Ps, s)
                A[f"KVz {rd}"] = k0, feed(te.uv, b, *Pz, s); A[f"KVjz {rd}"] = k0, feed(te.uv, b, *Pz, s, Rh, B)
                A[f"KVall {rd}"] = k1, feed(te.uv, b, *planV(te, wt(te, k1), bz, prof, own, f0), s, Rh, B)
            for n, a in A.items():
                n, _, only = n.partition(" ")
                for rd, x in te.score(*a).items():
                    if only in ("", rd): r[f"{n}@{b}_{rd}"] = x
                    elif n in ("KVall", "KVjz"): r[f"{n}x@{b}_{rd}"] = x  # encoder made for the other reader
        data[str(i)] = r; f.write_text(json.dumps(data)); print(i, "%.0fs" % (time.time() - t0), json.dumps({k: round(v * 1e3, 2) if not isinstance(v, list) else v for k, v in r.items()}), flush=True)
if __name__ == "__main__": main()
