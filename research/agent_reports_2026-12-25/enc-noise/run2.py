from joint import *
fold = sys.argv[1]; LAY = [(9 * j) % 28 for j in range(28)] if len(sys.argv) < 3 else list(map(int, sys.argv[2].split(","))); f = HERE / f"run2_{fold}.json"; data = json.loads(f.read_text()) if f.exists() else {}
for i in LAY:
    if str(i) in data: continue
    t0 = time.time(); lay = Lay(fold, i); T = [Text(lay, n, i) for n in FOLDS[fold]]; te = T.pop(); r = {}
    prof = fitV(lay, T, None); G, f0 = headmetric(lay, T, False); Rh, B, Ra = roots(G); Ga, _ = headmetric(lay, T, True); Rh1, B1, Ra1 = roots(Ga)
    for b in (2, 3):
        def key(t): u = t.uk.clone(); u[:, 1:] = code(t.uk[:, 1:], b, lay.m.root); return u
        kq = [key(t) for t in T]; k0 = key(te); v0 = te.uv.clone(); v0[:, 1:] = code(te.uv[:, 1:], b)
        ph = rows(te.q, k0 @ lay.m.ik.transpose(-1, -2))
        b0 = fitz(lay, T, [None] * len(T), prof, b, False); bs = fitz(lay, T, kq, prof, b, False); bz = fitz(lay, T, kq, prof, b)
        vm = te.uv.clone(); vm[:, 1:] = code(te.uv[:, 1:], b, Ra)
        arms = dict(K=(k0, None), V=(None, v0), Vm=(None, vm), Vs=(None, encodeV(te, b, None, b0, prof)), Vj=(None, encodeV(te, b, None, None, None, Rh, B)), Vjs=(None, encodeV(te, b, None, b0, prof, Rh, B)),
            Vjso=(None, encodeV(te, b, None, b0, prof, Rh, B, True, f0)),
            KV=(k0, v0), KVs=(k0, encodeV(te, b, ph, bs, prof)), KVz=(k0, encodeV(te, b, ph, bz, prof)), KVjz=(k0, encodeV(te, b, ph, bz, prof, Rh, B)), KVjzo=(k0, encodeV(te, b, ph, bz, prof, Rh, B, True, f0)))
        for n, a in arms.items():
            for rd, x in te.score(*a).items(): r[f"{n}@{b}_{rd}"] = x
    data[str(i)] = r; f.write_text(json.dumps(data)); print(i, "%.0fs" % (time.time() - t0), json.dumps({k: round(v * 1e3, 2) for k, v in r.items()}), flush=True)
