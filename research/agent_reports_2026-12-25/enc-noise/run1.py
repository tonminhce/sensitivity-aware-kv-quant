from feed import *
fold = sys.argv[1]; LAY = range(28) if len(sys.argv) < 3 else map(int, sys.argv[2].split(",")); f = HERE / f"run1_{fold}.json"; data = json.loads(f.read_text()) if f.exists() else {}
for i in LAY:
    if str(i) in data: continue
    t0 = time.time(); lay = Lay(fold, i); T = [Text(lay, n, i) for n in FOLDS[fold]]; te = T.pop(); r = {}
    prof = fitV(lay, T, None); bv, gv = regress(lay, T, prof, "V"); bk, gk = regress(lay, T, prof, "K"); r["fitgain"] = [float(gv), float(gk)]
    # stationary filter alone: best single coefficient on the profile
    Sv = torch.einsum("hk,hkts->hts", bv, feats(te, prof, "V")); Sk = torch.einsum("hk,hkts->hts", bk, feats(te, prof, "K"))
    for b in (2, 3):
        k0, v0 = te.uk.clone(), te.uv.clone(); k0[:, 1:], v0[:, 1:] = code(te.uk[:, 1:], b, lay.m.root), code(te.uv[:, 1:], b)
        v1, k1 = encode(te.uv, b, None, Sv), encode(te.uk, b, lay.m.root, Sk)
        for n, a in dict(KV=(k0, v0), K=(k0, None), V=(None, v0), Vs=(None, v1), Ks=(k1, None), KVs=(k1, v1)).items():
            for rd, x in te.score(*a).items(): r[f"{n}@{b}_{rd}"] = x
    data[str(i)] = r; f.write_text(json.dumps(data)); print(i, "%.0fs" % (time.time() - t0), json.dumps({k: (round(v * 1e3, 2) if not isinstance(v, list) else v) for k, v in r.items()}), flush=True)
