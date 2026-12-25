"predictions against the measured weighted errors of enc-search (search) and against plain rounding measured here. python compare.py FOLD FROM TO"
from theory import *
fold, a, b_ = map(int, sys.argv[1:4]); p = ME / f"cmp{fold}.json"; out = json.loads(p.read_text()) if p.exists() else {}
for i in range(a, b_):
    f = Fold(fold, i); m = f.m.astype(np.float64); H_ = m.transpose(0, 2, 1) @ f.W.astype(np.float64) @ m
    ms = maps(f.ck, f.cq, f.m, f.mw); ms["white"] = (bmap(f, .05, .003)[0], .01); ms["diag_white"] = (bmap(f, 0., diag=True)[0], .03)
    r = layer(f.ck.astype(np.float64), H_, ms)
    if fold == 1 and i % 3 == 0:  # plain rounding on every map, same trellis and bytes
        for n, (M, _) in ms.items():
            inv = np.linalg.inv(M); u = (f.k[:, 1:] @ M.transpose(0, 2, 1)).astype(np.float32)
            for b in (2, 3):
                y = encode(u, np.eye(D)[None].repeat(8, 0), b, ridge=0.0) @ (m @ inv).transpose(0, 2, 1).astype(np.float32)
                r[f"{n}|{b}"]["m_rnd"] = f.wmse(y)
    out[str(i)] = r; p.write_text(json.dumps(out)); del f
