"python blind.py predict | measure | table : settings that nobody ran before, tune1 (fold 1), layers 3 9 15 21 27; predictions are saved first"
from theory import *
import time
L = (3, 9, 15, 21, 27); rng = np.random.default_rng(5); RND = np.linalg.qr(rng.normal(size=(D, D)))[0]
V = {"b.05": (.05, .01, None), "b-.05": (-.05, .01, None), "b.5 (flat weight)": (.5, .01, None), "b.35": (.35, .01, None), "ridge .003": (.05, .003, None), "ridge .0003": (.05, .0003, None), "b.1 ridge .001": (.1, .001, None),
     "no mixing (W diagonal)": (.05, .01, "eye"), "random rotation": (.05, .01, "rnd"), "equal pivots": (.05, .01, "rot"), "order reversed": (.05, .01, "rev"), "equal pivots b.15": (.15, .01, "rot"), "white, plain rounding": (.05, None, None)}
def setup(f, beta, ridge, how):
    M = bmap(f, beta)[0]
    if how in ("eye", "rnd"): M = (np.eye(D) if how == "eye" else RND) @ HAD.T @ M
    if how == "rev": M = M[:, ::-1]
    if how == "rot": inv = np.linalg.inv(M); M = adv.equal_pivots(adv.ridged(inv.transpose(0, 2, 1) @ f.H @ inv, ridge)).transpose(0, 2, 1) @ M
    return M
def get(i):
    f = Fold(1, i); m = f.m.astype(np.float64); f.H = m.transpose(0, 2, 1) @ f.W.astype(np.float64) @ m; return f
if sys.argv[1] == "predict":
    p = {}
    for i in L:
        f = get(i); x = f.k[:, 1:].astype(np.float64); own = x.transpose(0, 2, 1) @ x / x.shape[1]
        for tag, C_ in (("fit", f.ck.astype(np.float64)), ("own", own)):
            b0 = layer(C_, f.H, dict(base=(f.m.astype(np.float64), .1)))
            for n, (beta, ridge, how) in V.items():
                r = layer(C_, f.H, dict(x=(setup(f, beta, ridge or .01, how), ridge or .01)))
                for b in "23": p[f"{n}|{b}|{i}|{tag}"] = {k: r[f"x|{b}"]["rnd" if ridge is None else k] / b0[f"base|{b}"]["fb" if ridge is None or k == "fb" else k] for k in ("fb", "f2")}
    assert not (ME / "blind_measured.json").exists(); (ME / "blind_predicted.json").write_text(json.dumps(p)); print("saved", time.ctime())
elif sys.argv[1] == "measure":
    q = {}
    for i in L:
        f = get(i); inv0 = f.m.transpose(0, 2, 1); b0 = {b: f.wmse(adv.enc(f, b)) for b in (2, 3)}
        for n, (beta, ridge, how) in V.items():
            M = setup(f, beta, ridge or .01, how); inv = np.linalg.inv(M); W = inv.transpose(0, 2, 1) @ f.H @ inv; u = (f.k[:, 1:] @ M.transpose(0, 2, 1)).astype(np.float32)
            for b in (2, 3):
                y = encode(u, np.eye(D)[None].repeat(8, 0), b, ridge=0.) if ridge is None else adv.enc(f, b, u=u, W=W, ridge=ridge)
                q[f"{n}|{b}|{i}"] = f.wmse((y @ inv.transpose(0, 2, 1) @ inv0).astype(np.float32)) / b0[b]
    (ME / "blind_measured.json").write_text(json.dumps(q)); print("measured", time.ctime())
else:
    p, q = (json.loads((ME / f"blind_{n}.json").read_text()) for n in ("predicted", "measured"))
    for b in "23":
        rows = []
        for n in V:
            g = lambda h: np.exp(np.mean([np.log(h(i)) for i in L])); rows.append([g(lambda i: q[f"{n}|{b}|{i}"])] + [g(lambda i: p[f"{n}|{b}|{i}|{t}"][k]) for t, k in (("own", "fb"), ("fit", "fb"), ("own", "f2"))])
            print(b, f"{n:24}", "measured %.3f | feedback model own %.3f fit %.3f | ideal finite-rate %.3f" % tuple(rows[-1]))
        x = np.log(np.array(rows)); k = [j for j, n in enumerate(V) if "rounding" not in n]; print("   correlation of logs: own %.2f fit %.2f ideal %.2f" % tuple(np.corrcoef(x[k, 0], x[k, j])[0, 1] for j in (1, 2, 3)))
