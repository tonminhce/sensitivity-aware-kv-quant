"ridge eps of the covariance inside the white map, Keys BEFORE RoPE, mean removed; maps from fit_k (16,352 tokens), scored on test_k. predict | measure | table"
from theory import *
B = ME.parent / "bigdata"; ang = np.arange(512)[:, None] * 1e6 ** (-np.arange(64) / 64); co, si = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
unrope = lambda x: np.concatenate([x[..., :64] * co + x[..., 64:] * si, -x[..., :64] * si + x[..., 64:] * co], -1)[:, 1:]
def cov(p, ws, mu=None):
    k = np.load(p, mmap_mode="r"); s, m, n = 0., 0., 0
    for w in ws: x = unrope(np.asarray(k[w], np.float32)); s, m, n = s + (x.transpose(0, 2, 1) @ x).astype(float), m + x.sum(1).astype(float), n + x.shape[1]
    s, m = s / n, m / n; o = lambda a, b: np.einsum("hi,hj->hij", a, b)
    return (s - o(m, m), m) if mu is None else s - o(m, mu) - o(mu, m) + o(mu, mu)
L, EPS, res = (0, 5, 9, 14, 18, 23, 27), (.01, .003, .001, .0003, .0001, .00001), {}
out = ME / f"eps_{sys.argv[1]}.json"
if sys.argv[1] != "table":
    for i in L:
        c, mu = cov(B / f"fit_k_L{i:02d}.npy", range(32)); q = np.load(B / f"q2_L{i:02d}.npy").astype(float); H_ = q[0::2] + q[1::2]; f = type("F", (), dict(ck=c, cq=H_))
        T = cov(B / f"test_k_L{i:02d}.npy", range(10), mu); x = unrope(np.asarray(np.load(B / f"test_k_L{i:02d}.npy", mmap_mode="r")[3], np.float32)) - mu[:, None].astype(np.float32)
        ms = {"tdiag": (bmap(f, .25, diag=True)[0], .1), "wush": (bmap(f, .25)[0], .1), **{str(e): (bmap(f, .05, e)[0], .01) for e in EPS}}
        if sys.argv[1] == "predict":
            r = layer(T, H_, ms); res.update({f"{k}|{i}": v for k, v in r.items()})
        else:
            for n, (M, r) in ms.items():
                inv = np.linalg.inv(M); u = (x @ M.transpose(0, 2, 1)).astype(np.float32); W = inv.transpose(0, 2, 1) @ H_ @ inv
                for b in (2, 3):
                    for tag, A, rr in (("search", W, r), ("round", np.eye(D)[None].repeat(8, 0), 0.)):
                        e = adv.enc(None, b, u=u, W=A, ridge=rr) - u; res[f"{n}|{b}|{i}|{tag}"] = float(np.einsum("hni,hij,hnj->", e, W, e, optimize=True))
    out.write_text(json.dumps(res)); print(sys.argv[1], "saved", __import__("time").ctime())
else:
    p, q = (json.loads((ME / f"eps_{n}.json").read_text()) for n in ("predict", "measure")); g = lambda h: np.exp(np.mean([np.log(h(i)) for i in L]))
    for b in "23":
        for n in ["wush"] + [str(e) for e in EPS]:
            P = lambda k: g(lambda i: p[f"{n}|{b}|{i}"][k] / p[f"tdiag|{b}|{i}"][k]); m = [q[f"{n}|{b}|{i}|search"] / q[f"tdiag|{b}|{i}|search"] for i in L]
            print(b, f"{n:7}", "search: measured %.3f (%.2f..%.2f) | fb %.3f f2 %.3f hi %.3f || rounding: measured %.3f predicted %.3f" % (g(lambda i: q[f"{n}|{b}|{i}|search"] / q[f"tdiag|{b}|{i}|search"]), min(m), max(m), P("fb"), P("f2"), P("hi"), g(lambda i: q[f"{n}|{b}|{i}|round"] / q[f"tdiag|{b}|{i}|round"]), P("rnd")))
