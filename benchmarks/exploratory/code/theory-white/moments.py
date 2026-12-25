"predictions for every layer from bigdata: Key covariance before RoPE (mean removed), Query moment q2. python moments.py FROM TO | table"
from theory import *
from floor import f1
B = ME.parent / "bigdata"; p = ME / "moments.json"
if "table" not in sys.argv:
    out = json.loads(p.read_text()) if p.exists() else {}
    ang = np.arange(512)[:, None] * 1e6 ** (-np.arange(64) / 64); co, si = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    for i in range(int(sys.argv[1]), int(sys.argv[2])):
        k = np.load(B / f"fit_k_L{i:02d}.npy", mmap_mode="r"); s, mu, n = np.zeros((8, D, D)), np.zeros((8, D)), 0
        for w in range(0, 32, 2):
            x = np.asarray(k[w], np.float32); x = np.concatenate([x[..., :64] * co + x[..., 64:] * si, -x[..., :64] * si + x[..., 64:] * co], -1)[:, 1:]  # RoPE undone, token 0 out
            s += x.transpose(0, 2, 1) @ x; mu += x.sum(1); n += x.shape[1]
        q = np.load(B / f"q2_L{i:02d}.npy").astype(np.float64); H_ = q[0::2] + q[1::2]; C_ = s / n - np.einsum("hi,hj->hij", mu / n, mu / n); r = {}
        r["pred"] = layer(C_, H_, maps(C_, H_)); l = np.array([np.sort(np.maximum(np.linalg.eigvals(C_[h] @ H_[h]).real, 0)) for h in range(8)]); g = np.maximum(l, 1e-6 * l.mean())
        am, gm = np.sqrt(g).mean(1), np.exp(.5 * np.log(g).mean(1)); r["half_gap_bits"] = np.log2(am / gm).mean()  # bits lost by the balanced map under the ideal search; plain rounding on it loses twice this
        r["gap_white_round_bits"] = (.5 * np.log2(g.mean(1) / gm**2)).mean(); r["mean_share"] = float(((mu / n) ** 2).sum() / (np.trace(s / n, axis1=1, axis2=2).sum()))
        for R in (2.25, 3.25):
            t = [f1(x, R) for x in g]; cut = [(np.minimum(x, th).sum()) for x, th in zip(g, g[:, -1])]; lo = []
            for x in g:
                a, z = -80., np.log(x.max())
                for _ in range(60): m_ = (a + z) / 2; a, z = (m_, z) if (.5 * np.log2(np.maximum(x / np.exp(m_), 1))).mean() > R else (a, m_)
                lo.append((x < np.exp(a)).mean())
            r[f"below_water_{R}"] = float(np.mean(lo)); r[f"white_f2_over_f1_{R}"] = float(np.mean([f2(np.maximum(x, 1e-12), np.ones(D), R) / f1(x, R) for x in g]))
        out[str(i)] = r; p.write_text(json.dumps(out)); print(i, flush=True)
else:
    d = json.loads(p.read_text()); a = lambda f_: np.array([f_(v) for v in d.values()]); q = lambda x: "%.3f [%.3f..%.3f]" % (np.median(x), x.min(), x.max())
    for k in [k for k in next(iter(d.values())) if k != "pred"]: print(k, q(a(lambda v: v[k])))
    for b in "23":
        for n in ("wush", "diag_white", "white"): print(b, n, {k: q(a(lambda v: v["pred"][f"{n}|{b}"][k] / v["pred"][f"base|{b}"][k])) for k in ("rnd", "hi", "f2", "fb")})
