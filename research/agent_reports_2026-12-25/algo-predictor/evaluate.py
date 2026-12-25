"""index: noise tables -> eta2.pkl | lomo: leave-one-model-out on ex6 | freeze: frozen_params.json + predictions for ex9 (never opens ex9)"""
import sys, json, pickle, time, csv, numpy as np, torch
import eta as E, kv_alloc_diagnostic as kd
from eta import R, TAG, QZ, HAD, scalars, moments, sh, ex
np.set_printoptions(precision=2, linewidth=200, suppress=True)
B9 = (2, 3, 4, 5, 6, 8); BI = [B9.index(b) for b in kd.BITS]; Q = list(QZ); MS = list(TAG); SHORT = dict(zip(Q, ("paper", "mid", "rot", "diag")))
rank = lambda x: np.argsort(np.argsort(x)); sp = lambda a, b: float(np.corrcoef(rank(np.asarray(a)), rank(np.asarray(b)))[0, 1])
steady = False

def tokens(x, T=128, seed=0):
    t = kd.draw(x, T, seed)
    if steady: t = np.where((x / x.sum(-1, keepdims=True) > .05)[..., None, :], np.abs(t), t)
    return t

def roundtrip(name, x, w, side):
    if name == "kivi": return lambda t, b: ex.kivi(torch.from_numpy(t), b, side).numpy()
    kind, code, clip = QZ[name]; h = {"none": None, "rot": np.ones_like(x), "diag": (sh(w) / sh(x)) ** .25}[kind]
    def f(t, b):
        ex.S.code, ex.S.clip = code, clip
        y = t if h is None else (t * h[..., None, :]) @ HAD.T
        y = ex.quant(torch.from_numpy(y), b).numpy()
        return y if h is None else y @ HAD / h[..., None, :]
    return f

def index():
    global steady
    P = "../realdata/tune0_L%02d_%s.npy"; phi = []
    own = np.arange(512)[:, None] // 64 == np.arange(512)[None] // 64
    for i in range(28):
        K, Qr = (np.load(P % (i, n)).astype(np.float32) for n in "kq")
        a = torch.softmax(torch.from_numpy(Qr @ np.repeat(K, 2, 0).transpose(0, 2, 1) / 128 ** .5).masked_fill(torch.ones(512, 512).triu(1).bool(), -1e9), -1).numpy() ** 2
        phi.append((a * ~own).sum() / a.sum())
    phi = float(np.mean(phi)); print("share of sum a^2 outside the own 64-token block (Qwen3-1.7B, 512 tokens)", round(phi, 3))
    steady = True; out = {"phi": phi}
    for m, mode in [(m, "est") for m in MS] + [("qwen3-1.7b", "true")]:
        q, k, v, w = moments(m, mode); g = int(np.load(f"feat_{m}.npz")["g"]); s = scalars(m); tk, tv = tokens(k), tokens(v)
        sig = (w * v).sum(-1).mean(1)[:, None]; r = {"gamma": s["grad_k_norm_kvmix"] ** 2 / s["P2_Q_rms"] ** 2, "share": (k.max(-1) / k.sum(-1)).mean(1)}
        for n in Q + ["kivi"]:
            fk, fv = roundtrip(n, k, q, 0), roundtrip(n, v, w, 1)
            r[n] = (np.stack([kd.noise(tk, q / g, fk, b).mean(1) / 128 for b in B9], 1), np.stack([kd.noise(tv, w, fv, b).mean(1) for b in B9], 1) / sig,
                    np.stack([kd.noise(tk, np.ones_like(q), fk, b).mean(1) / 128 for b in B9], 1))
        out[m, mode] = r
    pickle.dump(out, open("eta2.pkl", "wb"))

def load():
    I = pickle.load(open("eta2.pkl", "rb")); D, A, AL = {}, {}, {}
    for m in MS:
        d = json.load(open(R + f"benchmarks/exploratory/ex6_{m}.json")); A[m] = {a: np.array(v) for a, v in d["arms"].items()}; AL[m] = d["allocations"]
        for n in Q: D[m, n] = np.array([[[c[str(b)] for b in kd.BITS] for c in r] for r in d["measured"][n]])
    return I, D, A, AL
best_mode = lambda m: (m, "true") if m == "qwen3-1.7b" else (m, "est")
BUD = (2.5, 3.0, 3.5, 4.0)

def predict(I, m, n, p, bi=BI, mode=None, scale=1.):
    r = I[mode or best_mode(m)]; return kd.sensitivities(r["gamma"], r[n][0][:, bi], r[n][1][:, bi], 128, p) * scale

def Ssum(D, bits): return sum(D[i, s, kd.BITS.index(b)] for i, x in enumerate(bits) for s, b in enumerate(x) if b != 16)

def cells(D, A, AL, m, n, budgets=BUD):
    fp = A[m]["16,16:none,none"]; L = len(D[m, n])
    for x in budgets:
        us = [(A[m][f"{a},{b}:{n}"], (a, b)) for a, b in kd.UNIFORM[x] if f"{a},{b}:{n}" in A[m]]
        u, sp_ = min(us, key=lambda t: t[0].mean()); dp = A[m][f"dp{x:g}:{n}"]; z = u - dp
        yield dict(model=m, quantizer=SHORT[n], bits=x, split=sp_, gain=z.mean(), half=2.069 * z.std(ddof=1) / 24 ** .5, Nu=(u - fp).mean(), Nd=(dp - fp).mean(),
                   Su=Ssum(D[m, n], [sp_] * L), Sd=Ssum(D[m, n], AL[m][f"dp{x:g}:{n}"]), n=n)

def fit(I, D, A, AL, train, quants=Q):
    best = None
    X = [(m, n, s, I[best_mode(m)]["gamma"][:, None] * 64, I[best_mode(m)][n][s][:, BI], D[m, n][:, s]) for m in train for n in quants for s in (0, 1)]
    for es in np.r_[np.logspace(0, 3, 31)]:
        res = [np.log(np.maximum(d, 1e-7) / (g * e / (1 + (e / es if s == 0 else 0)))) for _, _, s, g, e, d in X]
        k = np.mean(np.concatenate([r.ravel() for r in res])); sse = sum(((r - k) ** 2).sum() for r in res)
        if best is None or sse < best[0]: best = sse, k, es, res
    _, k, es, res = best
    grp = {}
    for (m, n, *_), r in zip(X, res): grp.setdefault((m, n), []).append(r[:, :3].mean(1))
    grp = {a: np.concatenate(v) for a, v in grp.items()}
    c = [c for m in train for n in quants for c in cells(D, A, AL, m, n, BUD + (5.0,))]
    pts = np.array([(c_[a], max(c_[b], 1e-9)) for c_ in c for a, b in (("Su", "Nu"), ("Sd", "Nd"))]); ok = (pts[:, 0] > .01) & (pts[:, 1] > .003); bm = None
    for nm in (8., 12., 16., 24., 48.):
        y = np.log(pts[:, 1] / np.maximum(1 - pts[:, 1] / nm, .02)); q, a = np.polyfit(np.log(pts[ok, 0]), y[ok], 1)
        pr = np.exp(a) * pts[:, 0] ** q; e = np.log(pts[:, 1]) - np.log(pr / (1 + pr / nm)); s = (e[ok] ** 2).sum()
        if bm is None or s < bm[0]: bm = s, a, q, nm, e
    _, a, q, nm, e = bm; pe = e.reshape(-1, 2)[ok.reshape(-1, 2).all(1)]
    return dict(ln_kappa=float(k), eta_sat=float(es), sd_tensor=float(np.mean([v.std() for v in grp.values()])), sd_model=float(np.std([v.mean() for v in grp.values()])),
                ln_A=float(a), p=float(q), N_max=float(nm), sd_map=float(e[ok].std()), map_corr=float(np.clip(np.corrcoef(pe.T)[0, 1], 0, .95)))

amgm = lambda w: float(np.mean(w) / np.exp(np.mean(np.log(np.maximum(w, 1e-12)))))

def lomo():
    I, D, A, AL = load(); rows, tens = [], []
    for m in MS:
        tr = [x for x in MS if x != m]; p = fit(I, D, A, AL, tr); print(m, {k: round(v, 2) for k, v in p.items()}); s = scalars(m); r = I[best_mode(m)]
        for n in Q:
            t = predict(I, m, n, p); pq = fit(I, D, A, AL, tr, [x for x in Q if x != n]); tq = predict(I, m, n, pq); d = D[m, n]
            for b in (1, 2):
                l = np.log(t[:, :, b] / np.maximum(d[:, :, b], 1e-7)); K = d[:, 0, b]; w = r["gamma"] * s["P2_Q_rms"] ** 2
                tens.append(dict(model=m, q=SHORT[n], b=kd.BITS[b], ours_K=sp(t[:, 0, b], K), ours_V=sp(t[:, 1, b], d[:, 1, b]), ours_all=sp(t[:, :, b].ravel(), d[:, :, b].ravel()), rq_w=sp(w, K), w_mse=sp(w * r[n][2][:, BI[b]], K),
                                 S_l=sp(s["S_l"], K), crest=sp(s["k_within_outlier"], K), share=sp(r["share"], K), bias=np.exp(np.median(l)), in3=float((abs(l) < np.log(3)).mean()), sd=l.std()))
            for c in cells(D, A, AL, m, n, BUD + (5.0,)):
                o, oq = kd.diagnose(t, c["bits"], p), kd.diagnose(tq, c["bits"], pq); f = lambda S: float(kd.to_nll(S, p)); w4 = d[:, :, 2].ravel()
                Dp = t.reshape(1, -1, 4); jb = kd.allocate(Dp, c["bits"])[1][0]; c["Spred_alloc"] = float(d.reshape(-1, 4)[np.arange(jb.size), jb].sum())
                c.update({k: o[k] for k in ("gain",)} and dict(pred=o["gain"], lo=o["lo"], hi=o["hi"], pred_q=oq["gain"], pred_split=o["split"], point=f(kd.uniform_sums(Dp, c["bits"]).min()) - f(kd.allocate(Dp, c["bits"])[0][0]),
                         ceiling=f(c["Su"]) - f(c["Sd"]), rq_oracle=f(c["Su"]) - f(c["Su"] / amgm(w4)), rq_ratio=amgm(r["gamma"] * s["P2_Q_rms"] ** 2), spread=.5 * np.log2(amgm(w4)), S_l=amgm(s["S_l"] ** 2), crest=float(s["k_within_outlier"].max()),
                         share=float(r["share"].max()), Su_pred=float(kd.uniform_sums(Dp, c["bits"]).min()), regret=f(c["Spred_alloc"]) - f(c["Sd"]), via=f(c["Su"]) - f(c["Spred_alloc"])))
                rows.append(c)
    main = [c for c in rows if c["bits"] < 5]; tau = kd.TAU
    print("\nTENSORS: mean over quantizers x bits 3,4; Spearman within one model and quantizer")
    keys = ("ours_K", "w_mse", "rq_w", "S_l", "crest", "share", "ours_V", "ours_all", "bias", "in3", "sd")
    print("group".ljust(12), *(k.rjust(8) for k in keys))
    for lab, z in [(m, [t for t in tens if t["model"] == m]) for m in MS] + [(q, [t for t in tens if t["q"] == q]) for q in SHORT.values()] + [("all", tens)]: print(lab.ljust(12), *(f"{np.mean([t[k] for t in z]):8.2f}" for k in keys))
    arr = lambda k, z: np.array([c[k] for c in z])
    for c in main:
        o = [x for x in main if x["model"] != c["model"] and x["quantizer"] == c["quantizer"] and x["bits"] == c["bits"]]; c["lookup"] = float(np.median(arr("gain", o))); c["truth"] = c["gain"] > tau
        for k in ("rq_ratio", "S_l", "crest", "share", "spread"):
            z = [x for x in main if x["model"] != c["model"]]; v, y = arr(k, z), arr("gain", z) > tau; th = max(np.r_[v, np.inf], key=lambda q: ((v >= q) == y).mean()); c["d_" + k] = c[k] >= th
        for k in ("pred", "pred_q", "ceiling", "rq_oracle", "lookup"): c["d_" + k] = c[k] > tau
        c["d_always"], c["d_never"] = True, False
    sets = {"all64": main, "paper+mid": [c for c in main if c["quantizer"] in ("paper", "mid")], "rot": [c for c in main if c["quantizer"] == "rot"], "diag": [c for c in main if c["quantizer"] == "diag"], "rot+diag": [c for c in main if c["quantizer"] in ("rot", "diag")]}
    print("\nGAINS: Spearman predicted vs realised nats"); print("predictor".ljust(12), *(k.rjust(10) for k in sets))
    for k in ("pred", "pred_q", "Su_pred", "ceiling", "spread", "Su", "rq_oracle", "rq_ratio", "S_l", "crest", "share", "lookup"): print(k.ljust(12), *(f"{sp(arr(k, z) + 1e-9 * np.arange(len(z)), arr('gain', z)):10.2f}" for z in sets.values()))
    print("cells with 95% interval off zero", {k: int((abs(arr("gain", z)) > arr("half", z)).sum()) for k, z in sets.items()}, "worth it", {k: int(arr("truth", z).sum()) for k, z in sets.items()})
    z = sets["rot+diag"]; print("rot+diag: spread vs log(Nu/Nd)", round(sp(arr("spread", z), np.log(np.maximum(arr("Nu", z), .001) / np.maximum(arr("Nd", z), .001))), 2))
    print("\nDECISION at tau", tau); print("rule".ljust(12), "errors/64 missed false  nats lost by misses | errors rot+diag/32 | per held-out model")
    for k in ("pred", "pred_q", "ceiling", "rq_oracle", "rq_ratio", "spread", "S_l", "crest", "share", "lookup", "always", "never"):
        g = arr("d_" + k, main).astype(bool); y = arr("truth", main); e = g != y; rd = np.isin(arr("quantizer", main), ("rot", "diag"))
        print(k.ljust(12), f"{e.sum():4d} {int((~g & y).sum()):6d} {int((g & ~y).sum()):6d} {arr('gain', main)[~g & y].sum():10.3f} {e[rd].sum():10d}      ", [int(e[arr('model', main) == m].sum()) for m in MS])
    for t2 in (.01, .05): print(" tau", t2, {k: int(((arr(k, main) > t2) != (arr("gain", main) > t2)).sum()) for k in ("pred", "pred_q", "ceiling", "rq_oracle", "lookup")})
    cov = lambda z: f"{np.mean((arr('gain', z) >= arr('lo', z) - .005) & (arr('gain', z) <= arr('hi', z) + .005)):.2f}"; print("80% interval coverage (+-0.005 nat measurement noise)", {k: cov(z) for k, z in sets.items()})
    lr = np.log10(np.maximum(arr("pred", main), .001) / np.maximum(arr("gain", main), .001)); big = arr("gain", main) > tau; print("log10 pred/realised where worth it: median %.2f sd %.2f, within factor 3: %.2f" % (np.median(lr[big]), lr[big].std(), (abs(lr[big]) < np.log10(3)).mean()))
    print("allocation from predicted table, nats via map: mean loss against measured dp", {k: round(float(arr("regret", z).mean()), 3) for k, z in sets.items()}, "share of dp gain kept", {k: round(float(arr("via", z).sum() / arr("ceiling", z).sum()), 2) for k, z in sets.items()})
    print("\ncell table: model quant bits | realised +-half | predicted [lo, hi] | ceiling"); [print(f"{c['model']:11}{c['quantizer']:6}{c['bits']:4} | {c['gain']:7.3f} +-{c['half']:.3f} | {c['pred']:7.3f} [{c['lo']:.3f}, {c['hi']:.3f}] | {c['ceiling']:7.3f}", "" if c["d_pred"] == c["truth"] else "  WRONG") for c in main]
    with open("fig_predicted_vs_realised.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("model quantizer mean_bits uniform_split realised_gain realised_half95 predicted_gain predicted_lo80 predicted_hi80 predicted_gain_unseen_quantizer gain_from_measured_KL ratequant_measured_KL lookup primary".split())
        [w.writerow([c["model"], c["quantizer"], c["bits"], "%d/%d" % c["split"]] + [round(float(c[k]), 5) for k in ("gain", "half", "pred", "lo", "hi", "pred_q", "ceiling", "rq_oracle")] + [round(c["lookup"], 5) if "lookup" in c else "", int(c["bits"] < 5)]) for c in rows]

def real():
    """Qwen3-1.7B: noise of real tokens (tune0, 512 tokens) against noise of tokens drawn from the moments. No KL used."""
    q, k, v, w = moments("qwen3-1.7b", "true"); P = "../realdata/tune0_L%02d_%s.npy"; sig = (w * v).sum(-1).mean(1); I = pickle.load(open("eta2.pkl", "rb")); out = {}
    for n in Q + ["kivi"]:
        r = np.zeros((2, 28, 6))
        for i in range(28):
            for side, (x, c, wt, z) in enumerate(((k, "k", q / 2, 128.), (v, "v", w, sig[i]))):
                t = np.load(P % (i, c)).astype(np.float32); t = t[None] if n == "kivi" else t
                f = roundtrip(n, x[i], (q, w)[side][i], side)
                for j, b in enumerate(B9): y = f(t, b); r[side, i, j] = ((y - t).reshape(-1, 512, 128) ** 2 * wt[i][:, None]).sum(-1).mean() / z
        out[n] = r; syn = np.stack(I["qwen3-1.7b", "true"][n][:2]); l = np.log(syn / r)[..., [0, 1, 2]]
        print(n.ljust(22), "synthetic/real noise at 2,3,4 bits: Key median %.2f sd log %.2f | Value median %.2f sd log %.2f" % (np.exp(np.median(l[0])), l[0].std(), np.exp(np.median(l[1])), l[1].std()))
    pickle.dump(out, open("real_noise.pkl", "wb"))

def more():
    z = [r for r in csv.DictReader(open("fig_predicted_vs_realised.csv")) if r["primary"] == "1"]; F = lambda r, k: float(r[k]); t = kd.TAU
    I, D, A, AL = load(); names = {v: k for k, v in SHORT.items()}; bs = []
    print("three-way advice (80% interval against tau):")
    for lab, sel in (("allocate", lambda r: F(r, "predicted_lo80") > t), ("uniform", lambda r: F(r, "predicted_hi80") < t), ("measure first", lambda r: F(r, "predicted_lo80") <= t <= F(r, "predicted_hi80"))):
        s_ = [r for r in z if sel(r)]; print("  ", lab, len(s_), "cells, worth it in", sum(F(r, "realised_gain") > t for r in s_), "| rot+diag", sum(r["quantizer"] in ("rot", "diag") for r in s_), "worth it", sum(F(r, "realised_gain") > t for r in s_ if r["quantizer"] in ("rot", "diag")))
    for r in z:  # bits saved: where the best-uniform curve (log loss, linear in bits) reaches the loss of dp
        m, n = r["model"], names[r["quantizer"]]; fp = A[m]["16,16:none,none"].mean(); xs, ys = [], []
        for x in BUD: xs.append(x); ys.append(min(A[m][f"{a},{b}:{n}"].mean() for a, b in kd.UNIFORM[x] if f"{a},{b}:{n}" in A[m]) - fp)
        nd = A[m][f"dp{F(r, 'mean_bits'):g}:{n}"].mean() - fp; ys = np.minimum.accumulate(ys); w4 = D[m, n][:, :, 2].ravel()
        bs.append(np.interp(-np.log(max(nd, 1e-3)), -np.log(np.maximum(ys, 1e-3)), xs) - F(r, "mean_bits")); r["spread"] = .5 * np.log2(amgm(w4)); r["Su"] = kd.uniform_sums(D[m, n].reshape(1, -1, 4), F(r, "mean_bits")).min()
    for lab, qs in (("paper+mid", ("paper", "mid")), ("rot", ("rot",)), ("diag", ("diag",)), ("rot+diag", ("rot", "diag"))):
        i = [j for j, r in enumerate(z) if r["quantizer"] in qs and F(r, "mean_bits") < 4]; g = [F(z[j], "realised_gain") for j in i]
        print(lab, len(i), "cells below 4 bits: measured spread vs bits saved", round(sp([z[j]["spread"] + 1e-9 * j for j in i], np.array(bs)[i] + 1e-9 * np.array(i)), 2), "| spread vs nats", round(sp([z[j]["spread"] + 1e-9 * j for j in i], g), 2), "| spread x uniform KL vs nats", round(sp([z[j]["Su"] * (1 - 4. ** -z[j]["spread"]) for j in i], g), 2), "| our prediction vs nats", round(sp([F(z[j], "predicted_gain") for j in i], g), 2))

def freeze():
    import hashlib, glob, os
    I, D, A, AL = load(); RN = pickle.load(open("real_noise.pkl", "rb")); full = fit(I, D, A, AL, MS); syn = I["qwen3-1.7b", "true"]["kivi"]; corr = [float(np.exp(np.median(np.log(syn[s][:, :3] / RN["kivi"][s][:, :3])))) for s in (0, 1)]
    out = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "ex9_files_present_unread": sorted(glob.glob("/private/tmp/claude-501/s/395372284326/scratchpad/ex9/*/*")), "tau": kd.TAU, "params_all_four_models": full, "phi_kivi": I["phi"], "kivi_synthetic_over_real": corr, "predictions": []}
    kd.UNIFORM.update({2.5: [(3, 2)], 3.0: [(3, 3), (4, 2)], 3.5: [(4, 3), (5, 2)], 4.0: [(4, 4), (5, 3)]})  # splits that ex9 runs
    for m in MS:
        p = fit(I, D, A, AL, [x for x in MS if x != m])
        for n in (Q[0], "kivi", Q[2], Q[3]):
            r = dict(I[best_mode(m)])
            if n == "kivi": r["kivi"] = tuple(RN["kivi"]) if m == "qwen3-1.7b" else (r["kivi"][0] / corr[0], r["kivi"][1] / corr[1])
            t = kd.sensitivities(r["gamma"], r[n][0], r[n][1], 128, p) * (I["phi"] if n == "kivi" else 1.)
            for x in BUD: out["predictions"].append(dict(model=m, quantizer=SHORT.get(n, "kivi"), bits=x, arm=("kl" if n == Q[0] else "dp") + f"{x:g}", **diagnose9(t, x, p, kd.BITS if n == Q[0] else B9)))
    out["sha256"] = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in ("evaluate.py", "kv_alloc_diagnostic.py", "eta.py", "eta2.pkl", "real_noise.pkl")}
    json.dump(out, open("frozen_params.json", "w"), indent=1); print({k: v for k, v in out.items() if k not in ("predictions", "sha256")}); [print(*c.values()) for c in out["predictions"] if c["quantizer"] in ("kivi", "diag")]

def test9():
    F = json.load(open("frozen_params.json")); print("rule frozen at", F["frozen_at"], "| opened at", time.strftime("%Y-%m-%d %H:%M:%S")); rows = []
    sha = {f: __import__("hashlib").sha256(open(f, "rb").read()).hexdigest() for f in F["sha256"]}; print("files unchanged since freeze:", sha == F["sha256"])
    for m in MS:
        try: d = json.load(open(f"/private/tmp/claude-501/s/395372284326/scratchpad/ex9/{m}/arms.json"))["rows"]
        except (OSError, ValueError) as e: print(m, "not available:", type(e).__name__); continue
        N = {a: np.array([r[a][1] for r in d]) for a in d[0]}; n = len(d); T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 8: 2.36, 10: 2.26, 12: 2.20}.get(n, 2.2); print(m, n, "articles")
        for c in F["predictions"]:
            if c["model"] != m or f"{c['quantizer']}_{c['arm']}" not in N: continue
            us = [f"{c['quantizer']}_{s}" for s in {2.5: ("3,2",), 3.0: ("3,3", "4,2"), 3.5: ("4,3", "5,2"), 4.0: ("4,4", "5,3")}[c["bits"]] if f"{c['quantizer']}_{s}" in N]
            u = min(us, key=lambda a: N[a].mean()); z = N[u] - N[f"{c['quantizer']}_{c['arm']}"]; c.update(split=u, gain=float(z.mean()), half=float(T95 * z.std(ddof=1) / n ** .5) if n > 1 else float("nan"), Nu=float((N[u] - N["f16"]).mean())); rows.append(c)
            adv = "allocate" if c["lo"] > .02 else "uniform" if c["hi"] < .02 else "measure"
            print(f"{m:11}{c['quantizer']:6}{c['bits']:4} | uniform {u.split('_')[1]} loss {c['Nu']:7.3f} | gain {c['gain']:7.3f} +-{c['half']:.3f} | predicted {c['pred']:7.3f} [{c['lo']:.3f}, {c['hi']:.3f}] {adv:9}", "" if (c["pred"] > .02) == (c["gain"] > .02) else "WRONG")
    for lab, qs in (("kivi", ("kivi",)), ("paper", ("paper",)), ("rot", ("rot",)), ("diag", ("diag",)), ("all", ("kivi", "paper", "rot", "diag"))):
        z = [c for c in rows if c["quantizer"] in qs]
        if len(z) > 3: g, p = np.array([c["gain"] for c in z]), np.array([c["pred"] for c in z]); print(lab, len(z), "cells: Spearman %.2f, wrong decisions %d (missed %d, false %d), inside 80%% interval +-0.005: %d" % (sp(g, p), ((g > .02) != (p > .02)).sum(), ((g > .02) & (p <= .02)).sum(), ((g <= .02) & (p > .02)).sum(), sum(c["lo"] - .005 <= c["gain"] <= c["hi"] + .005 for c in z)))
    json.dump(rows, open("test9.json", "w"), indent=1)

def diagnose9(t, x, p, dp_bits):
    """as kd.diagnose; uniform splits may use 5 bits even when the allocation (paper quantizer) may not"""
    L = len(t); g = np.random.default_rng(0); R_ = 400; T_ = t.reshape(1, 2 * L, 6) * np.exp(p["sd_tensor"] * g.standard_normal((R_, 2 * L, 1)) + p["sd_model"] * g.standard_normal((R_, 1, 1)))
    s = kd.allocate(T_[..., [B9.index(b) for b in dp_bits]], x, dp_bits)[0]; u = kd.uniform_sums(T_, x, B9).min(1)
    c, w = p["sd_map"] * p["map_corr"] ** .5, p["sd_map"] * (1 - p["map_corr"]) ** .5; m = c * g.standard_normal(R_); e = w * (u > 1.02 * s)[:, None] * g.standard_normal((R_, 2))
    z = kd.to_nll(u, p) * np.exp(m + e[:, 0]) - kd.to_nll(s, p) * np.exp(m + e[:, 1]); lo, mid, hi = np.quantile(z, [.1, .5, .9])
    return dict(pred=round(float(mid), 4), lo=round(float(lo), 4), hi=round(float(hi), 4), S_uniform=round(float(np.median(u)), 4), advice="allocate" if mid > kd.TAU else "uniform is enough")

if __name__ == "__main__": [globals()[s]() for s in sys.argv[1:]]
