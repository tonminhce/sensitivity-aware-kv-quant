"""Test 3: a latent z_j (r numbers per token for the WHOLE model) predicts every Key (before RoPE) and Value; tcqw codes the residuals, closed loop.
python t3.py main|swap [layers] ; arms below. Fit texts only for means, basis, maps, W. Token 0 exact in every arm."""
import json, re, sys, time, numpy as np, torch
from pathlib import Path
from types import SimpleNamespace as NS
import offline_real as o, t1
pa = o.pa; HERE = Path(__file__).parent; F = "swap" if "swap" in sys.argv else "main"; NAMES = o.NAMES
T = [128, 128, 512, 512]; cut = np.cumsum([0] + [n - 1 for n in T]); nf = cut[3]; ANG = np.outer(np.arange(512), t1.F)
def rot(k): c, s = np.cos(ANG[: k.shape[1]]), np.sin(ANG[: k.shape[1]]); x, y = k[..., :64], k[..., 64:]; return np.concatenate([x * c - y * s, y * c + x * s], -1).astype(np.float32)  # noqa: E702
def gram(kind):
    f = HERE / f"gram_{F}_{kind}.npy"
    if not f.exists():
        G = 0
        for l in range(28):
            k, v = t1.tensors(l, NAMES)
            for x, on in ((k, kind == "L"), (v, True)):
                if on: x = t1.cen(x, nf); G = G + (x @ x.T) / (x[:nf] ** 2).sum() * nf
        np.save(f, G)
    return np.load(f).astype(np.float64)
CACHE = {}
def operator(kind, r, bits, fit):
    """H [tokens, fit tokens]: prediction of all tokens = H (X_fit - mean). Test rows use the stored latent (`bits` per number, static scale);
    fit rows are cross-fitted in 8 blocks so that the residual statistics (maps, W) are not in-sample."""
    if (kind, r, bits, fit) in CACHE: return CACHE[kind, r, bits, fit]
    G = gram(kind); H = np.zeros((cut[4], nf)); idx = np.arange(nf)[-fit:]  # fit = number of fitting tokens used
    def project(rows, at, quant):
        w, U = np.linalg.eigh(G[np.ix_(at, at)]); w, U = w[::-1][:r].clip(1e-9), U[:, ::-1][:, :r]; L = U / np.sqrt(w); Z = G[np.ix_(rows, at)] @ L
        if quant: s = np.abs(G[np.ix_(at, at)] @ L).max(0) * 1.25 / (2 ** (bits - 1) - .5) if bits > 4 else (w / len(at)) ** .5 * {4: .335, 3: .586, 2: .996}[bits]; n = 2 ** (bits - 1); Z = (np.clip(np.floor(Z / s), -n, n - 1) + .5) * s
        H[np.ix_(rows, at)] = Z @ L.T
    for part in np.array_split(np.arange(nf), 8): project(part, np.setdiff1d(idx, part), False)
    project(np.arange(nf, cut[4]), idx, True); CACHE[kind, r, bits, fit] = H; return H
def predict(l, texts, arm):
    "arm = kind r [q bits] [n fit tokens]; kind M: means only, V: latent of the Values for the Values, L: latent of K and V for both. -> per text (Key prediction after RoPE, Value prediction)"
    kind = arm[0]; r, bits, fit = int(re.match(r"\w(\d+)", arm)[1]), int((re.search(r"q(\d+)", arm) or [0, 8])[1]), int((re.search(r"n(\d+)", arm) or [0, nf])[1])
    ks = [t1.unrot(x[1][0].numpy())[:, 1:] for x in texts]; vs = [x[2][0].numpy()[:, 1:] for x in texts]; P, out = [], []
    cat = lambda xs: np.concatenate(xs, 1).transpose(1, 0, 2).reshape(cut[4], 1024).astype(np.float64)  # noqa: E731
    for X, on in ((cat(ks), kind == "L"), (cat(vs), kind in "LV")):
        mu = X[nf - fit:nf].mean(0); P.append(mu + (operator(kind, r, bits, fit) @ (X[:nf] - mu) if on and r else np.zeros((cut[4], 1))))
    for i in range(4):
        k, v = (np.concatenate([np.zeros((8, 1, 128)), p[cut[i]:cut[i + 1]].reshape(-1, 8, 128).transpose(1, 0, 2)], 1).astype(np.float32) for p in P)
        out.append((rot(k), v))
    return out
def run(l, arms, bits=(2, 3)):
    KEYS = {}
    fake = o.Layer(l); texts = fake.text; row = {}
    ref = None
    for arm in arms:
        pred = None
        if arm == "tcqw0": pred = [(np.zeros(x[1][0].shape, np.float32),) * 2 for x in texts]
        elif arm != "tcqw": pred = predict(l, texts, arm)
        if pred: fake.text = [(q, k - torch.from_numpy(a)[None], v - torch.from_numpy(b)[None]) for (q, k, v), (a, b) in zip(texts, pred)]; [x[c].__setitem__((slice(None), slice(None), 0), 0) for x in fake.text for c in (1, 2)]
        model = NS(model=fake); stats = pa.statistics(model, [[0], [1], [2]], "cpu"); pa.fit_maps(model, None, stats, 512, "cpu")
        q, k, v = texts[3]; fake.text = texts
        def out(k, v): fake.text = [(q, k, v)]; y = fake(torch.zeros(1, 1, dtype=torch.long))[256:]; fake.text = texts; return y  # noqa: E702
        pa.P.arm = None; ref = out(k, v) if ref is None else ref
        for b in bits:
            h = []
            for side, x in enumerate((k, v)):
                if side == 0 and arm[0] == "V" and "n" not in arm and b in KEYS: h.append(KEYS[b]); continue  # same Keys as M0
                p = torch.from_numpy(pred[3][side])[None] if pred else 0
                h.append(torch.cat([x[:, :, :1], (pa.ours("tcqw", (x - p)[:, :, 1:], b, side, l) + (p[:, :, 1:] if pred else 0))], 2))
            if arm == "M0": KEYS[b] = h[0]
            for n, a in (("kv", h), ("k", (h[0], v)), ("v", (k, h[1]))): row[f"{arm} {n} {b}"] = float((out(*a) - ref).pow(2).sum() / ref.pow(2).sum())
    return row
def table(d, base="tcqw"):
    arms = sorted({n.split()[0] for r in d.values() for n in r}, key=lambda a: (a[0] != "t", a[0], len(a), a))
    for n in ("kv", "k", "v"):
        for b in (2, 3):
            print(f"{F} {n} {b} bits, {len(d)} layers")
            for a in arms:
                r = [z for z in d.values() if f"{a} {n} {b}" in z]
                x, w = (np.log([z[f"{c} {n} {b}"] for z in r]) for c in (a, base)); print(f"  {a:9}{1e3*np.exp(x.mean()):8.2f}  ratio {np.exp((x-w).mean()):.3f} [{np.exp((x-w).min()):.2f},{np.exp((x-w).max()):.2f}] better {(x<w).sum()}/{len(r)}")
if __name__ == "__main__":
    arms = sys.argv[2].split(","); ls = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 and sys.argv[3][0].isdigit() else [(9 * j) % 28 for j in range(28)]
    f = HERE / f"t3c_{F}.json"; d = json.loads(f.read_text()) if f.exists() else {}
    with torch.no_grad():
        for l in ls:
            todo = [a for a in arms if f"{a} kv 2" not in d.get(str(l), {})]
            if todo: t0 = time.time(); d[str(l)] = {**d.get(str(l), {}), **run(l, todo)}; f.write_text(json.dumps(d)); print(l, round(time.time() - t0, 1), flush=True)
    table({k: v for k, v in d.items() if int(k) in ls})
