"""Score-noise index eta_K and Value-noise index eta_V per layer, bit width and quantizer, from channel moments only.
Tokens are drawn from the moments: x_i ~ N(0, m_i), except channels holding > 5 % of the energy, whose size is held fixed.
mode true: diagonals of realdata/moments.npz (Qwen3-1.7B only); mode est: feat_*.npz + layer scalars."""
import sys, json, numpy as np, torch
sys.path.insert(0, "/private/tmp/claude-501/s/395372284326/scratchpad")
torch.set_num_threads(1)
import explore_v8 as ex
R = "/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/"
TAG = {"qwen3-1.7b": "qwen3_1_7b", "smollm3-3b": "smollm3_3b", "qwen3-4b": "qwen3_4b", "phi4-mini": "phi4_mini"}
BITS = (2, 3, 4, 8)
QZ = {"none,none": ("none", "max", False), "none,none:mid+clip": ("none", "mid", True), "rot,rot:mid+clip": ("rot", "mid", True), "diag,diag:mid+clip": ("diag", "mid", True)}
sh = lambda a: a + .01 * a.mean(-1, keepdims=True)
HAD = ex.hadamard(128).numpy()

def scalars(m):
    j5 = json.load(open(R + f"benchmarks/baselines/j5_modern_rq1_rq2_{TAG[m]}_windows_x86_64.json"))["proxies"]
    j8 = json.load(open(R + f"benchmarks/baselines/j8_modern_mechanism_{TAG[m]}_windows_x86_64.json"))["steps"]
    s = {k: np.array(v) for k, v in {**j8["proxies"]["values"], **j5}.items()}
    s["resid"] = np.array([r["incoming_residual_rms"] for r in j8["chain"]["rows"]])
    return s

def moments(m, mode):
    """(q, k, v, w) diagonals [L, H, d]; q summed over the query heads of a KV head, absolute scale from the layer scalars."""
    f = np.load(f"feat_{m}.npz"); s = scalars(m); g = int(f["g"])
    if mode == "true":
        z = np.load("../realdata/moments.npz"); L = len(s["S_l"])
        q, k, v = (np.stack([np.diagonal(z[f"L{i:02d}_{n}"], axis1=-2, axis2=-1) for i in range(L)]).astype(float) for n in "qkv")
        return q * (1 if abs(np.sqrt(q.mean()/g) - s["q_norm"].mean()) < abs(np.sqrt(q.mean()) - s["q_norm"].mean()) else g), k, v, f["wo"]
    # K channels are not stored for three models. Known: r = q/k per channel (exported map) and the token crest max|k|/rms(k).
    # k ~ r^-u with one u per layer that reproduces the crest. Check on Qwen3-1.7B: chk5.py.
    n = lambda a: a / a.mean(-1, keepdims=True); r = n(f["rk"])
    k = np.stack([r[i] ** -solve(r[i], s["k_within_outlier"][i]) for i in range(len(r))])
    k = n(k); q = k * f["rk"]
    k *= (s["k_rms"] ** 2 / k.mean((1, 2)))[:, None, None]; q *= (g * s["P2_Q_rms"] ** 2 / q.mean((1, 2)))[:, None, None]
    vs = sh(f["wo"]) / f["rv"]; v = np.maximum(vs - .01 / 1.01 * vs.mean(-1, keepdims=True), 1e-12)
    v = v * (s["v_rms"] ** 2 / v.mean((1, 2)))[:, None, None]
    return q, k, v, f["wo"]

def solve(r, target):
    def crest(u):
        x = draw(r ** -u, 64, 1); return (np.abs(x).max(-1) / np.sqrt((x ** 2).mean(-1))).mean()
    lo, hi = -.5, 3.
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if crest(mid) < target else (lo, mid)
    return (lo + hi) / 2

def draw(x, T, seed):
    z = np.random.default_rng(seed).standard_normal((*x.shape[:-1], T, x.shape[-1]))
    fixed = (x / x.sum(-1, keepdims=True) > .05)[..., None, :]
    return np.where(fixed, np.sign(z) * (1 + .1 * np.abs(z)) / np.sqrt(1 + .2 * .798 + .01), z) * np.sqrt(x)[..., None, :]

def noise(x, w, name, bits, scale_eps=.01, tokens=None):
    """E[err' diag(w) err] per head for tokens with channel energies x and error weights w."""
    kind, ex.S.code, ex.S.clip = QZ[name]
    t = draw(x, 128, 0) if tokens is None else tokens
    h = {"none": None, "rot": np.ones_like(x), "diag": (sh(w) / sh(x)) ** .25}[kind]
    y = t if h is None else (t * h[..., None, :]) @ HAD.T
    e = ex.quant(torch.from_numpy(y).float(), bits).numpy().astype(float) - y
    if h is not None: e = e @ HAD / h[..., None, :]
    return (e ** 2 * w[..., None, :]).sum(-1).mean(-1)

def table(m, mode="est"):
    q, k, v, w = moments(m, mode); g = int(np.load(f"feat_{m}.npz")["g"]); d = q.shape[-1]
    out = {}
    for name in QZ:
        K = np.stack([noise(k, q / g, name, b) / d for b in BITS], -1)  # score error variance [L,H,b]
        V = np.stack([noise(v, w, name, b) for b in BITS], -1)
        out[name] = K, V
    return out, (q, k, v, w)
if __name__ == "__main__":
    import pickle
    res = {(m, mode): table(m, mode) for m, mode in [(m, "est") for m in TAG] + [("qwen3-1.7b", "true")]}
    pickle.dump(res, open("eta.pkl", "wb"))
    np.set_printoptions(precision=2, linewidth=220, suppress=True)
    for key, (t, _) in res.items():
        for n in QZ: print(key, n, "etaK@4", t[n][0][..., 2].mean(1))
