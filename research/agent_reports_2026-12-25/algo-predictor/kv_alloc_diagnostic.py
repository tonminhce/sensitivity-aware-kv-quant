#!/usr/bin/env python3
"""Is KV bit allocation worth doing? Answer from UNQUANTIZED passes only (one of them with a gradient).

Per layer l the caller gives diagonal second moments per KV head (q, k, v), the diagonal w of W_O^T W_O, and
gk2 = sum over tokens of ||dL/dK_t||^2 for the token-mean loss L on a text of T tokens. For a quantizer given as a
function, the tokens are drawn from the moments and rounded offline; the model never runs quantized.

  Gamma   = d gk2 / tr(Sq)                      gradient energy per attention score
  eta_K   = E[sum_i q_i dk_i^2] / d             variance of the score error caused by the Keys
  nsr_V   = E[sum_i w_i dv_i^2] / sum_i w_i v_i relative error of the Value contribution
  KL_K    = kappa T Gamma/2 * eta_K/(1+eta_K/eta_sat),   KL_V = kappa T Gamma/2 * nsr_V
  dNLL    = A S^p / (1 + A S^p / N_max)         S = summed KL of all tensors

Second-order expansion: dL/dK_j = sum_i (dL/ds_ij) q_i/sqrt(d); score and Value errors enter the head output through
the same weights a_ij^2, so one gradient pass on the Keys serves both sides. kappa = 1 if token gradients are
independent and the empirical Fisher matrix equals the Hessian. Only kappa, eta_sat, A, p and three spreads are fitted."""
import numpy as np

PARAMS = None  # filled by evaluate.py --freeze -> frozen_params.json
TAU = 0.02  # nats of mean NLL, about 2 % perplexity: smaller gains are called "uniform is enough"
UNIFORM = {2.0: [(2, 2)], 2.5: [(3, 2), (2, 3)], 3.0: [(3, 3), (4, 2), (2, 4)], 3.5: [(4, 3), (3, 4)], 4.0: [(4, 4)], 5.0: [(8, 2)]}
BITS = (2, 3, 4, 8)


def draw(x, T=128, seed=0):
    """Tokens [..., T, d] with channel energies x [..., d]; a channel with > 5 % of the energy keeps a steady size."""
    z = np.random.default_rng(seed).standard_normal((*x.shape[:-1], T, x.shape[-1]))
    fixed = (x / x.sum(-1, keepdims=True) > .05)[..., None, :]
    return np.where(fixed, np.sign(z) * (1 + .1 * np.abs(z)) / np.sqrt(1 + .2 * .798 + .01), z) * np.sqrt(x)[..., None, :]


def noise(tokens, weight, roundtrip, bits):
    """E[err' diag(weight) err] per head. roundtrip(tokens, bits) -> decoded tokens in the ORIGINAL coordinates."""
    return ((roundtrip(tokens, bits) - tokens) ** 2 * weight[..., None, :]).sum(-1).mean(-1)


def sensitivities(gamma, eta, nsr, T, p):
    """gamma [L], eta and nsr [L, bits] -> predicted KL [L, 2, bits]."""
    c = .5 * np.exp(p["ln_kappa"]) * T * gamma[:, None]
    return np.stack([c * eta / (1 + eta / p["eta_sat"]), c * nsr], 1)


def to_nll(s, p):
    a = np.exp(p["ln_A"]) * np.asarray(s) ** p["p"]
    return a / (1 + a / p["N_max"])


def allocate(D, mean_bits, bits=BITS):
    """Exact dynamic program. D [R, n, bits] (R independent tables) -> (smallest sums [R], picks [R, n])."""
    R, n, _ = D.shape
    B = round(mean_bits * n)
    cost, picks = np.full((R, B + 1), np.inf), np.zeros((n, R, B + 1), np.int8)
    cost[:, 0] = 0
    for i in range(n):
        new = np.full((len(bits), R, B + 1), np.inf)
        for j, b in enumerate(bits):
            new[j, :, b:] = cost[:, : B + 1 - b] + D[:, i, j, None]
        picks[i] = new.argmin(0)
        cost = new.min(0)
    at, out, r = cost.argmin(1), np.zeros((R, n), int), np.arange(R)
    best = cost[r, at]
    for i in reversed(range(n)):
        out[:, i] = picks[i, r, at]
        at = at - np.asarray(bits)[out[:, i]]
    return best, out


def uniform_sums(D, mean_bits, bits=BITS):
    j = {b: i for i, b in enumerate(bits)}
    t = D.reshape(len(D), -1, 2, len(bits))
    return np.stack([t[:, :, 0, j[a]].sum(1) + t[:, :, 1, j[b]].sum(1) for a, b in UNIFORM[mean_bits]], 1)


def diagnose(table, mean_bits, p, tau=TAU, draws=400, seed=0):
    """Predicted gain of the best allocation over the best layer-uniform K/V split, in nats, with an 80 % interval.

    The interval draws what the diagnostic does not see: a factor per tensor (which creates spread the allocation can
    use), a factor per model and an error of the KL-to-NLL map."""
    L, _, nb = table.shape
    g = np.random.default_rng(seed)
    f = np.exp(p["sd_tensor"] * g.standard_normal((draws, 2 * L, 1)) + p["sd_model"] * g.standard_normal((draws, 1, 1)))
    D = table.reshape(1, 2 * L, nb) * f
    s_dp, s_u = allocate(D, mean_bits)[0], uniform_sums(D, mean_bits).min(1)
    common, own = p["sd_map"] * np.sqrt(p["map_corr"]), p["sd_map"] * np.sqrt(1 - p["map_corr"])
    m = common * g.standard_normal(draws)
    e = own * (s_u > 1.02 * s_dp)[:, None] * g.standard_normal((draws, 2))
    n_u, n_dp = to_nll(s_u, p) * np.exp(m + e[:, 0]), to_nll(s_dp, p) * np.exp(m + e[:, 1])
    lo, mid, hi = np.quantile(n_u - n_dp, [.1, .5, .9])
    return {"gain": float(mid), "lo": float(lo), "hi": float(hi), "uniform_loss": float(np.median(n_u)), "p_worth": float((n_u - n_dp > tau).mean()),
            "bits": np.asarray(BITS)[allocate(table.reshape(1, 2 * L, nb), mean_bits)[1][0]].reshape(L, 2),
            "split": UNIFORM[mean_bits][int(uniform_sums(table.reshape(1, 2 * L, nb), mean_bits)[0].argmin())],
            "advice": "allocate" if mid > tau else "uniform is enough", "sure": bool(lo > tau or hi < tau)}  # fmt: skip


def demo():
    p = dict(ln_kappa=0., eta_sat=30., ln_A=0., p=1.3, N_max=12., sd_tensor=.5, sd_model=.3, sd_map=.3, map_corr=.5)
    rng, L = np.random.default_rng(0), 6
    D = rng.random((1, 2 * L, 4)) * 4. ** -np.arange(4)
    import itertools
    brute = min(sum(D[0, i, j] for i, j in enumerate(c)) for c in itertools.product(range(4), repeat=6) if sum(BITS[j] for j in c) <= 18)
    s, k = allocate(D[:, :6], 3.0)
    assert abs(s[0] - brute) < 1e-12 and np.asarray(BITS)[k[0]].sum() <= 18 and abs(sum(D[0, i, j] for i, j in enumerate(k[0])) - s[0]) < 1e-12
    x = np.ones((1, 128)); t = draw(x, 4096)
    assert abs(noise(t, x, lambda y, b: y * .9, 4)[0] / 1.28 - 1) < .02  # 10 % shrinkage -> 1 % of the energy
    flat, eta = np.full(30, 1e-4), np.outer(np.ones(30), 4. ** -np.arange(2, 6))
    a = diagnose(sensitivities(flat, eta, eta, 128, p), 4.0, p)
    spiky = eta.copy(); spiky[0] *= 3e5
    b = diagnose(sensitivities(np.r_[3e-3, flat[1:]], spiky, eta, 128, p), 4.0, p)
    assert a["advice"] == "uniform is enough" and b["advice"] == "allocate", (a, b)
    assert b["bits"][0, 0] == 8 and a["lo"] <= a["gain"] <= a["hi"]
    print("self-check ok", {k: a[k] for k in ("gain", "lo", "hi", "advice")}, {k: b[k] for k in ("gain", "lo", "hi", "advice")})


if __name__ == "__main__":
    demo()
