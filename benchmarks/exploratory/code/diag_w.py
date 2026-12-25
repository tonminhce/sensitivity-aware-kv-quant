"""Why does the weights-only Query metric W fail for shaped rounding? Share of real Query energy in its top directions."""
import numpy as np
S = "/private/tmp/claude-501/s/395372284326/scratchpad/swarm/"
w, m = np.load(S + "algo-online/weight_cov.npz"), np.load(S + "realdata/moments.npz")
d, h = 128, 64
f = 1e6 ** (-np.arange(h) / h)  # Qwen3 rope_theta 1,000,000
def unturn(x):
    a = np.arange(x.shape[1])[:, None] * f
    u, v = x[..., :h], x[..., h:]
    return np.concatenate([u * np.cos(a) + v * np.sin(a), v * np.cos(a) - u * np.sin(a)], -1)
def top(c, n): return np.linalg.eigh(c)[1][:, :, -n:]
rows = []
for l in range(28):
    q0, q1 = (unturn(np.load(S + f"realdata/tune{i}_L{l:02d}_q.npy").astype(np.float64)).reshape(8, -1, d) for i in (0, 1))
    g = w[f"L{l:02d}_qnorm"].astype(np.float64)
    c = w[f"L{l:02d}_q"].astype(np.float64) * g[:, None] * g
    test = q1.transpose(0, 2, 1) @ q1 / q1.shape[1]
    # each metric is scored in the channel scaling that makes the real diagonal flat, as the maps roughly do
    s = 1 / np.sqrt(np.einsum("haa->ha", test))
    n = lambda x: x * s[:, :, None] * s[:, None]
    other = n(q0.transpose(0, 2, 1) @ q0 / q0.shape[1])
    mu = q0.mean(1); mean = n(mu[:, :, None] * mu[:, None])
    cw = c / np.einsum("haa->ha", c)[:, :, None]**.5 / np.einsum("haa->ha", c)[:, None]**.5
    t = n(test)
    share = lambda u: (np.einsum("hai,hab,hbi->h", u, t, u) / d).mean()
    rows.append([share(top(t, 8)), share(top(other, 8)), share(top(cw, 8)), share(top(mean, 1)), share(top(cw * .5 + mean, 8))])
r = np.array(rows)
print("share of the Query energy of article 1 in 8 directions: own | article 0 | weights | (1 direction: mean of article 0) | weights + mean")
for l in (*range(0, 28, 4), 27): print(l, r[l].round(3))
print("mean", r.mean(0).round(3), "chance", 8 / d)
