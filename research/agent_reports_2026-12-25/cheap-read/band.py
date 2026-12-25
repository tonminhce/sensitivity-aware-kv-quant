"""Global numbers plus blocks shared by neighbouring layers, fitted by alternating least squares. args: R g K s its split [cyclic]"""
import sys; from lib import *
def mask(R, g, K, s, cyc=False):
    c = (R - g) // K; w = (s - g) // c; m = np.zeros((L, R), bool); m[:, :g] = True; at = (np.arange(K) + .5) / K * L; use = np.zeros(K, int)
    for l in range(L):
        a = abs(at - l - .5); a = np.minimum(a, L - a) if cyc else a
        for k in np.argsort(a + 1e-6 * np.arange(K), kind="stable")[:w]: m[l, g + k * c:g + k * c + c] = True
    return m
if __name__ == "__main__":
    R, g, K, s, its = map(int, sys.argv[1:6]); split = sys.argv[6]; cyc = len(sys.argv) > 7; name = f"band_{R}_{g}_{K}_{s}{'c' * cyc}_{split}"
    m = mask(R, g, K, s, cyc) if s < R else np.ones((L, R), bool); rng = np.random.default_rng(1); scale = np.load(OUT + "lam.npy")[:R] ** .5
    print(name, "reads", m.sum(1).min(), m.sum(1).max(), "readers per number", m.sum(0).min(), m.sum(0).max(), flush=True)
    def B0(l):
        b = rng.standard_normal((H * d, R), np.float32) * scale[min(g, R - 1):].mean() * .03; V = np.load(Bf("V", l), mmap_mode="r"); n = g if s < R else R; b[:, :n] = V[:, :n] * scale[:n]; return b * m[l]
    als(name, m, None, B0, its, split=split); e = left(name)
    print(name, "LEFT", round(e.sum(), 4), rss(), flush=True); np.save(f"{OUT}{name}_left.npy", e)
