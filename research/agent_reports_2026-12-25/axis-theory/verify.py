"""Asserts for the propositions of axis_theory.tex on random cases, and the 2-bit token case."""
import itertools, numpy as np
r = np.random.default_rng(0); l2 = np.log2
D = lambda pi, ph: float((pi * l2(pi / ph)).sum())
for _ in range(300):                                                       # P1: gain = half relative entropy, chain rule, optimal bits
    s = np.exp(r.normal(0, 1.5, (3, 4, 5))); s *= np.exp(r.normal(0, 1, (3, 1, 1))) * np.exp(r.normal(0, 1, (3, 4, 1))); n = s.size; ph = s / s.sum(); pi = np.full(s.shape, 1 / n)
    gain = .5 * D(pi, ph); assert np.isclose(gain, .5 * l2(s.mean() / np.exp(np.log(s).mean())))
    b = 4 + .5 * l2(s) - .5 * l2(s).mean(); assert np.isclose(b.mean(), 4) and np.isclose(gain, .5 * l2((s * 4. ** -4).sum() / (s * 4. ** -b).sum()))
    a, c = ph.sum((1, 2)), ph.sum(2); parts = .5 * D(np.full(3, 1 / 3), a) + np.mean([.5 * D(np.full(4, .25), c[i] / a[i]) for i in range(3)]) + np.mean([.5 * D(np.full(5, .2), ph[i, j] / c[i, j]) for i in range(3) for j in range(4)]); assert np.isclose(gain, parts)
for _ in range(300):                                                       # P2: maps. scale invariance, bound on what P can do to token ratios
    d = 6; M = r.normal(size=(d, d)); P = M.T @ M; Pi = np.linalg.inv(P); k = r.normal(size=(9, d)); q = r.normal(size=(20, d)); a = r.random((20, 9)) ** 4
    S = lambda P, Pi: np.einsum("jd,de,je->j", k, P, k) * (a * np.einsum("id,de,ie->i", q, Pi, q)[:, None]).sum(0)
    x, y = np.log(S(P, Pi)), np.log(S(np.eye(d), np.eye(d))); assert np.allclose(S(9 * P, Pi / 9), S(P, Pi))
    z = x - y; assert z.max() - z.min() <= 2 * np.log(np.linalg.cond(P)) + 1e-9
s = np.exp(r.normal(0, 1.3, (4000, 512))); pm = lambda p: np.mean(.5 * (l2((s ** p).mean(-1)) / p - l2(s).mean(-1)))   # P3: power mean 1/2, half of the log-normal gain
assert abs(pm(.5) / pm(1) - .5) < .02 and abs(pm(1) - np.log(2) / 4 * (1.3 / np.log(2)) ** 2) < .02
for _ in range(2000): sk, sv = np.exp(r.normal(0, 2, 2)); assert (sk / 4 + 4 * sv < sk + sv) == (sk > 4 * sv)                          # P4: K/V threshold
for ph in (.05, .1, .3):                                                   # P5: rises with length to the ceiling
    y = [.5 * D(np.array([p, 1 - p]), np.array([ph, 1 - ph])) for p in np.linspace(ph, 1 - 1e-9, 60)]; assert (np.diff(y) > -1e-12).all() and abs(y[-1] - .5 * l2(1 / ph)) < 1e-3
c, m, T = .035, .25, 200000; x = r.normal(size=(T // 100, 8)) + 1                                                                     # P6: shrinkage floor
for n in (4, 40, 400):
    e = np.array([(-(c) * (x0 := r.normal(size=(n, 16)) + 1.) + np.sqrt(c * (1 - c) * (x0 ** 2).mean(-1, keepdims=True)) * r.normal(size=(n, 16))).sum(0) * m / n for _ in range(1500)]); x2 = 2.0
    want = c * (1 - c) * m ** 2 / n * x2 + c ** 2 * m ** 2 * (1 + 1 / n); assert abs((e ** 2).mean() / want - 1) < .06, ((e ** 2).mean(), want)
print("all asserts pass")
import tokaxis as t
for mean in (2, 3, 4): print(mean, {k: round(float(t.run(k, mean)[0]), 2) for k in ("first", "pos")}, "fixed size", round(float(t.run("pos", mean, True)[0]), 2))
