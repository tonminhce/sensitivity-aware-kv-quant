"""Output error (share of the output energy, output projection included) with 2-bit codes of what is left, when the shared code is read at all cached tokens or only where p >= theta
(the rest: weight times the mean of z). args: layers, then models name:R"""
import sys; from lib import *
LAY = [int(a) for a in sys.argv[1].split(",")]; e2 = np.load("tcq.npy", allow_pickle=True).item()[2]; TH = (.02, .01, .005, .002, .001)
for spec in sys.argv[2:]:
    name, R = spec.split(":"); R = int(R); Z = encode(name, "test")[:, :R].reshape(10, 511, R); a = {}; reads = 0
    def add(k, v): a[k] = a.get(k, 0) + float(v)
    for l in LAY:
        X1 = X("test", l).reshape(10, 511, H, d); V = np.load(Bf(name, l))[:, :R]; reads = max(reads, int((np.abs(V).max(0) > 0).sum()))
        for w in range(10):
            q, k = (np.load(f"{D}test_{c}_L{l:02d}.npy", mmap_mode="r")[w].astype(np.float32) for c in "qk"); x = X1[w].transpose(1, 0, 2); y = (Z[w] @ V.T).reshape(511, H, d).transpose(1, 0, 2); r2 = np.square(x - y).sum(2)
            for t in (159, 223, 287, 351, 415, 479, 511):
                s = np.einsum("hd,hjd->hj", q[:, t], np.repeat(k[:, :t + 1], 2, 0)) / d ** .5; p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); p = p[:, 1:t]; n = t - 1
                Y = np.repeat(y[:, :n], 2, 0); add("out", np.square(np.einsum("hj,hjd->hd", p, np.repeat(x[:, :n], 2, 0))).sum()); add("codes", (p ** 2 * np.repeat(r2[:, :n], 2, 0)).sum() * e2); mean = Y.mean(1); add("n", 16 * n)
                for th in TH:
                    m = p >= th; o = p * ~m; add(th, np.square(np.einsum("hj,hjd->hd", o, Y) - o.sum(1)[:, None] * mean).sum()); add(("c", th), m.sum())
                    if t in (159, 511): add(("c", th, t), m.sum() / (len(LAY) * 160))
    print(f"{spec:28} reads {reads:5d} at every token: output error {100*a['codes']/a['out']:.3f}% |", "; ".join(f"p>={th}: {100*(a['codes']+a[th])/a['out']:.3f}% x{a[('c', th)]/a['n']:.3f} ({a[('c',th,159)]:.0f} of 158, {a[('c',th,511)]:.0f} of 510)" for th in TH), rss(), flush=True)
