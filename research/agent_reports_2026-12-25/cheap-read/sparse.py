"""Read the shared code only at the k cached tokens with the largest weights p (the others: weight times the running mean of z), or for a few mixed patterns per layer.
Added error against the energy of the head output and against the error of 2-bit codes of what is left. Token 0 and the newest token are exact."""
import sys; from lib import *
R = int(sys.argv[1]); LAY = [int(a) for a in sys.argv[2].split(",")]; KS = (8, 16, 32, 64, 128); tcq2 = np.load("tcq.npy", allow_pickle=True).item()[2]
Z = encode("V", "test")[:, :R].reshape(10, 511, R); acc = {}
def add(k, v): acc[k] = acc.get(k, 0) + v
for l in LAY:
    X1 = X("test", l).reshape(10, 511, H, d); V = np.load(Bf("V", l))[:, :R]
    for w in range(10):
        q = np.load(f"{D}test_q_L{l:02d}.npy", mmap_mode="r")[w].astype(np.float32); k = np.load(f"{D}test_k_L{l:02d}.npy", mmap_mode="r")[w].astype(np.float32)
        x = X1[w].transpose(1, 0, 2); y = (Z[w] @ V.T).reshape(511, H, d).transpose(1, 0, 2); r2 = np.square(x - y).sum(2)
        for t in range(127, 512, 32):
            s = np.einsum("hd,hjd->hj", q[:, t], np.repeat(k[:, :t + 1], 2, 0)) / d ** .5; p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); p = p[:, 1:t]  # cached tokens 1..t-1
            Y = np.repeat(y[:, :t - 1], 2, 0); out = np.einsum("hj,hjd->hd", p, np.repeat(x[:, :t - 1], 2, 0)); add("out", np.square(out).sum()); add("codes", (p ** 2 * np.repeat(r2[:, :t - 1], 2, 0)).sum() * tcq2)
            add("shared", np.square(np.einsum("hj,hjd->hd", p, Y)).sum()); mean = Y.mean(1); order = np.argsort(-p, 1); n = t - 1; add("n", n)
            for c in KS:
                m = np.zeros_like(p); np.put_along_axis(m, order[:, :c], 1, 1); o = p * (1 - m); add(("drop", c), np.square(np.einsum("hj,hjd->hd", o, Y)).sum()); add(("mean", c), np.square(np.einsum("hj,hjd->hd", o, Y) - o.sum(1)[:, None] * mean).sum())
            for th in (.02, .01, .005, .002):
                m = p >= th; o = p * ~m; add(("thr", th), np.square(np.einsum("hj,hjd->hd", o, Y) - o.sum(1)[:, None] * mean).sum()); add(("cnt", th), m.mean() * n)
            e, U = np.linalg.eigh(p @ p.T); U = U[:, ::-1]
            for c in (4, 8, 12): o = p - U[:, :c] @ (U[:, :c].T @ p); add(("mix", c), np.square(np.einsum("hj,hjd->hd", o, Y)).sum())
    print("layer", l, rss(), flush=True)
print("R", R, "2-bit codes of the rest: error / output energy", round(acc["codes"] / acc["out"], 4), "| shared part / output", round(acc["shared"] / acc["out"], 3), "| mean cached tokens", round(acc["n"] / (len(LAY) * 130), 1))
for key, v in acc.items():
    if isinstance(key, tuple) and key[0] != "cnt": print(key, "added error / output", round(v / acc["out"], 5), "| against 2-bit codes", round(v / acc["codes"], 3), "| tokens read" if key[0] == "thr" else "", round(acc[("cnt", key[1])] / (len(LAY) * 130), 1) if key[0] == "thr" else "")
