"cost of a white map fitted on other text: 1/2 log2 AM/GM of the spectrum of M C_test M' (bits per value), Keys before RoPE, mean removed; n = calibration tokens"
from theory import *
B = ME.parent / "bigdata"; ang = np.arange(512)[:, None] * 1e6 ** (-np.arange(64) / 64); co, si = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
def cov(p, ws):
    k = np.load(p, mmap_mode="r"); s, mu, n = 0., 0., 0
    for w in ws:
        x = np.asarray(k[w], np.float32); x = np.concatenate([x[..., :64] * co + x[..., 64:] * si, -x[..., :64] * si + x[..., 64:] * co], -1)[:, 1:]
        s, mu, n = s + (x.transpose(0, 2, 1) @ x).astype(float), mu + x.sum(1).astype(float), n + x.shape[1]
    return s / n - np.einsum("hi,hj->hij", mu / n, mu / n)
if __name__ != "__main__": raise SystemExit
res = {}
for i in range(0, 28, 3):
    T = cov(B / f"test_k_L{i:02d}.npy", range(10)); q = np.load(B / f"q2_L{i:02d}.npy").astype(float); H_ = q[0::2] + q[1::2]
    for n in (2, 4, 8, 32):
        c = cov(B / f"fit_k_L{i:02d}.npy", range(n)); f = type("F", (), dict(ck=c, cq=H_))
        for nm, M in (("white", bmap(f, 0., .003)[0]), ("diag_white", bmap(f, 0., .003, True)[0])):
            l = np.linalg.eigvalsh(M @ T @ M.transpose(0, 2, 1)); l = np.maximum(l, 1e-9 * l.max(1, keepdims=True)); res.setdefault((nm, n * 511), []).append((.5 * np.log2(l.mean(1)) - .5 * np.log2(l).mean(1)).mean())
for k, v in res.items(): print(k, "bits lost: median %.3f, range %.3f..%.3f" % (np.median(v), min(v), max(v)))
print("split of the loss with 16,352 tokens: white map, ridge eps; on its own text (= cost of the ridge) and on the test text")
R = {}
for i in range(0, 28, 3):
    T = cov(B / f"test_k_L{i:02d}.npy", range(10)); c = cov(B / f"fit_k_L{i:02d}.npy", range(32)); f = type("F", (), dict(ck=c, cq=c * 0 + np.eye(D)))
    for e in (.003, .0003, .00003):
        M = bmap(f, 0., e)[0]
        for t, X in (("own", c), ("test", T)):
            l = np.linalg.eigvalsh(M @ X @ M.transpose(0, 2, 1)); l = np.maximum(l, 1e-9 * l.max(1, keepdims=True)); R.setdefault((e, t), []).append((.5 * np.log2(l.mean(1)) - .5 * np.log2(l).mean(1)).mean())
for k, v in R.items(): print(k, "median %.3f, range %.3f..%.3f" % (np.median(v), min(v), max(v)))
