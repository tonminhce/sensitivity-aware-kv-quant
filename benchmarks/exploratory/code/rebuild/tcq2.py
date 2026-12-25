import ctypes, numpy as np, os
L = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libtcq2.dylib")); L.init()
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
GRID = 16.0  # steps per octave of the one-byte scale; 256 values cover 16 octaves
def byte(s): return np.clip(np.round(np.log2(np.maximum(s, 1e-30)) * GRID) + 128, 0, 255).astype(np.uint8)
def unbyte(b): return np.exp2((b.astype(np.float32) - 128) / GRID).astype(np.float32)
U2, U3 = np.arange(8, dtype="f4") - 3.5, (np.arange(16, dtype="f4") - 7.5) * .55
LEV = {"l2": U2, "l3": U3}
def encode(x, U, c, tries=(1.0,), free=True, extra=0, refit=False):
    "As tcq.encode; extra: elements (the last ones of the search) with 3 bits; refit: least squares step in the metric of U after the codes are known"
    x = np.ascontiguousarray(x, np.float32); U = np.ascontiguousarray(U, np.float32); n, d = x.shape
    b = byte(np.sqrt((x ** 2).mean(1))[:, None] * c * np.array(tries)[None]); st = np.ascontiguousarray(unbyte(b))
    sym = np.zeros((n, d), np.uint8); s0 = np.zeros(n, np.int32); pk = np.zeros(n, np.int32); y = np.zeros((n, d), np.float32)
    L.encode(P(x), P(U), int(U.ndim == 3), n, d, P(st), len(tries), int(free), P(sym), P(s0), P(pk), P(y), extra, P(LEV["l2"]), P(LEV["l3"]))
    b = b[np.arange(n), pk]
    if refit:
        w = (lambda z: z @ U.T) if U.ndim == 2 else (lambda z: (U @ z[..., None])[..., 0]); a, e = w(y), w(x); old = unbyte(b)
        b = byte(old * np.maximum((a * e).sum(1) / np.maximum((a * a).sum(1), 1e-30), 1e-3)); y = y * (unbyte(b) / old)[:, None]
    return y, sym, s0, b
def train(bits, rounds=30):  # Lloyd for the level table on a white Gaussian, subsets keep their labels
    r = np.random.default_rng(3); x = r.standard_normal((3000, 128)).astype("f4"); I = np.eye(128, dtype="f4"); k = "l2" if bits == 2 else "l3"; ex = 0 if bits == 2 else 128; c = .5
    LEV[k] = (U2 if bits == 2 else U3).copy()
    for _ in range(rounds):
        y, _, _, b = encode(x, I, c, extra=ex); s = unbyte(b)[:, None]; at = np.abs((y / s)[..., None] - LEV[k]).argmin(-1); z = x / s
        new = np.array([z[at == l].mean() if (at == l).any() else LEV[k][l] for l in range(len(LEV[k]))]); LEV[k] = ((new - new[::-1]) / 2).astype("f4")
    return LEV[k]
if __name__ == "__main__":
    r = np.random.default_rng(0); I = np.eye(128, dtype=np.float32); x = r.standard_normal((4000, 128)).astype("f4")
    snr = lambda **k: round(10 * np.log10((x**2).sum() / ((x - encode(x, I, **k)[0])**2).sum()), 2)
    print("uniform levels", [(c, snr(c=c)) for c in (.45, .5, .55)], "refit", snr(c=.5, refit=True), "+20 bits", snr(c=.5, refit=True, extra=20))
    l2, l3 = train(2), train(3); np.save("levels.npy", np.concatenate([l2, l3])); print("trained", l2.round(3), l3.round(3)); print("trained levels", snr(c=.5), "refit", snr(c=.5, refit=True), "+20 bits", snr(c=.5, refit=True, extra=20))
    import sys; sys.dont_write_bytecode = True; sys.path.insert(0, "../round4"); import torch; torch.set_num_threads(1); import offline_real, latent_arm; tr = latent_arm.pa.trellis
    s = lambda y: round(10 * np.log10((x**2).sum() / ((x - y.numpy())**2).sum()), 2); X = torch.from_numpy(x)
    print("THEIRS tcq (20 extra bits)", s(tr.compact(X, 2, 4)))
    at = tr.best_path(X / X.square().mean(-1, keepdim=True).sqrt(), [2] * 128, 4); y = tr.levels(4, 2, "cpu")[at]; g = (y * X).sum(-1, keepdim=True) / (y * y).sum(-1, keepdim=True); print("THEIRS without them", s(y * g))
    st = at >> 2; bit = at & 1; print("THEIRS: next state follows from the stored bits:", bool((st[:, 1:] == (((st[:, :-1] << 1) | bit[:, :-1]) & 15)).all()), "levels per state", tr.levels(4, 2, "cpu").view(16, 4)[:2])
