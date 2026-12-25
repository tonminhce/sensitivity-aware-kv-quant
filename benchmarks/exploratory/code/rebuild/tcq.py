import ctypes, numpy as np, os
L = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libtcq.dylib")); L.init()
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
GRID = 16.0  # steps per octave of the one-byte scale; 256 values cover 16 octaves
def byte(s): return np.clip(np.round(np.log2(np.maximum(s, 1e-30)) * GRID) + 128, 0, 255).astype(np.uint8)
def unbyte(b): return np.exp2((b.astype(np.float32) - 128) / GRID).astype(np.float32)
def encode(x, U, c, tries=(1.0,), free=True):
    """x [n, d]; U [d, d] or [n, d, d] upper triangular; c = step / rms. Returns what the DECODER rebuilds from symbols, start state and scale byte."""
    x = np.ascontiguousarray(x, np.float32); U = np.ascontiguousarray(U, np.float32); n, d = x.shape
    b = byte(np.sqrt((x ** 2).mean(1))[:, None] * c * np.array(tries)[None]); st = np.ascontiguousarray(unbyte(b))
    sym = np.zeros((n, d), np.uint8); s0 = np.zeros(n, np.int32); pk = np.zeros(n, np.int32); y = np.zeros((n, d), np.float32)
    L.encode(P(x), P(U), int(U.ndim == 3), n, d, P(st), len(tries), int(free), P(sym), P(s0), P(pk), P(y))
    return y, sym, s0, b[np.arange(n), pk]
if __name__ == "__main__":
    import time
    # trellis: two ways in and two ways out of every state; free distance of the subset code
    nx = np.array([[L.next_state(s, z) for z in (0, 1)] for s in range(16)]); assert (np.bincount(nx.ravel(), minlength=16) == 2).all()
    r = np.random.default_rng(0); I = np.eye(128, dtype=np.float32); x = r.standard_normal((2000, 128)).astype("f4")
    for c in (0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
        t = time.time(); y = encode(x, I, c)[0]; print("gauss 2 bits, step", c, "SNR dB %.2f" % (10 * np.log10((x**2).sum() / ((x - y)**2).sum())), "us/vector %.0f" % ((time.time() - t) / 2000 * 1e6))
    xs = r.standard_normal((1, 6)).astype("f4"); A = np.linalg.cholesky(np.cov(r.standard_normal((6, 40)))).T.astype("f4").copy()  # brute force over all codewords, d = 6
    import itertools
    y = encode(xs, A, 0.65)[0]; b = byte(np.sqrt((xs**2).mean(1)) * 0.65); best = 9e9; yy = np.zeros(6, "f4")
    for s in range(16):
        for sy in itertools.product(range(4), repeat=6):
            q = np.array(sy, np.uint8); L.decode(P(q), 6, s, ctypes.c_float(float(unbyte(b)[0])), P(yy)); best = min(best, float(((A @ (xs[0] - yy))**2).sum()))
    print("weighted d=6: search", float(((A @ (xs[0] - y[0]))**2).sum()), "best possible", best)
