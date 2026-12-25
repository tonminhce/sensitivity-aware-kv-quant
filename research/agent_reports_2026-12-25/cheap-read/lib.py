"""Shared Value code with sparse reading. Weighted Values: x = (v - mean) (Wo'Wo)^(1/2) per Value head, every layer scaled to energy 1 per token.
Model: x_l ~ z[S_u] B_u' for unit u (a head or a layer); z is linear in x. ALS on all fit tokens, one T x R matrix in memory at a time."""
import os; os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, resource, time
S = "/private/tmp/claude-501/s/395372284326/scratchpad/swarm/"; D, OUT = S + "bigdata/", S + "cheap-read/tmp/"; os.makedirs(OUT, exist_ok=True)
L, H, d = 28, 8, 128; N = L * H * d; t0 = time.time()
_buf = {}
def raw(name, l, m=0, A=None):
    """Tokens 1..511 of all windows, [T, 1024]; one reused buffer per split, filled two windows at a time."""
    v = np.load(f"{D}{name.replace('half', 'fit')}_v_L{l:02d}.npy", mmap_mode="r"); W = len(v); n = 256 if name == "half" else 511
    if name not in _buf: _buf[name] = np.empty((W * n, H * d), np.float32)
    o = _buf[name]
    for a in range(0, W, 2):
        x = v[a:a + 2, :, 1::2 if n == 256 else 1].astype(np.float32).transpose(1, 0, 2, 3).reshape(H, -1, d) - m; x = x if A is None else x @ A
        o[a * n:a * n + x.shape[1]] = x.transpose(1, 0, 2).reshape(-1, H * d)
    return o
def prep(diag=False):
    out = {}
    for l in range(L):
        v = raw("fit", l).reshape(-1, H, d); m = v.mean(0); wo = np.load(f"{S}realdata/L{l:02d}_wo.npy", mmap_mode="r").astype(np.float32).reshape(-1, H, 2, d); A = []
        for h in range(H):
            M = sum(wo[:, h, q].T.astype(np.float64) @ wo[:, h, q] for q in (0, 1))
            if diag: M = np.diag(np.diag(M))
            e, U = np.linalg.eigh(M); A.append((U * np.sqrt(e.clip(0))) @ U.T)
        A = np.stack(A).astype(np.float32); x = raw("fit", l, m[:, None], A); A *= (len(x) / float(np.vdot(x, x))) ** .5; out[f"m{l}"], out[f"A{l}"] = m, A
    np.savez(OUT + ("prep_diag.npz" if diag else "prep.npz"), **out)
_p = {}
def X(name, l, tag="prep"):
    if tag not in _p: _p[tag] = dict(np.load(f"{OUT}{tag}.npz"))
    p = _p[tag]; return raw(name, l, p[f"m{l}"][:, None], p[f"A{l}"])  # the buffer is reused by the next call
rss = lambda: f"{time.time()-t0:.0f}s {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.0f}MB"
Bf = lambda name, l: f"{OUT}{name}_B{l:02d}.npy"
def inv(M, r=1e-6): M[np.diag_indices(len(M))] += r * np.trace(M) / len(M); return np.linalg.inv(M)  # changes M
C = 1022  # tokens per piece
def als(name, mask, Z=None, B0=None, it=1, tag="prep", ridge=0., split="fit"):
    """mask [units, R] bool, units = 28 (layers) or 224 (heads). Start from [Z] (T x R, float16) or from loadings B0(l). Saves B and the encoder matrix."""
    R = mask.shape[1]; u = len(mask) // L; w = H * d // u; full = mask.all(); Z = Z.pop() if Z else None
    for k in range(it):
        if Z is not None:
            G = np.zeros((R, R), np.float32)
            for a in range(0, len(Z), C): z = Z[a:a + C].astype(np.float32); G += z.T @ z / len(Z)
            if full: G = inv(G)
        NB = np.zeros((R, R), np.float32)
        for l in range(L):
            if Z is None: b = B0(l)
            else:
                x = X(split, l, tag); c = np.zeros((H * d, R), np.float32)
                for a in range(0, len(Z), C): c += x[a:a + C].T @ Z[a:a + C].astype(np.float32) / len(Z)
                if full: b = c @ G
                else:
                    b = np.zeros_like(c)
                    for j in range(u):
                        s = slice(j * w, j * w + w); i = np.flatnonzero(mask[l * u + j]); b[s, i] = np.linalg.solve(G[np.ix_(i, i)] + (1e-5 + ridge) * np.eye(len(i), dtype=np.float32), c[s][:, i].T).T
            np.save(Bf(name, l), b); NB += b.T @ b
        G = c = b = Z = z = x = None; E = inv(NB, 1e-7); np.save(f"{OUT}{name}_E.npy", E); NB = None
        if k == it - 1: break
        Z = encode(name, split, E, tag); r = rms(Z); E = None
        for a in range(0, len(Z), C): Z[a:a + C] = Z[a:a + C] / r
        if k % 4 == 3: print(name, 'it', k, rss(), flush=True)
def rms(Z): return np.sqrt(sum(np.square(Z[a:a + C].astype(np.float32)).sum(0) for a in range(0, len(Z), C)) / len(Z))
def encode(name, split, E=None, tag="prep", dtype=np.float16):
    """z = x B E in float16, computed in pieces; two passes over the columns keep the sum in float32."""
    E = np.load(f"{OUT}{name}_E.npy") if E is None else E; R = len(E); Z = None
    for l in range(L):
        x = X(split, l, tag); b = np.load(Bf(name, l)) @ E  # scale-free: E makes the sum of order rms(z)
        if Z is None: Z = np.zeros((len(x), R), np.float32 if split == "test" else dtype)
        for a in range(0, len(x), C): Z[a:a + C] = Z[a:a + C] + x[a:a + C] @ b
    return Z
def left(name, split="test", tag="prep", Z=None):
    "Energy left per head, as a share of the total energy of the split."
    Z = encode(name, split, None, tag) if Z is None else Z; e = np.zeros((L, H)); tot = 0
    for l in range(L):
        x = X(split, l, tag); tot += float(np.vdot(x, x)); b = np.load(Bf(name, l)).T
        for a in range(0, len(x), 2048): x[a:a + 2048] -= Z[a:a + 2048] @ b
        e[l] = np.einsum('td,td->d', x, x).reshape(H, d).sum(1)
    return e / tot
