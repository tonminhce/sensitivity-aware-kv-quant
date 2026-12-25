"""Prediction with equal bits per channel (generalized triangular decomposition), decoded by one linear map."""
from h import *

def gmd(H):
    """H = Q R P^T with R upper triangular and all diagonal entries equal (Jiang, Hager, Li 2005). H [d,d] float64."""
    U, s, Vt = np.linalg.svd(H)
    d = len(s); s = np.maximum(s, s[0] * 1e-12)
    R, Q, P = np.diag(s), U.copy(), Vt.T.copy()
    g = np.exp(np.log(s).mean())
    for k in range(d - 1):
        dd = np.diag(R)
        # put an entry >= g and an entry <= g at positions k, k+1
        if dd[k] >= g: j = k + 1 + int(np.argmin(dd[k + 1:]))
        else: j = k + 1 + int(np.argmax(dd[k + 1:]))
        if j != k + 1:
            for M in (R,):
                M[:, [k + 1, j]] = M[:, [j, k + 1]]; M[[k + 1, j], :] = M[[j, k + 1], :]
            Q[:, [k + 1, j]] = Q[:, [j, k + 1]]; P[:, [k + 1, j]] = P[:, [j, k + 1]]
        a, b = R[k, k], R[k + 1, k + 1]
        if abs(a - b) < 1e-14 * g: c, t = 1.0, 0.0
        else:
            c = math.sqrt(min(max((g * g - b * b) / (a * a - b * b), 0), 1)); t = math.sqrt(1 - c * c)
        G1 = np.array([[c, -t], [t, c]])                    # right rotation
        G2 = np.array([[c * a, -t * b], [t * b, c * a]]) / g   # left rotation
        R[:, k:k + 2] = R[:, k:k + 2] @ G1; P[:, k:k + 2] = P[:, k:k + 2] @ G1
        R[k:k + 2, :] = G2.T @ R[k:k + 2, :]; Q[:, k:k + 2] = Q[:, k:k + 2] @ G2
        R[k + 1, k] = 0.0
    return Q, R, P

NOISE = {2: 0.12, 3: 0.04, 4: 0.012, 5: 0.0035, 8: 1e-4}

def design(cv, wt, eps, b, wiener=True):
    """(E, A, B): y = x E^T, r_i = y_i - sum_j<i A_ij yhat_j, yhat = r + pred, xhat = rhat B^T"""
    cv, wt = X.shrink(cv, eps).numpy(), X.shrink(wt, eps).numpy()
    Es, As, Bs = [], [], []
    for h in range(cv.shape[0]):
        w, u = np.linalg.eigh(wt[h]); w = np.maximum(w, w[-1] * 1e-12)
        r, ri = (u * w ** .5) @ u.T, (u * w ** -.5) @ u.T
        lam, e = np.linalg.eigh(r @ cv[h] @ r); lam = np.maximum(lam, lam[-1] * 1e-12)
        D = 0.0
        if wiener:
            for _ in range(50): D = NOISE[b] * math.exp(np.log(lam + D).mean())
        # noisy covariance e (lam + D) e^T = H H^T, H = e sqrt(lam+D); H^T = Q R P^T -> H = P R^T Q^T
        Q, R, P = gmd(np.diag((lam + D) ** .5) @ e.T)
        Lc = R.T; g = np.diag(Lc).copy(); L = Lc / g            # unit lower triangular columns
        E = P.T @ r
        A = np.eye(len(g)) - np.linalg.inv(L)
        C = P.T @ (e * (lam / (lam + D))) @ e.T @ P               # Wiener filter in y space
        Es.append(E); As.append(np.tril(A, -1)); Bs.append(ri @ P @ C @ L)
    return tuple(torch.from_numpy(np.stack(x)).float() for x in (Es, As, Bs))

def encode(x, E, A, b, clips=CL):
    """closed loop with one step per vector; all clip candidates in parallel. Returns rhat [h,T,d]."""
    y = x @ E.transpose(-1, -2)                                   # [h,T,d]
    z = y - y @ A.transpose(-1, -2)                               # open-loop residual, sets the step
    n = 2 ** (b - 1); d = y.shape[-1]
    s = z.abs().amax(-1)[..., None] * torch.tensor(clips) / n     # [h,T,c]
    s = torch.where(s == 0, torch.ones_like(s), s)
    H, T, c = s.shape
    yh = torch.zeros(H, d, T * c); rh = torch.zeros(H, d, T * c); er = torch.zeros(H, T * c); s = s.reshape(H, T * c)
    yy = y.transpose(1, 2)[..., None].expand(H, d, T, c).reshape(H, d, T * c)
    for i in range(d):
        p = (A[:, i:i + 1, :i] @ yh[:, :i])[:, 0] if i else 0.0
        r = yy[:, i] - p
        q = (torch.clamp(torch.floor(r / s), -n, n - 1) + 0.5) * s
        rh[:, i] = q; yh[:, i] = p + q; er += (r - q) ** 2
    best = er.reshape(H, T, c).argmin(-1)
    rh = rh.reshape(H, d, T, c).gather(3, best[:, None, :, None].expand(H, d, T, 1))[..., 0]
    return rh.transpose(1, 2)

def gtd(eps=1e-2, wiener=True):
    def f(c, side, b):
        cv, wt = (c["sk"], c["sq"]) if side == "K" else (c["sv"], c["ww"])
        x = c["k"] if side == "K" else c["v"]
        E, A, B = design(cv, wt, eps, b, wiener)
        return encode(x, E, A, b) @ B.transpose(-1, -2)
    return f

if __name__ == "__main__":
    rng = np.random.default_rng(0); H = rng.normal(size=(32, 32)) * np.logspace(0, -3, 32)
    Q, R, P = gmd(H); assert np.allclose(Q @ R @ P.T, H) and np.allclose(np.diag(R), np.diag(R)[0]) and np.allclose(np.tril(R, -1), 0) and np.allclose(Q.T @ Q, np.eye(32))
    print("gmd ok")
    ly = range(0, 28, 4) if len(sys.argv) < 2 else range(28)
    run({"diag": lin("diag"), "full": lin("full"), "gtd plain": gtd(wiener=False), "gtd wiener": gtd(), "gtd w eps1e-3": gtd(1e-3)}, layers=ly, bits=(2, 3, 4))
