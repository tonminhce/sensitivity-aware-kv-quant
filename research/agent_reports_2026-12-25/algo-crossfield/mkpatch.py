p = "v9_gtd.py"; s = open(p).read()
def sub(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
sub('''def coded(x, bits, pair, side):
''', '''NOISE = {2: 0.12, 3: 0.04, 4: 0.012, 5: 0.0035, 6: 0.00104, 8: 0.00009}  # mid + clip error of a Gaussian vector


def gmd(h):
    """h = Q R P^T with R upper triangular and a constant diagonal (Jiang, Hager and Li 2005). Returns R, P."""
    r, pt = np.linalg.svd(h)[1:]
    d, p = len(r), pt.T.copy()
    g, r = np.exp(np.log(r).mean()), np.diag(r)
    for k in range(d - 1):
        rest = np.diag(r)[k + 1 :]
        j = k + 1 + int(np.argmin(rest) if r[k, k] >= g else np.argmax(rest))
        r[:, [k + 1, j]], p[:, [k + 1, j]] = r[:, [j, k + 1]], p[:, [j, k + 1]]
        r[[k + 1, j]] = r[[j, k + 1]]
        a, b = r[k, k], r[k + 1, k + 1]
        c = 1.0 if abs(a - b) < 1e-13 * g else math.sqrt(min(max((g * g - b * b) / (a * a - b * b), 0.0), 1.0))
        t = math.sqrt(1 - c * c)
        right, left = np.array([[c, -t], [t, c]]), np.array([[c * a, -t * b], [t * b, c * a]]) / g
        r[:, k : k + 2], p[:, k : k + 2] = r[:, k : k + 2] @ right, p[:, k : k + 2] @ right
        r[k : k + 2] = left.T @ r[k : k + 2]
        r[k + 1, k] = 0.0
    return r, p


def predictive(cov, weight):
    """Channel prediction with the same bit width for every channel: (E, A, B), each [KV heads, bit widths, d, d].

    y = E x, residual u_i = y_i - sum_{j<i} A_ij yhat_j, stored code Q(u), yhat = Q(u) + prediction, xhat = B Q(u).
    The decoder is linear, so a Key is scored as (B^T q) . Q(u), the cost of `full`. The geometric mean
    decomposition gives all residuals the same variance, the geometric mean of the eigenvalues, which is
    what transform coding reaches with a separate bit width per channel (Weng, Chen and Vaidyanathan 2010).
    The noise of the stored prefix is part of the design, and B contains the Wiener filter (Zamir et al. 2008).
    """
    cov, weight, out = cov.numpy(), weight.numpy(), []
    for c, w in zip(cov, weight):
        lam, u = np.linalg.eigh(w)
        lam = np.maximum(lam, lam[-1] * 1e-12)
        root, inv = (u * lam**0.5) @ u.T, (u * lam**-0.5) @ u.T
        lam, u = np.linalg.eigh(root @ c @ root)
        lam = np.maximum(lam, lam[-1] * 1e-12)
        for noise in NOISE.values():
            n = 0.0
            for _ in range(50):
                n = noise * math.exp(np.log(lam + n).mean())
            r, p = gmd(np.diag((lam + n) ** 0.5) @ u.T)
            low = r.T / np.diag(r)
            wiener = p.T @ (u * (lam / (lam + n))) @ u.T @ p
            out.append((p.T @ root, np.tril(np.eye(len(lam)) - np.linalg.inv(low), -1), inv @ p @ wiener @ low))
    h, d = cov.shape[0], cov.shape[-1]
    return tuple(torch.from_numpy(np.stack(x)).reshape(h, len(NOISE), d, d) for x in zip(*out))


def predictive_codes(y, a, bits):
    """Q(u) for y [batch, KV heads, T, d]; one step per vector, the best of CLIPS (all run in parallel)."""
    n, d = 2 ** (bits - 1), y.shape[-1]
    top = (y - y @ a.transpose(-1, -2)).abs().amax(-1)
    top = torch.where(top == 0, torch.ones_like(top), top)
    s = top[..., None] * torch.tensor(CLIPS, device=y.device) / n  # [batch, heads, T, clips]
    yhat, codes, err = torch.zeros(*s.shape, d, device=y.device), [], 0.0
    for i in range(d):
        guess = torch.einsum("bhtcj,hj->bhtc", yhat[..., :i], a[:, i, :i]) if i else torch.zeros_like(s)
        u = y[..., i, None] - guess
        q = (torch.clamp(torch.floor(u / s), -n, n - 1) + 0.5) * s
        err = err + (u - q).pow(2)
        yhat[..., i] = guess + q
        codes.append(q)
    pick = err.argmin(-1)[..., None, None].expand(*s.shape[:-1], 1, d)
    return torch.stack(codes, -1).gather(-2, pick)[..., 0, :]


def coded(x, bits, pair, side):
''')
sub('''    m, inv = pair
    return quant(''', '''    if len(pair) == 3:
        e, a, back = (m[:, list(NOISE).index(bits)] for m in pair)
        return predictive_codes(x @ e.transpose(-1, -2), a, bits) @ back.transpose(-1, -2)
    m, inv = pair
    return quant(''')
sub('''    d = cov.shape[-1]
    cov, weight = shrink(cov, eps), shrink(weight, eps)
''', '''    d = cov.shape[-1]
    if kind == "gtd":
        return predictive(shrink(cov, 0.1 * eps), shrink(weight, 0.1 * eps))
    cov, weight = shrink(cov, eps), shrink(weight, eps)
''')
sub('''  qfull  P = Sq''', '''  gtd    channel prediction, equal bits, equal residual variances (codes are always mid+clip)
  qfull  P = Sq''')
sub('''            store.update({i: (m * c, m_inv / c) for i, (m, m_inv) in store.items()})''',
    '''            if c != 1.0:
                store.update({i: (m * c, m_inv / c) for i, (m, m_inv) in store.items()})''')
open(p, "w").write(s)
