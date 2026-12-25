p = "patch/b/research/explore_allocation.py"; t = open(p).read()
def sub(a, b):
    global t
    assert t.count(a) == 1, (t.count(a), a); t = t.replace(a, b)
sub('GROUP = 64  # tokens per Key group of KIVI\n', '''GROUP = 64  # tokens per Key group of KIVI
SHAPED = {  # uniform arms only, not in the `fisher` tables: `shape` picks the Key codes for a small query-weighted error,
    # `center` subtracts the calibrated mean Key (as FlagRot, arXiv 2611.03992). Neither adds bytes that grow with tokens.
    "diag_shape": ("diag", "mid+clip+shape"), "diag_center": ("diag", "mid+clip+center"),
    "diag_center_shape": ("diag", "mid+clip+center+shape"), "rot_shape": ("rot", "mid+clip+shape"),
}  # fmt: skip
FLIPS = 32  # upper limit; at 2 to 4 bits a Key needs 9 to 12 on average
''')
sub('    tap = False\n\n\n# ---', '''    tap = False
    shape = center = False  # see SHAPED
    mean, count = {}, {}  # layer -> sum of the Keys of each KV head, and their number
    second = {}  # layer -> second moment of the Queries
    weight = {}  # map kind -> layer -> second moment of the mapped Queries, mean diagonal 1


# --------------------------------------------------------------------------- shaped rounding
def shaped(x, bits, weight, flips):
    """mid+clip codes of x, then `flips` greedy moves of one code by one step that lower e' W e, e = output - x.

    Scale, bit width and decoder stay as they are; only the writer of the cache works more: d^2 + flips * d
    multiplications per Key. x is [1, H, T, d], weight [H, d, d].
    """
    n = 2 ** (bits - 1)
    top = x.abs().amax(-1, keepdim=True)
    top = torch.where(top == 0, torch.ones_like(top), top)
    y = err = step = None
    for c in ex.CLIPS:
        s = top * c / n
        z = (torch.clamp(torch.floor(x / s), -n, n - 1) + 0.5) * s
        e = (z - x).pow(2).sum(-1, keepdim=True)
        y, step, err = (z, s, e) if y is None else (torch.where(e < err, z, y), torch.where(e < err, s, step), torch.minimum(e, err))
    grad, own = (y - x) @ weight, weight.diagonal(dim1=-2, dim2=-1)[:, None]
    head = torch.arange(x.shape[1], device=x.device)[None, :, None]
    for _ in range(flips):
        move = -torch.sign(grad) * step
        gain = 2 * move * grad + step * step * own  # change of e' W e
        gain = torch.where((y + move).abs() > (n - 0.25) * step, torch.full_like(gain, math.inf), gain)
        best, at = gain.min(-1, keepdim=True)
        move = torch.where(best < 0, move.gather(-1, at), torch.zeros_like(best))
        y = y.scatter_add(-1, at, move)
        grad = grad + move * weight[head, at[..., 0]]
    return y


def keys(x, bits, i, kind):
    if bits == 16 or not (A.shape or A.center):
        return ex.coded(x, bits, ex.S.mk.get(i), 0)
    assert isinstance(bits, int), "uniform bits per tensor only"
    m, inv = ex.S.mk[i]
    mean = (A.mean[i] / A.count[i])[None, :, None].float().to(x) if A.center else 0.0
    u = (x - mean) @ m.transpose(-1, -2)
    y = shaped(u, bits, A.weight[kind][i], FLIPS) if A.shape else ex.quant(u, bits)
    return y @ inv.transpose(-1, -2) + mean


# ---''')
sub('''    if S.stats is not None:
        return BASE(''', '''    if S.stats is not None:
        A.mean[i] = A.mean.get(i, 0.0) + key[0, :, 1:].sum(1).cpu().double()  # without the first token, an outlier
        A.count[i] = A.count.get(i, 0) + key.shape[2] - 1
        return BASE(''')
sub('k, v = ex.coded(key, kb, S.mk.get(i), 0), ', 'k, v = keys(key, kb, i, A.kind), ')
sub('''    maps = {}
    for kind in''', '''    maps = {}
    A.second = {i: row["q"] / row["n"] for i, row in stats.items()}
    for kind in''')
sub('''        maps[kind] = ex.S.mk, ex.S.mv
''', '''        maps[kind] = ex.S.mk, ex.S.mv
        for i, (_, inv) in ex.S.mk.items():
            inv = inv.cpu().double()
            w = ex.shrink(inv.transpose(-1, -2) @ A.second[i] @ inv, 1e-2)
            w = w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
            A.weight.setdefault(kind, {})[i] = w.float().to(device)
''')
sub('''    kind, code = QUANTIZERS[name]
    ex.S.mk''', '''    kind, code = {**QUANTIZERS, **SHAPED}[name]
    A.kind, A.shape, A.center = kind, "shape" in code, "center" in code
    ex.S.mk''')
sub('''# --------------------------------------------------------------------------- scoring
''', '''def shaped_arms(n):
    "Uniform schedules of the SHAPED quantizers with their controls; needs no `fisher` tables."
    arms = {}
    for q in ("diag", "rot", *SHAPED):
        for k, v in ((2, 2), (3, 2), (3, 3), (4, 3), (4, 4), (5, 4)):
            arms[f"{q}_{k},{v}"] = (q, [(k, v)] * n, 0)
            if q in ("diag", "diag_shape", "diag_center_shape"):
                arms[f"{q}_{k},{v}_skip1"] = (q, [(k, v)] * n, 1)
    return arms


# --------------------------------------------------------------------------- scoring
''')
sub('choices=("fisher", "arms", "check")', 'choices=("fisher", "arms", "shaped", "check")')
sub('''        fisher(model, cfg, ids, maps, device, out, args.samples)
''', '''        fisher(model, cfg, ids, maps, device, out, args.samples)
    elif args.step == "shaped":
        score(model, ids["validation"][: args.articles], shaped_arms(cfg.num_hidden_layers), maps, device, out / "shaped.json")
''')
sub('key=lambda k: list(QUANTIZERS).index', 'key=lambda k: list({**QUANTIZERS, **SHAPED}).index')
sub('''    print("self-check passed")''', '''    gen = torch.Generator().manual_seed(0)
    x = torch.randn(1, 2, 40, 16, generator=gen)
    root = torch.randn(2, 16, 16, generator=gen) * torch.linspace(0.1, 2, 16)
    w = ex.shrink((root @ root.transpose(-1, -2)).double(), 1e-2).float()
    cost = lambda y, w: (((y - x) @ w) * (y - x)).sum(-1)  # noqa: E731
    ex.S.code, ex.S.clip = "mid", True
    for b in (2, 3, 4):
        plain, y = ex.quant(x, b), shaped(x, b, w, 200)
        assert torch.equal(shaped(x, b, w, 0), plain)  # same scale and codes as the plain quantizer
        assert torch.allclose(shaped(x, b, torch.eye(16).expand(2, 16, 16), 50), plain)  # nearest codes are best for W = I
        assert (cost(y, w) <= cost(plain, w) * (1 + 1e-5)).all() and cost(y, w).mean() < 0.8 * cost(plain, w).mean()
        assert max(len(v.unique()) for v in (y / y.abs().amin(-1, keepdim=True)).round().flatten(0, 2)) <= 2**b
        step = 2 * y.abs().amin(-1, keepdim=True)  # smallest level is half a step; holds when a vector uses it
        for j in range(16):  # no single move improves the result any further
            for sign in (-1, 1):
                z = y.clone()
                z[..., j] += sign * step[..., 0]
                inside = z[..., j].abs() < (2 ** (b - 1) - 0.25) * step[..., 0]
                assert (cost(z, w) >= cost(y, w) * (1 - 1e-4))[inside].all()
    print("self-check passed")''')
open(p, "w").write(t)
