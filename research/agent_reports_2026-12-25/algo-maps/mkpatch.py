import re
f="explore_kv_transforms.py"; s=open(f).read()
def sub(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:60]); s=s.replace(a,b)
sub('''    model.model.rotary_emb = type(model.model.rotary_emb)(cfg).to(device)
''','''    model.model.rotary_emb = type(model.model.rotary_emb)(cfg).to(device)
    S.freq = model.model.rotary_emb.inv_freq
''')
sub('''    clip = False


''','''    clip = False
    freq = None  # rotary frequencies, for the position-averaged moments of the `w...r` maps


''')
sub('''def quant(x, bits):
    """One scale per vector. S.code selects the integer codes, S.clip the scale:
''','''def quant(x, bits, width=None, weight=1.0):
    """One scale per vector. S.code selects the integer codes, S.clip the scale:
''')
sub('''    clip  the scale with the smallest squared error among CLIPS times the max-abs scale
    """
    if bits == 16:
        return x
    n = 2 ** (bits - 1)
''','''    clip  the scale with the smallest squared error among CLIPS times the max-abs scale
    width: bits per channel with mean `bits` (then `mid` only); weight: weight of the error per channel in the choice of the clip
    """
    if bits == 16:
        return x
    assert width is None or S.code == "mid"
    n = 2 ** (bits - 1) if width is None else torch.pow(2.0, width - 1)
''')
sub("        e = (y - x).pow(2).sum(-1, keepdim=True)\n","        e = ((y - x).pow(2) * weight).sum(-1, keepdim=True)\n")
sub('''        return torch.cat([coded(x[:, h : h + 1], b, pair and tuple(m[h : h + 1] for m in pair), side) for h, b in enumerate(bits)], 1)
''','''        head = lambda p, h: {b: head(t, h) for b, t in p.items()} if isinstance(p, dict) else p and tuple(m[h : h + 1] for m in p)  # noqa: E731
        return torch.cat([coded(x[:, h : h + 1], b, head(pair, h), side) for h, b in enumerate(bits)], 1)
''')
sub('''    m, inv = pair
    return quant(x @ m.transpose(-1, -2), bits) @ inv.transpose(-1, -2)
''','''    m, inv, *more = pair[bits] if isinstance(pair, dict) else pair
    if not more:
        return quant(x @ m.transpose(-1, -2), bits) @ inv.transpose(-1, -2)
    mu, *how = more  # `mu` cancels in the softmax (Keys) or is a constant of the output (Values): nothing to store per token
    return quant((x - mu) @ m.transpose(-1, -2), bits, *how) @ inv.transpose(-1, -2) + mu
''')
sub('''        row["n"] += 1
''','''        row["n"] += 1
        if S.weighted:
            for name, x in weighted_moments(module, query[0], k, v, attention_mask, scaling).items():
                row[name] = row.get(name, 0.0) + x.cpu().double()
''')
sub('''    freq = None  #''','''    weighted = False  # also collect the softmax-weighted moments of the `w` maps
    freq = None  #''')
sub('''# --------------------------------------------------------------------------- transforms
def spd_power''','''# --------------------------------------------------------------------------- softmax-weighted moments
def turn(x, offset, freq):
    """Rotary embedding of `offset` more positions; pairs (i, i + r) of the first 2r channels, the others stay."""
    if offset == 0 or freq is None:
        return x
    r = freq.shape[0]
    a = (offset * freq.float()).to(x.device)
    c, s, lo, hi = a.cos(), a.sin(), x[..., :r], x[..., r : 2 * r]
    return torch.cat([lo * c - hi * s, hi * c + lo * s, x[..., 2 * r :]], -1)


def weighted_moments(module, q, k, v, mask, scaling, skip=16, offsets=tuple(range(4096, 32768, 4096))):
    """Per-article sums that give the `w` maps. q [query heads, T, d]; k, v [KV heads, T, d].

    To first order the squared output error of the layer is sum_ij a_ij (e_j . q_i)^2 with
    a_ij = p_ij^2 |W (v_j - o_i)|^2, and |e_j|^2 grows with |M k_j|^2. So the Key moments are weighted by
    w_j = sum_i a_ij q_i P^-1 q_i and the Query moments by w_i = sum_j a_ij k_j P k_j, with P the plain `diag`
    map of the article (one step of the fixed point). `r` entries average over later positions as well.
    """
    H, d = k.shape[0], k.shape[-1]
    rep = q.shape[0] // H
    many = lambda x: x.repeat_interleave(rep, 0)  # noqa: E731
    by_kv = lambda x: x.reshape(H, rep, *x.shape[1:]).sum(1)  # noqa: E731
    ridge = lambda x: x + 1e-2 * x.mean(-1, keepdim=True)  # noqa: E731
    w = module.o_proj.packed.rows(slice(None)).float()
    w = w.reshape(w.shape[0], q.shape[0], d)
    gram = torch.einsum("ogc,oge->gce", w, w)
    scores = q @ many(k).transpose(1, 2) * scaling
    p = torch.softmax(scores if mask is None else scores + mask[0], -1)
    vv, o = many(v), p @ many(v)
    vg, og = vv @ gram, o @ gram
    out = torch.einsum("gtc,ogc->to", o, w)[skip:].pow(2).sum()
    a = p.pow(2) * ((vg * vv).sum(-1)[:, None] + (og * o).sum(-1)[..., None] - 2 * og @ vv.transpose(1, 2)).clamp(min=0) / out
    a[:, :skip] = 0
    q2 = by_kv(q.pow(2).mean(1)) / rep
    centred = (k - k.mean(1, keepdim=True)).pow(2)
    m = (ridge(q2) / ridge(centred.mean(1))).sqrt()
    wi = (a @ many(centred @ m[..., None]))[..., 0]
    wj = by_kv(torch.einsum("gij,gi->gj", a, (q.pow(2) @ many(1 / m)[..., None])[..., 0]))
    rows = {"kn": wj.sum(1, keepdim=True)}
    freq = S.freq if getattr(module, "use_rope", True) else None
    for t, off in enumerate((0, *offsets)):
        x, y = turn(k, off, freq), turn(q, off, freq)
        now = (x.pow(2) * wj[..., None]).sum(1), (x * wj[..., None]).sum(1), by_kv((y.pow(2) * wi[..., None]).sum(1))
        for name, z in zip(("k2", "k1", "q2"), now):
            if t == 0:
                rows[name] = z
            rows[name + "r"] = z / 2 if t == 0 else rows[name + "r"] + z / 2 / len(offsets)
    # Values: the output error is sum_ij p_ij^2 |W e_j|^2
    c, own = p[:, skip:].pow(2).sum(1) / out, gram.diagonal(dim1=-2, dim2=-1)
    centred = (v - v.mean(1, keepdim=True)).pow(2)
    m = (ridge(by_kv(own)) / ridge(centred.mean(1))).sqrt()
    wj = by_kv((own / many(m)).sum(-1, keepdim=True) * c)
    wg = (c * many(centred @ m[..., None])[..., 0]).sum(1, keepdim=True)
    return rows | {"vn": wj.sum(1, keepdim=True), "v2": (v.pow(2) * wj[..., None]).sum(1), "v1": (v * wj[..., None]).sum(1), "o2": by_kv(wg * own)}


NOISE = {1: NOISE1}  # squared error of mid+clip on Gaussian vectors, d = 128


def widths(cost, bits):
    """Bits per channel group with mean `bits` that minimize sum cost * NOISE (exact)."""
    best = {0: (0.0, ())}
    for c in cost:
        step = {}
        for used, (total, picks) in best.items():
            for b, e in NOISE.items():
                if used + b <= bits * len(cost) and (used + b not in step or total + c * e < step[used + b][0]):
                    step[used + b] = (total + c * e, (*picks, b))
        best = step
    return best[bits * len(cost)][1]


def weighted_map(kind, row, side, eps):
    """`wdiag`, `wgroup` (Keys only, Values as wdiag), each with `r` for moments averaged over later positions."""
    r = "r" if kind.endswith("r") and side == 0 else ""
    second, first, error = (row[x + r] for x in (("k2", "k1", "q2") if side == 0 else ("v2", "v1", "o2")))
    n = row["kn" if side == 0 else "vn"]
    mu = first / n
    cov = (second / n - mu * mu).clamp(min=0)
    cov, error = cov + eps * cov.mean(-1, keepdim=True), error + eps * error.mean(-1, keepdim=True)
    s, d, mu = (error / cov).pow(0.25), cov.shape[-1], mu[:, None]
    if side == 1 or not kind.startswith("wgroup"):
        return hadamard(d) * s[:, None], hadamard(d).T / s[..., None], mu
    size, maps = d // 4, {}
    order = (cov * error).argsort(-1, descending=True).reshape(-1, 4, size)  # most important channels first
    pick = lambda x: x.gather(-1, order.flatten(1)).reshape(order.shape)  # noqa: E731
    cost = pick(cov * error).sqrt().sum(-1).pow(2)  # noise of a group for equal bits
    unit = pick(s) / (pick(cov) * pick(s).pow(2)).mean(-1, keepdim=True).sqrt()  # every group has unit variance: one scale per token
    m, inv = (torch.zeros(len(cov), d, d, dtype=torch.float64) for _ in range(2))
    u = hadamard(size)
    for h in range(len(cov)):
        for g in range(4):
            at = slice(g * size, (g + 1) * size)
            m[h, at, order[h, g]] = u * unit[h, g]
            inv[h, order[h, g], at] = u.T / unit[h, g][:, None]
    weight = (cost / cost.mean(-1, keepdim=True)).repeat_interleave(size, -1)[:, None]
    for b in range(2, 9):
        width = torch.tensor([widths(c, b) for c in cost.tolist()], dtype=torch.float64).repeat_interleave(size, -1)[:, None]
        maps[b] = m, inv, mu, width, weight
    return maps


# --------------------------------------------------------------------------- transforms
def spd_power''')
sub('''  full   P = Sk^-1 # Sq, Hadamard;''','''  wdiag  diag from softmax-weighted, centred moments; the Key mean cancels in the softmax (needs S.weighted)
  wgroup wdiag for Keys in 4 channel groups, each with its Hadamard and width; mean width and one scale as before
  ...r   wdiagr, wgroupr: Key moments averaged over 8 positions up to 28672 (maps fitted on short texts drift at long range)
  full   P = Sk^-1 # Sq, Hadamard;''')
sub('''        for store, kind, cov, weight in ((S.mk, kinds[0], row["k"], row["q"]), (S.mv, kinds[1], row["v"], wo)):
            if kind != "none":
''','''        to = lambda p: {b: to(t) for b, t in p.items()} if isinstance(p, dict) else tuple(x.float().to(device) for x in p)  # noqa: E731
        for side, (store, kind, cov, weight) in enumerate(((S.mk, kinds[0], row["k"], row["q"]), (S.mv, kinds[1], row["v"], wo))):
            if kind[0] == "w":
                store[layer] = to(weighted_map(kind, row, side, eps))
            elif kind != "none":
''')
sub('''    S.stats = {}
    nll(model, ids["calibration"]''','''    S.stats, S.weighted = {}, any(k.startswith("w") for a in args.arms for k in a.split(":")[1].split(","))
    nll(model, ids["calibration"]''')
from maps import cb
s=s.replace("{1: NOISE1}","{"+", ".join(f"{b}: {cb(b):.3g}" for b in range(1,10))+"}")
open(f,"w").write(s)
