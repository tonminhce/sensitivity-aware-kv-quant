p="explore_v8_values.py"; s=open("../../explore_v8.py").read()
def sub(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
sub("import argparse\nimport json\n","import argparse\nimport functools\nimport json\n")
sub("""    clip = False

""","""    clip = False
    skip = 0  # first tokens kept unquantized; count 16 * skip / tokens bits per value

""")
sub("""def coded(x, bits, pair, side):
""",'''DIMS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)  # channels that one byte can cover
GAINS = (0.75, 0.87, 1.0, 1.15, 1.32, 1.6, 2.0, 2.8, 4.0)  # the large ones are for vectors with a few very large channels


@functools.lru_cache(None)
def book(n):
    """256 code words for a standard normal vector of n channels (seeded k-means, no model data) and their error per channel."""
    gen = torch.Generator().manual_seed(n)
    x, test = torch.randn(65536, n, generator=gen), torch.randn(16384, n, generator=gen)
    near = lambda x, c: torch.cat([(c.pow(2).sum(-1) - 2 * p @ c.T).argmin(-1) for p in x.split(8192)])  # noqa: E731
    c = x[:256].clone()
    for _ in range(30):
        i = near(x, c)
        count = torch.zeros(256).index_add_(0, i, torch.ones(len(x)))
        c = torch.where(count[:, None] > 0, torch.zeros_like(c).index_add_(0, i, x) / count.clamp(min=1)[:, None], c)
    return c, float((c[near(test, c)] - test).pow(2).mean())


@functools.lru_cache(None)
def layout(lam, n_bytes):
    """Channels per byte, for channels in order of decreasing weight lam: smallest expected error (dynamic program)."""
    total = np.concatenate([[0.0], np.cumsum(lam)])
    best = {0: (0.0, ())}
    for _ in range(n_bytes):
        step = {}
        for used, (cost, picks) in best.items():
            for n in DIMS:
                if used + n < len(total):
                    c = cost + (total[used + n] - total[used]) * book(n)[1]
                    if used + n not in step or c < step[used + n][0]:
                        step[used + n] = (c, (*picks, n))
        best = step
    return min((c + total[-1] - total[used], picks) for used, (c, picks) in best.items())[1]


def byte_codes(x, bits, triple):
    """bits * d / 8 bytes per vector plus one byte for its gain. Every byte covers 1 to 32 channels of the eigenbasis.

    The layout is the same for all KV heads of a layer. Channels left over at the end are not stored (decoded as 0).
    """
    m, inv, lam = triple
    y = x @ m.transpose(-1, -2)
    sizes = layout(tuple(lam.double().mean(0).tolist()) if lam.device.type == "cpu" else tuple(lam.cpu().double().mean(0).tolist()), round(bits * x.shape[-1] / 8))
    root = lam.sqrt()[:, None]  # [heads, 1, d]
    g = y[..., : sum(sizes)].pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-9)
    g = torch.stack([torch.exp2(torch.round(torch.log2(g * c) * 8) / 8) for c in GAINS])  # eighths of an octave: one byte
    out, at = torch.zeros((len(GAINS), *y.shape), device=x.device), 0
    for n in sizes:
        part, c = slice(at, at + n), book(n)[0].to(x.device)
        w = root[..., part]
        cw = c * w  # [heads, 256, n]
        i = (cw.pow(2).sum(-1)[:, None] - 2 * (y[..., part] / g * w) @ cw.transpose(-1, -2)).argmin(-1)
        out[..., part] = c[i] * g
        at += n
    pick = ((out - y) * root).pow(2).sum(-1, keepdim=True).argmin(0, keepdim=True)
    return out.gather(0, pick.expand(1, *y.shape))[0] @ inv.transpose(-1, -2)


def coded(x, bits, pair, side):
''')
sub("""    m, inv = pair
    return quant(""","""    if len(pair) == 3:
        return byte_codes(x, bits, pair)
    m, inv = pair
    return quant(""")
sub("""        key, value = coded(key, kb, S.mk.get(layer), 0), coded(value, vb, S.mv.get(layer), 1)
""","""        k, v = coded(key, kb, S.mk.get(layer), 0), coded(value, vb, S.mv.get(layer), 1)
        if S.skip:
            k, v = (torch.cat([a[:, :, : S.skip], b[:, :, S.skip :]], 2) for a, b in ((key, k), (value, v)))
        key, value = k, v
""")
sub("""  qfull  P = Sq in""","""  evq    Values: eigenbasis of Sv weighted by W_O^T W_O, byte codes (see byte_codes); Keys: as diag
  qfull  P = Sq in""")
sub("""    u = hadamard(d)
    if kind == "rot":""","""    if kind == "evq":  # unit variance per channel; lam is the weight of its error, in decreasing order
        root, inv = spd_power(weight, 0.5), spd_power(weight, -0.5)
        lam, u = torch.linalg.eigh(root @ cov @ root)
        lam, u = lam.flip(-1).clamp(min=1e-12), u.flip(-1)
        half = lam.sqrt()[..., None, :]
        return (root @ u / half).transpose(-1, -2), inv @ u * half, lam
    u = hadamard(d)
    if kind == "rot":""")
sub("""            if kind != "none":
""","""            if kind == "evq" and store is S.mk:
                kind = "diag"
            if kind != "none":
""")
sub("""tuple(int(b) for b in t.split(","))""","""tuple(float(b) if "." in b else int(b) for b in t.split(","))""")
sub("""        S.clip = "clip" in "".join(code)
""","""        S.clip = "clip" in "".join(code)
        S.skip = next((int(t[4:]) for t in code if t.startswith("skip")), 0)
""")
sub("""(m * c, m_inv / c) for i, (m, m_inv) in store.items()""","""(m * c, m_inv / c, *lam) for i, (m, m_inv, *lam) in store.items()""")
s=s.replace("""tuple(lam.double().mean(0).tolist()) if lam.device.type == "cpu" else tuple(lam.cpu().double().mean(0).tolist())""","""tuple(lam.cpu().double().mean(0).tolist())""")
open(p,"w").write(s)
