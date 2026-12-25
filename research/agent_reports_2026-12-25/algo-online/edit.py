from pathlib import Path
p=Path(__file__).parent/"explore_v9.py"; s=p.read_text()
def sub(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
sub('''    model.model.rotary_emb = type(model.model.rotary_emb)(cfg).to(device)
''','''    model.model.rotary_emb = type(model.model.rotary_emb)(cfg).to(device)
    model.model.rotary_emb.register_forward_pre_hook(shift_positions, with_kwargs=True)
    S.rotary = rotary_table(model)
''')
sub('''    clip = False


CLIPS''','''    clip = False
    offset = 0  # position of the first token; scores depend on distances only, so FP16 does not change, but the codes see turned vectors
    context = 512  # tdiag and wdiag maps are averaged over the positions 0..context - 1
    rotary = None  # (layer, positions, device) -> cos, sin of the rotary pairs, set by load


def shift_positions(_, args, kw):
    if "position_ids" in kw:
        return args, {**kw, "position_ids": kw["position_ids"] + S.offset}
    return (args[0], args[1] + S.offset, *args[2:]), kw


CLIPS''')
sub('''        row["n"] += 1
    if S.bits is not None:
''','''        row["n"] += 1
        at = S.rotary(layer, torch.arange(k.shape[1]) + S.offset, k.device)
        for name, x in (("tq", query[0]), ("tk", k)):
            row[name] = row.get(name, 0.0) + pair_moments(x, len(k), *at).cpu().double()
    if S.bits is not None:
        refresh(layer, query, key, value)
''')
sub('''  qfull  P = Sq in the eigenbasis of Sq^1/2 Sk Sq^1/2     (score metric, one scale)"""
''','''  qfull  P = Sq in the eigenbasis of Sq^1/2 Sk Sq^1/2     (score metric, one scale)
  tdiag  as diag, moments turned to the positions 0..context - 1 (diag keeps the positions of the calibration text)
  wdiag  as tdiag, moments from the weights alone         (data-free)
  wdiagN as wdiag, mixed with the first N tokens of the document that is scored, then frozen"""
''')
sub('''def fit(model, cfg, stats, kinds, eps, device):
    S.mk, S.mv = {}, {}
''','''# The rotary embedding turns the channels (i, i + h) of token m by the angle m theta_i, so second moments of stored
# Keys belong to the positions they were measured at. The kinds tdiag and wdiag keep the moments E u^2, E v^2, E uv of
# every pair before the rotation and average them over the positions of the context:
#   E u'^2 = c2 E u^2 + s2 E v^2 - 2 cs E uv,   E v'^2 = s2 E u^2 + c2 E v^2 + 2 cs E uv,
# with c2, s2, cs the means of cos^2, sin^2 and sin cos. Everything that runs on the device is float32.
PRIOR, DIAG_EPS = 16, 1e-3  # the weights count as 16 tokens; 1e-2 costs up to a quarter more Key error in layer 0


def rotary_table(model):
    layers, emb = model.model.layers, model.model.rotary_emb

    def table(layer, positions, device):
        x = torch.zeros(1, device=emb.inv_freq.device)
        cos, sin = (t[0, :, : t.shape[-1] // 2].to(device) for t in emb(x, (positions - S.offset)[None].to(x.device)))  # the hook adds the offset
        if not getattr(layers[layer].self_attn, "use_rope", 1):  # SmolLM3 has layers without rotary embedding
            return torch.ones_like(cos), torch.zeros_like(sin)
        return cos, sin

    return table


def pair_moments(x, kv_heads, cos, sin):
    """x [heads, tokens, d] after the rotary embedding -> [KV heads, d + h]: E x_i^2 and E x_i x_(i+h) before it."""
    h = cos.shape[-1]
    u, v, rest = x[..., :h], x[..., h : 2 * h], x[..., 2 * h :]
    n = cos * cos + sin * sin  # not 1 where the model scales the embedding
    u, v = (u * cos + v * sin) / n, (v * cos - u * sin) / n
    return torch.cat([(t * w).mean(-2) for t, w in ((u, u), (v, v), (rest, rest), (u, v))], -1).unflatten(0, (kv_heads, -1)).mean(1)


def turned(m, turn):
    c2, s2, cs = turn
    h = len(c2)
    d = m.shape[-1] - h
    a, b, rest, c = m.split([h, h, d - 2 * h, h], -1)
    return torch.cat([c2 * a + s2 * b - 2 * cs * c, s2 * a + c2 * b + 2 * cs * c, rest], -1)


def unit(m, d):
    return m / m[..., :d].mean(-1, keepdim=True)


def scaled(cov, weight, u):
    """(M, M^-1) of M = U D with D^4 = weight / cov, from second moments [KV heads, d]."""
    cov, weight = (unit(x, x.shape[-1]) + DIAG_EPS for x in (cov, weight))
    s = (weight / cov).pow(0.25)
    return u * s[:, None], u.T / s[..., None]


def weight_moments(layer, cfg, d, h):
    """Moments of q, k (before the rotary embedding) and v for an isotropic input of the attention block."""
    at, g = layer.self_attn, layer.input_layernorm.weight.cpu().double()
    rows = lambda m: m.packed.rows(slice(None)).cpu().double()  # noqa: E731
    heads = cfg.num_key_value_heads
    if hasattr(at, "qkv_proj"):
        w = rows(at.qkv_proj).split([cfg.num_attention_heads * d, heads * d, heads * d])
    else:
        w = [rows(m) for m in (at.q_proj, at.k_proj, at.v_proj)]
    out = []
    for name, x in zip("qkv", w):
        x = (x * g).reshape(-1, d, len(g))
        norm = getattr(at, f"{name}_norm", None)  # QK-norm: gain * x / rms(x)
        gain = 1.0 if norm is None else norm.weight.cpu().double()
        diag = x.pow(2).sum(-1)
        m = torch.cat([diag * gain**2, (x[:, :h] * x[:, h : 2 * h]).sum(-1) * (1.0 if norm is None else gain[:h] * gain[h : 2 * h])], -1)
        if norm is not None:
            m = m / diag.mean(-1, keepdim=True)
        out.append(unit(m.unflatten(0, (heads, -1)).mean(1), d))
    return out


class Prefix(tuple):
    """The current (M, M^-1) plus what `refresh` needs to fit it again on the next document."""

    def __new__(cls, pair, known):
        t = super().__new__(cls, pair)
        t.__dict__.update(known)
        return t


def refresh(layer, query, key, value):
    """Fits the maps of kind wdiagN on the first N tokens of the document in this forward pass."""
    p = S.mk.get(layer)
    if isinstance(p, Prefix):
        n, d = min(p.n, key.shape[2]), key.shape[-1]
        k, q = (pair_moments(x[0, :, :n], key.shape[1], p.cos[:n], p.sin[:n]) for x in (key, query))
        k, q = (turned((n * unit(x, d) + PRIOR * w) / (n + PRIOR), p.turn) for x, w in ((k, p.k), (q, p.q)))
        S.mk[layer] = Prefix(scaled(k, q, p.u), vars(p))
    p = S.mv.get(layer)
    if isinstance(p, Prefix):
        n = min(p.n, value.shape[2])
        v = (n * unit(value[0, :, :n].pow(2).mean(-2), value.shape[-1]) + PRIOR * p.v) / (n + PRIOR)
        S.mv[layer] = Prefix(scaled(v, p.wo, p.u), vars(p))


def fit_turned(model, cfg, layer, row, kind, wo, side, device):
    d = wo.shape[-1]
    at = torch.arange(0, S.context, max(1, S.context // 4096))
    cos, sin = (x.double() for x in S.rotary(layer, at, "cpu"))
    turn, h = ((cos * cos).mean(0), (sin * sin).mean(0), (sin * cos).mean(0)), cos.shape[-1]
    u, dev = hadamard(d), lambda x: x.float().to(device)
    if kind == "tdiag":
        q, k, v = row["tq"] / row["n"], row["tk"] / row["n"], (row["v"] / row["n"]).diagonal(dim1=-2, dim2=-1)
    else:
        q, k, v = weight_moments(model.model.layers[layer], cfg, d, h)
        v = v[:, :d]
    pair = scaled(turned(k, turn), turned(q, turn), u) if side == 0 else scaled(v, wo, u)
    pair, n = tuple(dev(x) for x in pair), int(kind[5:] or 0)
    if not n:
        return pair
    first = S.rotary(layer, torch.arange(n) + S.offset, device)
    known = {"n": n, "u": u, "k": k, "q": q} if side == 0 else {"n": n, "u": u, "v": v, "wo": unit(wo, d)}
    known = {a: dev(x) if torch.is_tensor(x) else x for a, x in known.items()}
    return Prefix(pair, {**known, "turn": tuple(dev(x) for x in turn), "cos": first[0], "sin": first[1]})


def fit(model, cfg, stats, kinds, eps, device):
    S.mk, S.mv = {}, {}
''')
sub('''        for store, kind, cov, weight in (''','''        for side, (store, kind) in enumerate(((S.mk, kinds[0]), (S.mv, kinds[1]))):
            if kind[:5] in ("tdiag", "wdiag"):
                store[layer] = fit_turned(model, cfg, layer, row, kind, wo.diagonal(dim1=-2, dim2=-1), side, device)
        for store, kind, cov, weight in (''')
sub('''            if kind != "none":
                store[layer] =''','''            if kind != "none" and kind[:5] not in ("tdiag", "wdiag"):
                store[layer] =''')
sub('''    if path.stem.split("_")[1:] in (["rot", "rot"], ["diag", "diag"], ["kdiag", "kdiag"]) and d & (d - 1) == 0:''',
'''    assert not any(isinstance(m, Prefix) for m in (*S.mk.values(), *S.mv.values())), "these maps change with every document"
    if set(path.stem.split("_")[1:]) <= {"rot", "diag", "kdiag", "tdiag", "wdiag"} and d & (d - 1) == 0:''')
sub('''    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
''','''    ap.add_argument("--out", type=Path)
    ap.add_argument("--offset", type=int, default=0, help="position of the first token when the arms are scored; the maps are fitted at 0")
    ap.add_argument("--context", type=int, help="tokens over which tdiag and wdiag average (default: offset + 512)")
    args = ap.parse_args()
''')
sub('''    result = {"status": "exploratory", "model": args.model, "eps": args.eps,''','''    S.offset, S.context = args.offset, args.context or args.offset + 512
    result = {"status": "exploratory", "model": args.model, "eps": args.eps, "offset": S.offset, "context": S.context,''')
sub('''        for store in (S.mk, S.mv):
            store.update(''','''        for store in (S.mk, S.mv) if c != 1 else ():
            assert not any(isinstance(m, Prefix) for m in store.values())
            store.update(''')
p.write_text(s)
