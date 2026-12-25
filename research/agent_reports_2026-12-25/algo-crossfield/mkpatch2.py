"""Builds the patched copies from explore_v8.py: 1 channel prediction, 2 unbiased decode scale, 3 positions; `all` = 1+2+3."""
import subprocess, sys
SRC = "../../explore_v8.py"
def edit(s, a, b):
    assert s.count(a) == 1, (s.count(a), a); return s.replace(a, b)
one = [l for l in [open("mkpatch.py").read()]][0]
def p1(s):
    open("v9_gtd.py", "w").write(s); exec(compile(one, "mkpatch", "exec"), {}); return open("v9_gtd.py").read()
def p2(s):
    s = edit(s, "    clip = False\n", "    clip = False\n    unbiased = False\n")
    s = edit(s, "def coded(x, bits, pair, side):\n", '''def rescaled(y, yq):
    """Decode scale with <yq, y> = <y, y> (RaBitQ, arXiv 2405.12497): stored in place of the encoder scale, no extra bytes."""
    if not S.unbiased:
        return yq
    dot = (y * yq).sum(-1, keepdim=True)
    return yq * (y * y).sum(-1, keepdim=True) / torch.where(dot == 0, torch.ones_like(dot), dot)


def coded(x, bits, pair, side):
''')
    s = edit(s, "    if pair is None:\n        return quant(x, bits)\n", "    if pair is None:\n        return rescaled(x, quant(x, bits))\n")
    s = edit(s, "    return quant(x @ m.transpose(-1, -2), bits) @ inv.transpose(-1, -2)", "    y = x @ m.transpose(-1, -2)\n    return rescaled(y, quant(y, bits)) @ inv.transpose(-1, -2)")
    if "len(pair) == 3" in s:
        s = edit(s, "        return predictive_codes(x @ e.transpose(-1, -2), a, bits) @ back.transpose(-1, -2)",
                 "        y = x @ e.transpose(-1, -2)\n        xq = predictive_codes(y, a, bits) @ back.transpose(-1, -2)\n        return xq if not S.unbiased else xq * (rescaled(y, xq @ e.transpose(-1, -2)) / (xq @ e.transpose(-1, -2))).nanmedian(-1, keepdim=True).values")
    return edit(s, '''        S.clip = "clip" in "".join(code)\n''', '''        S.clip = "clip" in "".join(code)\n        S.unbiased = "unb" in "".join(code)\n''')
def p3(s):
    s = edit(s, "    clip = False\n", "    clip = False\n    offset = 0  # added to every position; exact attention does not change\n    block = 0  # Keys are stored with positions relative to the start of their block of this many tokens\n    rotary = None  # (rotary module, layers without rotary embedding)\n")
    s = edit(s, "def attention(module, query,", '''def turn(x, layer, sign):
    """Rotates Keys [batch, heads, T, d] by sign * (start of their block), as the rotary embedding does."""
    emb, plain = S.rotary
    if layer in plain:
        return x
    f = emb.inv_freq.float().to(x.device)
    pos = torch.arange(x.shape[2], device=x.device) + S.offset
    angle = sign * (pos // S.block * S.block).float()[:, None] * f
    cos, sin, n = angle.cos(), angle.sin(), len(f)
    a, b = x[..., :n], x[..., n : 2 * n]
    return torch.cat([a * cos - b * sin, b * cos + a * sin, x[..., 2 * n :]], -1)


def positions(model, cfg):
    """Adds S.offset to the positions that the rotary embedding sees."""
    def shift(_, args, kw):
        if "position_ids" in kw:
            return args, {**kw, "position_ids": kw["position_ids"] + S.offset}
        return (args[0], args[1] + S.offset, *args[2:]), kw

    model.model.rotary_emb.register_forward_pre_hook(shift, with_kwargs=True)
    used = getattr(cfg, "no_rope_layers", None) or [1] * cfg.num_hidden_layers  # 1 = rotary embedding used (SmolLM3)
    S.rotary = model.model.rotary_emb, {i for i, u in enumerate(used) if not u}


def attention(module, query,''')
    s = edit(s, "        key, value = coded(key, kb, S.mk.get(layer), 0), coded(value, vb, S.mv.get(layer), 1)\n", '''        key = turn(key, layer, -1) if S.block else key
        key, value = coded(key, kb, S.mk.get(layer), 0), coded(value, vb, S.mv.get(layer), 1)
        key = turn(key, layer, 1) if S.block else key
''')
    s = edit(s, "    model.model.rotary_emb = type(model.model.rotary_emb)(cfg).to(device)\n", "    model.model.rotary_emb = type(model.model.rotary_emb)(cfg).to(device)\n    positions(model, cfg)\n")
    s = edit(s, "    half = torch.diag_embed(vc.pow(-0.5))\n", "    half = torch.diag_embed(vc.pow(-0.5))\n") if False else s
    s = edit(s, '''    elif kind in ("diag", "diagn"):\n''', '''    elif kind == "diagt":  # one scale per rotary pair, so the map commutes with the rotary embedding (full rotary only)
        vc, vw = ((t[..., : d // 2] + t[..., d // 2 :]).repeat_interleave(2, 0).reshape(*t.shape) for t in (vc, vw))
        half = torch.diag_embed((vw / vc).pow(0.25))
    elif kind in ("diag", "diagn"):\n''')
    s = s.replace("(t[..., : d // 2] + t[..., d // 2 :]).repeat_interleave(2, 0).reshape(*t.shape)", "torch.cat([t[..., : d // 2] + t[..., d // 2 :]] * 2, -1)")
    s = edit(s, "  diagn  as diag without the Hadamard step\n", "  diagt  as diag with one scale per rotary pair         (does not depend on the position)\n  diagn  as diag without the Hadamard step\n")
    s = edit(s, '''    ap.add_argument("--out", type=Path)\n''', '''    ap.add_argument("--out", type=Path)
    ap.add_argument("--offset", type=int, default=0, help="score at positions offset, offset + 1, ...; the maps are fitted at 0, 1, ...")
    ap.add_argument("--block", type=int, default=0, help="store Keys with positions relative to blocks of this many tokens")\n''')
    s = edit(s, '''        rows = nll(model, ids["validation"][: args.articles], args.device)\n''', '''        S.offset, S.block = args.offset, args.block
        rows = nll(model, ids["validation"][: args.articles], args.device)
        S.offset, S.block = 0, 0\n''')
    return s
src = open(SRC).read()
for name, steps in {"survivor1_channel_prediction": [p1, p3], "survivor2_unbiased_scale": [p2], "all": [p1, p3, p2]}.items():
    s = src
    for f in steps: s = f(s)
    open(f"v9_{name}.py", "w").write(s); compile(s, name, "exec")
    d = subprocess.run(["diff", "-u", "--label", "a/explore_v8.py", "--label", "b/explore_v8.py", SRC, f"v9_{name}.py"], capture_output=True, text=True).stdout
    open(f"{name}.patch", "w").write(d); print(name, d.count("\n+"), "lines added")
open("v9_gtd.py", "w").write(open("v9_survivor1_channel_prediction.py").read())
