"""Builds explore_v8_tcq.py from explore_v8.py and writes tcq.patch; the levels are the int8 numbers a kernel would use."""
import base64, difflib, sys, torch
SRC='/private/tmp/claude-501/s/395372284326/scratchpad/explore_v8.py'
T=torch.load('tables1.pt'); M=4
def pack(m):
    out=[]
    for b in (2,3,4,5):
        t=T[m][b]; u=float(t.abs().max())/127; out.append((base64.b64encode((t/u).round().to(torch.int8).numpy().tobytes()).decode(),u))
    return out
def lit(m):
    rows=''.join(f'        {b}: ("{s}", {u:.8f}),\n' for b,(s,u) in zip((2,3,4,5),pack(m)))
    return f'    {m}: {{\n{rows}    }},\n'
NEW='''
# Levels of `lloyd` (0 state bits) and `tcq` (4 state bits): int8 numbers and their unit, trained on Gaussian vectors with
# rms 1 (generalized Lloyd). Index for `tcq`: last 4 coded bits, then the b-bit symbol, whose lowest bit is the coded bit.
LEVELS = {
'''+lit(0)+lit(M)+'''}  # fmt: skip
_levels: dict = {}


def levels(m, b, device):
    if (m, b, device) not in _levels:
        text, unit = LEVELS[m][b]
        _levels[m, b, device] = torch.tensor(np.frombuffer(base64.b64decode(text), dtype=np.int8).astype(np.float32) * unit, device=device)
    return _levels[m, b, device]


def log8(s):
    """One-byte scale: steps of 2^(1/16), so the byte spans 16 octaves around a constant of the head."""
    return torch.exp2(torch.round(torch.log2(s) * 16) / 16)


def best_path(z, widths, m):
    """Viterbi search over 2^m states for the rows of z [N, d]; returns the table index of every element.

    One bit per symbol enters the state (Ungerboeck's trellis), so an index needs only the bits stored next to it.
    The start state is free; its m bits are stored.
    """
    n, states = z.shape[0], 1 << m
    cost, back = z.new_zeros(n, states), []
    for j, b in enumerate(widths):
        e = (z[:, j : j + 1] - levels(m, b, z.device)).square().view(n, states, 1 << (b - 1), 2)
        e, sym = e.min(2)
        cost, old = (cost[:, :, None] + e).view(n, 2, states).min(1)
        back.append((old.to(torch.uint8), sym.view(n, -1).to(torch.uint8)))
    s, out = cost.argmin(1, keepdim=True), []
    for b, (old, sym) in zip(widths[::-1], back[::-1]):
        full = (old.gather(1, s).long() << m) + s  # m + 1 coded bits, the newest lowest
        s = full >> 1
        out.append((s << b) + 2 * sym.gather(1, full).long() + (full & 1))
    return torch.cat(out[::-1], 1)


def best_path_weighted(z, widths, m, root):
    """As `best_path` for z [heads, N, d], but for the error (z - y)^T R^T R (z - y) with R = root [heads, d, d], lower triangular.

    Every survivor carries the feedback of its own errors to the later elements, as GPTQ does for a single path. Not exact.
    """
    h, n, d = z.shape
    states, z = 1 << m, z[:, :, None]
    diag = root.diagonal(dim1=-2, dim2=-1)
    unit = (root / diag[..., None])[:, None, None]  # [heads, 1, 1, d, d]
    cost, back = z.new_zeros(h, n, states), []
    fed = z.new_zeros(h, n, states, d)  # feedback into the elements j.. of every survivor
    for j, b in enumerate(widths):
        table = levels(m, b, z.device).view(states, 1 << (b - 1), 2)
        gap = (z[..., j] + fed[..., 0])[..., None, None] - table
        e, sym = gap.square().min(3)
        cost, old = (cost[..., None] + e * diag[:, None, None, j : j + 1].square()).view(h, n, 2, states).min(2)
        full = (old << m) + torch.arange(states, device=z.device)
        s, u = full >> 1, sym.view(h, n, -1).gather(2, full)
        back.append((old.to(torch.uint8), sym.view(h * n, -1).to(torch.uint8)))
        if j + 1 < d:
            err = z[..., j] - table.reshape(-1)[(s << b) + 2 * u + (full & 1)]
            fed = fed[..., 1:].gather(2, s[..., None].expand(-1, -1, -1, d - j - 1)) + err[..., None] * unit[..., j + 1 :, j]
    s, out = cost.view(h * n, -1).argmin(1, keepdim=True), []
    for b, (old, sym) in zip(widths[::-1], back[::-1]):
        full = (old.view(h * n, -1).gather(1, s).long() << m) + s
        s = full >> 1
        out.append((s << b) + 2 * sym.gather(1, full).long() + (full & 1))
    return torch.cat(out[::-1], 1)


def compact(x, bits, m, root=None):
    """`lloyd` (m = 0) and `tcq` (m = 4) in the bytes of `mid`: d * bits / 8 + 4 per vector.

    The scale takes one byte instead of four. The 24 bits saved hold the start state and one more bit for the last 24 - m
    elements. The scale is refitted by least squares after the codes are known. With `root` (code `tcqw`) the codes minimize
    the score or output error expected from the calibration moments; what is stored and how it is read do not change.
    """
    d, extra = x.shape[-1], 24 - m
    widths, out = [bits] * (d - extra) + [bits + 1] * extra, []
    for v in x.reshape(-1, d).split(8192) if root is None else x[0].split(512, 1):
        v = v.reshape(-1, d)
        s = v.square().mean(-1, keepdim=True).sqrt()
        s = log8(torch.where(s == 0, torch.ones_like(s), s))
        z = v / s
        if root is not None:
            at = best_path_weighted(z.view(x.shape[1], -1, d), widths, m, root)
        elif m:
            at = best_path(z, widths, m)
        else:
            tables = (levels(0, b, x.device) for b in widths)
            at = torch.stack([torch.bucketize(z[:, j].contiguous(), (t[1:] + t[:-1]) / 2) for j, t in enumerate(tables)], 1)
        y = torch.cat([levels(m, b, x.device)[part] for b, part in ((bits, at[:, : d - extra]), (bits + 1, at[:, d - extra :]))], 1)
        if root is not None:  # least squares in the same metric
            wide = lambda t: (t.view(x.shape[1], -1, d) @ root.transpose(-1, -2)).view(-1, d)  # noqa: E731
            num, den = (wide(y) * wide(v)).sum(-1, keepdim=True), wide(y).square().sum(-1, keepdim=True)
        else:
            num, den = (y * v).sum(-1, keepdim=True), y.square().sum(-1, keepdim=True)
        out.append(y * log8(torch.where(num > 0, num / den, torch.zeros_like(num))))  # a zero vector gets the scale 0
    return torch.cat(out).view_as(x) if root is None else torch.cat([y.view(x.shape[1], -1, d) for y in out], 1)[None]

'''
s=open(SRC).read()
def rep(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
rep('import argparse\nimport json','import argparse\nimport base64\nimport json')
rep('    code = "max"  # see quant and kivi','    code = "max"  # see quant, compact and kivi')
rep('    clip  the scale with the smallest squared error among CLIPS times the max-abs scale\n    """\n    if bits == 16:\n        return x\n',
    '    clip  the scale with the smallest squared error among CLIPS times the max-abs scale\n    lloyd, tcq  see compact; 8 bits fall back to mid with clip\n    """\n    if bits == 16:\n        return x\n    if S.code in ("lloyd", "tcq") and bits < 8:\n        return compact(x, bits, 4 if S.code == "tcq" else 0)\n')
rep('        if S.code == "mid":\n','        if S.code != "max":\n')
rep('    if not S.clip:\n','    if not S.clip and S.code in ("max", "mid"):\n')
rep('\ndef kivi(x, bits, side):',NEW+'\ndef kivi(x, bits, side):')
rep('S.code = next((c for c in ("mid", "kivi") if','S.code = next((c for c in ("mid", "kivi", "lloyd", "tcq") if')
rep("def quant(x, bits):","def quant(x, bits, root=None):")
s=s.replace('compact(x, bits, 4 if S.code == "tcq" else 0)','compact(x, bits, 0 if S.code == "lloyd" else 4, root if S.code == "tcqw" else None)').replace('S.code in ("lloyd", "tcq") and','S.code in ("lloyd", "tcq", "tcqw") and').replace('("mid", "kivi", "lloyd", "tcq")','("mid", "kivi", "lloyd", "tcqw", "tcq")').replace('lloyd, tcq  see compact;','lloyd, tcq, tcqw  see compact;')
rep('    m, inv = pair\n    return quant(x @ m.transpose(-1, -2), bits) @ inv','    m, inv, *root = pair\n    return quant(x @ m.transpose(-1, -2), bits, *root) @ inv')
rep('                store[layer] = tuple(x.float().to(device) for x in transform(kind, cov / row["n"], weight, eps))','                m, inv = transform(kind, cov / row["n"], weight, eps)\n                store[layer] = tuple(x.float().to(device) for x in (m, inv, error_root(inv, weight)))')
rep('def fit(model, cfg, stats','''LAMBDA = 0.1


def error_root(inv, weight, lam=None):
    """Lower triangular R with R^T R = the error weight of the stored vector, plus a share `lam` of its mean for the identity."""
    w = inv.transpose(-1, -2) @ weight @ inv
    w = shrink(w, LAMBDA if lam is None else lam).flip(-1, -2)
    return torch.linalg.cholesky(w).flip(-1, -2).transpose(-1, -2)


def fit(model, cfg, stats''')
rep('store.update({i: (m * c, m_inv / c) for i, (m, m_inv) in store.items()})','store.update({i: (m * c, m_inv / c, *root) for i, (m, m_inv, *root) in store.items()})')
rep('m, m_inv = S.mk.get(i, (eye, eye))','m, m_inv = S.mk.get(i, (eye, eye))[:2]')
rep('w, w_inv = S.mv.get(i, (eye, eye))','w, w_inv = S.mv.get(i, (eye, eye))[:2]')
open('explore_v8_tcq.py','w').write(s)
open('tcq.patch','w').writelines(difflib.unified_diff(open(SRC).read().splitlines(1),s.splitlines(1),'a/explore_v8.py','b/explore_v8.py'))
