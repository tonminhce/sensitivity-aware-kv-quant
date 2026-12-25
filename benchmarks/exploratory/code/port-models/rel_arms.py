#!/usr/bin/env python3
"""EXPLORATORY: `tcqw` with a weight per Key that the encoder knows at write time. Same bytes, same decoder as tcqw / tcq.

    import rel_arms; rel_arms.install(model)     # before pa.statistics; then score the arms below as any arm of published_arms, regime s1w0
    python rel_arms.py --model qwen3-1.7b --out DIR --regimes s1w0 --bits 2 3 --arms tcqw tcqr tcqp tcqn tcqo tcqov
    python rel_arms.py                           # check on one layer of the saved tensors, CPU

  tcqr   W_s = R_s C R_s' + own: C = moment of the calibration Queries in the frame of the Key they read, each pair weighted by
         a_ts^2 |(v_s - o_t) Wo|^2 (what an error of this score does to the layer output); own = the Query of the token itself
  tcqp   tcqr, and the part of C explained by the Key itself: readers have the mean B k_s (regression on the calibration pairs)
  tcqn   tcqp without the own Query (for regimes where the newest token is read exact)
  tcqo   tcqp with the sums of the text itself added to those of the calibration texts (these count as PRIOR tokens); they are
         updated 16 times per text and never contain the block of the Key that is being written
  tcqov  tcqo for Keys, and Values searched in the metric of the output weights
"""
import math

import torch

import published_arms as pa

P, trellis, ex = pa.P, pa.trellis, pa.ex
NEW = {"tcqr": (0, 1, 0), "tcqp": (1, 1, 0), "tcqn": (1, 0, 0), "tcqo": (1, 1, 1), "tcqov": (1, 1, 1)}  # name: (regression, own Query, online)
TOP, FIRST, RIDGE, PRIOR, ROWS = 64, 1, 0.3, 128, 256  # largest weights per Query that are summed; exact first tokens; ridge of B; see tcqo; Queries at once


class R:
    patched = False
    block = 32  # tokens between two updates of the sums of the text
    G: dict = {}  # layer -> W_o' W_o per Query head
    sums: dict = {}  # layer -> calibration sums
    run = None  # sums of the current text and layer, per block
    own: dict = {}  # layer -> weight of every token's own Query in the current text
    rootv: dict = {}
    want = staticmethod(lambda: True)
    hook, hooked = None, ()


def scan(i, q, k, v, scaling, block):
    """Weight w_ts of the error of every score (Query t, Key s), 0 for exact tokens. Returns the weights w_tt [Query heads, tokens] and
    the sums over the other pairs H, X, Z [blocks of Queries, heads, d, d] and w [blocks, heads]; block 0: no sums."""
    kv, n, d, rep = k.shape[1], q.shape[2], q.shape[-1], q.shape[1] // k.shape[1]
    pos, g, vv = torch.arange(n), R.G[i].to(q.device), v[0].repeat_interleave(rep, 0)
    kt, vg, kk = pa.turn(k, i, pos, back=True)[0], vv @ g, k[0].repeat_interleave(rep, 0).transpose(-1, -2)
    cos, sin = ex.S.rotary(i, pos, q.device)
    size = cos * cos + sin * sin
    cos, sin, own = cos / size, -sin / size, []
    out = [torch.zeros((n - 1) // block + 1, kv, *([d, d] if j < 3 else []), device=q.device) for j in range(4)] if block else None
    step = min(block or ROWS, ROWS)
    for t0 in range(0, n, step):
        now, t = q[0, :, t0 : t0 + step], torch.arange(t0, min(n, t0 + step), device=q.device)
        a = torch.softmax((now @ kk * scaling).masked_fill(torch.arange(n, device=q.device) > t[:, None], -math.inf), -1)
        o = a @ vv
        w = a * a * ((vg * vv).sum(-1)[:, None] - 2 * o @ vg.transpose(-1, -2) + ((o @ g) * o).sum(-1)[..., None]).clamp(min=0)
        w[..., :FIRST] = 0
        row = torch.arange(len(t), device=q.device)
        own.append(w[:, row, t].clone())
        if not block:
            continue
        w[:, row, t] = 0
        top, at = w.topk(min(TOP, n), -1)
        w, e = torch.zeros_like(w).scatter(-1, at, top), t0 // block
        for h in range(w.shape[0]):
            rows = now[h, :, None].expand(-1, at.shape[-1], -1)
            rows = (pa.es.rotate(rows, cos[at[h]], sin[at[h]]) * top[h, ..., None].sqrt()).flatten(0, 1)
            j = h // rep
            out[0][e, j] += rows.T @ rows
            out[1][e, j] += pa.es.rotate(w[h].T @ now[h], cos, sin).T @ kt[j]
            out[2][e, j] += (kt[j] * w[h].sum(0)[:, None]).T @ kt[j]
            out[3][e, j] += w[h].sum()
    return torch.cat(own, 1), out and [x.cpu().double() for x in out]


def collect(i, q, k, v, scaling):
    s, n = R.sums.setdefault(i, [0.0] * 5), q.shape[2]
    for j, x in enumerate(scan(i, q, k, v, scaling, n)[1]):
        s[j] = s[j] + x[0]
    s[4] += n - FIRST


def fitted(i, reg, block, device):
    "C per Key, weight per Key, B; block: number of whole blocks of the text that are already written, None: calibration only"
    H, X, Z, w, n = R.sums[i]
    H, X, Z, w = H / n, X / n, Z / n, w / n
    if block is not None:
        H, X, Z, w = ((a * PRIOR + b[:block].sum(0)) / (PRIOR + block * R.block) for a, b in zip((H, X, Z, w), R.run))
    dead = Z.diagonal(dim1=-2, dim2=-1).sum(-1) < 1e-20  # a head whose errors never matter in the fitting windows (0 in FP32): plain rounding
    if dead.any():
        eye = torch.eye(Z.shape[-1], dtype=Z.dtype)
        H, X, Z = (torch.where(dead[:, None, None], y, x) for x, y in ((H, eye), (X, 0 * eye), (Z, eye)))
    B = torch.zeros_like(H)
    if reg:
        B = torch.linalg.solve(ex.shrink(Z, RIDGE), X.transpose(-1, -2)).transpose(-1, -2)
        H = H - B @ X.transpose(-1, -2) - X @ B.transpose(-1, -2) + B @ Z @ B.transpose(-1, -2)
    return [x.float().to(device) for x in (H, w, B)]


def lower(w, ridge=0.1):
    "R with R'R = w / mean diagonal + 0.1 I"
    w = w / w.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] + ridge * torch.eye(w.shape[-1], device=w.device)
    w = w.flip(-1, -2).cpu()  # ponytail: Cholesky on the CPU, on the GPU if it supports it
    low, bad = torch.linalg.cholesky_ex(w)
    for more in (0.1, 1.0, 10.0):  # rounding can leave a negative eigenvalue in a head with almost no weight; the others keep their factor
        if not bad.any():
            break
        low, bad = torch.linalg.cholesky_ex(w + more * (bad > 0)[..., None, None] * torch.eye(w.shape[-1]))
    assert not bad.any(), "weight of a Key is not positive definite"
    return low.flip(-1, -2).transpose(-1, -2).to(w.device)


def turned(m, i, pos, device):
    "R_s m R_s' for every position; m [heads, tokens or 1, d, d]"
    cos, sin = (x[:, None] for x in ex.S.rotary(i, pos, device))
    m = pa.es.rotate(m, cos, sin).transpose(-1, -2)
    return pa.es.rotate(m, cos, sin)


def search(z, widths, m, root):
    "trellis.best_path_weighted for root [heads, tokens, d, d]"
    h, n, d = z.shape
    if m == 4 and d <= 128:  # same codes in C, one root per vector
        return trellis.fastpath.run(trellis, z.reshape(-1, d), widths, m, root.reshape(-1, d, d)).view(h, n, d)
    states, z = 1 << m, z[:, :, None]
    diag = root.diagonal(dim1=-2, dim2=-1)
    unit = (root / diag[..., None])[:, :, None]
    cost, back, fed = z.new_zeros(h, n, states), [], z.new_zeros(h, n, states, d)
    for j, b in enumerate(widths):
        table = trellis.levels(m, b, z.device).view(states, 1 << (b - 1), 2)
        e, sym = ((z[..., j] + fed[..., 0])[..., None, None] - table).square().min(3)
        cost, old = (cost[..., None] + e * diag[:, :, None, j : j + 1].square()).view(h, n, 2, states).min(2)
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
    return torch.cat(out[::-1], 1).view(h, n, d)


def keys(name, x, bits, i, pos, query, kind="tdiag", raw=None):
    "raw: the Key itself if x is what is left of it after a prediction"
    m, inv = P.maps[kind][0][i]
    white = kind.startswith("white")
    reg, own, online = NEW[name]
    kt, u, out = pa.turn(x if raw is None else raw, i, pos, back=True)[0], (x @ m.transpose(-1, -2))[0], []
    d, extra, rep = x.shape[-1], 20, query.shape[1] // x.shape[1]
    widths, r2 = [bits] * (d - extra) + [bits + 1] * extra, lambda r, y: (r @ y[..., None])[..., 0]  # noqa: E731
    for part in torch.arange(len(pos)).split([int(z) for z in torch.bincount(pos.cpu() // min(R.block, 128)) if z]):
        at, v = pos[part], u[:, part]
        if online or part[0] == 0:
            c, sw, b = fitted(i, reg, int(at[0]) // R.block if online else None, x.device)
        w = c[:, None]
        if reg:
            p = kt[:, part] @ b.transpose(-1, -2)
            w = w + sw[:, None, None, None] * p[..., None] * p[..., None, :]
        w = turned(w.expand(-1, len(at), -1, -1), i, at, x.device)
        if own:
            q = (query[0][:, at] * R.own[i][:, at, None].sqrt()).unflatten(0, (-1, rep)).transpose(1, 2)  # [heads, tokens, rep, d]
            w = w + q.transpose(-1, -2) @ q
        root = lower(inv.transpose(-1, -2)[:, None] @ w @ inv[:, None], 0.01 if white else 0.1)
        s = v.square().mean(-1, keepdim=True).sqrt()
        s = trellis.log8(torch.where(s == 0, torch.ones_like(s), s))
        s = trellis.log8(s * 1.05) if white else s
        code = search(v / s, widths, 4, root)
        y = torch.cat([trellis.levels(4, w_, x.device)[part] for w_, part in ((bits, code[..., : d - extra]), (bits + 1, code[..., d - extra :]))], -1)
        ry = r2(root, y)
        num, den = (ry * r2(root, v)).sum(-1, keepdim=True), ry.square().sum(-1, keepdim=True)
        if white:  # <output, v>_W = <v, v>_W, as compact(unbiased=True)
            num, den = torch.where(num > 0, r2(root, v).square().sum(-1, keepdim=True), num), torch.where(num > 0, num, torch.ones_like(num))
        out.append(y * trellis.log8(torch.where(num > 0, num / den, torch.zeros_like(num))))
    return (torch.cat(out, 1) @ inv.transpose(-1, -2))[None]


for _name in NEW:
    pa.OURS[_name], pa.ARMS[_name] = ("tdiag", "tcqw", "tcq"), ("ours", 128)


def install(model):
    for store in (R.G, R.sums, R.own, R.rootv):
        store.clear()
    for i, layer in (model.model.layers.items() if isinstance(model.model.layers, dict) else enumerate(model.model.layers)):
        o = layer.self_attn.o_proj.packed.rows(slice(None)).cpu().float()
        o = o.unflatten(1, (-1, 128)).transpose(0, 1)  # ponytail: head size 128, true for the four models
        R.G[i] = o.transpose(-1, -2) @ o
    if R.patched:
        return
    R.patched, attention, quantized = True, pa.attention, pa.quantized

    def new_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        i = module.layer_idx
        if P.phase == "stats" and R.want():
            collect(i, query, key, value, scaling)
        elif P.arm and P.arm[0] in NEW:
            assert P.arm[1] in ("s1w0", "s1n1")
            R.block = max(32, query.shape[2] // 16)  # the statistics come from the exact cache; a real encoder has the quantized one (t6.py: same result)
            R.own[i], R.run = scan(i, query, key, value, scaling, R.block * NEW[P.arm[0]][2])
        return attention(module, query, key, value, attention_mask, scaling, dropout, **kw)

    def new_quantized(name, x, bits, side, i, pos, query):
        if name not in NEW or (side == 1 and name != "tcqov"):
            return quantized(name, x, bits, side, i, pos, query)
        if side == 0:
            return R.hook(name, x, bits, i, pos, query) if name in R.hooked else keys(name, x, bits, i, pos, query)
        m, inv = P.maps["tdiag"][1][i]
        if i not in R.rootv:
            g = R.G[i].to(x.device)
            R.rootv[i] = lower(inv.transpose(-1, -2) @ g.view(x.shape[1], -1, *g.shape[1:]).sum(1) @ inv)
        return trellis.compact(x @ m.transpose(-1, -2), bits, 4, R.rootv[i]) @ inv.transpose(-1, -2)

    pa.attention = ex.attention = new_attention
    pa.quantized = new_quantized


if __name__ == "__main__":
    import sys
    import time

    if "--model" in sys.argv:  # the command line of published_arms, with the arms above
        fit = pa.statistics
        pa.statistics = lambda model, *a: (install(model), fit(model, *a))[1]
        sys.exit(pa.main())
    from types import SimpleNamespace as NS

    import offline_real as o

    for i in (0, 9):
        fake = o.Layer(i)
        model = NS(model=fake)
        install(model)
        pa.fit_maps(model, None, pa.statistics(model, [[0], [1], [2]], "cpu"), 512, "cpu")
        text = torch.tensor([[3]])
        with torch.no_grad():
            P.arm = None
            ref = fake(text)[256:]
            for name in ("tcqw", "tcqr", "tcqp", "tcqn", "tcqo", "tcqov"):
                t0, P.arm = time.time(), (name, "s1w0", 2)
                print(i, name, round(1e3 * float((fake(text)[256:] - ref).pow(2).sum() / ref.pow(2).sum()), 2), f"{time.time() - t0:.1f}s", flush=True)
