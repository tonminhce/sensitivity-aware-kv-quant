#!/usr/bin/env python3
"""EXPLORATORY: one bit budget per token and layer, shared by the KV heads, on top of the trellis codes. Same bytes per token as `tcqw`.

    python heads_arm.py --model qwen3-1.7b --out DIR --arms tcqw veig vheads kheads kvheads --regimes s1w0 --bits 2 3     # any option of published_arms.py
    python heads_arm.py --report --out DIR

  veig     Values in the eigenbasis of their moments weighted by W_O, whole bits 0..5 per channel, trellis; Keys as tcqw
  vheads   veig, but the 8 x 128 channels of a token share the budget; a head counts by the attention energy sum a^2 |v|^2 it has in the fitting text (floor 1/4 of the mean)
  kheads   Keys as tcqw with a budget per head, by the output error that the head causes in the fitting text at equal bits (same floor); Values as tcqw
  kvheads  kheads and vheads together
"""
import published_arms as pa, torch
P, ex, tr = pa.P, pa.ex, pa.trellis
tr.LEVELS[4][1] = ("oRQnw+laPtS3Hh2N2zZ/7haP0Ctv6uQ8JbGtDzvZ614=", 0.01383196)  # 1 bit, trained like the others on Gaussian vectors
NAMES = {"veig": (0, 1), "vheads": (0, 2), "kheads": (1, 0), "kvheads": (1, 2)}  # (Key budgets per head, Values: 0 tcq, 1 eigenbasis, 2 and shared budget)
for name in NAMES:
    pa.OURS[name], pa.ARMS[name] = ("tdiag", "tcqw", "tcq"), ("ours", 128)
MSE = [1.0, 0.278, 0.0745, 0.0192, 0.0049, 0.0013]  # trellis with 16 states on Gaussian vectors, 0..5 bits
FLOOR, SKIP, EPS = 0.25, 64, 2e-2
energy, keyerr, plan, wo, state = {}, {}, {}, {}, {}  # state: model, windows


def allot(var, total):
    "Whole bits per element, greedy; optimal because MSE is convex."
    b, gain = [0] * len(var), [v * (MSE[0] - MSE[1]) for v in var]
    for _ in range(total):
        j = max(range(len(var)), key=gain.__getitem__)
        b[j] += 1
        gain[j] = var[j] * (MSE[b[j]] - MSE[b[j] + 1]) if b[j] < 5 else -1.0
    return b


def out_proj(i, heads, d):
    if i not in wo:
        o = state["model"].model.layers[i].self_attn.o_proj.packed.rows(slice(None)).cpu().double()
        wo[i] = o.reshape(o.shape[0], heads, -1, d)  # [out, KV head, group, d]
    return wo[i]


def weights(q, k, a, b):
    s = q[:, :, a:b] @ k[:, None, :b].transpose(-1, -2) / k.shape[-1] ** 0.5
    j = torch.arange(b, device=k.device)
    return torch.softmax(s.masked_fill(j > j[a:, None], -torch.inf), -1)


def measure(i, query, key, value, bits=None):
    "Per KV head: attention energy of the Values (bits None), or the output error of tcqw Keys."
    kv, n, d = key.shape[1:]
    o, q = out_proj(i, kv, d), query[0].unflatten(0, (kv, -1))
    gram = torch.einsum("ohgc,ohge->hgce", o, o).float().to(key.device)
    kh = None if bits is None else torch.cat([key[:, :, :1], ORIGINAL("tcqw", key[:, :, 1:], bits, 0, i, None, None)], 2)[0]
    total = torch.zeros(kv)
    for a in range(min(SKIP, n // 2), n, pa.ROWS):
        p = weights(q, key[0], a, min(n, a + pa.ROWS))
        p.diagonal(a, -2, -1).zero_()  # regime s1n1: the newest token reads itself exact, so its own read must not steer the budgets
        if bits is None:
            e = p[..., 1:].square().sum(-2) * value[0, :, None, 1 : p.shape[-1]].square().mean(-1) * gram.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None]
        else:
            y = (weights(q, kh, a, min(n, a + pa.ROWS)) - p) @ value[0, :, None, : p.shape[-1]]
            e = (y @ gram) * y
        total += e.sum((1, 2, 3) if e.dim() == 4 else (1, 2)).cpu()
    return total


def attention(module, query, key, value, *args, **kw):
    i = module.layer_idx
    if P.phase == "stats":
        energy[i] = energy.get(i, 0.0) + measure(i, query, key, value)
    elif P.phase == "keyerr":
        keyerr[i, state["bits"]] = measure(i, query, key, value, state["bits"])
    return PLAIN(module, query, key, value, *args, **kw)


def statistics(model, windows, device):
    for store in (energy, keyerr, plan, wo):
        store.clear()
    state.update(model=model, windows=windows)
    stats = STATISTICS(model, windows, device)
    state["v"] = {i: row["v"] / row["n"] for i, row in stats.items()}
    return stats


def fit_maps(*args):
    plan.clear(), keyerr.clear()
    return FIT_MAPS(*args)


def share(x):
    return (x / x.mean()).clamp(min=FLOOR)


def value_plan(i, bits, mode, device):
    "Per head: v = z @ back, z = v @ to has unit variance; bits and squared weight per channel."
    if (i, bits, mode) not in plan:
        cov, heads, d = state["v"][i], *state["v"][i].shape[:2]
        o = out_proj(i, heads, d)
        cov = ex.shrink(cov * d / cov.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None], EPS)
        low = torch.linalg.cholesky(ex.shrink(torch.einsum("ohgc,ohge->hce", o, o), 1e-2))
        lam, u = torch.linalg.eigh(low.transpose(-1, -2) @ cov @ low)
        gam, each = share(energy[i] / o.square().sum((0, 2, 3)).float()) if mode == 2 else torch.ones(heads), d * bits + 20
        rel = lam  # holds the size of W_O, so it is divided out of the energy
        w = allot((gam[:, None] * rel).flatten().tolist(), heads * each) if mode == 2 else sum((allot(r.tolist(), each) for r in rel), [])
        rows = []
        for h in range(heads):
            b, to, back, weight = torch.tensor(w[d * h : d * h + d]), low[h] @ u[h], torch.linalg.solve(low[h].T, u[h]).T, lam[h].clone()
            t, ti = torch.eye(d, dtype=torch.float64), torch.eye(d, dtype=torch.float64)
            for x in set(b.tolist()) - {0}:  # channels of one width share a rotation: heavy tails spread
                at = (b == x).nonzero()[:, 0]
                r, m, rot = lam[h, at].pow(0.25), lam[h, at].sqrt().mean(), ex.hadamard(len(at))
                t[at[:, None], at], ti[at[:, None], at], weight[at] = (rot / r).T / m.sqrt(), rot * r * m.sqrt(), m * m
            rows.append(((to @ t).float().to(device), (ti @ back).float().to(device), b.tolist(), weight.float().to(device)))
        plan[i, bits, mode] = rows
    return plan[i, bits, mode]


def trellis_path(z, widths, weight):
    "tr.best_path with a weight per element; returns the levels."
    if z.shape[1] <= 128:  # same codes in C
        at = tr.fastpath.run(tr, z, widths, 4, weight=weight)
        return torch.stack([tr.levels(4, b, z.device)[at[:, j]] for j, b in enumerate(widths)], 1)
    n, cost, back = len(z), z.new_zeros(len(z), 16), []
    for j, b in enumerate(widths):
        e = (z[:, j : j + 1] - tr.levels(4, b, z.device)).square().view(n, 16, 1 << (b - 1), 2) * weight[j]
        e, sym = e.min(2)
        cost, old = (cost[:, :, None] + e).view(n, 2, 16).min(1)
        back.append((old.to(torch.uint8), sym.view(n, -1).to(torch.uint8)))
    s, out = cost.argmin(1, keepdim=True), []
    for b, (old, sym) in zip(widths[::-1], back[::-1]):
        full = (old.gather(1, s).long() << 4) + s
        s = full >> 1
        out.append(tr.levels(4, b, z.device)[(s << b) + 2 * sym.gather(1, full).long() + (full & 1)])
    return torch.cat(out[::-1], 1)


def values(x, bits, i, mode):
    out = []
    for v, (to, back, widths, weight) in zip(x[0], value_plan(i, bits, mode, x.device)):
        z, y = v @ to, torch.zeros_like(v)
        on = torch.tensor([j for j, b in enumerate(widths) if b], device=x.device)
        s = z[:, on].square().mean(-1, keepdim=True).sqrt()
        s = tr.log8(torch.where(s == 0, torch.ones_like(s), s))
        y[:, on] = trellis_path(z[:, on] / s, [b for b in widths if b], weight[on])
        num, den = (z * y * weight).sum(-1, keepdim=True), (y * y * weight).sum(-1, keepdim=True)
        out.append(y * tr.log8(torch.where(num > 0, num / den, torch.zeros_like(num))) @ back)
    return torch.stack(out)[None]


def keys(x, bits, i):
    heads, d = x.shape[1], x.shape[-1]
    if (i, bits) not in keyerr:  # one more pass over the last fitting window
        state["bits"], arm, P.phase, P.arm = bits, P.arm, "keyerr", None
        state["model"].model(input_ids=torch.tensor([state["windows"][-1]], device=x.device), use_cache=False)
        P.phase, P.arm = None, arm
    if ("k", i, bits) not in plan:
        w = allot(share(keyerr[i, bits]).repeat_interleave(d).tolist(), heads * (d * bits + 20))
        plan["k", i, bits] = [sum(w[d * h : d * h + d]) for h in range(heads)]
    (m, inv), root, out = P.maps["tdiag"][0][i], pa.root("tdiag", i), []
    for h, n in enumerate(plan["k", i, bits]):
        w, u = [n // d] * (d - n % d) + [n // d + 1] * (n % d), x[0, h] @ m[h].T
        parts = []
        for v in u.split(512):
            s = v.square().mean(-1, keepdim=True).sqrt()
            s = tr.log8(torch.where(s == 0, torch.ones_like(s), s))
            at = tr.best_path_weighted((v / s)[None], w, 4, root[h : h + 1])
            y = torch.cat([tr.levels(4, b, x.device)[at[:, j : j + 1]] for j, b in enumerate(w)], 1)
            a, z = y @ root[h].T, v @ root[h].T
            num, den = (a * z).sum(-1, keepdim=True), a.square().sum(-1, keepdim=True)
            parts.append(y * tr.log8(torch.where(num > 0, num / den, torch.zeros_like(num))))
        out.append(torch.cat(parts) @ inv[h].T)
    return torch.stack(out)[None]


def quantized(name, x, bits, side, i, pos, query):
    mode = NAMES[name][side] if name in NAMES else 0
    if not mode:
        return ORIGINAL("tcqw" if name in NAMES else name, x, bits, side, i, pos, query)
    return values(x, bits, i, mode) if side else keys(x, bits, i)


ORIGINAL, PLAIN, STATISTICS, FIT_MAPS = pa.quantized, pa.attention, pa.statistics, pa.fit_maps
pa.quantized, pa.attention, ex.attention, pa.statistics, pa.fit_maps = quantized, attention, attention, statistics, fit_maps

if __name__ == "__main__":
    pa.main()
