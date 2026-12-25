"""Rotary tables on the tiny models with the real configs: Keys and Queries that the attention receives, turned back by published_arms.turn, are the outputs of the
projections; turning a mean Key forward gives what must be subtracted; rel_arms' weight per Key equals the sum over pairs written out."""
import sys; from tiny import *; import tiny, rel_arms
for key in ex.MODELS:
    real = tiny.make(key); model, cfg = ex.load(key, "cpu"); seen, raw = {}, {}; h, kv = cfg.num_attention_heads, cfg.num_key_value_heads
    def attention(m, q, k, v, mask, scaling, dropout=0.0, **kw): seen[m.layer_idx] = q, k, v, scaling; return pa.HARNESS(m, q, k, v, mask, scaling)
    ex.attention = attention
    for i, layer in enumerate(model.model.layers):
        a = layer.self_attn; note = lambda name, i=i: lambda m, args, out: raw.__setitem__((name, i), out[0])
        if hasattr(a, "qkv_proj"): a.qkv_proj.register_forward_hook(note("qkv"))
        else: (getattr(a, "q_norm", None) or a.q_proj).register_forward_hook(note("q")); (getattr(a, "k_norm", None) or a.k_proj).register_forward_hook(note("k"))
    n = 300; pos = torch.arange(n)
    with torch.no_grad(): model.model(input_ids=torch.tensor(tiny.words(5, 1, n)), use_cache=False)
    gaps, spins = [], []
    for i, (q, k, v, scaling) in seen.items():
        if ("qkv", i) in raw: x = raw["qkv", i]; q0, k0 = x[:, : h * 128], x[:, h * 128 : (h + kv) * 128]
        else: q0, k0 = raw["q", i], raw["k", i]
        for x, x0 in ((q, q0), (k, k0)):
            x0 = x0.reshape(n, -1, 128).transpose(0, 1); gaps.append(float((pa.turn(x, i, pos, back=True)[0] - x0).abs().max() / x0.abs().max())); gaps.append(float((pa.turn(x0[None], i, pos) - x).abs().max() / x.abs().max()))
        spins.append(round(float((k[0] - k0.reshape(n, -1, 128).transpose(0, 1)).norm() / k.norm()), 2))
    cos, sin = ex.S.rotary(0, pos, "cpu"); size = float((cos * cos + sin * sin).sqrt().mean())
    # weight per Key: x' W_s x = sum over later Queries t of w_ts (q_t' x)^2, x an error of the Key as it is stored
    from types import SimpleNamespace as NS; rel_arms.install(NS(model=NS(layers=dict(enumerate(model.model.layers))))); worst = 0
    for i in (0, 3):
        q, k, v, scaling = (x[:, :, :60].double() if torch.is_tensor(x) else x for x in seen[i]); rel_arms.TOP = 10**6; rel_arms.R.G[i] = rel_arms.R.G[i].double(); H = rel_arms.scan(i, q, k, v, scaling, 60)[1][0][0]; rep = h // kv; want = torch.zeros_like(H); g, vv = rel_arms.R.G[i], v[0].repeat_interleave(rep, 0)
        c, s = ex.S.rotary(i, torch.arange(60), "cpu"); A = torch.empty(60, 128, 128, dtype=torch.float64)
        for p in range(60):  # the rotation as a matrix, written out
            m, hh = torch.eye(128, dtype=torch.float64), len(c[0])
            for j in range(hh): m[j, j] = m[hh + j, hh + j] = c[p, j]; m[j, hh + j], m[hh + j, j] = -s[p, j], s[p, j]
            A[p] = torch.linalg.inv(m)
        for a in range(h):
            K = k[0, a // rep]; p = torch.softmax((q[0, a] @ K.T * scaling).masked_fill(torch.ones(60, 60).triu(1).bool(), -1e30), -1); o = p @ vv[a]
            for t in range(60):
                e = vv[a, : t + 1] - o[t]; w = p[t, : t + 1] ** 2 * ((e @ g[a]) * e).sum(-1); w[0] = 0; w[t] = 0; u = A[: t + 1] @ q[0, a, t].double(); want[a // rep] += (u * w[:, None].double()).T @ u
        worst = max(worst, float((H - want).norm() / want.norm()))
    print(f"{key}: hidden {cfg.hidden_size}, {h} Query and {kv} Value heads of 128, {real['num_hidden_layers']} layers, rotary channels {2 * cos.shape[-1]}, size of the table {size:.4f}, base {real['rope_theta']:.0f}; largest error of turning {max(gaps):.1e}; share of a Key changed by its rotation per layer {spins}; weight per Key against loops {worst:.1e}", flush=True)
    assert max(gaps) < 1e-4 and worst < 1e-3; rel_arms.TOP = 64
print("rotary checks passed")
