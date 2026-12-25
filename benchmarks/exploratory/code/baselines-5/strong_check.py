"""Checks of strong_arms.py on the CPU with a tiny random model. python strong_check.py [codes | model]: two parts keep each below 600 MB"""
import functools, itertools, math, time
import numpy as np, torch
import strong_arms as sa
pa, F, P = sa.pa, sa.F, sa.P

def model_():
    from transformers import AttentionInterface, AutoConfig, AutoModelForCausalLM
    from transformers.masking_utils import AttentionMaskInterface, eager_mask
    AttentionInterface.register("kvx", sa.attention); AttentionMaskInterface.register("kvx", eager_mask)
    torch.manual_seed(0)
    cfg = AutoConfig.for_model("qwen3", vocab_size=300, hidden_size=128, intermediate_size=256, num_hidden_layers=3, num_attention_heads=8, num_key_value_heads=4, head_dim=128, max_position_embeddings=8192, pad_token_id=0, tie_word_embeddings=False)
    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="kvx").eval().requires_grad_(False)
    for mod in m.modules():
        if isinstance(mod, torch.nn.Linear): mod.packed = pa.Dense(mod.weight)
    m.lm_head.weight.mul_(30); m.model.rotary_emb.register_forward_pre_hook(pa.ex.shift_positions, with_kwargs=True); pa.ex.S.rotary = pa.ex.rotary_table(m)
    return m, cfg

def codes():
    c = torch.arange(256.); c = c[(c % 128) < 127]
    assert torch.equal(sa.e4m3(sa.e4m3_value(c))[c != 128], c[c != 128]); assert float(sa.e4m3_value(torch.tensor(126.))) == 448
    x = torch.randn(600, 1024, generator=torch.Generator().manual_seed(3))
    for b in (2, 3, 4):
        q, s = sa.higgs_encode(x, b); y = sa.higgs_decode(q, s, b)
        print(f"  higgs {b} bits: relative error on Gaussian {float((y - x).pow(2).sum() / x.pow(2).sum()):.5f}; bytes per 1,024 numbers {q.shape[1] * 2 * b / 8 + 2:.0f} = {(q.shape[1] * 2 * b + 16) / 1024:.4f} bits per value")
    r = torch.linalg.qr(torch.randn(128, 128))[0]; x = x[:, :128]; q, s, z = sa.oscar_encode(x, r, 2, .96)
    raw = np.packbits(((q.numpy().astype(np.uint8)[..., None] >> np.arange(2)) & 1).reshape(len(q), -1), axis=1); raw = np.concatenate([raw, s.numpy().astype("<f2").view(np.uint8), z.numpy().astype("<f2").view(np.uint8)], 1)
    bits = np.unpackbits(raw[:, :32], axis=1).reshape(len(q), 128, 2) @ np.array([1, 2]); s2, z2 = (torch.from_numpy(raw[:, a:a + 2].copy().view("<f2").astype(np.float32)) for a in (32, 34))
    assert torch.equal(sa.oscar_decode(torch.from_numpy(bits).float(), s2, z2, r), sa.oscar_decode(q, s, z, r)); print(f"  oscar: {raw.shape[1]} bytes per 128 numbers = {raw.shape[1] / 16} bits per value, decoded from the bytes alone")
    t = (x @ r).abs(); assert torch.allclose((sa.oscar_decode(q, s, z, torch.eye(128)).abs().amax(-1)), torch.quantile(t, .96, dim=-1), rtol=.03)
    pa.REGIMES["paper"] = 64, 256; print(f"  oscar at 128K tokens with 64 + 256 exact tokens: {sa.stored('oscar', 'paper', 2, 131072)[0]:.3f} bits, paper 2.28"); del pa.REGIMES["paper"]
    print(f"  AQUA-KV, 28 layers of 1,024 Key and Value numbers: predictors {27 * 3 * 1024 ** 2 * 2 / 2 ** 20:.0f} MiB, paper 162; HIGGS {2 + 16 / 1024:.3f}, paper 2.02")
    x = torch.randn(50, 1024) * torch.logspace(0, -2, 1024)
    for size, kind in ((1, "int2"), (4, "int4"), (64, "fp8"), (1, "one"), (16, "int2")):
        u = x[:, : size * 16]; b = sa.to_bytes(u, kind); assert b.shape[1] * 8 == sa.price(size, kind) and torch.equal(sa.from_bytes(b, size, kind), sa.blockwise(u, kind)), kind
    # the dynamic program against all ways to cut 5 cells
    d = torch.randn(200, 80, generator=torch.Generator().manual_seed(5)) * torch.logspace(1, -1.5, 80); kinds = ("int2", "int4", "fp8")
    err = {(a, s, k): float((sa.blockwise(d[:, a * 16:(a + s) * 16], k) - d[:, a * 16:(a + s) * 16]).pow(2).sum()) for s in (1, 4) for a in range(6 - s) for k in (*kinds, *(("one",) if s == 1 else ()))}
    zero = [float(d[:, a * 16:a * 16 + 16].pow(2).sum()) for a in range(5)]
    def best(a, left): return 0. if a == 5 else min([zero[a] + best(a + 1, left)] + [err[a, s, k] + best(a + s, left - sa.price(s, k)) for s, k in {(s, k) for (b, s, k) in err if b == a} if sa.price(s, k) <= left])
    for budget in (96, 200, 330, 700): assert abs(sa.plan(d, budget, False)[1] * sum(zero) / best(0, budget // 32 * 32) - 1) < 1e-4; assert sum(sa.price(s, k) for _, s, k in sa.plan(d, budget, False)[0]) <= budget
    print("  KVTC blocks: decoded from bytes alone; the dynamic program equals exhaustive search")

def window():
    "attention() with P.cache against one query at a time."
    class M: layer_idx = 0
    g = torch.Generator().manual_seed(1); n = 420; q, k, v, ke, ve = (torch.randn(1, c, n, 128, generator=g) for c in (4, 2, 2, 2, 2)); P.cache = {0: (ke, ve)}
    for regime, (first, w) in (("s1n1", (1, 1)), ("s4w128", (4, 128))):
        P.arm = "turbo", regime, 2; got = pa.attention(M, q, k, v, None, 128 ** -.5)[0][0].transpose(0, 1); worst = 0
        kc, vc = pa.turbo(ke, 2), pa.turbo(ve, 2)
        for t in (0, 3, 4, 5, 131, 132, 133, 259, 260, 300, 419):
            K, V = kc[0, :, :t + 1].clone(), vc[0, :, :t + 1].clone(); K[:, :first], V[:, :first] = ke[0, :, :t + 1][:, :first], ve[0, :, :t + 1][:, :first]
            a = first + max(t - first, 0) // w * w if w > 1 else t; K[:, a:], V[:, max(t - w, 0) if w > 1 else t:] = ke[0, :, a:t + 1], ve[0, :, max(t - w, 0) if w > 1 else t:t + 1]; K[:, t], V[:, t] = k[0, :, t], v[0, :, t]
            for h in range(4): p = torch.softmax(K[h // 2] @ q[0, h, t] / 128 ** .5, 0); worst = max(worst, float((p @ V[h // 2] - got[h, t]).abs().max()))
        print(f"  {regime}: largest difference to one query at a time {worst:.1e}"); assert worst < 2e-5
    P.arm, P.cache = None, {}

def main():
    torch.set_num_threads(1); pa.trellis.fastpath.THREADS = 1 if hasattr(pa.trellis, "fastpath") else None; t0 = time.time(); part = __import__("sys").argv[1:]
    if part != ["model"]: print("codes:"); codes(); print("window of the exact pass:"); window()
    if part == ["codes"]: return print("codes passed")
    model, cfg = model_(); g = torch.Generator().manual_seed(1); draw = lambda n: torch.randint(1, 300, (n,), generator=g).tolist()
    fit, held, ids, n = [draw(560) for _ in range(3)], [draw(520) for _ in range(2)], draw(200), 200; sa.RANK, sa.TOKENS = 256, 1650
    arms = [("higgs", 2), ("aqua", 2), ("aqua", 14), ("aquat", 2), ("tmean", 2), ("kvtc", 2), ("kvtcx", 2), ("kvtct", 2), ("oscar", 2), ("oscar", 14)]
    with torch.no_grad():
        pa.fit_maps(model, cfg, pa.statistics(model, held, "cpu"), n, "cpu"); sa.calibrate(model, fit + held, 3, n, "cpu", [a for a in arms if a[0] != "oscar"]); print(f"\nfitted {time.time() - t0:.0f}s")
        row = sa.score(model, ids, ["s1n1", "s4w128"], arms, "cpu"); low = row["aqua@s1n1_2"]["own"][-1]
        # exact codes give the exact output
        for a in ("aqua@s1n1_14", "oscar@s1n1_14"): assert max(row[a]["prefill"], row[a]["own"][-1]) < 1e-3 * low, a
        keep, pa.ours = pa.ours, lambda name, x, *_: x; a = sa.score(model, ids, ["s1n1", "s4w128"], [("aquat", 2), ("tmean", 2)], "cpu"); pa.ours = keep; assert all(max(r["prefill"], r["own"][0]) < 1e-3 * low for r in a.values())
        plans = dict(F.plan)
        for side in (0, 1): F.plan["kvtcx", 2, side] = [(c, 1, "one") for c in range(F.pca[side]["order"].numel() // 16)]
        a = sa.score(model, ids, ["s1n1"], [("kvtcx", 2)], "cpu"); assert max(a["kvtcx@s1n1_2"]["prefill"], a["kvtcx@s1n1_2"]["own"][-1]) < 1e-3 * low; F.plan = plans
        # predictions read the coded cache only: rebuild the chain from what is stored
        for name in ("aqua", "aquat"):
            seen, old = {}, pa.quantized; pa.quantized = lambda nm, x, b, side, i, pos, q: seen.setdefault((i, side), old(nm, x, b, side, i, pos, q)); pa.states(model, ids, "cpu", (name, "s1n1", 2)); pa.quantized = old; pos, prev = torch.arange(1, n), None
            for i in range(3):
                cur = [None, None]
                for side in (0, 1):
                    w, b = F.chain[name, 2][i][side]; p = b.expand(n - 1, -1) if w is None else (prev[0] if side == 0 else torch.cat([prev[1], cur[0]], 1)) @ w + b; rest = F.left[i, side]
                    turn = lambda x, back=False: x if side else pa.turn(x, i, pos, back)
                    y = turn(sa.wide(p + rest, 4)) if name == "aqua" else turn(sa.wide(p, 4)) + rest; assert torch.allclose(y, seen[i, side], atol=1e-4), (name, i, side); cur[side] = sa.flat(turn(y, True))
                prev = cur
        print("AQUA-KV: the cache of all layers rebuilt from residual codes and tables alone")
        # KVTC, own: token by token
        F.keep = {}; ref = pa.states(model, ids, "cpu"); cache = {i: [x.clone() for x in p] for i, p in F.keep.items()}; out = []
        for t in range(60):
            sa.fill("kvtcx", 2, {i: tuple(x[:, :, :60] for x in p) for i, p in cache.items()}, 60); F.keep = {}; out.append(pa.states(model, ids[:60], "cpu", ("kvtcx", "s1n1", 2))[t])
            for i, p in F.keep.items(): cache[i][0][:, :, t], cache[i][1][:, :, t] = p[0][:, :, t], p[1][:, :, t]
        F.keep = None; seq = torch.stack(out); kl = 1e3 * float(pa.losses(model, ids[:60], ref[:60], seq)[0].mean()); sa.ROUNDS = 60; r = sa.score(model, ids[:60], ["s1n1"], [("kvtcx", 2)], "cpu")["kvtcx@s1n1_2"]; print(f"KVTC own: token by token {kl:.4f}, after 4 repeats {r['own'][4]}, after 59 {r['own'][-1]}"); assert r["own"][-1] == round(kl, 3) and r["gap"] == 0
        # bytes of a packed example
        F.keep = {}; pa.states(model, ids, "cpu"); raw = sa.fill("kvtc", 2, F.keep, n, pack=True); F.keep = None; got = sum(b.size for b in raw) * 8 / (2 * (n - 1) * 3 * 512); print(f"KVTC packed example: {got:.4f} bits per value, counted {sa.rate('kvtc', 2, 3, 4, 128):.4f}"); assert abs(got - sa.rate("kvtc", 2, 3, 4, 128)) < 1e-9
    print(f"all checks passed, {time.time() - t0:.0f}s")
main()
