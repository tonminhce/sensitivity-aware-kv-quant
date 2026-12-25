"""A second reader, written from scratch in numpy, that gets ONLY: packed bytes per token, fixed tables, the exact token 0, the exact newest token, the Queries.
It must give the attention outputs of split_arm.attention. Real tensors (swarm/bigdata), basis of rank 256 from 8 windows of wiki.valid."""
import sys, types, time; sys.path.insert(0, "../round5")
import numpy as np, torch; torch.set_num_threads(1)
import split_arm as s
pa, L, tr = s.pa, s.L, s.trellis; tr.fastpath.THREADS = 1
NS, D = types.SimpleNamespace, "../bigdata/"
s.GRID, s.TOP = {0: "", 256: ""}, 256; KEEP = (0, 13, 27)
for a, b in ((2, 2), (2, 1), (2, 0), (1, 1), (3, 2)): s.ARMS[f"s256k{a}v{b}"] = 256, a, b
FREQ = 1e6 ** (-np.arange(64) / 64)
pa.ex.S.rotary = lambda i, pos, device: tuple(torch.tensor(f(np.outer(pos.numpy(), FREQ))).float() for f in (np.cos, np.sin))
load = lambda name, w: torch.from_numpy(np.load(f"{D}{name}.npy", mmap_mode="r")[w].astype(np.float32))[None]
WO = lambda i: np.load(f"../realdata/L{i:02d}_wo.npy", mmap_mode="r")
class Fake:
    layers = {i: NS(self_attn=NS(o_proj=NS(packed=NS(rows=lambda at, i=i: torch.from_numpy(WO(i)[:].astype(np.float32)))))) for i in range(28)}
    def __call__(self, input_ids, use_cache=False):
        w, out = int(input_ids[0, 0]), {}
        for i in range(28):
            if pa.P.arm and i not in KEEP: continue
            kv = [load(f"{'fit' if w >= 100 else 'test'}_{c}_L{i:02d}", w % 100) for c in "kv"]; q = load(f"test_q_L{i:02d}", w % 10)
            y = pa.attention(NS(layer_idx=i), q, *kv, None, 128 ** -.5)[0][0]
            if i in KEEP: out[i] = y
        return out
fake = Fake(); model = NS(model=fake); L.text = [[100 + j] for j in range(8)]; t0 = time.time()
with torch.no_grad():
    stats = s.statistics(model, [[0], [1]], "cpu")
    only = lambda d: {i: v for i, v in d.items() if i in KEEP}
    L.saved = {r: (only(a), b) for r, (a, b) in L.saved.items()}; s.fit_maps(model, None, only(stats), 512, "cpu"); print(f"fitted {time.time() - t0:.0f}s", flush=True)
    ref = fake(torch.tensor([[5]])); z_ref = L.z.clone()
    # 1. z_j is a function of token j alone: other tokens of the text replaced by those of another article
    def z_of(w, cut=None, other=None):
        z = 0
        for i in range(28):
            v = load(f"test_v_L{i:02d}", w)[0]
            if cut: v = torch.cat([v[:, :cut], load(f"test_v_L{i:02d}", other)[0][:, cut:]], 1)
            z = z + ((v - L.mv[i]) * L.w[i]).transpose(0, 1).flatten(1) @ L.B[i]
        return z
    a, b = z_of(5), z_of(5, 300, 7); print("1. z of tokens 0..299 after replacing the Values of tokens 300..511: max change", float((a - b)[:300].abs().max()), "| hook equals this formula", float((a - z_ref).abs().max() / a.abs().max()), "| tokens 300.. do change", float((a - b)[300:].abs().max()))
    levels = {b: tr.levels(4, b, torch.device("cpu")).numpy().astype(np.float64) for b in (1, 2, 3, 4)}
    print("levels per state and symbol are int8 multiples:", {b: bool(np.allclose(t / (np.abs(t).max() / 127), np.round(t / (np.abs(t).max() / 127)), atol=1e-3)) for b, t in levels.items()})
    # capture what the encoder writes
    log, run0, log80 = [], tr.fastpath.run, tr.log8
    def run(*a, **k): at = run0(*a, **k); log.append(["at", at.numpy(), list(a[2])]); return at
    def log8(x): y = log80(x); log.append(["s", y.numpy()[:, 0]]); return y
    tr.fastpath.run, tr.log8 = run, log8
    def pack(at, widths, scale, base):
        "bits of every vector: scale byte, start state, symbols without the states"
        w = np.array(widths); c = np.where(scale > 0, np.round(np.log2(np.maximum(scale, 1e-30)) * 16) - base, 0).astype(int); assert c.min() >= 0 and c.max() <= 255, (c.min(), c.max())
        sym = at & ((1 << w) - 1); start = at[:, 0] >> w[0]; bits = [((c[:, None] >> np.arange(8)) & 1), ((start[:, None] >> np.arange(4)) & 1)] + [((sym[:, j : j + 1] >> np.arange(w[j])) & 1) for j in range(len(w))]
        return np.packbits(np.concatenate(bits, 1).astype(np.uint8), axis=1)
    def unpack(raw, b, base):
        "decoder: sees the bytes only"
        x = np.unpackbits(raw, axis=1).astype(int); val = lambda a, n: (x[:, a : a + n] << np.arange(n)).sum(1)
        scale, state, y, at = 2.0 ** ((val(0, 8) + base) / 16), val(8, 4), [], 12
        for j in range(128):
            n = b + (j >= 108); v = val(at, n); at += n; y.append(levels[n][(state << n) | v]); state = (2 * state + (v & 1)) & 15
        assert at == 128 * b + 32; return np.stack(y, 1) * scale[:, None]
    for arm, (R, kb, vb) in [(n, a) for n, a in s.ARMS.items() if n in ("s256k2v2", "s256k2v1", "s256k2v0", "s256k1v1", "s256k3v2")]:
        for i in KEEP:
            q, k, v = (load(f"test_{c}_L{i:02d}", 5) for c in "qkv"); mod = NS(layer_idx=i); log.clear(); L.z = z_ref
            pa.P.arm = (arm, "s1n1", 2); out = pa.attention(mod, q, k, v, None, 128 ** -.5)[0][0].numpy().astype(np.float64)  # [tokens, 16, 128]
            pa.P.arm = None; ats = [e for e in log if e[0] == "at"]; sc = [e[1] for e in log if e[0] == "s"]; assert len(ats) == (vb > 0) + 1 and len(sc) == 3 * len(ats)
            pieces, size = [], 0
            for n, (rate, e) in enumerate(zip((kb, vb), ats)):
                final = sc[3 * n + 2]; lg = np.log2(final[final > 0]) * 16; base = int(np.median(np.round(lg))) - 128
                raw = pack(e[1], e[2], final, base); size += raw.shape[1] * 8; pieces.append((unpack(raw, rate, base) * (final > 0)[:, None], lg.min() - base, lg.max() - base))
            step = L.rms.numpy().astype(np.float64) * .3352; code = np.clip(np.floor(z_ref.numpy() / step), -8, 7).astype(int) + 8; assert code.min() >= 0 and code.max() <= 15; zq = (code - 7.5) * step
            n, V = 512, 28 * 8 * 256; pairs = n * (n + 1) // 2; count = (pa.stored(arm, "s1n1", 2, n, 8)[1] * V * pairs - (2 * n - 1) * V * 16) / (pairs - 2 * n + 1)  # counted bits per coded token, exact tokens removed
            # reader
            kind = "white_res256"; inv = [pa.P.maps[kind][n][i][1].numpy().astype(np.float64) for n in (0, 1)]; mk, mv, w, B = (x.numpy().astype(np.float64) for x in (L.mk[i][0, :, 0], L.mv[i][:, 0], L.w[i][:, 0], L.B[i])); B = B.reshape(8, 128, 256) / w[:, :, None]
            q, k, v = (x[0].numpy().astype(np.float64) for x in (q, k, v)); worst = 0
            ang = lambda t: np.outer(np.atleast_1d(t), FREQ)
            def rope(x, t): c, n = np.cos(ang(t)), np.sin(ang(t)); a, b = x[..., :64], x[..., 64:]; return np.concatenate([a * c - b * n, a * n + b * c], -1)
            for g in range(16):
                h = g // 2; Khat = pieces[0][0].reshape(8, 511, 128)[h] @ inv[0][h].T + rope(np.broadcast_to(mk[h], (511, 128)), np.arange(1, 512)); rest = pieces[1][0].reshape(8, 511, 128)[h] @ inv[1][h].T if vb else 0
                for t in (0, 1, 2, 7, 100, 257, 400, 511):
                    c = slice(0, max(t - 1, 0)); keys = np.concatenate([k[h, :1], Khat[c], k[h, t : t + 1]][: 3 if t else 1]); sco = keys @ q[g, t] / 128 ** .5; p = np.exp(sco - sco.max()); p /= p.sum()
                    y = p[0] * v[h, 0]
                    if t: pc = p[1:-1]; y = y + p[-1] * v[h, t] + (pc @ rest[c] if vb else 0) + B[h] @ (pc @ zq[1 : t]) + mv[h] * pc.sum()
                    worst = max(worst, np.abs(y - out[t, g]).max() / np.abs(out[t, g]).max())
            print(f"2. {arm} layer {i}: bytes-only reader against split_arm, largest relative difference {worst:.1e}; packed bits per token (all layers) {size * 8 * 28 + 1024} counted {count:.1f}; scale byte range used " + " ".join(f"{a:.0f}..{b:.0f}" for _, a, b in pieces), flush=True)
    # 3. Value rate 0: does the arm look at the Values of the pass with codes?
    i = 13; q, k, v = (load(f"test_{c}_L{i:02d}", 5) for c in "qkv"); mod = NS(layer_idx=i); junk = v.clone(); junk[:, :, 1:] = 5 * torch.randn_like(v[:, :, 1:])
    for arm in ("s256k2v0", "s256k2v2"):
        pa.P.arm = (arm, "s1n1", 2); a, b = (pa.attention(mod, q, k, x, None, 128 ** -.5)[0][0] for x in (v, junk)); pa.P.arm = None
        kq = torch.cat([k[:, :, :1], s.ours(arm, k[:, :, 1:], 2, 0, i)], 2)[0]; t = 400; own = []
        for g in range(16): sc = torch.cat([kq[g // 2, :t], k[0, g // 2, t : t + 1]]) @ q[0, g, t] / 128 ** .5; own.append(torch.softmax(sc, 0)[-1] * (junk - v)[0, g // 2, t])
        print(f"3. {arm}: Values of tokens 1.. replaced by noise in the pass with codes: output change at token 400 {float((b - a)[t].norm() / a[t].norm()):.3f}; after removing the newest token's own term {float((b[t] - a[t] - torch.stack(own)).norm() / a[t].norm()):.1e}")
