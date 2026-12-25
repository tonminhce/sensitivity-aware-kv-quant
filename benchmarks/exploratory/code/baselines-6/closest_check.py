"""Checks of closest_arms.py on the CPU with a tiny random model. python closest_check.py window|kvbits|seal|bellows (one part at a time stays below 500 MB)"""
import sys, tempfile, time; import relief
import numpy as np, torch
import closest_arms as ca
pa, sa, F, P, C = ca.pa, ca.sa, ca.F, ca.P, ca.C
torch.set_num_threads(1); pa.trellis.fastpath.POOL = __import__("concurrent.futures").futures.ThreadPoolExecutor(2); t0 = time.time()

def model_(layers):
    from transformers import AttentionInterface, AutoConfig, AutoModelForCausalLM
    from transformers.masking_utils import AttentionMaskInterface, eager_mask
    AttentionInterface.register("kvx", pa.attention); AttentionMaskInterface.register("kvx", eager_mask)
    torch.manual_seed(0)
    cfg = AutoConfig.for_model("qwen3", vocab_size=300, hidden_size=128, intermediate_size=256, num_hidden_layers=layers, num_attention_heads=8, num_key_value_heads=4, head_dim=128, max_position_embeddings=8192, pad_token_id=0, tie_word_embeddings=False)
    m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="kvx").eval().requires_grad_(False)
    for mod in m.modules():
        if isinstance(mod, torch.nn.Linear): mod.packed = pa.Dense(mod.weight)
    m.lm_head.weight.mul_(30); m.model.rotary_emb.register_forward_pre_hook(pa.ex.shift_positions, with_kwargs=True); pa.ex.S.rotary = pa.ex.rotary_table(m)
    return m, cfg

def setup(windows=2, size=560, n=200, layers=3):
    g = torch.Generator().manual_seed(1); draw = lambda n: torch.randint(1, 300, (n,), generator=g).tolist()  # noqa: E731
    model, cfg = model_(layers); held, fit, ids = [draw(260) for _ in range(3)], [draw(size) for _ in range(windows)], draw(n)
    pa.fit_maps(model, cfg, pa.statistics(model, held, "cpu"), n, "cpu"); return model, fit, ids

def window():
    "attention() of the new regimes against one query at a time, and the stored bits counted token by token"
    class M: layer_idx = 0
    g = torch.Generator().manual_seed(1); n = 460; q, k, v, ke, ve = (torch.randn(1, c, n, 128, generator=g) for c in (4, 2, 2, 2, 2))
    for regime in ("s1n1", *sorted(pa.SLIDE)):
        for cache in ({0: (ke, ve)}, {}):
            P.cache = cache; first, w = pa.REGIMES[regime]; P.arm = "turbo", regime, 2; got = pa.attention(M, q, k, v, None, 128 ** -.5)[0][0].transpose(0, 1); worst = 0; near = cache.get(0, (k, v)); coded = [pa.turbo(x, 2) for x in near]
            for t in (0, 3, 4, 5, 63, 64, 67, 68, 127, 128, 131, 132, 255, 256, 383, 384, 385, 459):
                K, V = ([(near[s][0, :, j] if j < first or j > t - w else coded[s][0, :, j]) for j in range(t)] + [(k, v)[s][0, :, t]] for s in (0, 1)); K, V = torch.stack(K, 1), torch.stack(V, 1)
                for h in range(4): p = torch.softmax(K[h // 2] @ q[0, h, t] / 128 ** .5, 0); worst = max(worst, float((p @ V[h // 2] - got[h, t]).abs().max()))
            print(f"  {regime}, cache from {'the exact pass' if cache else 'the same pass'}: largest difference to one query at a time {worst:.1e}"); assert worst < 2e-5
        size = [sum(16 if j < first or j > t - w else 2.25 for j in range(t + 1)) for t in range(600)]; count = [t + 1 for t in range(600)]
        assert np.allclose(pa.stored("tcqw", regime, 2, 600), (sum(size[-512:]) / sum(count[-512:]), sum(size) / sum(count)))
    P.arm, P.cache = None, {}

def by_token(model, ids, arm, n=40):
    "own filling token by token against the rounds of score()"
    F.keep = {}; ref = pa.states(model, ids[:n], "cpu"); cache = {i: [x.clone() for x in p] for i, p in F.keep.items()}; out = []
    for t in range(n):
        ca.fill(*arm, {i: tuple(p) for i, p in cache.items()}, n); F.keep = {}; out.append(pa.states(model, ids[:n], "cpu", (arm[0], "s1n1", arm[1]))[t])
        for i, p in F.keep.items(): cache[i][0][:, :, t], cache[i][1][:, :, t] = p[0][:, :, t], p[1][:, :, t]
    F.keep = None; kl = round(1e3 * float(pa.losses(model, ids[:n], ref, torch.stack(out))[0].mean()), 3); old, sa.ROUNDS = sa.ROUNDS, n
    r = sa.score(model, ids[:n], ["s1n1"], [arm], "cpu")[f"{arm[0]}@s1n1_{arm[1]}"]; sa.ROUNDS = old
    print(f"{arm[0]} own: token by token {kl}, after 5 rounds {r['own'][4]}, after {n} {r['own'][-1]}"); assert abs(r["own"][-1] - kl) <= 2e-3 * kl

def kvbits_exact():
    "no rounding and as many numbers as two layers of the tiny model hold: the exact output"
    model, fit, ids = setup(5, layers=2); arm = "kvbits_untrained_dense", 1; C.levels = None
    for ca.INV in (1e-9, 1e-4):
        ca.calibrate(model, fit, [arm], "cpu"); F.keep = {}; pa.states(model, fit[0], "cpu"); keep, F.keep = F.keep, None; pos = torch.arange(1, len(fit[0])); ys = [ca.normal(i, *(x[:, :, 1:].float() for x in keep[i]), pos) for i in range(2)]
        for label, xs in (("FP32", ys), ("rounded to FP16 as the fit saw it", [y.half().float() for y in ys])):
            z = ca.encode(*arm, xs); print(f"  fitted maps of full width, no rounding, ridge in the inverse {ca.INV}, fitting text in {label}: energy left {[round(float((ca.decode(*arm, z, i) - y).square().sum() / y.square().sum()), 5) for i, y in enumerate(ys)]}")
    q = torch.linalg.qr(torch.randn(2048, 2048, generator=torch.Generator().manual_seed(2)))[0]; print("  a turn in place of the fitted maps")
    C.code[arm] = [(q[i * 1024 : i * 1024 + 1024], q[i * 1024 : i * 1024 + 1024].T, 1.0, torch.arange(2048)) for i in range(2)]
    for k, x in sa.score(model, ids, ["s1n1", "s4r128"], [arm], "cpu").items(): assert max(x["prefill"], x["own"][-1]) < 0.02

B = 0.5  # KiB in the tiny model
def kvbits():
    layers, r = 28, 4096; at = [ca.sector(i, layers, r, False) for i in range(layers)]; degree = torch.bincount(torch.cat(at), minlength=r)
    assert all(len(a) == len(a.unique()) == 1536 for a in at) and set(degree[:256].tolist()) == {28}
    print(f"  layers per ring number: {float(degree[256:].float().mean()):.2f} (paper 9.3), {int(degree[256:].min())} to {int(degree[256:].max())}; tables for 36 layers of 2,048 numbers in FP16 {36 * 2 * 2048 * 1536 * 2 / 1e6:.1f} MB (paper 453.8 with scales and biases)")
    print(f"  2 KiB per token on 28 layers: {ca.rate('kvbits_untrained', 2, 28, 8, 128):.4f} bits per value (paper 0.22 to 0.29), {28 * 2048 * 2 / 2048:.0f}x (paper 56x for this shape)")
    model, fit, ids = setup(4, 300, layers=2); arms = [("kvbits_untrained", B), ("kvbits_untrained_dense", B)]
    ca.calibrate(model, fit, arms, "cpu"); sa.score(model, ids, ["s1n1", "s4r128"], arms, "cpu")
    F.keep = {}; pa.states(model, ids, "cpu"); keep, F.keep = F.keep, None; z = ca.fill("kvbits_untrained", B, keep, 200); raw = ca.pack(z); pos = torch.arange(1, 200)
    assert raw.shape == (199, 1024 * B) and torch.equal(ca.unpack(raw), z)
    for i in range(2):
        for a, b in zip(ca.denormal(i, ca.decode("kvbits_untrained", B, ca.unpack(raw), i), pos), F.coded[i]): assert torch.equal(a.half(), b[:, :, 1:])
    got = raw.size * 8 / (199 * 2 * 2 * 512); print(f"  packed example: {got:.4f} bits per value, counted {ca.rate('kvbits_untrained', B, 2, 4, 128):.4f}; Keys and Values of all layers come back from these bytes and the tables"); assert abs(got - ca.rate("kvbits_untrained", B, 2, 4, 128)) < 1e-9
    by_token(model, ids, ("kvbits_untrained", B))

def bitpack(codes, b): return np.packbits((codes.numpy().astype(np.uint8)[..., None] >> np.arange(b) & 1).reshape(len(codes), -1), axis=1)
def bitread(raw, b, n): return torch.from_numpy(np.unpackbits(raw, axis=1)[:, : n * b].reshape(len(raw), n, b) @ (1 << np.arange(b)))

def cptc():
    "constants of appendix F, the search against all rings, a packed block, the bytes of table 23"
    table = ca.codebook(torch.device("cpu")); print(f"  codebook: {len(table.unique())} values, mean {float(table.mean()):.4f}, std {float(table.std(correction=0)):.4f}, largest {float(table.max())} (paper 127, 0, 2.0008, 6.75)")
    assert len(table.unique()) == 127 and abs(float(table.std(correction=0)) - 2.0008) < 1e-3 and float(table.max()) == 6.75 == -float(table.min())
    g = torch.Generator().manual_seed(3); z = 2 * torch.randn(300, 5, generator=g); ring = torch.arange(1024); syms = torch.stack([ring >> 2 * j & 3 for j in range(5)], 1)
    cost, code = (z[:, None] - ca.cptc_read(syms, 2)[None]).square().sum(-1), ca.cptc(z, 2, True); got = (z - ca.cptc_read(code, 2)).square().sum(-1); seam = (code[:, :4] << 2 * torch.arange(4)).sum(1)
    assert torch.allclose(got, torch.where((ring & 255)[None] == seam[:, None], cost, torch.tensor(1e9)).min(1)[0], atol=1e-4)
    print(f"  rings of 10 bits: always the best ring for its seam; error {float(got.sum() / cost.min(1)[0].sum()):.2f} x the best of all 1,024 rings (the seam is 8 of the 10 bits here)")
    z = 2 * torch.randn(1500, 128, generator=g)
    for b in (2, 3, 4): print(f"  Gaussian, {b} bits: {.5 * np.log2(float(z.square().mean() / (z - ca.cptc(z, b)).square().mean())):.3f} effective bits" + (" (paper 3.79)" if b == 4 else ""))
    x, pos = torch.randn(1, 1, 64, 128, generator=g) + torch.randn(128, generator=g), torch.arange(128, 192); r = ca.rotation("sealc", 128, x.device); e = x[0, 0] @ r; mean = e.view(4, 16, 128).mean(1)
    m, u = ca.mean_record(mean); rest = e - (m * (u - 8)).repeat_interleave(16, 0); rho = rest.std(-1, correction=0, keepdim=True); scale = ca.bf16(rho / 2); sym = ca.cptc((2 * rest / rho).half().float(), 2, True)
    half = lambda x: x.to(torch.bfloat16).view(torch.uint8).numpy().tobytes(); raw = bitpack(u, 4).tobytes() + half(m) + bytes(4 * 6), bitpack(sym, 2).tobytes() + half(scale)  # 64 + 2 + 6 bytes of padding per block
    back = lambda b, k: torch.frombuffer(bytearray(b), dtype=torch.bfloat16).float().view(k, 1); a, b = raw
    mu = (bitread(np.frombuffer(a[:256], np.uint8).reshape(4, 64), 4, 128) - 8) * back(a[256:264], 4); y = (ca.cptc_read(bitread(np.frombuffer(b[: 64 * 32], np.uint8).reshape(64, 32), 2, 128), 2) * back(b[64 * 32 :], 64) + mu.repeat_interleave(16, 0)) @ r.mT
    diff = float((y - ca.seal("sealc", x, 2, 0, 0, pos)[0, 0]).abs().max()); size = (len(a) + len(b)) * 8 / (64 * 128); print(f"  packed: {size} bits per value (paper 2.40625); decoded from the bytes alone, largest difference to the arm {diff:.1e}"); assert size == 2.40625 and diff < 2e-2
    print("  whole cache at 4K, 16K, 32K, 64K:", [round(float(ca.seal_size("sealc", "s128r256", 2, n, 128)[-1] / n / 128), 2) for n in (4096, 16384, 32768, 65536)], "(paper, table 23: 3.68, 2.72, 2.57, 2.49)")
    x = torch.randn(1, 4, 100, 128, generator=g); keep, ca.cptc = ca.cptc, lambda z, b: z; print(f"  no rounding: {float((ca.seal('sealc', x, 2, 1, 0, torch.arange(4, 104)) - x).abs().max()):.1e}"); ca.cptc = keep

def seal_exact():
    model, fit, ids = setup(1, n=460, layers=2); score = lambda r, a: sa.score(model, ids, r, a, "cpu")
    T, box = pa.trellis, {}; old = T.best_path, T.best_path_weighted, T.levels; T.best_path = T.best_path_weighted = lambda z, *a: (box.update(z=z), torch.arange(z.numel()).view(z.shape))[1]; T.levels = lambda *a: box["z"].flatten()
    for k, x in score(["s128r256", "s1n1"], [("seal", 2), ("sealw", 2)]).items(): assert max(x["prefill"], x["own"][-1]) < 0.5, "no rounding of the codes, only of the scales"
    T.best_path, T.best_path_weighted, T.levels = old

def seal():
    model, fit, ids = setup(1, n=460, layers=2); score = lambda r, a: sa.score(model, ids, r, a, "cpu")
    row = score(["s1n1", "s4r128", "s128r256"], [("sealc", 2)]); row |= score(["s128r256"], [(a, 2) for a in ("seal", "sealw", "tcqw", "white_v", "wmean")])
    n = 460; count = lambda each: sum(16 * min(t, 384) + each * max(t - 384, 0) for t in range(1, n + 1)) / sum(range(1, n + 1))
    for a in ("tcqw", "white_v", "wmean"): print(f"  {a}: {row[a + '@s128r256_2']['bits']:.5f}, by hand {count(2.25):.5f}"); assert abs(row[a + "@s128r256_2"]["bits"] - count(2.25)) < 1e-6

def bellows():
    size = lambda a, b, n: (68 * 16 + (n - 68) * ca.rate(a, b, 32, 8, 128)) / n
    for a, b, want in (("bellows4", 4, 13.84), ("bellows4", 3, 17.65), ("bellows4", 2.5, 20.47)): print(f"  {a} {b} bits at 32K, without the basis: {16 / size(a, b, 32768):.2f}x (paper {want})"); assert abs(16 / size(a, b, 32768) - want) < 0.02
    model, fit, ids = setup(3, layers=2); C.rank, ca.SHRINK = None, 1.0; ca.calibrate(model, fit, [("bellows2", 12)], "cpu")
    for k, x in sa.score(model, ids, ["s1n1", "s4r64"], [("bellows2", 12)], "cpu").items(): assert max(x["prefill"], x["own"][-1]) < 0.5
    C.rank, ca.SHRINK = 1, .95; arms = [("bellows2", 4), ("bellows4", 4), ("bellows4", 2.5)]; ca.calibrate(model, fit, arms, "cpu"); sa.score(model, ids, ["s1n1", "s4r64"], arms, "cpu")
    F.keep = {}; pa.states(model, ids, "cpu"); keep, F.keep = F.keep, None; pos = torch.arange(1, 200); block = C.bel[2][0]
    k = torch.cat([ca.flat(pa.turn(keep[i][0][:, :, 1:].float(), i, pos, back=True)) for i in (0, 1)], 1); v = torch.cat([ca.flat(keep[i][1][:, :, 1:].float()) for i in (0, 1)], 1)
    a, b, coef, basis = ca.bellows_encode("bellows2", 2.5, block, k, v); raw = [bitpack(p[0].flatten(1), w) for p, w in ((a, 3), (b, 2))]; rest = [x.numpy().tobytes() for x in (*a[1:], *b[1:], coef)]
    got = 8 * (sum(x.size for x in raw) + sum(map(len, rest))) / (199 * 2 * 1024); print(f"  packed: {got:.5f} bits per value, counted {ca.rate('bellows2', 2.5, 2, 4, 128):.5f}; basis {basis.numel() * 2} bytes per text"); assert abs(got - ca.rate("bellows2", 2.5, 2, 4, 128)) < 1e-9
    new = [(bitread(x, w, 512).view_as(p[0]).float(), *p[1:]) for x, w, p in zip(raw, (3, 2), (a, b))]; ca.fill("bellows2", 2.5, keep, 200)
    for i, y in enumerate(ca.bellows_decode(block, (*new, coef, basis))[1].chunk(2, 1)): assert torch.equal(ca.wide(y, 4).half(), F.coded[i][1][:, :, 1:])
    print(f"  Key error left {float((ca.bellows_decode(block, (a, b, coef, basis))[0] - k).norm() / k.norm()):.3f}, without the whisper {float((ca.bellows_read(a, block[1]) - k).norm() / k.norm()):.3f}"); ca.WHISPER = 0; by_token(model, ids, ("bellows2", 4))  # its basis comes from the whole text, so it has no token-by-token form

def main():
    "main() of closest_arms.py with the tiny model, invented token numbers and texts of 200 tokens in place of the real ones"
    import types
    g = torch.Generator().manual_seed(5); draw = lambda n: torch.randint(1, 300, (n,), generator=g).tolist()
    model, cfg = model_(2); wiki = draw(1200); dev = {k: [{"by_model": {ca.KEY: {"token_ids": draw(200)}}} for _ in range(2)] for k in ("calibration", "tune", "validation")}
    sa.ex.load = lambda *a: (model, cfg); ca.wiki_tokens = lambda key: wiki; ca.json = types.SimpleNamespace(loads=lambda s: dev); ca.N, ca.DEVICE, pa.BLOCK = 200, "cpu", 100
    with tempfile.TemporaryDirectory(dir=".") as folder:
        out = ca.Path(folder) / "x.json"; sys.argv = ["", str(out), "1", "s4r64", *sys.argv[2:]]; ca.main(); rows = __import__("json").loads(out.read_text()); print("  rows written:", len(rows["0"])); assert len(rows["0"]) == len(sys.argv[4:])
    sys.argv = ["", "main"]

if __name__ == "__main__":
    with torch.no_grad():
        for part in sys.argv[1:2]: globals()[part]()
    print(f"passed {sys.argv[1:]}, {time.time() - t0:.0f}s, peak {__import__('resource').getrusage(0).ru_maxrss >> 20} MB")
