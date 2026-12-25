"""CPU checks of explore_v8.py with tiny random models. Run: .venv/bin/python test_harness.py"""
import itertools, math, sys, os
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch
sys.path.insert(0, "/private/tmp/claude-501/s/395372284326/scratchpad")
import explore_v8 as ex
from transformers import AttentionInterface, AutoModelForCausalLM, Qwen3Config, SmolLM3Config, Phi3Config
from transformers.masking_utils import AttentionMaskInterface, eager_mask
torch.set_num_threads(2); torch.set_grad_enabled(False)
AttentionInterface.register("kvx", ex.attention); AttentionMaskInterface.register("kvx", eager_mask)
S = ex.S

def ref_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **_):
    """Written from the definition: per token and head store Q(Mk), Q(Wv); read with M^-T q, W^-1; causal by construction."""
    i, (nq, T, d), nkv = module.layer_idx, query.shape[1:], key.shape[1]
    kb, vb = (16, 16) if S.bits is None else S.bits[i]
    eye = torch.eye(d, dtype=key.dtype)
    out = torch.zeros_like(query[0])
    for h in range(nq):
        g = h // (nq // nkv)
        (m, mi), (w, wi) = (tuple(x[g] for x in s[i]) if i in s else (eye, eye) for s in (S.mk, S.mv))
        bk, bv = (b[g] if isinstance(b, (list, tuple)) else b for b in (kb, vb))
        sk, sv = [], []
        for t in range(T):
            k, v = m @ key[0, g, t], w @ value[0, g, t]
            sk.append(k if bk == 16 else ex.quant(k, bk)); sv.append(v if bv == 16 else ex.quant(v, bv))
            p = torch.softmax(torch.stack(sk) @ (mi.T @ query[0, h, t]) * scaling, 0)
            out[h, t] = wi @ (p @ torch.stack(sv))
    return out[None].transpose(1, 2), None
AttentionInterface.register("ref", ref_attention); AttentionMaskInterface.register("ref", eager_mask)

def tiny(kind, impl="kvx", dtype=torch.float64):
    torch.manual_seed(1)
    base = dict(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    cfg = {"qwen3": lambda: Qwen3Config(**base, head_dim=16), "smollm3": lambda: SmolLM3Config(**base, no_rope_layers=[1, 0, 1, 1]), "phi3": lambda: Phi3Config(**base)}[kind]()
    model = AutoModelForCausalLM.from_config(cfg, dtype=dtype, attn_implementation=impl).eval()
    for n, p in model.named_parameters():
        if p.dim() == 2: p.mul_(12)
        if n.endswith("k_proj.weight"): p[3] *= 15  # outlier Key channel
    for name, mod in model.named_modules():  # the packed path of `load`
        if name.endswith("o_proj"):
            s = mod.weight.abs().amax(1, keepdim=True) / 127
            w = ex.Packed(torch.round(mod.weight / s).to(torch.int8), s.float(), None)
            mod.weight.copy_(w.rows(slice(None))); mod.packed = w
            if dtype == torch.float32: mod.forward = w.linear
    return model, cfg

def reset(code="max", clip=False, bits=None):
    S.code, S.clip, S.bits = code, clip, bits

docs = [torch.randint(3, 97, (72,), generator=torch.Generator().manual_seed(s)).tolist() for s in range(4)]
logits = lambda model, ids: model(input_ids=torch.tensor([ids]), use_cache=False).logits[0]
done = []
def ok(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info, flush=True); done.append((name, bool(cond)))

class Mod: layer_idx = 0
g = torch.Generator().manual_seed(5); rnd = lambda *z: torch.randn(*z, dtype=torch.float64, generator=g)
q, k, v = rnd(1, 6, 20, 16), rnd(1, 2, 20, 16) * torch.logspace(-1, 1, 16), rnd(1, 2, 20, 16)
mask = torch.full((20, 20), float("-inf"), dtype=torch.float64).triu(1)
mk, mv = rnd(2, 16, 16), rnd(2, 16, 16)
S.mk, S.mv = {0: (mk, torch.linalg.inv(mk))}, {0: (mv, torch.linalg.inv(mv))}; reset("mid", True, [(3, 2)])
a, b = ex.attention(Mod, q, k, v, mask, 0.25)[0], ref_attention(Mod, q, k, v, mask, 0.25)[0]
S.mk = {0: (mk, torch.linalg.inv(mk).transpose(1, 2))}; wrong = ref_attention(Mod, q, k, v, mask, 0.25)[0]
S.mk = {0: (mk.flip(0), torch.linalg.inv(mk).flip(0))}; heads = ref_attention(Mod, q, k, v, mask, 0.25)[0]
ok("attention on random tensors, 6 Query and 2 KV heads, dense random maps", float((a - b).abs().max()) < 1e-10, f"gap {float((a - b).abs().max()):.1e}; controls: transposed inverse {float((a - wrong).abs().max()):.2f}, swapped KV heads {float((a - heads).abs().max()):.2f}")

for kind in ("qwen3", "smollm3", "phi3"):
    model, cfg = tiny(kind); ref, _ = tiny(kind, "ref"); eager, _ = tiny(kind, "eager")
    n, H = cfg.num_hidden_layers, cfg.num_key_value_heads
    S.mk, S.mv = {}, {}; reset()
    ok(f"{kind}: no quantization = HF eager attention", torch.allclose(logits(model, docs[0]), logits(eager, docs[0]), atol=1e-5), '(HF softmax is float32)')
    S.stats = {}; ex.nll(model, docs[:3], "cpu"); stats, S.stats = S.stats, None
    for kinds in (("none", "none"), ("rot", "rot"), ("diag", "diag"), ("full", "full")):
        ex.fit(model, cfg, stats, kinds, 1e-2, "cpu")
        for st in (S.mk, S.mv): st.update({i: tuple(x.double() for x in p) for i, p in st.items()})
        inv_err = max([float((m @ mi - torch.eye(m.shape[-1])).abs().max()) for st in (S.mk, S.mv) for m, mi in st.values()] or [0])
        worst, change = 0.0, 0.0
        for code, clip, bits in (("max", False, [(3, 4)] * n), ("mid", True, [(2, 8), (4, 2), (3, 3), (8, 4)]), ("mid", True, [([2, 8], [4, 3])] * n)):
            reset(code, clip, bits)
            a, b = logits(model, docs[3]), logits(ref, docs[3])
            worst = max(worst, float((a - b).abs().max().nan_to_num(9e9))); S.bits = None; change = max(change, float((a - logits(model, docs[3])).abs().max()))
        ok(f"{kind} {kinds[0]}: harness = store Q(Mk), read M^-T q, own token included", worst < 1e-5 and change > 1e-2, f"max logit gap {worst:.1e}, quantization moves logits by {change:.2f}, |M M^-1 - I| {inv_err:.1e}")
    # causality
    for code, clip in (("max", False), ("mid", True), ("kivi", False)):
        if code == "kivi": S.mk, S.mv = {}, {}
        reset(code, clip, [(2, 4)] * n)
        changed = docs[3][:60] + [(t + 40) % 90 + 3 for t in docs[3][60:63]] + docs[3][63:]
        gap = (logits(model, docs[3]) - logits(model, changed)).abs().amax(-1)
        early = float(gap[:60].max())
        ok(f"{kind} {code}: logits at 0..59 do not depend on tokens 60..62", early < 1e-9, f"largest change {early:.2e}, at the changed tokens {float(gap[60:63].max()):.2f}")
    # step-by-step decoding with a growing cache
    ex.fit(model, cfg, stats, ("diag", "diag"), 1e-2, "cpu")
    for st in (S.mk, S.mv): st.update({i: tuple(x.double() for x in p) for i, p in st.items()})
    for code in ("mid", "kivi"):
        if code == "kivi": S.mk, S.mv = {}, {}
        reset(code, code == "mid", [(3, 3)] * n)
        cache, steps = None, []
        for t in docs[3]:
            o = model(input_ids=torch.tensor([[t]]), use_cache=True, past_key_values=cache); cache = o.past_key_values; steps.append(o.logits[0, 0])
        gap = float((torch.stack(steps) - logits(model, docs[3])).abs().max())
        ok(f"{kind} {code}: one pass = token-by-token decoding", gap < 1e-9, f"gap {gap:.2e}")

# measure: float32 as in the real runs, against the plain definition
for kind in ("qwen3", "smollm3", "phi3"):
    model, cfg = tiny(kind, dtype=torch.float32); n, H = cfg.num_hidden_layers, cfg.num_key_value_heads
    S.mk, S.mv = {}, {}; reset(); S.stats = {}; ex.nll(model, docs[:3], "cpu"); stats, S.stats = S.stats, None
    ex.fit(model, cfg, stats, ("diag", "diag"), 1e-2, "cpu"); reset("mid", True)
    before = model.model.layers
    tab, heads = ex.measure(model, docs[:3], n, "cpu"), ex.measure(model, docs[:3], n, "cpu", (3,), H)
    assert model.model.layers is before and S.bits is None
    def plain(i, side, b):
        total = 0.0
        for ids in docs[:3]:
            S.bits = None; r = torch.log_softmax(logits(model, ids).double(), -1)
            S.bits = [(16, 16)] * n; S.bits[i] = (b, 16) if side == 0 else (16, b)
            g = torch.log_softmax(logits(model, ids).double(), -1); S.bits = None
            total += float((r.exp() * (r - g)).sum(-1)[16::4].mean())
        return total / 3
    rel = max(abs(tab[i][s][b] - plain(i, s, b)) / plain(i, s, b) for i in range(n) for s in (0, 1) for b in (2, 3, 4))
    abs8 = max(abs(tab[i][s][8] - plain(i, s, 8)) for i in range(n) for s in (0, 1))
    relh = max(abs(heads[i][s][3][h] - plain(i, s, [3 if g == h else 16 for g in range(H)])) / plain(i, s, [3 if g == h else 16 for g in range(H)]) for i in range(n) for s in (0, 1) for h in range(H))
    ok(f"{kind}: measure = KL of full runs (layer {rel:.1e}, head {relh:.1e} relative; 8 bits {abs8:.1e} nats absolute)", rel < 1e-2 and relh < 1e-2 and abs8 < 1e-6)

# dynamic program against all assignments
rng = np.random.default_rng(0); bad = 0; mism = 0
for trial in range(400):
    L = int(rng.integers(1, 4)); X = float(rng.choice([2, 2.5, 3, 3.5, 4, 5]))
    if trial % 2: tab = [[{b: float(rng.uniform(0, 1)) for b in (2, 3, 4, 8)} for _ in (0, 1)] for _ in range(L)]  # not monotone
    else: tab = [[{b: float(rng.lognormal(0, 2)) * 4.0**-b for b in (2, 3, 4, 8)} for _ in (0, 1)] for _ in range(L)]
    al = ex.allocate(tab, X); flat = [b for p in al for b in p]; cells = [c for r in tab for c in r]
    budget = round(X * 2 * L); use = [p for p in itertools.product((2, 3, 4, 8), repeat=2 * L) if sum(p) <= budget]
    full = max(map(sum, use)); cost = lambda p: sum(c[b] for c, b in zip(cells, p))
    bad += sum(flat) != full or abs(cost(flat) - min(cost(p) for p in use if sum(p) == full)) > 1e-12
    mism += full != budget
ok("allocate = brute force at exactly the budget", bad == 0, f"400 random problems, {mism} where the budget cannot be hit exactly")
bad = 0
for trial in range(100):
    L, H = 1 + trial % 2, 2
    tab = [[{b: float(rng.lognormal(0, 1)) * 4.0**-b for b in (2, 3, 4, 8)} for _ in (0, 1)] for _ in range(L)]
    by = [[{3: [float(x) for x in rng.lognormal(-4, 1.5, H)]} for _ in (0, 1)] for _ in range(L)]
    al = ex.allocate_heads(tab, by, 3.0)
    cost = lambda f: sum(by[i][s][3][h] * tab[i][s][f[i][s][h]] / tab[i][s][3] for i in range(L) for s in (0, 1) for h in range(H))
    def shape(p): return [(p[2 * H * i : 2 * H * i + H], p[2 * H * i + H : 2 * H * (i + 1)]) for i in range(L)]
    best = min(cost(shape(p)) for p in itertools.product((2, 3, 4, 8), repeat=2 * L * H) if sum(p) == 3 * 2 * L * H)
    bad += abs(cost(al) - best) > 1e-12 or sum(b for p in al for s in p for b in s) != 6 * L * H
ok("allocate_heads = brute force, bits land on the right layer, side and head", bad == 0)

# quantizer
x = torch.randn(4000, 128, dtype=torch.float64)
for code, lev in (("max", lambda b: 2**b - 1), ("mid", lambda b: 2**b)):
    reset(code); got = []
    for b in (2, 3, 4, 8):
        y = ex.quant(x * 1000, b); s = (x * 1000).abs().amax(-1, keepdim=True) / (2 ** (b - 1) - (code == "max"))
        got.append(len(torch.unique(torch.round(2 * y / s))))
    ok(f"{code}: number of levels", got == [lev(b) for b in (2, 3, 4, 8)], str(got))
print("\nrelative squared error; 'outlier': one channel 20 times the others")
o = x.clone(); o[:, 5] *= 20
for label, z in (("gauss", x), ("outlier", o)):
    for name, code, clip in (("max (paper)", "max", False), ("max+clip", "max", True), ("mid", "mid", False), ("mid+clip", "mid", True)):
        reset(code, clip); e = [float(((ex.quant(z, b) - z)[:, [i for i in range(128) if i != 5]] ** 2).sum() / (z[:, [i for i in range(128) if i != 5]] ** 2).sum()) for b in (2, 3, 4, 8)]
        print(f"  {label:8}{name:12}", "  ".join(f"{b}b {v:.4f}" for b, v in zip((2, 3, 4, 8), e)))
reset("mid", True); print("  mid code of an all-zero vector:", float(ex.quant(torch.zeros(1, 4), 4)[0, 0]))

# transforms
torch.manual_seed(0); d = 16
a, b = (torch.randn(2, 40, d, dtype=torch.float64) * torch.logspace(-1, 1, d, dtype=torch.float64)[torch.randperm(d)] for _ in (0, 1))
A, B = a.transpose(1, 2) @ a, b.transpose(1, 2) @ b
obj = lambda P: torch.einsum("hij,hji->h", P, A) * torch.einsum("hij,hji->h", torch.linalg.inv(P), B)
val = {k: obj((lambda m: m.transpose(1, 2) @ m)(ex.transform(k, A, B, 0.0)[0])) for k in ("rot", "kdiag", "diag", "full")}
rd = min(float((obj(torch.diag_embed(torch.diagonal((lambda m: m.transpose(1, 2) @ m)(ex.transform("diag", A, B, 0.0)[0]), dim1=1, dim2=2) * torch.exp(0.05 * torch.randn(2, d, dtype=torch.float64)))) / val["diag"]).min()) for _ in range(300))
lower = torch.stack([torch.linalg.eigvals(A[h] @ B[h]).real.clamp(min=0).sqrt().sum() ** 2 for h in (0, 1)])
ok("diag is optimal among diagonal maps, full reaches (tr (AB)^1/2)^2", rd >= 1 - 1e-12 and torch.allclose(val["full"], lower, rtol=1e-8), str({k: [round(float(z), 1) for z in v] for k, v in val.items()}))
print("\nfailed:", [n for n, c in done if not c])
