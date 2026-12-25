"""CPU self-checks of patched/ on random tensors and tiny random models. No GPU, no model files.

    OMP_NUM_THREADS=2 .venv/bin/python check_published.py
"""
import importlib
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.dont_write_bytecode = True
torch.set_num_threads(2)
HERE = Path(__file__).parent


def harness(folder):
    for name in ("explore_allocation", "explore_kv_transforms", "published_quantizers"):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(HERE / folder))
    mod = importlib.import_module("explore_allocation")
    sys.path.pop(0)
    assert Path(mod.__file__).parent.name == folder and Path(mod.ex.__file__).parent.name == folder
    return mod


old, new = harness("original"), harness("patched")
pub, ex = new.pub, new.ex
rng = torch.Generator().manual_seed(1)
rand = lambda *s: torch.randn(*s, generator=rng)  # noqa: E731
rel = lambda y, x: float((y - x).pow(2).sum() / x.pow(2).sum())  # noqa: E731


def spiky(h, n, d):
    x = rand(1, h, n, d)
    x[..., 5] += 30
    x[..., d // 2 + 9] -= 20
    return x


# 1. TurboQuant: published distortions (theorem 1; exact values in RateQuant, Table 8)
x = rand(1, 4, 2048, 128)
for b, want in ((1, 0.3634), (2, 0.1175), (3, 0.03455), (4, 0.009501)):
    got = float(((pub.turbo(x, b) - x).pow(2).sum(-1) / x.pow(2).sum(-1)).mean())
    print(f"turbo {b} bits: relative squared error {got:.5f}, published {want}")
    assert abs(got / want - 1) < 0.05
slope = lambda y: float((y * x).sum() / x.pow(2).sum())  # noqa: E731
print(f"<x, Q(x)> / <x, x> at 2 bits: turbo {slope(pub.turbo(x, 2)):.3f}, turboprod {slope(pub.turbo(x, 2, True)):.3f}")
assert abs(slope(pub.turbo(x, 2, True)) - 1) < 0.02


# 2. KIVI: the masks equal a token-by-token cache that follows models/llama_kivi.py
class Mod:
    layer_idx, use_rope = 0, False


def kivi_cache(q, k, v, bits, R=128):
    out, kq, vq, kf, vf = [], k[:, :, :0], v[:, :, :0], k[:, :, :0], v[:, :, :0]

    def pack(x):
        g = x.reshape(*x.shape[:-1], -1, 32)
        lo, hi = g.min(-1, keepdim=True)[0], g.max(-1, keepdim=True)[0]
        s = ((hi - lo) / (2**bits - 1)).half().float()
        lo = lo.half().float()
        return (((g - lo) / s).round().clamp(0, 2**bits - 1) * s + lo).reshape(x.shape)

    for t in range(k.shape[2]):
        kf, vf = torch.cat([kf, k[:, :, t : t + 1]], 2), torch.cat([vf, v[:, :, t : t + 1]], 2)
        score = torch.cat([q[:, :, t : t + 1] @ kq.mT, q[:, :, t : t + 1] @ kf.mT], -1) / math.sqrt(k.shape[3])
        if kf.shape[2] == R:
            kq, kf = torch.cat([kq, pack(kf.mT).mT], 2), k[:, :, :0]
        p, n = score.softmax(-1), vq.shape[2]
        out.append(p[..., :n] @ vq + p[..., n:] @ vf)
        if vf.shape[2] > R:
            vq, vf = torch.cat([vq, pack(vf[:, :, :1])], 2), vf[:, :, 1:]
    return torch.cat(out, 2)


n, d = 300, 64
q, k, v = rand(1, 2, n, d), spiky(2, n, d), rand(1, 2, n, d)
mask = torch.full((n, n), float("-inf")).triu(1)[None, None]
run = lambda mod, *t: mod.attention(Mod, *t, mask, d**-0.5)[0].transpose(1, 2)  # noqa: E731
ex.S.stats, ex.S.code, ex.S.bits = None, "kivi_paper", [(2, 2)]
got, want = run(new, q, k, v), kivi_cache(q, k, v, 2)
print(f"kivi_paper against a streaming cache: largest difference {float((got - want).abs().max()):.1e}")
assert torch.allclose(got, want, atol=1e-4)

# 3. causality of every KIVI arm: changing tokens >= 200 must not change outputs before 200
k2, v2 = k.clone(), v.clone()
k2[:, :, 200:] += 50
v2[:, :, 200:] -= 50
for mod, code in ((old, "kivi"), (new, "kivi"), (new, "kivi_paper")):
    mod.ex.S.stats, mod.ex.S.code, mod.ex.S.bits = None, code, [(3, 3)]
    a, b = run(mod, q, k, v), run(mod, q, k2, v2)
    print(f"{code} ({'patched' if mod is new else 'original'}): future tokens change earlier outputs by {float((a - b)[:, :, :200].abs().max()):.1e}")
    assert torch.equal(a[:, :, :200], b[:, :, :200])

# 4. stored bits
s = lambda code, b, n: pub.stored_bits(code, [(b, b)], n, 128)  # noqa: E731
assert s("turbosplit", 2, 512) == 2.5 and abs(16 - 13 * (1 - 128 / 32768) - 3.05) < 0.005
print("stored bits per value at 512 / 4096 / 32768 tokens for 2, 3, 4 bits (mean over the caches of 1..n tokens):")
for code in ("max", "kivi", "kivi_paper", "turbo", "turboprod", "turbosplit", "quarot", "rotatekv"):
    print(f"  {code:11}" + " |".join("".join(f" {s(code, b, n):6.3f}" for n in (512, 4096, 32768)) for b in (2, 3, 4)))


# 5. tiny random models: all arms, no FP64, only operators with an MPS kernel
class Guard(TorchDispatchMode):
    seen: set = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for y in out if isinstance(out, (tuple, list)) else (out,):
            assert not (isinstance(y, torch.Tensor) and y.dtype == torch.float64), func
        self.seen.add(func.name())
        return out


from transformers import AttentionInterface, Phi3Config, Phi3ForCausalLM, Qwen3Config, Qwen3ForCausalLM, SmolLM3Config, SmolLM3ForCausalLM  # noqa: E402
from transformers.masking_utils import AttentionMaskInterface, eager_mask  # noqa: E402

AttentionInterface.register("kvx", new.attention)
AttentionMaskInterface.register("kvx", eager_mask)
tiny = dict(vocab_size=200, hidden_size=256, intermediate_size=128, num_hidden_layers=2, num_key_value_heads=4, pad_token_id=0, attn_implementation="kvx")
phi_rope = {"rope_type": "longrope", "rope_theta": 1e4, "partial_rotary_factor": 0.75, "short_factor": [1.0] * 48, "long_factor": [1.5] * 48, "original_max_position_embeddings": 4096}
cases = {
    "qwen3": (Qwen3ForCausalLM, Qwen3Config(**tiny, num_attention_heads=8, head_dim=128)),
    "smollm3": (SmolLM3ForCausalLM, SmolLM3Config(**{**tiny, "hidden_size": 1024}, num_attention_heads=8, no_rope_layers=[1, 0])),
    "phi3": (Phi3ForCausalLM, Phi3Config(**{**tiny, "hidden_size": 1024}, num_attention_heads=8, max_position_embeddings=131072, original_max_position_embeddings=4096, rope_parameters=phi_rope)),
}


class Weight:
    def __init__(self, w):
        self.q = w.detach()

    def rows(self, at):
        return self.q[at]

    def linear(self, x):
        return x @ self.q.T


def build(name):
    cls, cfg = cases[name]
    torch.manual_seed(0)
    model = cls(cfg).eval().requires_grad_(False)
    model.lm_head.packed = Weight(model.lm_head.weight)
    for layer in model.model.layers:
        layer.self_attn.o_proj.packed = Weight(layer.self_attn.o_proj.weight)
        proj, at = (layer.self_attn.qkv_proj, 1024) if name == "phi3" else (layer.self_attn.k_proj, 0)
        proj.weight[at + 5] *= 12  # outlier channels before the rotary embedding
        proj.weight[at + 128 + 77] *= 12
    return model, cfg


doc = lambda n: torch.randint(0, 200, (n,), generator=rng).tolist()  # noqa: E731
ids = {"calibration": [doc(128)], "tune": [doc(200), doc(200)], "validation": [doc(320), doc(320)]}
mine = dict(new.QUANTIZERS)
new.QUANTIZERS.clear()
new.QUANTIZERS.update(pub.QUANTIZERS)
for name in cases:
    model, cfg = build(name)
    pub.watch(model)
    ex.S.bits, ex.S.code = None, "max"
    with torch.no_grad():
        maps = new.all_maps(model, cfg, ids, "cpu")
        for layer in model.model.layers:
            r = rand(1, 4, 50, 128)
            assert rel(pub.rope(pub.rope(r, layer.self_attn), layer.self_attn, inverse=True), r) < 1e-10
        toks, guard = torch.tensor([ids["validation"][0]]), Guard()
        ref = model(input_ids=toks, use_cache=False).logits
        print(name)
        for arm in pub.QUANTIZERS:
            new.use(maps, arm)
            errs = []
            for b in (2, 3, 4, 8):
                ex.S.bits = [(b, b)] * 2
                model(input_ids=toks, use_cache=False)  # fills the tables, which are built in FP64 on the CPU
                with guard:
                    errs.append(rel(model(input_ids=toks, use_cache=False).logits, ref))
            print(f"  {arm:11}" + "".join(f"  {b} bits {e:.1e}" for b, e in zip((2, 3, 4, 8), errs)))
            assert np.isfinite(errs).all() and errs[0] > errs[2] > errs[3]
        ex.S.bits = None
    has = torch._C._dispatch_has_kernel_for_dispatch_key
    lacking = [o for o in guard.seen if not any(has(o, key) for key in ("MPS", "CompositeExplicitAutograd", "CompositeImplicitAutograd", "CompositeExplicitAutogradNonFunctional"))]
    print("  operators without an MPS kernel:", lacking or "none", f"({len(guard.seen)} seen)")
    assert not lacking

# 6. the sensitivity sweep equals the slope of log p(labels) along the error of the quantizer as it is scored
model, cfg = build("qwen3")
pub.watch(model)
with torch.no_grad():
    maps = new.all_maps(model, cfg, ids, "cpu")
text = ids["validation"][0]
z, _ = new.sweep(model, text, maps, "cpu", 2, 7)
with torch.no_grad():
    logp = lambda: torch.log_softmax(model(input_ids=torch.tensor([text]), use_cache=False).logits[0].double(), -1)[:-1]  # noqa: E731
    p = torch.softmax(new_logits := model(input_ids=torch.tensor([text]), use_cache=False).logits[0].float(), -1)
    labels = torch.multinomial(p, 2, replacement=True, generator=torch.Generator().manual_seed(7)).T[:, :-1]
    full = ex.coded
    for arm in ("kivi_paper", "turbo", "rotatekv"):
        a, step, slopes = list(new.QUANTIZERS).index(arm), 0.02, []
        for sign in (1, -1):
            ex.coded = lambda t, b, pair, side: t + sign * step * (full(t, b, pair, side) - t)  # noqa: B023
            new.use(maps, arm)
            ex.S.bits = [(4, 4)] * 2
            slopes.append(torch.stack([logp().gather(1, y[:, None]).sum() for y in labels]))
        ex.coded, ex.S.bits = full, None
        num = ((slopes[0] - slopes[1]) / (2 * step)).numpy()
        ana = z[:, :, :, :, a, new.BITS.index(4)].sum((1, 2, 3))
        print(f"sweep, {arm}: {np.round(ana, 4)} against finite differences {np.round(num, 4)}")
        assert np.allclose(ana, num, rtol=0.05, atol=0.02)

# 7. the arms and sensitivities of the unpatched file do not change, apart from those of `kivi`
new.QUANTIZERS.clear()
new.QUANTIZERS.update(mine)
out = []
for mod in (old, new):
    AttentionInterface.register("kvx", mod.attention)
    model, cfg = build("qwen3")
    if mod is new:
        pub.watch(model)
    mod.ex.S.bits, mod.ex.S.code, mod.ex.S.clip = None, "max", False
    with torch.no_grad():
        maps = mod.all_maps(model, cfg, ids, "cpu")
    z, _ = mod.sweep(model, text, maps, "cpu", 2, 7)
    arms = {f"{q}_{b}": (q, [(b, b)] * 2, 0) for q in mine for b in (2, 4)}
    with tempfile.TemporaryDirectory() as tmp:
        out.append((z, mod.score(model, ids["validation"], arms, maps, "cpu", Path(tmp) / "a.json")["rows"]))
same = [name for a, name in enumerate(mine) if np.array_equal(out[0][0][..., a, :], out[1][0][..., a, :])]
z0, z1 = (np.sqrt((o[0][..., list(mine).index("kivi"), :] ** 2).mean()) for o in out)
print("scores identical:", out[0][1] == out[1][1], "| sensitivities identical:", same, f"| kivi: rms projection {z0:.4f} before, {z1:.4f} after")
assert out[0][1] == out[1][1] and same == [q for q in mine if q != "kivi"]

# 8. the whole --published path
new.QUANTIZERS.clear()
new.QUANTIZERS.update(pub.QUANTIZERS)
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    with torch.no_grad():
        maps = new.all_maps(model, cfg, ids, "cpu")
    new.fisher(model, cfg, ids, maps, "cpu", tmp, 2)
    arms = new.build_arms("qwen3-1.7b", tmp, list(pub.QUANTIZERS)) if (new.ex.ROOT / "benchmarks").exists() else None
    if arms is None:
        import json

        (tmp / "benchmarks" / "exploratory").mkdir(parents=True)
        (tmp / "benchmarks" / "exploratory" / "ex6_x.json").write_text(json.dumps({"measured": {}}))
        new.ex.ROOT = tmp
        arms = new.build_arms("x", tmp, list(pub.QUANTIZERS))
    done = new.score(model, ids["validation"][:1], arms, maps, "cpu", tmp / "arms.json")
    assert set(done["stored"]) == set(arms) and all(np.isfinite(v).all() for v in done["rows"][0].values())
    print(f"--published: {len(arms)} arms scored; stored bits of kivi_paper_2,2 at 320 tokens {done['stored']['kivi_paper_2,2']:.3f}")
print("all checks passed")
