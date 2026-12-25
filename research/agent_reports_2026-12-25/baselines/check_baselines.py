"""CPU self-checks of explore_v8_baselines.py on random tensors and tiny random models. No GPU, no model files.

    OMP_NUM_THREADS=2 .venv/bin/python check_baselines.py [path of the patched harness]
"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

torch.set_num_threads(2)
torch.set_grad_enabled(False)
path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "explore_v8_baselines.py")
spec = importlib.util.spec_from_file_location("harness", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
S, rng = m.S, torch.Generator().manual_seed(1)
rand = lambda *s: torch.randn(*s, generator=rng)  # noqa: E731
rel = lambda y, x: float((y - x).pow(2).sum() / x.pow(2).sum())  # noqa: E731


def spiky(h, n, d):
    """Key-like vectors: a few channels with a large mean."""
    x = rand(1, h, n, d)
    x[..., 5] += 30
    x[..., d // 2 + 9] -= 20
    return x


# 1. TurboQuant: distortion of theorem 1 (0.36, 0.117, 0.03, 0.009) and of RateQuant's Table 8 (d = 128)
x = rand(1, 4, 2048, 128)
for b, want in ((1, 0.3634), (2, 0.1175), (3, 0.03455), (4, 0.009501)):
    got = float(((m.turbo(x, b) - x).pow(2).sum(-1) / x.pow(2).sum(-1)).mean())
    print(f"turbo {b} bits: relative squared error {got:.5f}, published {want}")
    assert abs(got / want - 1) < 0.05
outlier = [round(rel(m.turbo(y, b), y), 4) for y in (spiky(4, 512, 128),) for b in (2, 3, 4)]
print(f"  same with two outlier channels, one fixed rotation, 2/3/4 bits: {outlier} (the theorem averages over rotations)")
c = m.lloyd_max(1024, 2) * 32
print("2-bit centroids times sqrt(d):", np.round(c, 3), "published 0.453, 1.51")
assert np.allclose(np.abs(c), [1.51, 0.453, 0.453, 1.51], atol=0.01)
assert all(np.all(np.diff(m.lloyd_max(d, b)) > 0) for d in (32, 96, 128) for b in (1, 2, 3, 4, 5, 8, 9))
e8 = rel(m.turbo(x, 8), x)
print(f"turbo 8 bits: {e8:.2e}, high-rate limit {math.sqrt(3) * math.pi / 2 / 4**8:.2e}")
assert e8 < 1.2 * math.sqrt(3) * math.pi / 2 / 4**8

print("relative squared error on Gaussian vectors, d = 128, 2 / 3 / 4 bits:")
codecs = {"max": ("max", False), "mid": ("mid", False), "mid+clip": ("mid", True), "quarot": ("quarot", False)}
for name, f in {**{k: lambda y, b, k=k: (setattr(S, "code", codecs[k][0]), setattr(S, "clip", codecs[k][1]), m.quant(y, b))[2] for k in codecs},
                "rotatekv": lambda y, b: m.asym(y, b, 0.8 if b == 2 else 1.0), "turbo": m.turbo}.items():  # fmt: skip
    print(f"  {name:9}" + "".join(f" {rel(f(x, b), x):.4f}" for b in (2, 3, 4)))

# 2. algorithm 2 is unbiased for inner products, algorithm 1 shrinks them by its distortion
x = rand(1, 8, 4096, 128)
slope = lambda y: float((y * x).sum() / x.pow(2).sum())  # noqa: E731
print(f"<x, Q(x)> / <x, x> at 2 bits: turbo {slope(m.turbo(x, 2)):.3f}, turboprod {slope(m.turbo(x, 2, True)):.3f}")
assert abs(slope(m.turbo(x, 2)) - (1 - 0.1175)) < 0.01 and abs(slope(m.turbo(x, 2, True)) - 1) < 0.02

# 3. KIVI: the vectorized mask equals a token-by-token cache that follows models/llama_kivi.py
class Mod:
    layer_idx, use_rope = 0, False


def kivi_cache(q, k, v, bits):
    """One token at a time: Keys move to the quantized part in blocks of R, Values one by one after R tokens."""
    h, n, d = k.shape[1:]
    out, kq, vq, kf, vf = [], k[:, :, :0], v[:, :, :0], k[:, :, :0], v[:, :, :0]

    def pack(x):  # quant/new_pack.py along the last dimension
        g = x.reshape(*x.shape[:-1], -1, 32)
        lo, hi = g.min(-1, keepdim=True)[0], g.max(-1, keepdim=True)[0]
        s = ((hi - lo) / (2**bits - 1)).half().float()
        lo = lo.half().float()
        return (((g - lo) / s).round().clamp(0, 2**bits - 1) * s + lo).reshape(x.shape)

    for t in range(n):
        kf, vf = torch.cat([kf, k[:, :, t : t + 1]], 2), torch.cat([vf, v[:, :, t : t + 1]], 2)
        score = torch.cat([q[:, :, t : t + 1] @ kq.mT, q[:, :, t : t + 1] @ kf.mT], -1) / math.sqrt(d)
        if kf.shape[2] == 128:
            kq, kf = torch.cat([kq, pack(kf.mT).mT], 2), k[:, :, :0]
        p, old = score.softmax(-1), vq.shape[2]
        out.append(p[..., :old] @ vq + p[..., old:] @ vf)
        if vf.shape[2] > 128:
            vq, vf = torch.cat([vq, pack(vf[:, :, :1])], 2), vf[:, :, 1:]
    return torch.cat(out, 2)


n, d = 300, 64
q, k, v = rand(1, 2, n, d), spiky(2, n, d), rand(1, 2, n, d)
mask = torch.full((n, n), float("-inf")).triu(1)[None, None]
S.code, S.bits = "kivistream", [(2, 2)]
got = m.attention(Mod, q, k, v, mask, d**-0.5)[0].transpose(1, 2)
want = kivi_cache(q, k, v, 2)
S.bits = None
exact = m.attention(Mod, q, k, v, mask, d**-0.5)[0].transpose(1, 2)
print(f"KIVI against a streaming cache: largest difference {float((got - want).abs().max()):.1e}; quantization changes it by {float((got - exact).abs().max()):.2f}")
assert torch.allclose(got, want, atol=1e-4) and torch.equal(got[:, :, :128], exact[:, :, :128])

# 4. stored bits against published averages
S.bits = [(2, 2)]
S.code = "kivistream"
at_32k = 16 - 13 * (1 - 128 / 32768)
print(f"KIVI-2 at 32K tokens: {m.stored_bits(32768, 128):.3f} here (mean over all shorter caches), {at_32k:.3f} for the full cache; KVQuant's Table 2 gives 3.05")
assert abs(at_32k - 3.05) < 0.005 and abs(m.stored_bits(32768, 128) - at_32k) < 0.05
S.code = "turbosplit"
print(f"TurboQuant, 32 channels at 3 bits and 96 at 2: {m.stored_bits(512, 128)} with two FP16 norms; its Table 1 gives 2.5")
assert m.stored_bits(512, 128) == 2.5
for code in ("max", "kivi", "kivistream", "turbo", "turboprod", "turbosplit", "quarot", "rotatekv"):
    S.code = code
    print(f"  {code:11}" + "".join(f"  {b} bits: {(setattr(S, 'bits', [(b, b)]), m.stored_bits(512, 128))[1]:6.3f} / {m.stored_bits(32768, 128):6.3f}" for b in (2, 3, 4)))
S.code, S.window = "kivistream", 32
print("  same, R = 32 " + "".join(f"  {b} bits: {(setattr(S, 'bits', [(b, b)]), m.stored_bits(512, 128))[1]:6.3f} / {m.stored_bits(32768, 128):6.3f}" for b in (2, 3, 4)))
S.window = 128
print("  (stored bits at 512 / 32768 tokens, d = 128)")


# 5. tiny random models: rotary inverse, sinks, stats, fit, all arms, no FP64 and only MPS operators on the hot path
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

AttentionInterface.register("kvx", m.attention)
AttentionMaskInterface.register("kvx", eager_mask)
tiny = dict(vocab_size=200, hidden_size=256, intermediate_size=128, num_hidden_layers=2, num_key_value_heads=4, pad_token_id=0, attn_implementation="kvx")
phi_rope = {"rope_type": "longrope", "rope_theta": 1e4, "partial_rotary_factor": 0.75, "short_factor": [1.0] * 48, "long_factor": [1.5] * 48, "original_max_position_embeddings": 4096}
cases = {
    "qwen3": (Qwen3ForCausalLM, Qwen3Config(**tiny, num_attention_heads=8, head_dim=128)),
    "smollm3": (SmolLM3ForCausalLM, SmolLM3Config(**{**tiny, "hidden_size": 1024}, num_attention_heads=8, no_rope_layers=[1, 0])),
    "phi3": (Phi3ForCausalLM, Phi3Config(**{**tiny, "hidden_size": 1024}, num_attention_heads=8, max_position_embeddings=131072, original_max_position_embeddings=4096, rope_parameters=phi_rope)),
}
arms = ["kivistream", "turbo", "turboprod", "turbosplit", "quarot", "rotatekv", "kivi", "mid"]
for name, (cls, cfg) in cases.items():
    torch.manual_seed(0)
    model = cls(cfg).eval()
    for i, layer in enumerate(model.model.layers):
        w = layer.self_attn.o_proj.weight
        layer.self_attn.o_proj.packed = type("W", (), {"rows": lambda self, at, w=w: w[at]})()
        proj = layer.self_attn.qkv_proj if name == "phi3" else layer.self_attn.k_proj
        at = 1024 if name == "phi3" else 0
        proj.weight[at + 5] *= 12  # outlier channels before the rotary embedding
        proj.weight[at + 128 + 77] *= 12
    m.watch(model)
    docs = [torch.randint(0, 200, (n,), generator=rng).tolist() for n in (128, 320)]
    S.code, S.clip, S.bits, S.stats = "max", False, None, {}
    m.nll(model, docs, "cpu")
    stats, S.stats = S.stats, None
    ref = model(input_ids=torch.tensor([docs[1]]), use_cache=False).logits
    # rotary inverse, on every layer
    seen = {}
    keep, m_quant = m.rotatekv, m.asym
    for layer in model.model.layers:
        k = rand(1, 4, 50, 128)
        there = m.rope(k, layer.self_attn)
        seen[layer.self_attn.layer_idx] = rel(there, k)
        assert rel(m.rope(there, layer.self_attn, inverse=True), k) < 1e-10
    print(f"{name}: rotary embedding changes Keys by {[round(s, 2) for s in seen.values()]} per layer, inverse exact")
    guard = Guard()
    for code in arms:
        errs = []
        for b in (2, 3, 4, 8):
            S.code, S.clip = code, code == "mid"
            m.fit(model, cfg, stats, {"turbosplit": ("hot", "hot"), "quarot": ("rot", "rot"), "mid": ("rot", "rot")}.get(code, ("none", "none")), 1e-2, "cpu")
            S.bits = [(b, b)] * 2
            model(input_ids=torch.tensor([docs[1]]), use_cache=False)  # fills the tables, which are made in FP64 on the CPU
            with guard:
                out = model(input_ids=torch.tensor([docs[1]]), use_cache=False).logits
            errs.append(rel(out, ref))
        print(f"  {code:11}" + "".join(f"  {b} bits {e:.1e}" for b, e in zip((2, 3, 4, 8), errs)))
        assert all(np.isfinite(errs)) and errs[0] > errs[2] > errs[3]
    if name != "smollm3":  # sinks: the kept tokens are untouched, and pre-rotary grouping with sorting beats a plain rotation
        S.code, S.bits = "rotatekv", [(2, 2)] * 2
        m.fit(model, cfg, stats, ("none", "none"), 1e-2, "cpu")
        S.sinks = torch.tensor([0, 7, 7])
        att = model.model.layers[0].self_attn
        pre = spiky(4, 256, 128)
        post = m.rope(pre, att)
        S.order[0] = m.head_groups(pre).mean(1).flatten().argsort()
        a = m.rotatekv(att, post, post, 2, 16)
        assert torch.equal(a[1], post) and torch.equal(a[0][:, :, [0, 7]], post[:, :, [0, 7]]) and not torch.equal(a[0][:, :, 1], post[:, :, 1])
        w = m.walsh(128, post.device)
        print(f"  2-bit Key error: rotatekv {rel(a[0], post):.4f}, plain Hadamard with QuaRot codes {rel(m.asym(post @ w, 2, 0.95) @ w, post):.4f}")
    S.mk, S.mv, S.bits = {}, {}, None
    has = torch._C._dispatch_has_kernel_for_dispatch_key
    lacking = [o for o in guard.seen if not any(has(o, key) for key in ("MPS", "CompositeExplicitAutograd", "CompositeImplicitAutograd", "CompositeExplicitAutogradNonFunctional"))]
    print("  operators without an MPS kernel:", lacking or "none", f"({len(guard.seen)} seen)")
    assert not lacking

# 6. a head-by-head list of bits gives the uniform result
S.code = "turbosplit"
x, p = spiky(4, 64, 128), torch.stack([torch.randperm(128, generator=rng) for _ in range(4)])
pair = (p.float(), p.argsort(-1).float())
assert torch.allclose(m.coded(x, [2] * 4, pair, 0), m.coded(x, 2, pair, 0))
print("all checks passed")

# 7. the old arms do not change, and `main` runs all arms, on a tiny model with random token ids
import json  # noqa: E402
import tempfile  # noqa: E402

old_path = path.parents[2] / "explore_v8.py"
spec = importlib.util.spec_from_file_location("old", old_path)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
arms = ["4,4:none,none", "3,3:rot,rot:mid+clip", "4,4:diag,diag:mid+clip", "3,4:none,none:kivi", "dp3:rot,rot:mid+clip", "hp3:rot,rot:mid+clip"]
new_arms = ["2,2:none,none:kivistream", "2,2:none,none:kivistream:g128", "2,2:none,none:kivistream:r32", "4,4:none,none:turbo", "2,2:hot,hot:turbosplit", "3,3:none,none:turboprod", "4,4:rot,rot:quarot", "2,2:none,none:rotatekv", "dp3:none,none:turbo", "dp3:none,none:rotatekv"]
cfg = cases["qwen3"][1]
with tempfile.TemporaryDirectory() as tmp:
    text = lambda n: {"by_model": {"qwen3-1.7b": {"token_ids": torch.randint(0, 200, (n,), generator=rng).tolist()}}}  # noqa: E731
    dev = Path(tmp) / "dev.json"
    dev.write_text(json.dumps({"calibration": [text(128)], "tune": [text(200)] * 2, "validation": [text(320)] * 2}))
    results = []
    for mod, todo in ((old, arms), (m, arms + new_arms)):
        AttentionInterface.register("kvx", mod.attention)
        torch.manual_seed(0)
        model = Qwen3ForCausalLM(cfg).eval()
        for layer in model.model.layers:
            w = layer.self_attn.o_proj.weight
            layer.self_attn.o_proj.packed = type("W", (), {"rows": lambda self, at, w=w: w[at]})()
        if mod is m:
            m.watch(model)
        mod.S.bits = mod.S.stats = None
        mod.S.code, mod.S.clip, mod.DEV, mod.load = "max", False, dev, lambda *_: (model, cfg)
        out = Path(tmp) / "out.json"
        sys.argv = ["x", "--device", "cpu", "--measure", "1", "--out", str(out), "--arms", *todo]
        mod.main()
        results.append(json.loads(out.read_text())["arms"])
assert all(results[0][a] == results[1][a] for a in arms), "an old arm changed"
print("old arms identical; main runs all new arms")
