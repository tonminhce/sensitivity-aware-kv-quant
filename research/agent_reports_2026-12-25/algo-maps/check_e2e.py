"""End-to-end CPU check with tiny random models: statistics, maps, per-head bits, scoring, position offset."""
import sys, types, tempfile; sys.dont_write_bytecode = True
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), "/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/research"]
import torch, explore_kv_transforms as ex, explore_allocation as al
from transformers import AttentionInterface, AutoModelForCausalLM, Qwen3Config, SmolLM3Config
from transformers.masking_utils import AttentionMaskInterface, eager_mask
torch.set_num_threads(1)
AttentionInterface.register("kvx", ex.attention); AttentionMaskInterface.register("kvx", eager_mask)
for C in (Qwen3Config, SmolLM3Config):
    torch.manual_seed(0)
    cfg = C(vocab_size=300, hidden_size=512, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    if C is Qwen3Config: cfg.head_dim = 128
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="kvx").eval().requires_grad_(False)
    for x in model.model.layers: x.self_attn.o_proj.packed = types.SimpleNamespace(rows=lambda at, w=x.self_attn.o_proj.weight: w[at])
    ex.S.freq, ex.S.weighted = model.model.rotary_emb.inv_freq, True
    print(C.__name__, "rope per layer", [getattr(x.self_attn, "use_rope", True) for x in model.model.layers], "freq", len(ex.S.freq))
    al.QUANTIZERS.clear(); al.QUANTIZERS.update({k: (k, "mid+clip") for k in ("diag", "wdiag", "wdiagr", "wgroup", "wgroupr")})
    docs = [torch.randint(3, 300, (n,)).tolist() for n in (96, 128)]
    with torch.no_grad(): maps = al.all_maps(model, cfg, {"calibration": docs, "tune": docs}, "cpu")
    if C is SmolLM3Config:  # a layer without rotary embedding must not be averaged over positions
        i = [bool(x.self_attn.use_rope) for x in model.model.layers].index(False)
        assert torch.allclose(maps["wdiag"][0][i][0], maps["wdiagr"][0][i][0], atol=1e-5); assert not torch.allclose(maps["wdiag"][0][0][0], maps["wdiagr"][0][0][0], atol=1e-3)
    arms = {"f16": ("diag", [(16, 16)] * 4, 0)} | {f"{q}{b}": (q, [(b, b)] * 4, 0) for q in al.QUANTIZERS for b in (2, 3, 4, 8)} | {"heads": ("wgroupr", [((3, 3), (3, 3))] * 4, 0)}
    rot, plain = model.model.rotary_emb, model.model.rotary_emb.forward
    for off in (0, 4096):
        rot.forward = lambda x, position_ids: plain(x, position_ids + off)
        with tempfile.TemporaryDirectory() as t: r = al.score(model, docs[:1], arms, maps, "cpu", Path(t) / "x.json")["rows"][0]
        print(off, {k: f"{v[0]:.2e}" for k, v in r.items()})
        assert abs(r["f16"][0]) < 1e-6 and r["heads"][0] == r["wgroupr3"][0] and all(r[f"{q}8"][0] < r[f"{q}2"][0] / 20 for q in al.QUANTIZERS)
print("end-to-end check passed")
