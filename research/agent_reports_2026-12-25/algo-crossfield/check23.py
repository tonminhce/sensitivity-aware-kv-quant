"""CPU self-check of the combined patch on a tiny random Qwen3 (no weights loaded)."""
import torch, numpy as np
torch.set_num_threads(1); torch.manual_seed(0)
import v9_all as N
from transformers import AttentionInterface, Qwen3Config, AutoModelForCausalLM
from transformers.masking_utils import AttentionMaskInterface, eager_mask
AttentionInterface.register("kvx", N.attention); AttentionMaskInterface.register("kvx", eager_mask)
cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=32, rope_theta=1e4)
m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, attn_implementation="kvx").eval().requires_grad_(False)
for q in m.model.layers: q.self_attn.k_proj.weight *= torch.logspace(0, 1, 64)[:, None]
N.positions(m, cfg); S = N.S; S.code, S.clip = "mid", True
x = torch.randint(0, 97, (1, 256)); run = lambda: torch.log_softmax(m(input_ids=x, use_cache=False).logits[0], -1)
S.stats = {}; run(); st, S.stats = S.stats, None
def maps(kind):
    S.mk = {i: tuple(t.float() for t in N.transform(kind, r["k"], r["q"], 1e-2)) for i, r in st.items()}
    S.mv = {i: tuple(t.float() for t in N.transform("rot", r["v"], r["v"], 1e-2)) for i, r in st.items()}
kl = lambda a, b: float((a.exp() * (a - b)).sum(-1).mean())
ref = run(); S.offset = 3072; assert (run() - ref).abs().max() < 2e-3, "offset must not change exact attention"; S.offset = 0
for kind in ("diag", "diagt", "gtd"):
    maps(kind); S.bits = [(3, 3)] * 3; row = []
    for off, block in ((0, 0), (3072, 0), (0, 256), (3072, 256), (3072, 64)):
        S.offset, S.block = off, block; y = run(); row.append(kl(ref, y))
        if (off, block) == (0, 0): base = y
        if block == 256: assert (y - base).abs().max() < 5e-2, "block-relative Keys must not depend on the offset"
    S.offset = S.block = 0
    S.unbiased = True; row.append(kl(ref, run())); S.unbiased = False
    print(kind, "KL at (offset, block) = (0,0) (3072,0) (0,256) (3072,256) (3072,64), then unbiased (0,0):", [round(r, 5) for r in row])
    S.bits = None
y = torch.randn(2, 5, 32); S.unbiased = True; yq = N.rescaled(y, N.quant(y, 2)); assert torch.allclose((y * yq).sum(-1), (y * y).sum(-1), rtol=1e-4)
print("self-check passed")
