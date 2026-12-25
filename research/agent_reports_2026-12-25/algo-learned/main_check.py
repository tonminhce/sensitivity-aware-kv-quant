"""Runs the whole `main` of learn_maps.py on the CPU with a tiny random model and random token ids instead of the real ones."""
import json, sys, tempfile, pathlib, numpy as np, torch
torch.set_num_threads(1)
import learn_maps as L
from transformers import AttentionInterface, Qwen3Config, Qwen3ForCausalLM
from transformers.masking_utils import AttentionMaskInterface, eager_mask

def load(name, device):
    torch.manual_seed(0)
    AttentionInterface.register("kvx", L.ex.attention); AttentionMaskInterface.register("kvx", eager_mask)
    cfg = Qwen3Config(vocab_size=1500, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=False)
    model = Qwen3ForCausalLM._from_config(cfg, attn_implementation="kvx", dtype=torch.float32).eval().requires_grad_(False)
    for n, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            w = mod.weight.reshape(mod.weight.shape[0], -1, 16); d = w.abs().amax(-1) / 127
            mod.packed = L.ex.Packed(torch.round(w / d[..., None]).to(torch.int8).flatten(1), d, None); mod.forward = mod.packed.linear
    return model, cfg

L.ex.load = load
rng = np.random.default_rng(0)
art = lambda n: {"by_model": {"qwen3-1.7b": {"token_ids": rng.integers(0, 1500, n).tolist()}}}
tmp = pathlib.Path(tempfile.mkdtemp(dir="."))
L.ex.DEV = tmp / "dev.json"
L.ex.DEV.write_text(json.dumps({"calibration": [art(32) for _ in range(5)], "tune": [art(64) for _ in range(10)], "validation": [art(64) for _ in range(24)]}))
for start, learn, epochs in (("diag", "dcr", "1"), ("fisher", "d", "0")):
    L.MAPS.clear()
    sys.argv = ["x", "--device", "cpu", "--bits", "2,2", "--learn", learn, "--start", start, "--epochs", epochs, "--out", str(tmp / "o.pt")]
    L.main()
    print(sorted(torch.load(tmp / "o.pt", weights_only=False)["scores"]))
