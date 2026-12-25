"Random models with the real configs of the four models (4 layers, 512 words, small MLP), written as GGUF files so that the real loader runs too. No real weight is read."
import os; os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MallocLargeCache="0", HF_HUB_OFFLINE="1")
import json, struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
import published_arms as pa
torch.set_num_threads(1); pa.trellis.fastpath.POOL = ThreadPoolExecutor(1); ex = pa.ex; HERE = Path(__file__).parent; REAL = dict(ex.MODELS); LAYERS, VOCAB, MLP = 4, 512, 256
pa.FIT = 768; SOFT = False  # SOFT: codes without a bias and flatter attention, for the two models without a norm on Queries and Keys

def gguf(path, tensors):
    "tensors: name -> (rows, columns, size of the entries) for Q4_0 or a vector"
    rng, head, data = np.random.default_rng(0), b"", b""
    for name, t in tensors.items():
        if isinstance(t, tuple):
            rows, cols, std = t; n = rows * cols // 32; raw = np.empty((n, 18), np.uint8); raw[:, :2] = (std / 4.6 * np.exp(.3 * rng.standard_normal(n))).astype(np.float16).view(np.uint8).reshape(n, 2); raw[:, 2:] = rng.integers(0, 256, (n, 16)) if not SOFT else rng.integers(1, 16, (n, 16)) + 16 * rng.integers(1, 16, (n, 16)); dims, kind, raw = (cols, rows), 2, raw.tobytes()
        else: dims, kind, raw = (len(t),), 0, t.astype(np.float32).tobytes()
        head += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", kind, len(data)); data += raw + bytes(-len(raw) % 32)
    top = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), 0) + head; path.write_bytes(top + bytes(-len(top) % 32) + data)

def make(key):
    global SOFT; SOFT = not key.startswith('qwen3'); g = 1.6 if SOFT else 3
    d = HERE / "tiny" / key; d.mkdir(parents=True, exist_ok=True); c = json.loads((ex.ROOT / REAL[key][0] / "config.json").read_text()); real = dict(c)
    c.update(num_hidden_layers=LAYERS, vocab_size=VOCAB, intermediate_size=MLP, bos_token_id=0, eos_token_id=0, pad_token_id=0); c.pop("auto_map", None)
    for k in ("layer_types", "no_rope_layers"):
        if k in c: c[k] = c[k][:LAYERS]
    (d / "config.json").write_text(json.dumps(c)); H, q, kv, hd = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]; w = H ** -.5; one = np.ones
    t = {"token_embd.weight": (VOCAB, H, 6 * w), "output_norm.weight": one(H)}
    for i in range(LAYERS):
        b = f"blk.{i}."; t |= {b + "attn_norm.weight": one(H), b + "ffn_norm.weight": one(H), b + "attn_output.weight": (H, q * hd, (q * hd) ** -.5), b + "ffn_down.weight": (H, MLP, MLP ** -.5)}
        if key == "phi4-mini": t |= {b + "attn_qkv.weight": ((q + 2 * kv) * hd, H, g * w), b + "ffn_up.weight": (2 * MLP, H, w)}
        else: t |= {b + "attn_q.weight": (q * hd, H, g * w), b + "attn_k.weight": (kv * hd, H, g * w), b + "attn_v.weight": (kv * hd, H, w), b + "ffn_gate.weight": (MLP, H, w), b + "ffn_up.weight": (MLP, H, w)}
        if key.startswith("qwen3"): t |= {b + "attn_q_norm.weight": one(hd) * 3, b + "attn_k_norm.weight": one(hd) * 3 + 1.0 * np.sin(np.arange(hd))}
    gguf(d / "tiny.gguf", t); ex.MODELS[key] = (str(d), str(d / "tiny.gguf")); return real

def words(seed, count, size=512): return np.random.default_rng(seed).zipf(1.3, (count, size)).clip(1, VOCAB - 1).tolist()
def dev(key):
    path = HERE / "tiny" / "dev.json"; path.write_text(json.dumps({s: [{"by_model": {k: {"token_ids": x} for k in ex.MODELS}} for x in words(i, n)] for i, (s, n) in enumerate((("calibration", 2), ("tune", 1), ("validation", 3)))})); ex.DEV = path
def text(key): return words(9, 4)
def setup(key): make(key); dev(key)
