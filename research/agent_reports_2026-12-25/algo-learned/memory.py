"""Memory estimate of learn_maps.py from the configs and tensor counts (nothing is loaded or run)."""
import json, sys, numpy as np
R = sys.argv[1]
import learn_maps as L
T, POS, GB = 512, 124, 2**30
for m, (hf, gguf) in L.ex.MODELS.items():
    c = json.load(open(f"{R}/{hf}/config.json")); n, dm, ff, h, kv, V = (c[k] for k in ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "vocab_size"))
    d = c.get("head_dim") or dm // h
    params = V * dm * (1 if c["tie_word_embeddings"] else 2) + n * (dm * h * d * 2 + 2 * dm * kv * d + 3 * dm * ff)
    weights = params * 1.25  # int8 code + FP32 scale per 32 (Q4_0) or 16 (Q6_K) weights: 1.125 to 1.25 bytes
    attn = (h * T * T * 3 + 2 * h * T * d * 2 + 2 * kv * T * d * 12) * 4  # scores, masked scores, probabilities; repeated K, V; quantizer
    mlp = 5 * T * ff * 4
    decoded = 2 * 16384 * dm * 4  # one decoded chunk and its int8-to-FP32 copy
    logits = 5 * POS * V * 4
    states = n * T * dm * 4
    maps = n * 2 * kv * (d + 1 + 7 * d // 2) * 4 * 4  # parameters, gradient, two Adam moments
    without = n * (attn + mlp) + params * 4  # no checkpointing, plain autograd keeping decoded weights
    print(f"{m:12} weights {weights/GB:.1f} GB, graph of one layer {(attn+mlp)/GB:.2f}, decoded chunk {decoded/GB:.2f}, logits {logits/GB:.2f}, layer inputs {states/GB:.2f}, maps {maps/GB:.3f}  => peak about {(weights+attn+mlp+decoded+logits+states+maps)/GB:.1f} GB (plain autograd would add {without/GB:.0f} GB)   parameters: d {n*2*kv*d}, dc {n*2*kv*(d+1)}, dcr {n*2*kv*(d+1+7*d//2)}, full {n*2*kv*d*(d+1)//2}")
