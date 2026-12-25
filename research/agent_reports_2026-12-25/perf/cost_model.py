"""Bytes and operations of decode attention, counted from the code. No timing, no measurement."""
M = {"Qwen3-1.7B": (28, 16, 8), "SmolLM3-3B": (36, 16, 4), "Qwen3-4B": (36, 32, 8), "Phi-4-mini": (32, 24, 8)}
D = 128
VEC = {"F16": 512, "K8V4": 128 + 64 + 8, "K4V4": 64 + 64 + 8, "K3V3": 48 + 48 + 8}  # Key + Value + scales
MB = 1e6
for name, (L, nq, nkv) in M.items():
    print(f"\n{name}: {L} layers, {nq} Query heads, {nkv} KV heads, head_dim {D}")
    maps = 2 * (nq + nkv)
    dense_b, dense_mac = 4 * nkv * D * D * 4, maps * D * D
    had_b, had_ops = 2 * nkv * D * 4, maps * (7 * D + 2 * D)
    print(f"  maps per layer and token: dense {dense_b/MB:.2f} MB read, {dense_mac/1e3:.0f}K MAC;"
          f" diagonal + Hadamard {had_b/1e3:.1f} KB, {had_ops/1e3:.0f}K add/mul")
    print("  split (dense MAC): Key %d K, Value %d K, Query %d K, output %d K" % tuple(n * D * D / 1e3 for n in (nkv, nkv, nq, nq)))
    print("  tokens | attention MAC per layer | MB per layer and token (distinct bytes): " + ", ".join(VEC) + " | dense maps / K4V4 bytes, / MAC")
    for T in (1024, 4096, 32768):
        mac = 2 * nq * T * D
        b = {k: v * nkv * T for k, v in VEC.items()}
        print(f"  {T:6d} | {mac/1e6:7.1f}M | " + ", ".join(f"{x/MB:.2f}" for x in b.values())
              + f" | {dense_b/b['K4V4']:.2f}, {dense_mac/mac:.3f} | Hadamard/MAC {had_ops/(2*mac):.4f}"
              + f" | whole model GB: " + ", ".join(f"{x*L/1e9:.2f}" for x in b.values()))
print("\nBalance for Qwen3-1.7B: ns per (Query row, token). ASSUMED: 4 cores x 4.4 GHz x IPC 4, 120 GB/s, each byte read once per KV head")
ins = {"F16 today": (348, 512), "K8V4 today": (485, 200), "K4V4 today": (512, 136), "mid4 today": (1974, 136),
       "F16, new softmax": (219, 512), "K8V4 new 15/16": (169, 200), "4-bit new 15/16": (177, 136),
       "4-bit new 8/8": (129, 136), "3-bit new 15/16": (217, 104), "3-bit new 8/8": (139, 104)}  # instructions.txt
for k, (i, b) in ins.items():
    cpu, mem = i / (4 * 4.4 * 4), b / 2 / 120
    print(f"  {k:16s} instructions {i:5d}: compute {cpu:6.2f}, memory {mem:5.2f} -> {'compute' if cpu > mem else 'memory'}-bound")
print("\nShare of maps and encoder, Qwen3-1.7B, instructions per layer and token (instructions.txt)")
for T in (1024, 4096, 32768):
    att = {"mid4 today": 16 * T * 1974, "4-bit new 15/16": 16 * T * 177}
    for k, x in att.items():
        print(f"  {T:6d} {k:16s} attention {x/1e6:8.1f}M | dense maps {558e3/x:6.1%} | Hadamard today {250e3/x:6.1%} | Hadamard new {40e3/x:6.1%} | encoder {92e3/x:6.1%}")
