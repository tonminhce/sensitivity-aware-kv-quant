"As direct.py on Keys of Qwen3-1.7B after RoPE: maps from 32 fit windows, error weighted by the Queries of 5 test articles."
import numpy as np, torch, sys, json
import control_arm as c, direct
es = c.es; B = "../bigdata/"; d = 128
f = 1e6 ** (-torch.arange(0, d, 2, dtype=torch.float64) / d); a = torch.arange(512, dtype=torch.float64)[:, None] * f
cos, sin = torch.cos(a), torch.sin(a)
tot = {}
for i in map(int, sys.argv[1].split(",")):
    k = np.load(f"{B}fit_k_L{i:02d}.npy", mmap_mode="r"); C = 0
    for w in range(32): x = torch.tensor(np.array(k[w, :, 1:])).double(); C = C + x.transpose(1, 2) @ x / (32 * 511)
    q = torch.tensor(np.load(f"{B}q2_L{i:02d}.npy")); H = es.average(q[0::2] + q[1::2], cos, sin)
    tq = torch.tensor(np.array(np.load(f"{B}test_q_L{i:02d}.npy", mmap_mode="r")[:5])).double(); Ht = torch.einsum("whni,whnj->hij", tq, tq) / (5 * 512); Ht = Ht[0::2] + Ht[1::2]
    x = torch.tensor(np.array(np.load(f"{B}test_k_L{i:02d}.npy", mmap_mode="r")[:5, :, 1:])).float()
    x = x.transpose(0, 1).flatten(1, 2)[None]; r = direct.run(C, H, x, Ht, f"L{i}")
    for b, row in r.items():
        for n, v in row.items(): tot.setdefault((b, n), []).append(np.log(v))
json.dump({f"{b} {n}": v for (b, n), v in tot.items()}, open(f"real_{sys.argv[1]}.json", "w"))
