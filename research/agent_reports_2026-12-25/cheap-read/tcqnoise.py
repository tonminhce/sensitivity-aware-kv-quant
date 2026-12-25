import sys, numpy as np, torch; torch.set_num_threads(1); R5 = "/private/tmp/claude-501/s/395372284326/scratchpad/swarm/round5/"; sys.path.insert(0, R5)
import trellis, one_bit
x = torch.randn(1500, 128, generator=torch.Generator().manual_seed(5)); out = {0: 1.0}; cpu = torch.device("cpu")
for b in (1, 2, 3, 4, 5):
    t = torch.from_numpy(np.load(R5 + "one_bit.npy")) if b == 1 else trellis.levels(4, b, cpu)
    out[b] = min((one_bit.error(t * s, x, b)[0], s) for s in (.95, 1., 1.05))[0]
out[6] = out[5] / 4; print({b: round(v, 5) for b, v in out.items()}, "bound", [round(4. ** -b, 5) for b in range(6)]); np.save("tcq.npy", out)
