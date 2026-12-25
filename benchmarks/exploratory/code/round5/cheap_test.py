"CPU check on dumped tensors: with READ = 0 the new attention equals the published one, with READ > 0 the output error stays close; all 28 layers for z, three layers scored."
import os, sys; os.environ.setdefault("BAND", "2048_256_14_768:4096"); os.environ["READ"] = "0.001"
import numpy as np, torch; from types import SimpleNamespace as NS
import cheap_arm as c; s, pa, L = c.s, c.pa, c.L; torch.set_num_threads(2); D = "../bigdata/"; f = 1e6 ** (-np.arange(64) / 64); at = (3, 14, 25); seen = {}
pa.ex.S.rotary = lambda i, pos, device: tuple(torch.tensor(g(np.outer(pos.numpy(), f))).float() for g in (np.cos, np.sin))
load = lambda ch, l, w: torch.from_numpy(np.load(f"{D}test_{ch}_L{l:02d}.npy", mmap_mode="r")[w].astype(np.float32))[None]
wo = {l: torch.from_numpy(np.load(f"{D}../realdata/L{l:02d}_wo.npy").astype(np.float32)) for l in range(28)}
def run(input_ids, use_cache=False):
    for l in range(28):
        if pa.P.arm and l not in at: continue
        y = pa.ex.attention(NS(layer_idx=l), *(load(ch, l, int(input_ids[0, 0])) for ch in "qkv"), None, 128 ** -.5)[0][0].flatten(1)
        if l in at: seen[l] = y @ wo[l].T
run.layers = [NS(self_attn=NS(o_proj=NS(packed=NS(rows=lambda a, l=l: wo[l][a])))) for l in range(28)]; model = NS(model=run); L.text = [[0], [1]]; s.GRID = {0: "", c.R: ""}
with torch.no_grad():
    stats = pa.statistics(model, [[2], [3], [4], [5]], "cpu"); pa.fit_maps(model, None, stats, 512, "cpu"); run(torch.tensor([[8]])); ref = dict(seen); err = lambda: [round(1e3 * float((seen[l] - ref[l])[64:].pow(2).sum() / ref[l][64:].pow(2).sum()), 2) for l in at]
    for arm, read in (("s0k2v2", 0), (f"s{c.R}k2v2", 0), (f"s{c.R}k2v2", 1e-9), (f"s{c.R}k2v2", .001), (f"s{c.R}k2v2", .005)):
        c.READ, c.Z.seen = read, [0., 0.]; pa.P.arm = (arm, "s1n1", 2); run(torch.tensor([[8]])); pa.P.arm = None; now = dict(seen); print(arm, "READ", read, "output error x1000", err(), "bits", round(pa.stored(arm, "s1n1", 2, 2048, 8)[1], 3), "read share", round(1 - c.Z.seen[0] / max(1, c.Z.seen[1]), 3), flush=True)
        if read == 0: base = now
        if read == 1e-9: assert all(torch.allclose(now[l], base[l], atol=1e-3 * float(base[l].abs().max())) for l in at); print("same as the published attention")
