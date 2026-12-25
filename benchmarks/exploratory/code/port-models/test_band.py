"CPU check on the dumped tensors of Qwen3-1.7B: energy left on the ten held-out articles, against the fit of S/swarm/cheap-read. args: shape rounds"
import os, sys, time, resource, pickle; os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
import numpy as np, torch, band_fit; torch.set_num_threads(1); torch.set_grad_enabled(False)
S = "/private/tmp/claude-501/s/395372284326/scratchpad/swarm/"; p = np.load(S + "cheap-read/tmp/prep.npz"); p = {k: torch.from_numpy(p[k]) for k in p.files}; t0 = time.time()
def X(split):
    def get(l):
        v = np.load(f"{S}bigdata/{split}_v_L{l:02d}.npy", mmap_mode="r"); out = torch.empty(len(v), 511, 1024)
        for w in range(len(v)): out[w] = ((torch.from_numpy(v[w, :, 1:].astype(np.float32)) - p[f"m{l}"][:, None]) @ p[f"A{l}"]).transpose(0, 1).flatten(1)
        return out.flatten(0, 1)
    return get
def left(b, Z):
    e = tot = 0.
    for l in range(28): x = X("test")(l); tot += float(x.square().sum()); e += float((x - Z @ b(l).T).square().sum())
    return e / tot
if __name__ == "__main__":
    shape, rounds, path = sys.argv[1], int(sys.argv[2]), f"state_{sys.argv[1]}.pt"; use = band_fit.readers(shape, 28); info = lambda: f"{time.time() - t0:.0f}s {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f}MB"
    if os.path.exists(path): f = band_fit.Band.__new__(band_fit.Band); f.__dict__.update(torch.load(path, weights_only=False)); f.X = X("fit")
    else: f = band_fit.Band(X("fit"), use, "cpu"); print("start", info(), flush=True)
    for _ in range(rounds): f.round(); f.n = getattr(f, "n", 0) + 1; full = lambda l: torch.zeros(1024, f.R).index_copy_(1, f.at[l], f.b[l]); print("round", f.n, "left", round(left(full, f.encode(X("test"))), 4), info(), flush=True)
    torch.save({k: v for k, v in f.__dict__.items() if k != "X"}, path)
