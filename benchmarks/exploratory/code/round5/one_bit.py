"""Level table of the 16-state trellis at one bit per element (trellis.py has 2 to 5): generalized Lloyd on Gaussian vectors, best of some starts.
D(R) of a Gaussian at one bit: 0.25; one-bit scalar rounding: 0.363."""
import numpy as np, torch, trellis
def error(table, x, b=1):
    trellis._levels[4, b, torch.device("cpu")] = table; at = trellis.fastpath.run(trellis, x, [b] * x.shape[1], 4); y = table[at]
    return float((x - y).square().mean()), at
if __name__ == "__main__":
    g = torch.Generator().manual_seed(0); x = torch.randn(3000, 128, generator=g); test = torch.randn(3000, 128, generator=g); best = (9, None)
    for b in (2, 3): print(b, "bits, given table", round(error(trellis.levels(4, b, torch.device("cpu")), test, b)[0], 4), "bound", 4.0 ** -b)
    for seed in range(24):
        t = torch.randn(32, generator=torch.Generator().manual_seed(seed)); 
        for _ in range(40):
            e, at = error(t, x); n = torch.bincount(at.flatten(), minlength=32).clamp(min=1); t = torch.bincount(at.flatten(), x.flatten(), minlength=32).float() / n
        e = error(t, test)[0]; best = min(best, (e, t), key=lambda p: p[0])
    e, t = best; unit = float(t.abs().max() / 127); q = (t / unit).round(); print("1 bit", round(e, 4), "stored as int8", round(error(q * unit, test)[0], 4)); np.save("one_bit.npy", (q * unit).numpy().astype(np.float32))
