"Trellis tables for 6 and 7 bits: the table one bit below at half the size, shifted to both halves, then generalized Lloyd on Gaussian vectors."
import numpy as np, torch
import control_arm as c
t = c.trellis; torch.manual_seed(1); old = t.levels; new = {}
t.levels = lambda m, b, device: new[b].to(device) if (m, b) in ((4, 6), (4, 7)) else old(m, b, device)
for b in (6, 7):
    low = t.levels(4, b - 1, "cpu").view(16, -1, 2).sort(1).values  # [state, levels, newest bit]
    gap = (low[:, -3:].mean() - low[:, :3].mean()) / (low.shape[1] - 3) / 2 * low.shape[1] / 2
    new[b] = torch.cat([low / 2 - gap, low / 2 + gap], 1).reshape(-1)
    for step in range(12):
        z = torch.randn(3000, 128); at = t.best_path(z, [b] * 128, 4); n = torch.bincount(at.flatten(), minlength=16 << b)
        mean = torch.zeros(16 << b).index_add_(0, at.flatten(), z.flatten()) / n.clamp_min(1); new[b] = torch.where(n > 2, mean, new[b])
        if step in (0, 11): print(b, step, "error", float((new[b][at] - z).square().mean()), "4^-b", 4.0**-b)
np.savez("more_levels.npz", b6=new[6].numpy(), b7=new[7].numpy())
