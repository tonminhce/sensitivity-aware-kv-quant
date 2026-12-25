"""How uneven would the Value weight be if it looked at the logits instead of the layer output? Direct path only: layer output -> output head.
Weight for head h: W_O' Cov(e) W_O, Cov(e) = covariance of the unembedding rows of the tokens of the fit texts. AM/GM of the eigenvalues after the diag map, dB."""
import numpy as np, emb, t1
ids = np.concatenate(t1.ids_of(["calibration0", "calibration1", "tune0"])); E = emb.rows("token_embd.weight", np.unique(ids)); u, c = np.unique(ids, return_counts=True)
p = c / c.sum(); E = (E - p @ E) * np.sqrt(p)[:, None]; mom = np.load(t1.DATA / "moments.npz"); out = []
for l in range(28):
    wo = t1.ld(f"L{l:02d}_wo.npy"); row = []
    for M in (wo, E @ wo):
        g = []
        for h in range(8):
            W = sum(M[:, j * 128:j * 128 + 128].T @ M[:, j * 128:j * 128 + 128] for j in (2 * h, 2 * h + 1)).astype(np.float64); C = mom[f"L{l:02d}_v"][h].astype(np.float64)
            s = (np.diag(C) / np.diag(W)) ** .25; w = np.linalg.eigvalsh(W * s[:, None] * s); g.append(10 * np.log10(w.mean() / np.exp(np.log(w.clip(1e-9 * w.mean())).mean())))
        row.append(np.mean(g))
    out.append(row)
out = np.array(out); print("Value weight AM/GM dB: layer output", out[:, 0].mean().round(2), "| logits, direct path", out[:, 1].mean().round(2), "min/max", out[:, 1].min().round(2), out[:, 1].max().round(2))
