"""Fit of the shared Value code with cheap reads on any device: global numbers plus blocks shared by neighbouring layers, alternating least squares.
Same model as S/swarm/cheap-read (lib.als, band.mask, quant.rotate), but one pass in memory, any number of layers and heads.
Model: x_l ~ z[:, read_l] b_l' for layer l; z = sum_l x_l b_l E[read_l]. Large products run on `device` in float32, inverses on the CPU in float64."""
import numpy as np, torch


def scaled(spec, layers, width):
    """The spec R_global_blocks_reads:bits is given for 28 layers of 1,024 Values (Qwen3-1.7B). Blocks grow with the layers (one per 2 layers stays one per
    2 layers), numbers per block with the Values of a layer, bits with all Values of a token: the same share of the cache in every model."""
    shape, bits = spec.split(":"); R, g, K, s = map(int, shape.split("_")); c, f = (R - g) // K, width / 1024; w = (s - g) // c
    g, c, K = round(g * f), round(c * f), max(1, round(K * layers / 28))
    return f"{g + K * c}_{g}_{K}_{g + min(w, K) * c}:{round(int(bits) * layers * width / 28672)}"


def readers(shape, layers):
    "[layers, R] bool: which numbers a layer reads, as band.mask: the global ones and the blocks nearest to the layer."
    R, g, K, s = map(int, shape.split("_")); c = (R - g) // K; use = np.zeros((layers, R), bool); use[:, :g] = True; at = (np.arange(K) + .5) / K * layers
    for l in range(layers):
        for k in np.argsort(abs(at - l - .5) + 1e-6 * np.arange(K), kind="stable")[: (s - g) // c]: use[l, g + k * c : g + k * c + c] = True
    return use


def inverse(m, ridge=1e-7):
    m = m + ridge * m.diagonal().mean() * torch.eye(len(m), dtype=m.dtype); return torch.cholesky_inverse(torch.linalg.cholesky(m))


class Band:
    "round() can be called one at a time (tests stop and resume); finish() turns the numbers of every group to principal axes with unit variance."

    def __init__(self, X, use, device, seed=1):
        self.X, self.use, self.device, (self.L, self.R) = X, use, device, use.shape; self.at = [torch.from_numpy(np.flatnonzero(u)).to(device) for u in use]; self.Z = None
        lead = np.flatnonzero(use.all(0)); g = len(lead); gen = torch.Generator().manual_seed(seed); T, D = X(0).shape; assert 0 < g < T
        Q = torch.linalg.qr(torch.randn(T, min(g + 32, T), generator=gen))[0].to(device)
        for _ in range(4):  # leading axes of all layers together, on the token side
            Y = 0
            for l in range(self.L): x = X(l); Y = Y + x @ (x.T @ Q)
            Q = torch.linalg.qr(Y.cpu())[0].to(device)
        B, lead = [X(l).T @ Q[:, :g] / T ** .5 for l in range(self.L)], torch.from_numpy(lead).to(device)
        noise = .03 * float(sum(b[:, g // 2 :].square().sum(0) for b in B).sqrt().mean()); self.b = []
        for b, at in zip(B, self.at): new = noise * torch.randn(D, len(at), generator=gen).to(device); new[:, torch.isin(at, lead)] += b; self.b.append(new)

    def encoder(self):
        N = torch.zeros(self.R, self.R, dtype=torch.float64)
        for b, at in zip(self.b, self.at): at = at.cpu(); N[at[:, None], at] += (b.T @ b).cpu().double()
        self.N, self.E = N, inverse(N)

    def encode(self, X=None):
        X, E, Z = X or self.X, self.E.float().to(self.device), None
        for l in range(self.L): x = X(l); Z = x.new_zeros(len(x), self.R) if Z is None else Z; Z.addmm_(x, self.b[l] @ E[self.at[l]])
        return Z

    def round(self):
        self.encoder(); Z = self.encode(); Z /= torch.linalg.vector_norm(Z, dim=0).clamp(min=1e-12) / len(Z) ** .5; T = len(Z); G = (Z.T @ Z / T).cpu().double()
        for l, at in enumerate(self.at):
            c = (self.X(l).T @ Z[:, at] / T).cpu().double(); i = at.cpu(); m = G[i[:, None], i] + 1e-5 * torch.eye(len(i), dtype=torch.float64)
            self.b[l] = torch.cholesky_solve(c.T, torch.linalg.cholesky(m)).T.float().to(self.device)
        self.encoder()

    def finish(self):
        "Numbers with the same readers are rotated among themselves, so every layer still reads the same ones. Returns loadings [layers][D, R], encoder matrix, energy of every number."
        Z = self.encode(); G = (Z.T @ Z / len(Z)).cpu().double(); lead, rest = (torch.from_numpy(np.flatnonzero(u)) for u in (self.use.all(0), ~self.use.all(0)))
        if len(rest):  # every layer reads the global numbers, so what they explain of a block number can move into the loadings: same fit, less energy to code
            T = torch.linalg.solve(G[lead[:, None], lead], G[lead[:, None], rest]); S, Si = torch.eye(self.R, dtype=G.dtype), torch.eye(self.R, dtype=G.dtype); S[lead[:, None], rest], Si[lead[:, None], rest] = -T, T
            G, self.N, self.E = S.T @ G @ S, Si @ self.N @ Si.T, S.T @ self.E @ S; self.b = [b @ Si.T[at.cpu()[:, None], at.cpu()].float().to(self.device) for b, at in zip(self.b, self.at)]
        M = torch.zeros_like(G); back, lam = M.clone(), torch.zeros(self.R, dtype=torch.float64)
        for g in (group := np.unique(self.use, axis=1, return_inverse=True)[1].ravel()).max() + 1 - np.arange(1, group.max() + 2):
            i = torch.from_numpy(np.flatnonzero(group == g)); at = i[:, None], i; k, W = torch.linalg.eigh(self.N[at]); k = k.clamp(min=1e-9); r = W * k.sqrt()
            e, U = torch.linalg.eigh(r.T @ G[at] @ r); e, U = e.flip(0).clamp(min=1e-9), U.flip(1); M[at] = W / k.sqrt() @ U * e.sqrt(); back[at] = (U / e.sqrt()).T @ r.T; lam[i] = e
        out = []
        for b, at in zip(self.b, self.at): full = torch.zeros(len(b), self.R, device=self.device); full[:, at] = b @ M[at.cpu()[:, None], at.cpu()].float().to(self.device); out.append(full)
        return out, (back @ self.E @ back.T).float(), lam.float()


def fit(X, shape, layers, device, rounds=6):
    f = Band(X, readers(shape, layers), device)
    for _ in range(rounds): f.round()
    return f.finish()
