from common import *
def km(x, C, it=15):
    g = torch.Generator().manual_seed(0); c = x[torch.randperm(len(x), generator=g)[:C]].clone()
    for _ in range(it):
        a = torch.cdist(x, c).argmin(1); n = torch.zeros(C).index_add_(0, a, torch.ones(len(x)))
        s = torch.zeros_like(c).index_add_(0, a, x); c = torch.where(n[:, None] > 0, s / n.clamp(min=1)[:, None], c)
    return c
def ridge(X, Y, Xt, lams=(.01, .1, 1., 10., 100.)):
    """dual ridge, lambda chosen by 4 contiguous folds; X, Y centred by the caller; lam relative to mean diag of the Gram matrix"""
    G = X @ X.T; n = len(X); s = G.diagonal().mean(); f = torch.arange(n) * 4 // n; err = []
    for lam in lams:
        e = 0
        for i in range(4):
            tr, te = f != i, f == i
            A = G[tr][:, tr] + lam * s * torch.eye(int(tr.sum())); e += (G[te][:, tr] @ torch.linalg.solve(A, Y[tr]) - Y[te]).pow(2).sum()
        err.append(float(e))
    lam = lams[int(np.argmin(err))]
    return Xt @ X.T @ torch.linalg.solve(G + lam * s * torch.eye(n), Y), lam
