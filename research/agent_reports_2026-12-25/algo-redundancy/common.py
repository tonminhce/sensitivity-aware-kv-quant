import json, numpy as np, torch
torch.set_num_threads(1); torch.set_grad_enabled(False)
HERE = '/private/tmp/claude-501/s/395372284326/scratchpad/swarm/algo-redundancy/'
R = HERE + '../realdata/'
IDS = {k: torch.tensor(v) for k, v in json.load(open(HERE + 'ids.json')).items()}
MOM = np.load(R + 'moments.npz')
DOCS = ('calibration0', 'calibration1', 'tune0', 'tune1')
F = 1e6 ** (-torch.arange(64, dtype=torch.float64) / 64)

def rope(x, sign=1, pos=None):
    """sign=+1 applies the rotary embedding (order i, i+64), -1 removes it."""
    pos = torch.arange(x.shape[-2], dtype=torch.float64) if pos is None else pos
    a = pos[:, None] * F * sign; c, s = a.cos().to(x.dtype), a.sin().to(x.dtype)
    p, q = x[..., :64], x[..., 64:]
    return torch.cat([p * c - q * s, q * c + p * s], -1)

def get(doc, l, n): return torch.from_numpy(np.load(f'{R}{doc}_L{l:02d}_{n}.npy').astype(np.float32))

def wo(l):
    o = torch.from_numpy(np.load(f'{R}L{l:02d}_wo.npy').astype(np.float32))
    return o
def wo2(l):
    o = wo(l).double().reshape(2048, 8, 2, 128)
    return torch.einsum('ohgc,ohge->hce', o, o)
def mom(l, n): return torch.from_numpy(MOM[f'L{l:02d}_{n}']).double()
def weight(l, n): return (mom(l, 'q') if n == 'k' else wo2(l)).diagonal(dim1=-2, dim2=-1).float()

def dscale(c, w, eps=1e-2):
    """per-channel factor of `diag` for second moments c and weights w [8,128], with the harness shrinkage"""
    c, w = c + eps * c.mean(-1, keepdim=True), w + eps * w.mean(-1, keepdim=True)
    return (w / c).pow(.25)
def noise(r, w, m):
    """Per-token noise factor [8,T] in the conditioned metric: energy after scaling times mean query (or W_O) gain."""
    return (r * m[:, None]).pow(2).sum(-1) * (w / m.pow(2)).sum(-1, keepdim=True)
