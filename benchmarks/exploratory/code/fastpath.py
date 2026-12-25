"""The trellis searches of trellis.py in C on six CPU threads: same algorithm, same codes. install(trellis) replaces both functions.

    python fastpath.py      # compares with the torch version, then times
"""
import ctypes
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

C = ctypes.CDLL(str(Path(__file__).with_name("fastpath.dylib"))).encode
C.restype, THREADS = None, 6
POOL = ThreadPoolExecutor(THREADS)
ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731


def run(trellis, z, widths, m, root=None, weight=None):
    "z [N, d]; root [heads or vectors, d, d], consecutive rows of z share one; weight [d]. Returns indices [N, d]."
    device, (n, d) = z.device, z.shape
    z = np.ascontiguousarray(z.detach().cpu().numpy(), np.float32)
    root = None if root is None else np.ascontiguousarray(root.detach().cpu().numpy(), np.float32)
    weight = None if weight is None else np.ascontiguousarray(weight.detach().cpu().numpy(), np.float32)
    share = n if root is None else n // len(root)
    assert d <= 128 and m <= 6 and (root is None or share * len(root) == n)
    w, tabs = np.array(widths, np.int32), {b: trellis.levels(m, b, torch.device("cpu")).numpy() for b in set(widths)}
    tab = (ctypes.c_void_p * 9)(*[tabs[b].ctypes.data if b in tabs else None for b in range(9)])
    at, step = np.empty((n, d), np.int32), max(1, -(-n // (4 * THREADS)))
    if root is not None:  # a job stays inside one root or takes whole ones
        step = min(step, share) if share > 1 else step

    def job(a, b):
        one = root is not None and share > 1
        C(ptr(z[a:b]), b - a, d, None if root is None else ptr(root[a // share :]), b - a if one or root is None else 1, None if weight is None else ptr(weight), tab, ptr(w), m, ptr(at[a:b]))

    cuts = sorted({*range(0, n, step), *(range(0, n, share) if root is not None else ()), n})
    list(POOL.map(job, cuts[:-1], cuts[1:]))
    return torch.from_numpy(at.astype(np.int64)).to(device)


def install(trellis):
    trellis.best_path = lambda z, widths, m: run(trellis, z, widths, m)
    trellis.best_path_weighted = lambda z, widths, m, root: run(trellis, z.reshape(-1, z.shape[-1]), widths, m, root)


if __name__ == "__main__":
    import time

    import trellis

    slow = trellis.SLOW if hasattr(trellis, "SLOW") else (trellis.best_path, trellis.best_path_weighted)
    torch.manual_seed(0)
    h, n, d = 4, 200, 128
    z, a = torch.randn(h, n, d), torch.randn(h, d, d) * torch.linspace(2, 0.2, d)
    c = a.mT @ a / d + 0.1 * torch.eye(d)
    root = torch.linalg.cholesky(c.flip(-1, -2)).flip(-1, -2).mT.contiguous()
    assert torch.allclose(root.mT @ root, c, atol=1e-4) and root.triu(1).abs().max() == 0
    for m in (4,):
        for bits in (2, 3, 4):
            widths = [bits] * (d - 20) + [bits + 1] * 20
            y = lambda at: torch.stack([trellis.levels(m, b, z.device)[at[:, j]] for j, b in enumerate(widths)], 1).view(h, n, d)  # noqa: E731
            for r in (None, root):
                old = slow[0](z.view(-1, d), widths, m) if r is None else slow[1](z, widths, m, r)
                new = run(trellis, z.view(-1, d), widths, m, r)
                err = [float(((e := z - y(q)) if r is None else e @ r.mT).square().sum()) if (e := z - y(q)) is not None else 0 for q in (old, new)]
                same = float((old == new).all(1).float().mean())
                print(f"{bits} bits {'plain' if r is None else 'weighted'}: same codes {same:.4f}, error {err[0]:.4f} {err[1]:.4f}")
                assert same > 0.99 and abs(err[1] / err[0] - 1) < 1e-4
            each = run(trellis, z.view(-1, d), widths, m, root[:, None].expand(-1, n, -1, -1).reshape(-1, d, d))  # one root per vector
            assert torch.equal(each, new)
    zz = torch.randn(4096, d)
    for r in (None, root.repeat(2, 1, 1)):
        t = time.time(); run(trellis, zz, [2] * 108 + [3] * 20, 4, r); print(f"4096 vectors, 2 bits, {'plain' if r is None else 'weighted'}: {time.time() - t:.3f}s")
