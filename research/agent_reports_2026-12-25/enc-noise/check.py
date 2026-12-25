import time
from lib import *
import trellis
m = maps("tune1", 9); q, k, v = tensors("tune1", 9)
x = (k @ m.mk.transpose(-1, -2))[:, 1:65].contiguous()
for b in (2, 3):
    for R in (None, m.root):
        t = time.time(); y = code(x, b, R); t1 = time.time(); z = trellis.compact(x[None], b, 4, R)[0]; t2 = time.time()
        w = lambda e: float((e if R is None else e @ R.transpose(-1, -2)).square().sum())
        print(b, R is not None, "ms/vector %.3f torch %.3f" % (1e3 * (t1 - t) / 512, 1e3 * (t2 - t1) / 512), "same vectors %.3f" % float((y - z).abs().amax(-1).lt(1e-4).float().mean()), w(y - x) / w(z - x))
