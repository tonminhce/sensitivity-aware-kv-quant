"""How many rotary frequencies does the mean Key need? Reader cost: q . R_j m is one more float product per cached token unless m has few pairs."""
import numpy as np, fold2 as f
for i in (0, 5, 9, 14, 18, 22, 27):
    L = f.Layer(i); e = np.sort(L.mk[:, :64]**2 + L.mk[:, 64:]**2, -1)[:, ::-1]; c = np.cumsum(e, -1) / e.sum(-1, keepdims=True)
    share = (L.mk**2).sum(-1) / np.trace(L.K2, axis1=1, axis2=2); print(i, "mean Key share of the Key energy per head", share.round(2), "pairs for 99% of it", (c < .99).sum(-1) + 1)
