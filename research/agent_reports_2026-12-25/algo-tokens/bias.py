# Key codes with and without the length correction; first token exact or not
from tok import *
ex.S.code, ex.S.clip = "mid", True
out = {}
for i in range(NL):
    (mk, mki), (mv, mvi) = maps(i); o = wo(i)
    for doc in ("tune0", "tune1"):
        q, k, v = layer(i, doc); T = 512; xk, xv = k @ mk.transpose(1, 2), v @ mv.transpose(1, 2)
        def f(yk, yv):
            p = probs(q, yk @ mki.transpose(1, 2)); return (p @ (yv @ mvi.transpose(1, 2)).repeat_interleave(2, 0)).transpose(0, 1).reshape(T, 2048) @ o.T
        ref = f(xk, xv); N = ref.pow(2).sum(-1)
        e = lambda *a: float(((f(*a) - ref).pow(2).sum(-1) / N).mean())
        for b in (2, 3, 4):
            yk, yv = ex.quant(xk, b), ex.quant(xv, b)
            un = yk * (xk.pow(2).sum(-1, keepdim=True) / (xk * yk).sum(-1, keepdim=True))        # unbiased along the key
            ls = yk * ((xk * yk).sum(-1, keepdim=True) / yk.pow(2).sum(-1, keepdim=True))        # least squares length
            def first(y, x): y = y.clone(); y[:, 0] = x[:, 0]; return y
            for n, a in dict(both=(yk, yv), K=(yk, xv), V=(xk, yv), both_unbiased=(un, yv), K_unbiased=(un, xv), K_ls=(ls, xv), K_first_exact=(first(yk, xk), xv), K_unb_first_exact=(first(un, xk), xv), both_first_exact=(first(yk, xk), first(yv, xv)), both_unb_first_exact=(first(un, xk), first(yv, xv)), only_first_K=(first(xk, yk), xv), only_first_K_unb=(first(xk, un), xv)).items():
                out.setdefault((b, n), []).append(e(*a))
for (b, n), x in out.items(): print(b, f"{n:22}", f"mean {np.mean(x):.5f}  geomean {np.exp(np.log(x).mean()):.5f}")
