from methods import *
import sys
# Logit corrections from the known error variance. sigma_ij^2 = s_j^2/12-like measured error energy: |e_j|^2/d * |M^-T q_i|^2 / d_head
b = int(sys.argv[1]); rows = {}
for L in range(28):
    l = Layer(L); W = B.shrink(l.Wk, 1e-2).float(); M, I = l.mk
    for a in (0, 1):
        l.art(a); add = lambda n, s, v: rows.setdefault(n, []).append(l.measure(s, v))
        x = l.k @ M.mT; y, s = quant_s(x, b); vh = coded(l.v, b, l.mv)
        qt = l.q @ I.repeat_interleave(2, 0)  # query in the mapped space
        def var(e): return qt.pow(2).sum(-1, keepdim=True) * (e.pow(2).mean(-1)[:, None]).repeat_interleave(2, 0) / 128
        for tag, y in (("", y), ("shaped ", shape(x, y, s, W, b, 64)[0])):
            e = y - x; sg = var(e)
            if tag:  # after shaping the error energy along q is known only through W: use e'We scaled by the query energy
                sg = qt.pow(2).sum(-1, keepdim=True) * (((e @ W) * e).mean(-1)[:, None]).repeat_interleave(2, 0) / 128
            s0 = l.score(y @ I.mT); f = torch.isfinite(s0); p = torch.softmax(s0, -1)
            g = (x * y).sum(-1, keepdim=True); gu = x.pow(2).sum(-1, keepdim=True) / g
            add(tag + "base", s0, vh)
            for c in (-1, -0.5, -0.25, 0.25, 0.5, 1): add(tag + f"logit {c:+} var", s0 + c * sg, vh)
            add(tag + "logit -var(1/2-p)", s0 - sg * (0.5 - p), vh); add(tag + "logit +var(1/2-p)", s0 + sg * (0.5 - p), vh)
            for t in (1.02, 1.05, 1.1): add(tag + f"scores x {t}", torch.where(f, s0 * t, s0), vh)
            su = l.score(y * gu @ I.mT); add(tag + "unbiased scale (RaBitQ)", su, vh); add(tag + "unbiased scale, -var/2", su - 0.5 * sg, vh)
            add(tag + "unbiased scale, -var(1/2-p)", su - sg * (0.5 - torch.softmax(su, -1)), vh)
        # Values: unbiased scale, per-token; mean error removed over 64-token blocks
        xv = l.v @ l.mv[0].mT; yv = vh @ l.mv[0].mT; add("V unbiased scale", l.score(quant_s(x, b)[0] @ I.mT), (yv * xv.pow(2).sum(-1, keepdim=True) / (xv * yv).sum(-1, keepdim=True)) @ l.mv[1].mT)
        ev = (l.v - vh).unflatten(1, (8, 64)).mean(2, keepdim=True).expand(-1, -1, 64, -1).flatten(1, 2); add("V block-mean error removed (+0.25 bit)", l.score(quant_s(x, b)[0] @ I.mT), vh + ev)
print(f"\n== {b} bits"); report(rows, "base", f"t3_{b}.json")
