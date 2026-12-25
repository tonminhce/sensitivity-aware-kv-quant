from methods import *
import sys
# Which map profits, how good must W be, and the published maps with and without shaped rounding. Values always diag, same bits.
b = int(sys.argv[1]); rows = {}
for L in range(28):
    base = Layer(L); lays = {"diag": base, "rot": Layer(L, "rot"), "full": Layer(L, "full"), "qfull": Layer(L, "qfull")}
    for a in (0, 1):
        base.art(a); add = lambda n, s, v: rows.setdefault(n, []).append(base.measure(s, v)); vh = coded(base.v, b, base.mv)
        for kind, l in lays.items():
            M, I = l.mk; W = B.shrink(l.Wk, 1e-2).float()
            for cen in (0, 1):
                km = base.kmean * cen; x = (base.k - km) @ M.mT; y, s = quant_s(x, b); t = kind + (" centered" if cen else "")
                add(t, base.score(y @ I.mT + km), vh)
                z, _ = shape(x, y, s, W, b, 64); add(t + " + shaped", base.score(z @ I.mT + km), vh)
                if kind == "diag" and cen:
                    f = z @ I.mT + km; f[:, 0] = base.k[:, 0]; vf = vh.clone(); vf[:, 0] = base.v[:, 0]; add("diag centered + shaped + first token exact", base.score(f), vf)
            if kind == "diag":
                x = base.k @ M.mT; y, s = quant_s(x, b); ev, U = torch.linalg.eigh(W)
                for r in (1, 4, 8, 16):
                    rest = (ev[:, :-r].mean(-1))[:, None, None]; Wr = rest * torch.eye(128) + (U[..., -r:] * (ev[:, -r:][:, None] - rest)) @ U[..., -r:].mT
                    add(f"diag + shaped, W rank {r}", base.score(shape(x, y, s, Wr, b, 64)[0] @ I.mT), vh)
                add("diag + shaped, W shuffled heads", base.score(shape(x, y, s, W.roll(1, 0), b, 64)[0] @ I.mT), vh)
print(f"\n== {b} bits"); report(rows, "diag", f"t4_{b}.json")
