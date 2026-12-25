from bench import *
# How skewed is the query metric after the diag map, and how is the error distributed? AM/GM is the room of shaped rounding.
print("L  AM/GM(Wk) top1% top4%  AM/GM(Wv) top1% | sink mass p0, max p, entropy | sigma of score error 2,3,4 bit | corr(e,s) e.shat")
for L in range(28):
    l = Layer(L); l.art(0); r = f"{L:2d} "
    for W in (l.Wk, l.Wv):
        w = torch.linalg.eigvalsh(W).clamp(min=1e-9); r += f"{float((w.mean(-1)/w.log().mean(-1).exp()).mean()):7.2f} {float((w[:,-1]/w.sum(-1)).mean())*100:5.1f} {float((w[:,-4:].sum(-1)/w.sum(-1)).mean())*100:5.1f} "
    p = l.p0; r += f"| {float(p[...,0].mean()):.2f} {float(p.amax(-1).mean()):.2f} {float(-(p*torch.where(p>0,l.lp0,torch.zeros(()))).sum(-1).mean()):.2f} |"
    m = torch.isfinite(l.s0)
    for b in (2, 3, 4):
        kh = coded(l.k, b, l.mk); e = (l.score(kh) - l.s0); e = torch.where(m, e, torch.zeros(())); n = m.sum()
        mu = e.sum(-1, keepdim=True) / m.sum(-1, keepdim=True); ec = torch.where(m, e - mu, torch.zeros(()))
        # gains: k.khat/k.k and k.khat/khat.khat in the mapped space
        x = l.k @ l.mk[0].mT; y = kh @ l.mk[0].mT
        r += f" {float((ec**2).sum()/ n)**.5:.3f} (cm {float(mu.abs().mean()):.3f}) g={float(((x*y).sum(-1)/(x*x).sum(-1)).mean()):.3f}/{float(((x*y).sum(-1)/(y*y).sum(-1)).mean()):.3f}"
    print(r, flush=True)
