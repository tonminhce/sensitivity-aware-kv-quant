from core import *
# sanity: encode == harness quantizer; score noise model; gaussian tables
x = torch.randn(1,1,64,D); ex.S.code, ex.S.clip = "mid", True
for b in (2,3,4):
    i,s = encode(x,b); assert torch.allclose(decode(i,s,b,b,False), ex.quant(x,b), atol=1e-6)
for b,c in ((2,2),(3,3),(4,4),(4,2),(4,1),(4,3),(1,1),(6,2)):
    m,r = table(b,c); i,s=encode(torch.randn(4000,D),b); print(b,c,"levels",[round(float(z),3) for z in m[len(m)//2:]][:4],"resid var/step^2 %.4f rel mse %.4f"%(r, r*float((s**2).mean())))
print("layer  sigma2 z_std z99.9 | sigma1 z_std | sigma4  | eff.tokens median head, p>1/512 frac")
for l in range(0,28,3):
    L=Layer(l,"tune0"); row=[]
    for b,c in ((4,2),(4,1),(4,4)):
        i,s=encode(L.k,b); e=(L.scores(decode(i,s,b,c))-L.s); sg=SC*(L.qn2*table(b,c)[1]).sqrt()*s[:,None].transpose(-1,-2)
        z=(e/sg)[:,:,~L.mask]; sig=sg.expand_as(e)[:,:,~L.mask]; row+= [float(sig.mean()), float(z.std()), float(z.abs().flatten()[::7].quantile(.999)) if z.numel()/7<16e6 else 0]
    ent=torch.exp(-(L.p*L.p.clamp(min=1e-20).log()).sum(-1))[:,:,ROWS].mean(-1).flatten()
    print(l, " ".join("%.2f"%r for r in row), "| eff", "%.0f %.0f %.0f"%tuple(ent.quantile(torch.tensor([.1,.5,.9])).tolist()))
