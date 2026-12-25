"""Rotary-aware prefix fit: moments of the un-rotated prefix, turned to the positions where the map is used."""
from common import *
from t1 import W, weight_var
NS=[4,8,16,32,64,128,256]; P=torch.arange(512)
def wpairs(l,n):
    C=torch.from_numpy(W[f"L{l:02d}_{n}"]).double(); s=torch.from_numpy(W[f"L{l:02d}_{n}norm"]).double()
    C=C/C.diagonal(dim1=1,dim2=2).mean(-1)[:,None,None]*s[:,None]*s[None]; i=torch.arange(64); dg=C.diagonal(dim1=1,dim2=2)
    return [dg[:,:64],dg[:,64:],C[:,i,i+64]]
res={}
def add(name,l,e): res.setdefault(name,np.zeros((L,H)))[l]=e.numpy()
if __name__=="__main__":
  for test in ("tune0","tune1"):
    res.clear()
    for l in range(L):
        k,q=load(test,l,"k"),load(test,l,"q"); fk,fq=load("tune0",l,"k"),load("tune0",l,"q"); a=256 if test=="tune0" else 0
        kt,qt=var(k[:,a:]),var(q[:,a:]); cq,ck,_=calib(l); pw_k,pw_q=wpairs(l,"k"),wpairs(l,"q")
        assert (turned(pw_k,P)-weight_var(l,"k")).abs().max()<1e-6
        uk,uq=rotate(fk,-P),rotate(fq,-P)
        add("calib",l,excess(kt,qt,half(ck,cq))); add("weights",l,excess(kt,qt,half(turned(pw_k,P),turned(pw_q,P))))
        for N in NS:
            mk,mq=pairs(uk[:,:N]),pairs(uq[:,:N])
            add(f"first{N:03d} plain",l,excess(kt,qt,half(var(fk[:,:N]),var(fq[:,:N]))))
            add(f"first{N:03d} unrot",l,excess(kt,qt,half(turned(mk,P),turned(mq,P))))
            for N0 in (4,16,64):
                g=lambda e,w: [(N*x+N0*y)/(N+N0) for x,y in zip(e,w)]
                add(f"first{N:03d} unrot+prior{N0:02d}",l,excess(kt,qt,half(turned(g(mk,pw_k),P),turned(g(mq,pw_q),P))))
    print("== K maps, fit tune0, test",test,"  geomean | worst layer | worst head")
    for k in sorted(res): r=res[k]; print(f"{k:28} {np.exp(np.log(r).mean()):8.4f}   {r.mean(1).max():8.3f} (L{r.mean(1).argmax():02d})  {r.max():8.3f}")
