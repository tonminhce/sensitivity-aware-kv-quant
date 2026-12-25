from common import *
import time
t=time.time()
for l in (0,1,13,27):
    w=wo(l); r=Ref("tune0",l,w); q,k,v=calib(l); W=wo_diag(w)
    m=ex.transform("diag", torch.from_numpy(MOM[f"L{l:02d}_k"]).double(), torch.from_numpy(MOM[f"L{l:02d}_q"]).double(), 1e-2)
    a=ex.quant(r.k@m[0].float().transpose(-1,-2),4)@m[1].float().transpose(-1,-2)
    hk,hv=half(k,q),half(v,W); b=coded(r.k,4,hk)
    print(l,"matches harness",float((a-b).abs().max()),"rot",r.score(coded(r.k,4,torch.ones(H,d)),coded(r.v,4,torch.ones(H,d))),"cal",r.score(b,coded(r.v,4,hv)),"excess k",excess(var(r.k),var(r.q),hk).max().item(), "rot", excess(var(r.k),var(r.q),torch.ones(H,d)).max().item(),round(time.time()-t,1))
