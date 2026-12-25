"""(1) eps of the diagonal map. (2) Position: map fitted at positions 0..511, used at P..P+511; map averaged over 0..T; re-based map."""
from common import *
P=torch.arange(512); res={}
def add(name,l,e): res.setdefault(name,np.zeros((L,H)))[l]=e.numpy()
OFF=[0,256,512,1024,2048,4096,8192,16384,32768]
for l in range(L):
    k,q=load("tune1",l,"k"),load("tune1",l,"q"); kt,qt=var(k),var(q); cq,ck,cv=calib(l)
    fk,fq=(rotate(load("tune0",l,n),-P) for n in "kq"); wd=wo_diag(wo(l)); vt=var(load("tune1",l,"v"))
    mk,mq=pairs(fk),pairs(fq)
    for e in (1e-1,1e-2,1e-3,1e-4,1e-5,0):
        add(f"1 eps {e:g} calib K",l,excess(kt,qt,half(ck,cq,e))); add(f"1 eps {e:g} calib V",l,excess(vt,wd,half(cv,wd,e)))
        add(f"1 eps {e:g} first64 unrot K",l,excess(kt,qt,half(turned(pairs(fk[:,:64]),P),turned(pairs(fq[:,:64]),P),e)))
        add(f"1 eps {e:g} first16 unrot K",l,excess(kt,qt,half(turned(pairs(fk[:,:16]),P),turned(pairs(fq[:,:16]),P),e)))
        add(f"1 eps {e:g} first64 V",l,excess(vt,wd,half(var(load('tune0',l,'v')[:,:64]),wd,e)))
    for o in OFF:  # same text, positions o..o+511: keys and queries turn together, scores do not change
        ko,qo=var(rotate(k,torch.full((512,),o))),var(rotate(q,torch.full((512,),o)))
        add(f"2 offset {o:5d}: map from 0..511",l,excess(ko,qo,half(ck,cq)))
        add(f"2 offset {o:5d}: map from o..o+511",l,excess(ko,qo,half(turned(mk,P+o),turned(mq,P+o))))
    for T in (512,1024,2048,4096,8192,16384,32768):  # one map for a whole context of T tokens, moments of the whole context
        p=torch.arange(0,T,max(1,T//4096)); kT,qT=turned(pairs(rotate(k,-P)),p),turned(pairs(rotate(q,-P)),p)
        best=(kt*qt).sqrt().sum(-1).pow(2)
        h=half(turned(mk,p),turned(mq,p)); w=h.double().pow(2); add(f"3 context {T:5d}: one map for 0..T, error vs own-block map",l,(kT*w).sum(-1)*(qT/w).sum(-1)/best)
        h=half(ck,cq); w=h.double().pow(2); add(f"3 context {T:5d}: calib map 0..511 for 0..T, vs own-block map",l,(kT*w).sum(-1)*(qT/w).sum(-1)/best)
        add(f"3 context {T:5d}: rot, vs own-block map",l,(kT).sum(-1)*(qT).sum(-1)/best)
        # re-based: keys turned to their position inside a block of B, queries anywhere 0..T after the block start
        for B in (256,512,1024):
            if B<=T:
                kb=turned(pairs(rotate(k,-P)),torch.arange(B)); mkb=turned(mk,torch.arange(B)); h=half(mkb,turned(mq,p)); w=h.double().pow(2)
                add(f"3 context {T:5d}: re-based block {B:4d}, queries 0..T after it",l,(kb*w).sum(-1)*(qT/w).sum(-1)/best)
for k in sorted(res): r=res[k]; print(f"{k:62} {np.exp(np.log(r).mean()):8.4f}   {r.mean(1).max():8.3f} (L{r.mean(1).argmax():02d})  {r.max():8.3f}")
