"""Real codes at later positions: Keys and Queries turned by `o` positions together, so the scores are the same and only the code sees the shift."""
from common import *
from t3 import wpairs
import json, time
P=torch.arange(512); out={}; E=1e-3; t0=time.time(); A="tune1"
for l in range(L):
    w=wo(l); r=Ref(A,l,w); cq,ck,cv=calib(l); pk,pq=wpairs(l,"k"),wpairs(l,"q"); uk,uq=rotate(r.k,-P),rotate(r.q,-P)
    fk,fq=(pairs(rotate(load("tune0",l,n),-P)) for n in "kq")
    k0,q0=r.k,r.q
    for o in (0,1536,3584,7680):
        r.k,r.q=rotate(k0,torch.full((512,),o)),rotate(q0,torch.full((512,),o)); T=torch.arange(0,o+512,max(1,(o+512)//4096))
        mix=lambda e,w,N,N0=16: [(N*x+N0*y)/(N+N0) for x,y in zip(e,w)]
        V={"rot":torch.ones(H,d),"calib 0..511 (eps 1e-2, as now)":half(ck,cq),"calib, turned to 0..T":half(turned(fk,T),turned(fq,T),E),
           "weights, turned to 0..T":half(turned(pk,T),turned(pq,T),E),"prefix64+weights, turned to 0..T":half(turned(mix(pairs(uk[:,:64]),pk,64),T),turned(mix(pairs(uq[:,:64]),pq,64),T),E),
           "calib, own block":half(turned(fk,P+o),turned(fq,P+o),E)}
        for n,h in V.items():
            for b in (2,3,4): 
                lp=r.logp(coded(r.k,b,h)); out.setdefault(f"{o+512}|{b}|{n}",[]).append([float((r.lp.exp()*(r.lp-lp).masked_fill(r.mask==-math.inf,0)).sum(-1).mean()),float((r.out(lp,r.v)-r.o).pow(2).sum()/r.n)])
    r.k,r.q=k0,q0
(Path(__file__).parent/"t7.json").write_text(json.dumps(out)); print(round(time.time()-t0),"s")
for k,x in out.items(): x=np.array(x); print(f"{k:52} KL {100*x[:,0].mean():8.3f} (worst {100*x[:,0].max():8.2f} L{x[:,0].argmax():02d})  Key-only output NSR {100*x[:,1].mean():8.3f} (worst {100*x[:,1].max():8.2f} L{x[:,1].argmax():02d})")
