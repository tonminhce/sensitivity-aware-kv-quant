"""Scoring with real codes (mid+clip, 2/3/4 bits), all layers. usage: t5.py <article>"""
from common import *
from t3 import wpairs
from t1 import weight_var
import json, time
A=sys.argv[1]; P=torch.arange(512); out={}; t0=time.time(); E=1e-3
mix=lambda e,w,N,N0: [(N*x+N0*y)/(N+N0) for x,y in zip(e,w)]
for l in range(L):
    w=wo(l); r=Ref(A,l,w); wd=wo_diag(w); cq,ck,cv=calib(l); other="tune1" if A=="tune0" else "tune0"
    pk,pq,wv=wpairs(l,"k"),wpairs(l,"q"),weight_var(l,"v"); uk,uq=rotate(r.k,-P),rotate(r.q,-P)
    def pre(N,N0=16,uk=uk,uq=uq,v=r.v):
        return (half(turned(mix(pairs(uk[:,:N]),pk,N,N0),P),turned(mix(pairs(uq[:,:N]),pq,N,N0),P),E), half((N*var(v[:,:N])+N0*wv)/(N+N0),wd,E))
    one=torch.ones(H,d); V={"none":None,"rot":(one,one),"calib eps1e-2":(half(ck,cq),half(cv,wd)),"calib":(half(ck,cq,E),half(cv,wd,E)),
       "weights":(half(turned(pk,P),turned(pq,P),E),half(wv,wd,E)),"own article (oracle)":(half(var(r.k),var(r.q),E),half(var(r.v),wd,E))}
    for N in (16,64,128): V[f"prefix{N} plain"]=(half(var(r.k[:,:N]),var(r.q[:,:N]),E),half(var(r.v[:,:N]),wd,E))
    for N in (8,16,32,64,128,256): V[f"prefix{N} aware+prior"]=pre(N)
    V["prefix64 aware"]=pre(64,0)
    V["other article aware"]=pre(512,16,rotate(load(other,l,"k"),-P),rotate(load(other,l,"q"),-P),load(other,l,"v"))
    seg=[pre(64),pre(128),pre(256)]; V["blocks 64/128/256 aware+prior"]=tuple(torch.cat([seg[0][i][:,None].expand(H,128,d),seg[1][i][:,None].expand(H,128,d),seg[2][i][:,None].expand(H,256,d)],1) for i in (0,1))
    for name,h in V.items():
        for b in (2,3,4):
            k,v=(ex.quant(r.k,b),ex.quant(r.v,b)) if h is None else (coded(r.k,b,h[0]),coded(r.v,b,h[1]))
            out.setdefault(name,{}).setdefault(b,[]).append(r.score(k,v))
    print(l,round(time.time()-t0),end=" ",flush=True)
    (Path(__file__).parent/f"t5_{A}.json").write_text(json.dumps(out))
