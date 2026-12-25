"""Key maps on all layers; statistics from articles that are not the test article"""
from maps import *
import time
t0=time.time(); res={}; out=sys.argv[1]; layers=range(int(sys.argv[2]),NL,int(sys.argv[3])); BITS=(2,3,4)
for l in layers:
    q,k,v,o=moments(l); dg=lambda x:x.diagonal(dim1=-2,dim2=-1).float()
    docs={d:Layer(d,l) for d in ("calibration0","calibration1","tune0","tune1")}
    A={d:aw(L) for d,L in docs.items()}
    for test in ("tune0","tune1"):
        fitd=[d for d in docs if d!=test]; Ls=[docs[d] for d in fitd]; As=[A[d] for d in fitd]; L=docs[test]
        put=lambda n,b,kk: res.__setitem__(f"{l}|{test}|{n}|{b}",L.err(k=kk))
        K2,Q2=dg(k)+1e-2*dg(k).mean(-1,True),dg(q)+1e-2*dg(q).mean(-1,True); p0=(Q2/K2).sqrt()
        P={"diag":p0}
        ks=torch.cat([x.k for x in Ls],1); qs=torch.cat([x.q.reshape(8,-1,128) for x in Ls],1); mu=ks.mean(1,True)
        K3,Q3=ks.pow(2).mean(1),qs.pow(2).mean(1); C3=(ks-mu).pow(2).mean(1)
        rg=lambda x:x+1e-2*x.mean(-1,True)
        P["diag_small"]=(rg(Q3)/rg(K3)).sqrt()
        kw,qw,pj=joint(Ls,As); P["diagw"]=pj; P["diagw_half"]=(pj/pj.log().mean(-1,True).exp()*p0/p0.log().mean(-1,True).exp()).sqrt()
        maps={n:Mdiag(p) for n,p in P.items()}
        Pf=gm(ex.shrink(k,1e-2),ex.shrink(q,1e-2)); maps["full"]=Mfull(Pf)
        for r in (1,4,8): maps[f"lr{r}"]=lowrank(Pf,p0,r)
        kf,qf,Pw=joint(Ls,As,full=True,it=6,P0=pj); maps["fullw"]=Mfull(Pw)
        bl=gm(Pf/Pf.diagonal(dim1=1,dim2=2).log().mean(-1).exp()[:,None,None],Pw/Pw.diagonal(dim1=1,dim2=2).log().mean(-1).exp()[:,None,None]); 
        hb=lambda a,b:(lambda r,i:r@ex.spd_power(i@b@i,.5)@r)(ex.spd_power(a,.5),ex.spd_power(a,-.5)); Ph=hb(Pf,Pw); maps["fullw_half"]=Mfull(Ph)
        maps["lrw4"]=lowrank(Pw,Pw.diagonal(dim1=1,dim2=2)*0+pj.double(),4)
        for n,(m,i) in maps.items():
            for b in BITS: put(n,b,apply(L.k,b,m,i))
        # centring: the shift cancels in the softmax
        m,i=Mdiag((rg(Q3)/rg(C3)).sqrt()); mc,ic=m,i
        kwc,qwc,pc=joint(Ls,As,mus=mu); mw,iw=Mdiag(pc)
        for b in BITS:
            put("cdiag",b,apply(L.k,b,mc,ic,mu)); put("cdiagw",b,apply(L.k,b,mw,iw,mu))
            for G in (2,4,8):
                put(f"g{G}",b,agroup(L.k,groups(dg(k),dg(q),b,G)))
                put(f"g{G}w",b,agroup(L.k,groups(kw,qw,b,G)))
            put("cg4",b,agroup(L.k,groups(C3,Q3,b,4),mu)); put("cg4w",b,agroup(L.k,groups(kwc,qwc,b,4),mu))
    json.dump(res,open(out,"w")); print(l,round(time.time()-t0),flush=True)
