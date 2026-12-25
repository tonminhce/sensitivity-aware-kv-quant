"""Convergence of the maps with the number of prefix tokens: excess factor, all layers. Analytic, no codes."""
from common import *
from t1 import weight_var, rot_avg
NS=[4,8,16,32,64,128,256]
res={}
def add(name,l,e): res.setdefault(name,np.zeros((L,H)))[l]=e.numpy()
pt=lambda h: h
for test,fit in (("tune0","tune0"),("tune1","tune0")):
    res.clear()
    for l in range(L):
        T={n:load(test,l,n) for n in "kqv"}; F={n:load(fit,l,n) for n in "kqv"}
        a=256 if test==fit else 0
        kt,qt,vt=(var(T[n][:,a:]) for n in "kqv"); cq,ck,cv=calib(l); wd=wo_diag(wo(l))
        wk,wq,wv=weight_var(l,"k"),weight_var(l,"q"),weight_var(l,"v")
        add("K rot",l,excess(kt,qt,torch.ones(H,d))); add("V rot",l,excess(vt,wd,torch.ones(H,d)))
        add("K weights",l,excess(kt,qt,half(wk,wq))); add("V weights",l,excess(vt,wd,half(wv,wd)))
        add("K weights,pair",l,excess(kt,qt,half(pair(wk),pair(wq))))
        add("K calib",l,excess(kt,qt,half(ck,cq))); add("V calib",l,excess(vt,wd,half(cv,wd)))
        add("K calib,pair",l,excess(kt,qt,half(pair(ck),pair(cq))))
        add("K oracle,pair",l,excess(kt,qt,half(pair(kt),pair(qt))))
        for N in NS:
            fk,fq,fv=(var(F[n][:,:N]) for n in "kqv")
            add(f"K first{N}",l,excess(kt,qt,half(fk,fq))); add(f"K first{N},pair",l,excess(kt,qt,half(pair(fk),pair(fq))))
            for N0 in (4,16):
                m=lambda e,w: (N*e/e.mean(-1,keepdim=True)+N0*w/w.mean(-1,keepdim=True))/(N+N0)
                add(f"K first{N},pair,prior{N0}",l,excess(kt,qt,half(m(pair(fk),pair(wk)),m(pair(fq),pair(wq)))))
                add(f"V first{N},prior{N0}",l,excess(vt,wd,half(m(fv,wv),wd)))
            add(f"V first{N}",l,excess(vt,wd,half(fv,wd)))
            # without the first token (attention sink)
            if N>4: add(f"K first{N},pair,no0",l,excess(kt,qt,half(pair(var(F['k'][:,1:N])),pair(var(F['q'][:,1:N]))))); add(f"V first{N},no0",l,excess(vt,wd,half(var(F['v'][:,1:N]),wd)))
    print(f"\n== fit {fit}, test {test}{' rows 256..511' if test==fit else ''}: excess factor geomean over layers/heads, worst layer (mean over heads), worst head")
    for k in sorted(res): r=res[k]; print(f"{k:28} {np.exp(np.log(r).mean()):8.4f}   {r.mean(1).max():8.3f} (L{r.mean(1).argmax():02d})  {r.max():8.3f}")
