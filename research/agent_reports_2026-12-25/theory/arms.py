"""Predicted against realised gain of allocation, all models, quantizers, budgets (ex6)."""
import json, numpy as np
from tables import load, MODELS, Q, BITS, delta
IX={b:i for i,b in enumerate(BITS)}
U={2.5:('3,2','2,3'),3:('3,3','4,2'),3.5:('4,3','3,4'),4:('4,4',),5:('8,2',)}
def cost(T,bits): return sum(T[i,s,IX[bits[i][s]]] for i in range(len(T)) for s in (0,1))
def ci(x): return x.mean(), 2.069*x.std(ddof=1)/len(x)**.5
rows=[]
if __name__=='__main__':
    print('100 x nats. closed = 4^-b law from the 4-bit table with real-valued bits (AM/GM); add = measured table + the DP allocation, additive; real = mean over 24 articles +- 95% t')
    for q in Q:
        for m in MODELS:
            d,T,A=load(m); T=T[q]; L=len(T); fp=A['16,16:none,none']
            for b,us in U.items():
                if b==5: continue
                add={u:cost(T,[tuple(map(int,u.split(',')))]*L) for u in us}
                real={u:A[f'{u}:{Q[q]}'] for u in us}
                ub=min(us,key=lambda u:real[u].mean()); ua=min(us,key=add.get)
                dp=A[f'dp{b}:{Q[q]}']; al=d['allocations'][f'dp{b}:{Q[q]}']
                s4=T[:,:,2]*4.**4
                law=lambda u:sum(s4[:,i].sum()*4.**-int(x) for i,x in enumerate(u.split(',')))
                opt=s4.size*np.exp(np.log(s4).mean())*4.**-b
                g_closed=min(law(u) for u in us)-opt
                g_add=add[ub]-cost(T,al); r,h=ci(real[ub]-dp)
                rows.append(dict(q=q,m=m,b=b,closed=g_closed,add=g_add,real=r,h=h,Uadd=add[ub],Ureal=(real[ub]-fp).mean(),DPadd=cost(T,al),DPreal=(dp-fp).mean(),same=ua==ub))
                print(f"{q:6}{m:12}{b:4} split {ub} (table picks {ua})  U add {100*add[ub]:9.2f} real {100*(real[ub]-fp).mean():9.2f} | dp add {100*cost(T,al):8.2f} real {100*(dp-fp).mean():8.2f} | gain closed {100*g_closed:9.2f} add {100*g_add:9.2f} real {100*r:9.2f} +- {100*h:.2f}")
    import itertools
    def sp(a,b):
        ra,rb=np.argsort(np.argsort(a)),np.argsort(np.argsort(b)); return np.corrcoef(ra,rb)[0,1]
    print()
    for q in list(Q)+['all']:
        R=[r for r in rows if q in ('all',r['q'])]
        a,c,x=(np.array([r[k] for r in R]) for k in ('add','closed','real')); hh=np.array([r['h'] for r in R])
        lu=np.log(np.array([max(r['Ureal'],1e-4)/r['Uadd'] for r in R]))
        print(f"{q:6} n={len(R)} spearman(add,real)={sp(a,x):.2f} spearman(closed,real)={sp(c,x):.2f}  real/add median {np.median(x/a):.2f}  real>0 significant {int((x>hh).sum())}  add inside real CI {int((abs(a-x)<=hh).sum())} closed inside {int((abs(c-x)<=hh).sum())}  U real/add median {np.median(np.exp(lu)):.2f}")
    json.dump([{k:(float(v) if isinstance(v,(np.floating,float)) else (bool(v) if isinstance(v,np.bool_) else v)) for k,v in r.items()} for r in rows],open('arms.json','w'))
