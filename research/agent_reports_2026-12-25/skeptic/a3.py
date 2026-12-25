# stability of table and allocation: ex4 vs ex6 (same 3 articles, other harness code), monotonicity, log-linear residual
from a1 import *
spread=lambda x: 0.5*np.log2(x.mean()/np.exp(np.log(x).mean()))
for m in M:
    a,b=load(m,'ex4'),load(m); q=Q[3]
    ta=np.array([[[s[str(k)] for k in (2,3,4)] for s in r] for r in a['measured'][q]]); tb=tab(b,q)[:,:,:3]
    r=np.log(ta/tb); print(m,'ex4/ex6 log-ratio sd %.4f max %.4f'%(r.std(),abs(r).max()), end=' ')
    for k in ('2.5','3','3.5'):
        x,y=np.array(a['allocations'][f'dp{k}:{q}']),np.array(b['allocations'][f'dp{k}:{q}']); print(f'dp{k} tensors changed {(x!=y).sum()}/{x.size}',end='; ')
    k='3'; same=[abs(np.array(a['arms'][x])-np.array(b['arms'][x])[:8]).max()*100 for x in a['arms'] if x in b['arms']]; print('max NLL diff same arm %.3f'%max(same))
print()
for q in Q:
  for m in M:
    t=np.maximum(tab(load(m),q),1e-7); l=np.log2(t[:,:,:3])
    mono=(t[:,:,0]<t[:,:,1]).sum()+(t[:,:,1]<t[:,:,2]).sum()
    # additive model tensor + bit-by-side
    res=l-l.mean(2,keepdims=True)-(l-l.mean(2,keepdims=True)).mean(0,keepdims=True)
    sd=np.sqrt((res**2).sum()/(res.shape[1]*2*(res.shape[0]-1)))
    s=[spread(t[:,:,j].ravel()) for j in range(3)]; w=[(spread(t[:,0,j])+spread(t[:,1,j]))/2 for j in range(3)]
    slope=[(l[:,s_,0]-l[:,s_,1]).mean() for s_ in (0,1)]+[(l[:,s_,1]-l[:,s_,2]).mean() for s_ in (0,1)]
    # rank corr of K sensitivities between 3 and 4 bits
    rk=lambda x: np.argsort(np.argsort(x)); c=lambda x,y: np.corrcoef(rk(x),rk(y))[0,1]
    print(f"{S[q]:5} {m:11} non-monotone {mono}/{t.shape[0]*4}  idiosync resid sd {sd:.2f} log2 ({sd*np.log(2):.2f} nat) | spread bits 2/3/4: {s[0]:.2f} {s[1]:.2f} {s[2]:.2f}; within K,V: {w[0]:.2f} {w[1]:.2f} {w[2]:.2f} | log2 drop/bit K23 V23 K34 V34 {slope[0]:.2f} {slope[1]:.2f} {slope[2]:.2f} {slope[3]:.2f} | rank corr 3v4 K {c(t[:,0,1],t[:,0,2]):.2f} V {c(t[:,1,1],t[:,1,2]):.2f} 2v3 K {c(t[:,0,0],t[:,0,1]):.2f} V {c(t[:,1,0],t[:,1,1]):.2f}")
