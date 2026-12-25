# (1) is article noise of dNLL just the sampling noise of a log-likelihood ratio? SD = sqrt(2 (KLa+KLb)/511). (2) hard vs easy half pooled. (3) tail. (4) cost of the wrong Key/Value exchange rate
from a1 import *
from a5 import part
from a6 import dp,interp
rng=np.random.default_rng(5)
print('observed SD of (dp - uniform) per article / SD expected from token sampling alone')
for q in Q[2:]:
  for b in (2.5,3,3.5,4):
    o=[]
    for m in M:
      d=load(m); A={k:np.array(v) for k,v in d['arms'].items()}; t=tab(d,q); L=len(t)
      pu,u=min((pred(t,sched(x,L)),x) for x in U[b]); x=A[f'dp{b}:{q}']-A[f'{u}:{q}']; e=np.sqrt(2*(pu+pred(t,d['allocations'][f'dp{b}:{q}']))/511)
      o.append(f'{m} {100*x.std(ddof=1):.2f}/{100*e:.2f}={x.std(ddof=1)/e:.2f}')
    print(S[q],b,'; '.join(o))
print('\nhard minus easy half of (dp - best uniform); and mean of the 3 worst articles, dp minus uniform; pooled over models')
for q in Q[2:]:
  tot=[]
  for b in (2.5,3,3.5,4):
    h=[];v=[];tl=[]
    for m in M:
      A={k:np.array(z) for k,z in load(m)['arms'].items()}; F=A['16,16:none,none']; u=min(U[b],key=lambda x:A[f'{x}:{q}'].mean()); D,V=100*(A[f'dp{b}:{q}']-F),100*(A[f'{u}:{q}']-F); x=D-V
      o=np.argsort(sum(A[f'{z}:{q}']-F for z in ('2,3','8,2'))); e,hh=x[o[:12]],x[o[12:]]
      h.append(hh.mean()-e.mean()); v.append(hh.var(ddof=1)/12+e.var(ddof=1)/12)
      I=rng.integers(0,24,(3000,24)); c=lambda y: np.sort(y[I],1)[:,-3:].mean(1); g=c(D)-c(V); tl.append((np.sort(D)[-3:].mean()-np.sort(V)[-3:].mean(),np.percentile(g,2.5),np.percentile(g,97.5)))
    print(S[q],b,'hard-easy',np.round(h,2),f'pooled {np.mean(h):+.2f} +- {1.96*np.sqrt(sum(v))/4:.2f}','| tail diff',[f'{a:+.1f}[{l:+.1f},{r:+.1f}]' for a,l,r in tl])
print('\nKey/Value exchange rate: expected 100 x dNLL with the fitted rates sK, sV (in-sample, uniform arms)')
for q in Q[3:]:
    for m in M:
      d=load(m); A={k:np.array(v) for k,v in d['arms'].items()}; F=A['16,16:none,none']; t=tab(d,q); L=len(t)
      P=np.array([part(t,sched(u,L)) for u in UA]); Y=np.array([100*(A[f'{u}:{q}']-F).mean() for u in UA]); w=1/P.sum(1)**.75
      s=np.linalg.lstsq(P*w[:,None],Y*w,rcond=None)[0]; s=np.maximum(s,.1*s.max()); W=t*s[None,:,None]
      for b in (2.5,3,3.5,4):
        ex=lambda bits,tt=t,g=B: 100*sum(s[z]*tt[i,z,g.index(bits[i][z])] for i in range(L) for z in (0,1))
        us={x:ex(sched(x,L)) for x in U[b]}; a=d['allocations'][f'dp{b}:{q}']; c,bits=dp(W,B,b); g=tuple(range(2,9)); c2,b2=dp(interp(W,g),g,b)
        print(f"{m} {b}: uniform "+' '.join(f'{k}={v:.2f}' for k,v in us.items())+f" | dp(KL) {ex(a):.2f} | dp(rate-corrected) {100*c:.2f}, bits 2-8 {100*c2:.2f} | Key/Value mean bits {np.mean([x[0] for x in a]):.2f}/{np.mean([x[1] for x in a]):.2f} -> {np.mean([x[0] for x in bits]):.2f}/{np.mean([x[1] for x in bits]):.2f} | real dp {100*(A[f'dp{b}:{q}']-F).mean():.2f} uniform {min(100*(A[f'{x}:{q}']-F).mean() for x in us):.2f}")
