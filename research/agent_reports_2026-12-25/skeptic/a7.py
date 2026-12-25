# article level: tails, medians, difficulty, 8-vs-16 split, ex5 rounding noise
from a1 import *
np.set_printoptions(precision=1,suppress=True,linewidth=220)
def signflip(x,n=200000):
    s=np.random.default_rng(0).choice((-1.,1.),size=(n,len(x))); return ((abs(s@x)>=abs(x.sum())-1e-12).sum()+1)/(n+1)
ps=[]
for q in Q[2:]:
  for b in (2.5,3,3.5,4):
    print('==',S[q],b)
    pool=[]
    for m in M:
      d=load(m); A={k:np.array(v) for k,v in d['arms'].items()}; F=A['16,16:none,none']
      u=min(U[b],key=lambda x:A[f'{x}:{q}'].mean()); U_=100*(A[f'{u}:{q}']-F); D=100*(A[f'dp{b}:{q}']-F); x=D-U_
      hard=np.mean([A[f'{v}:{q}']-F for v in ('2,3','8,2')],0); o=np.argsort(hard); lo,hi=x[o[:12]].mean(),x[o[12:]].mean()
      p=signflip(x); ps.append((p,S[q],b,m,x.mean())); pool.append(x)
      tr=np.sort(x)[3:-3].mean()
      print(f"{m:11} vs {u}: mean {x.mean():+.2f} median {np.median(x):+.2f} trimmed {tr:+.2f} dp better on {(x<0).sum()}/24 | worst article dp {D.max():.1f} u {U_.max():.1f}; mean of 3 worst dp {np.sort(D)[-3:].mean():.1f} u {np.sort(U_)[-3:].mean():.1f} | easy half {lo:+.2f} hard half {hi:+.2f} | first8 {x[:8].mean():+.2f} last16 {x[8:].mean():+.2f} hw {2.131*x[8:].std(ddof=1)/4:.2f} | p {p:.4f}")
    P=np.array(pool); print(f"   mean over models {P.mean():+.2f} +- {1.96*np.sqrt((P.var(axis=1,ddof=1)/24).sum())/4:.2f}; hard half corr of mean-over-model gain")
ps.sort(); n=len(ps); print('Holm over',n); h=0
for i,(p,*r) in enumerate(ps[:14]): h=max(h,min(1,(n-i)*p)); print(f'{h:.4f}',r)
print('\nex5: noise from a neutral constant, 4 bits: per-article SD across the 4 constants, SD of the 24-article mean, expected SD if independent')
for m in M:
    A=load(m,'ex5')['arms']
    for a in ('4,4:','8,4*'):
        X=100*np.array([v for k,v in A.items() if k.startswith(a)]); print(f"{m:11} {a} per-article {np.sqrt(X.var(axis=0,ddof=1).mean()):.2f}  mean {X.mean(1).std(ddof=1):.2f}  expected {np.sqrt(X.var(axis=0,ddof=1).mean()/24):.2f}")
