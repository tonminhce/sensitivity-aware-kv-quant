# realised vs predicted, calibration slope on uniform arms, attenuation of dp arms, power
from a1 import *
rng=np.random.default_rng(0); T23=2.069; T1=1.714
def sched(s,L): return [tuple(map(int,s.split(',')))]*L
UA=('2,3','3,2','3,3','4,2','3,4','4,3','4,4','8,2')
print('Slope of realised dNLL on predicted KL sum, uniform arms only, weights 1/pred (through 0); dp arms: realised minus slope*pred')
R0={}
for q in Q:
  for m in M:
    d=load(m); A={k:np.array(v) for k,v in d['arms'].items()}; F=A['16,16:none,none']; t=tab(d,q); L=len(t)
    p=np.array([100*pred(t,sched(u,L)) for u in UA]); X=np.array([100*(A[f'{u}:{q}']-F) for u in UA]) # arms x art
    y=X.mean(1); s=y.sum()/p.sum(); rk=lambda x: np.argsort(np.argsort(x))
    lp,ly=np.log(p),np.log(np.maximum(y,.02)); 
    bs=[1,1.5]; 
    dpb=(2.5,3,3.5,4,5); pdp=np.array([100*pred(t,d['allocations'][f'dp{b}:{q}']) for b in dpb]); ydp=np.array([100*(A[f'dp{b}:{q}']-F).mean() for b in dpb])
    allp=np.r_[p,pdp]; ally=np.r_[y,ydp]
    # bootstrap over articles: ratio realised/pred for uniform (<=3.5 bits) vs dp (2.5,3,3.5)
    Xd=np.array([100*(A[f'dp{b}:{q}']-F) for b in dpb[:3]]); ui=[UA.index(u) for u in ('3,2','3,3','4,3')]
    su=lambda I: X[ui][:,I].mean(1).sum()/p[ui].sum(); sd=lambda I: Xd[:,I].mean(1).sum()/pdp[:3].sum()
    b=np.array([(su(I),sd(I)) for I in rng.integers(0,24,(4000,24))]); r=np.log(b[:,1]/b[:,0]) if (b>0).all() else np.full(4000,np.nan)
    all_=np.arange(24)
    print(f"{S[q]:5} {m:11} slope {s:.2f}  spearman(all 13 arms) {np.corrcoef(rk(allp),rk(ally))[0,1]:.2f} | realised/pred  uniform(3,2;3,3;4,3) {su(all_):.2f}  dp(2.5;3;3.5) {sd(all_):.2f}  dp/uniform {sd(all_)/su(all_):.2f} [{np.exp(np.percentile(r,2.5)):.2f},{np.exp(np.percentile(r,97.5)):.2f}]")
print()
print('Power: dp minus uniform (KL-chosen split = the one with smaller predicted KL), x100 nats; hw=95% half width; MDE80 = 2.8 SE; expected = uniform-slope * predicted gain')
for q in Q[2:]:
  for b in (2.5,3,3.5,4):
    row=[]; ds=[]
    for m in M:
      d=load(m); A={k:np.array(v) for k,v in d['arms'].items()}; F=A['16,16:none,none']; t=tab(d,q); L=len(t)
      us=[(100*pred(t,sched(u,L)),u) for u in U[b]]; pu,u=min(us); pd=100*pred(t,d['allocations'][f'dp{b}:{q}'])
      s=sum(100*(A[f'{x}:{q}']-F).mean() for x in ('3,2','3,3','4,3'))/sum(100*pred(t,sched(x,L)) for x in ('3,2','3,3','4,3'))
      x=100*(A[f'dp{b}:{q}']-A[f'{u}:{q}']); se=x.std(ddof=1)/24**.5
      n1=np.ceil((2.8*x.std(ddof=1)/max(abs(s*(pd-pu)),1e-9))**2)
      row.append(f"{m} vs {u}: {x.mean():+.2f} hw {T23*se:.2f} MDE {2.8*se:.2f} exp {s*(pd-pu):+.2f} n_needed {n1:.0f} | 90%CI [{x.mean()-T1*se:+.2f},{x.mean()+T1*se:+.2f}]"); ds.append(x)
    X=np.array(ds); mm=X.mean(1); se=np.sqrt((X.var(axis=1,ddof=1)/24).sum())/4
    print(f'{S[q]} {b} bits: pooled fixed-model mean {mm.mean():+.2f} +- {1.96*se:.2f}'); print('    '+'\n    '.join(row))
