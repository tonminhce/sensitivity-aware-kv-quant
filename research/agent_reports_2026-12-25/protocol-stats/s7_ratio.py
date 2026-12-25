"""Intervals for relative KL gains at n=60: coverage and power on synthetic lognormal articles. numpy only.

D_u, D_d: KL per article of the uniform split and of the allocation. ln D = article effect + own noise.
Estimands: g = E ln(D_u / D_d) (t interval) and r = ln(E D_u / E D_d) (delta method on logs, Fieller = linear contrast).
"""
import numpy as np
rng=np.random.default_rng(11); N=60; T=2.0010; LN4=2*np.log(2)
print("coverage of nominal 95% intervals, 20000 data sets, n=60")
for art in (.3,.6):
  for s,tail in ((.1,None),(.2,None),(.4,None),(.4,3)):
    S=20000; a=art*rng.standard_normal((S,N)); e=(rng.standard_normal((S,N)) if tail is None else rng.standard_t(tail,(S,N))/3**.5)*s
    # skewed version: noise larger on articles with a large effect (allocation gains depend on the article)
    L=.2+e+.3*a*s/art; Du=np.exp(a); Dd=np.exp(a-L)
    big=.2; m=L.mean(1); h=T*L.std(1,ddof=1)/N**.5; c1=(abs(m-big)<h).mean()
    # truth of ln ratio of means by one large sample
    A=art*rng.standard_normal(4_000_000); E=(rng.standard_normal(4_000_000) if tail is None else rng.standard_t(tail,4_000_000)/3**.5)*s; tr=np.log(np.exp(A).mean()/np.exp(A-(.2+E+.3*A*s/art)).mean())
    mu,md=Du.mean(1),Dd.mean(1); inf=Du/mu[:,None]-Dd/md[:,None]; h2=T*inf.std(1,ddof=1)/N**.5; c2=(abs(np.log(mu/md)-tr)<h2).mean()
    print(f" article sd {art} ratio sd {s} {'t3 tails' if tail else 'normal':8}: mean log ratio, t {c1:.3f} | ratio of means, delta {c2:.3f} | half-width {h.mean()/LN4:.3f} / {h2.mean()/LN4:.3f} bit")
print("\nsmallest true distance from a threshold that a one-sided 2.5% test finds with power .80 / .95 (t, n=60), in bits, by SD of the per-article contrast (ln units)")
from math import sqrt
def power(delta,s,n=N,S=100000):
    me=delta+s/sqrt(n)*rng.standard_normal(S); se=s*np.sqrt(rng.chisquare(n-1,S)/(n-1))/sqrt(n); return (me-T*se>0).mean()
for s in (.1,.2,.3,.4,.6,.8):
    out=[]
    for want in (.8,.95):
        lo,hi=0.,2.
        for _ in range(18):
            mid=(lo+hi)/2; lo,hi=(mid,hi) if power(mid,s)<want else (lo,mid)
        out.append(hi/LN4)
    print(f"  sd {s}: {out[0]:.3f} / {out[1]:.3f} bit")
print("\nFieller interval for the kept fraction G_after/G_before, true .15/1.2, .30/.60 and .20/.25 (ln units), sd .3 after, .6 before, corr .3: coverage and width")
for ga,gb in ((.15,1.2),(.30,.60),(.20,.25)):
    S=20000; z=rng.standard_normal((S,N)); b=gb+.6*z; a=ga+.3*(.3*z+(1-.09)**.5*rng.standard_normal((S,N)))
    c=ga/gb; d=a-c*b; cov=(abs(d.mean(1))<T*d.std(1,ddof=1)/N**.5).mean()
    # interval by the quadratic
    ma,mb=a.mean(1),b.mean(1); va=a.var(1,ddof=1)/N; vb=b.var(1,ddof=1)/N; vab=((a-ma[:,None])*(b-mb[:,None])).sum(1)/(N-1)/N
    A=mb**2-T*T*vb; B=ma*mb-T*T*vab; C=ma**2-T*T*va; ok=(A>0)&(B*B-A*C>0); lo=(B-np.sqrt(np.maximum(B*B-A*C,0)))/A; hi=(B+np.sqrt(np.maximum(B*B-A*C,0)))/A
    print(f"  {ga}/{gb}: coverage {cov:.3f}; bounded in {ok.mean():.3f}; median interval [{np.median(lo[ok]):.2f},{np.median(hi[ok]):.2f}]; 'less than half kept' shown in {(ok&(hi<.5)).mean():.2f}")
