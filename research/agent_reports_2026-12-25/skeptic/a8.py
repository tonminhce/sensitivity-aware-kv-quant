# (1) relative gain and bit savings with article bootstrap; (2) winner's curse: how much of the predicted gain survives table noise
from a1 import *
from a6 import dp
from a5 import part
rng=np.random.default_rng(3); I=rng.integers(0,24,(4000,24))
print('share of the uniform loss removed by dp, KL-chosen split | predicted share. bits = .5 log2(u/dp)')
for q in Q:
  for b in (2.5,3,3.5,4):
    out=[]
    for m in M:
      d=load(m); A={k:np.array(v) for k,v in d['arms'].items()}; F=A['16,16:none,none']; t=tab(d,q); L=len(t)
      pu,u=min((pred(t,sched(x,L)),x) for x in U[b]); p=pred(t,d['allocations'][f'dp{b}:{q}'])
      D,V=A[f'dp{b}:{q}']-F,A[f'{u}:{q}']-F
      r=1-D[I].mean(1)/V[I].mean(1); ok=V[I].mean(1).min()>0
      out.append(f"{m[:6]}({u}) loss {100*V.mean():.1f}: {1-D.mean()/V.mean():+.2f} "+(f"[{np.percentile(r,2.5):+.2f},{np.percentile(r,97.5):+.2f}]" if ok else "[loss not > 0]")+f" pred {1-p/pu:.2f}")
    print(f'{S[q]:5} {b}:',' | '.join(out))
print("\nwinner's curse, diag: truth = additive smooth table (tensor effect + side/bit effect). noise = per-tensor article noise tau + per-cell residual sd. claimed / true ratio dp:u")
q=Q[3]
for m in M:
    t=tab(load(m),q)[:,:,:3]; L=len(t); l=np.log(t); a=l.mean(2,keepdims=True); g=(l-a).mean(0,keepdims=True); sm=a+g; sd=np.sqrt(((l-sm)**2).sum()/(4*(L-1)))
    for b in (3,4):
        full=lambda x: np.exp(np.concatenate([x, x[:,:,2:3]-4*np.log(3.9)],2))
        T=full(sm); us=[tuple(map(int,x.split(','))) for x in U[b]]; pu=min(pred(T,[x]*L) for x in us); best=dp(T,B,b)[0]/pu; out=[]
        for tau in (0,.25,.5,1.0):
            cl,tr=[],[]
            for _ in range(12):
                N=full(sm+rng.normal(0,tau,(L,2,1))+rng.normal(0,sd,(L,2,3))) ; c,bits=dp(N,B,b)
                cl.append(c/min(pred(N,[x]*L) for x in us)); tr.append(pred(T,bits)/pu)
            out.append(f"tau {tau}: claimed {np.mean(cl):.2f} true {np.mean(tr):.2f}")
        print(f"{m:11} {b} bits cell sd {sd:.2f}: noiseless {best:.2f} | "+' | '.join(out))
