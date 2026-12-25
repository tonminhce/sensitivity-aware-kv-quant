# do Key KL and Value KL convert to NLL at the same rate? y = sK*Ksum + sV*Vsum on uniform arms (all 8), article bootstrap
from a1 import *
rng=np.random.default_rng(1)
def part(t,bits): 
    return np.array([sum(t[i,s,B.index(bits[i][s])] for i in range(len(t))) for s in (0,1)])*100
if __name__=='__main__':
  for q in Q[2:]:
    for m in M:
      d=load(m); A={k:np.array(v) for k,v in d['arms'].items()}; F=A['16,16:none,none']; t=tab(d,q); L=len(t)
      P=np.array([part(t,sched(u,L)) for u in UA]); Y=np.array([100*(A[f'{u}:{q}']-F) for u in UA]); w=1/P.sum(1)**.75
      fit=lambda y: np.linalg.lstsq(P*w[:,None],y*w,rcond=None)[0]
      s=fit(Y.mean(1)); bt=np.array([fit(Y[:,I].mean(1)) for I in rng.integers(0,24,(3000,24))])
      one=(Y.mean(1)*w**2*P.sum(1)).sum()/(w**2*P.sum(1)**2).sum()
      pr=P@s; res=Y.mean(1)-pr
      print(f"{S[q]} {m:11} sK {s[0]:.2f} [{np.percentile(bt[:,0],2.5):.2f},{np.percentile(bt[:,0],97.5):.2f}] sV {s[1]:.2f} [{np.percentile(bt[:,1],2.5):.2f},{np.percentile(bt[:,1],97.5):.2f}]  P(sV<sK) {(bt[:,1]<bt[:,0]).mean():.3f}")
      print('     arm: real / fit  ', '  '.join(f'{u} {y:.2f}/{z:.2f}' for u,y,z in zip(UA,Y.mean(1),pr)))
      for b in (2.5,3,3.5,4):
        bits=d['allocations'][f'dp{b}:{q}']; k=part(t,bits); y=100*(A[f'dp{b}:{q}']-F).mean()
        print(f'     dp{b}: mean K bits {np.mean([x[0] for x in bits]):.2f} V {np.mean([x[1] for x in bits]):.2f}  KL K {k[0]:.2f} V {k[1]:.2f}  expected {k@s:.2f} realised {y:.2f}')
