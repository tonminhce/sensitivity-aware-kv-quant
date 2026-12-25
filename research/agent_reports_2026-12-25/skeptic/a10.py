# assay sensitivity at 4 bits: what does one extra bit per value buy? and power of the planned equivalence test
from a1 import *
q=Q[3]; ci=lambda x: f"{100*x.mean():+.2f} [{100*(x.mean()-2.069*x.std(ddof=1)/24**.5):+.2f},{100*(x.mean()+2.069*x.std(ddof=1)/24**.5):+.2f}]"
for m in M:
    A={k.replace(':'+q,''):np.array(v) for k,v in load(m)['arms'].items() if q in k}; E=load(m,'ex5')['arms']
    g=lambda s: np.mean([v for k,v in E.items() if k.startswith(s)],0)
    r=np.sqrt(np.var([v for k,v in E.items() if k.startswith('4,4:')],axis=0,ddof=1).mean()); c=(A['dp4']-A['4,4']).std(ddof=1)
    print(f"{m:11} dp5-(4,4) {ci(A['dp5']-A['4,4'])} | half the layers K8V4 - (4,4), 4 constants {ci(g('8,4*')-g('4,4:'))} | (4,4)-(3,3) {ci(A['4,4']-A['3,3'])} | SD of dp4-(4,4) {100*c:.2f}, of two reruns of one arm {100*r*2**.5:.2f}")
rng=np.random.default_rng(0)
print('power of equivalence, margin 1.0, n=60, 5% per side; SD from diag dp-uniform on 24 articles; true difference 0 / -0.2 / -0.4')
for b,u in ((3.5,'4,3'),(4,'4,4')):
  for m in M:
    A={k:np.array(v) for k,v in load(m)['arms'].items()}; sd=100*(A[f'dp{b}:{q}']-A[f'{u}:{q}']).std(ddof=1); E=load(m,'ex5')['arms']
    share=min(1,2*np.var([v for k,v in E.items() if k.startswith('4,4:')],axis=0,ddof=1).mean()/(A[f'dp4:{q}']-A[f'4,4:{q}']).var(ddof=1)); out=[]
    for s in (sd,sd*np.sqrt(1-.75*share)):
      out.append('/'.join(f"{np.mean([(abs(y.mean())+1.671*y.std(ddof=1)/60**.5)<1 for y in rng.normal(t,s,(4000,60))]):.2f}" for t in (0,-.2,-.4)))
    print(f'  {b} {m:11} SD {sd:.2f}: one constant {out[0]} | four constants (rounding share {share:.2f} as at 4 bits) {out[1]}')
