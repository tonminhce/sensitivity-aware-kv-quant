"""Greedy weighted rounding against the weighted trellis on the same article, layers, map, weight and bytes (Keys, tune1)."""
import json, numpy as np
from real import *
import importlib.util
spec=importlib.util.spec_from_file_location('patched','explore_v8_tcq.py'); X=importlib.util.module_from_spec(spec); spec.loader.exec_module(X)
def greedy(x,b,R,layout):
    """Same order of elements, factor and share 0.1 as tcqw, one path. compact: Lloyd-Max levels and the bytes of tcq; mid: uniform levels, f32 scale chosen among CLIPS."""
    unit=R/R.diagonal()[:,None]; n=2**(b-1); best=err=None
    for c in ((None,) if layout=='compact' else CLIPS):
        s=log8(rms(x)) if c is None else x.abs().amax(-1,keepdim=True)*c/n; fed=torch.zeros_like(x); y=torch.zeros_like(x)
        for j in range(128):
            t=x[:,j]+fed[:,j]
            if c is None: lv=X.levels(0,b+(j>=104),x.device); q=lv[torch.bucketize((t/s[:,0]).contiguous(),(lv[1:]+lv[:-1])/2)]
            else: q=torch.clamp(torch.floor(t/s[:,0]),-n,n-1)+.5
            y[:,j]=q*s[:,0]; fed[:,j+1:]+=(x[:,j]-y[:,j])[:,None]*unit[j+1:,j]
        e=((x-y)@R.T).square().sum(-1,keepdim=True); best,err=(y,e) if best is None else (torch.where(e<err,y,best),torch.minimum(e,err))
    return best
res={}; ref=json.load(open('run3_K.json'))
for L in range(28):
    l=Layer(L,'tune1'); m,inv=X.transform('diag',l.mom['k'],l.mom['q'],1e-2); R=X.error_root(inv,l.mom['q']).float(); m,inv=m.float(),inv.float(); z=l.k@m.mT
    for b in (2,3):
        for lay in ('mid','compact'): res.setdefault(f'{lay}:{b}',[]).append(l.keys(torch.stack([greedy(z[h],b,R[h],lay) for h in range(8)])@inv.mT))
    json.dump(res,open('greedy.json','w'))
for b in '23':
    B=np.array(ref[f'diag:mid:{b}'])[:,1:]; W=np.array(ref[f'diag:tcqw:{b}'])[:,1:]
    for lay in ('mid','compact'):
        A=np.array(res[f'{lay}:{b}'])
        for n,P,Q in (('greedy / mid+clip',A,B),('tcqw / greedy',W,A)):
            l=np.log(P/Q); mu,s=l.mean(0),l.std(0,ddof=1)/28**.5; print(f'{b} bits, greedy on {lay:8}{n:18} KL {np.exp(mu[0]):.3f} [{np.exp(mu[0]-2.05*s[0]):.3f},{np.exp(mu[0]+2.05*s[0]):.3f}] {int((l[:,0]<0).sum())}/28   output {np.exp(mu[1]):.3f} [{np.exp(mu[1]-2.05*s[1]):.3f},{np.exp(mu[1]+2.05*s[1]):.3f}] {int((l[:,1]<0).sum())}/28')
