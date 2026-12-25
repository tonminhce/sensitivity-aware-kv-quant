"""Same proxy at the block size of the harness ladder: ages 0-63, 64-127, 128-255, 256-511; first token 8 bits.
ref A: uniform 3 bits everywhere (first token too), so 'age' is comparable to the measured 0.40."""
import numpy as np, sys, joint as J
d=np.load(sys.path[0]+'/profile.npz'); Fa=J.fisher('qwen3-1.7b'); sel=[0,1,2,3,4]; J.BITS=J.BITS[sel]
m=lambda P: np.stack([P[...,:7].sum(-1),P[...,7],P[...,8],P[...,9]],-1); c=m(d['c']); cc=c/c.sum(); un=np.ones(448)/448; g=np.outer(un,cc); res={}
for f,(pa,pb) in ((0,(d['p0'],d['p1'])),(1,(d['p1'],d['p0']))):
    Kf,Ke=Fa[f].reshape(448,6),Fa[1-f].reshape(448,6); pf,pe=m(pa).reshape(448,4),m(pb).reshape(448,4); ft=pb.reshape(448,11)[:,10]
    fit=Kf[:,None,sel]*pf[:,:,None]; ev=Ke[:,None,sel]*pe[:,:,None]; const=(Ke[:,5]*ft).sum(); ref=Ke[:,1].sum()
    sc=lambda X: J.sv(ref/((ev*X).sum()+const)); w=fit[:,:,1].sum(1); far=pf[:,1:].sum(1)/pf.sum(1)
    lad=lambda G:(lambda cl:np.stack([fit[cl==i][:,:,1].sum(0)/w[cl==i].sum() for i in range(G)])[cl])(np.searchsorted(np.quantile(far,np.arange(1,G)/G),far) if G>1 else np.zeros(448,int))
    r={'first token only':J.sv(ref/(ev[:,:,1].sum()+const)),'first + head':sc(J.alloc(fit.sum(1),un)[:,None]),'first + age':sc(J.alloc(fit.sum(0),cc)[None])}
    for G in (1,2,4): r[f'first + head offset + {G} ladder(s)']=sc(J.alloc((fit.sum(1)[:,None]*lad(G)[:,:,None]).reshape(-1,5),g.ravel()).reshape(448,4,-1))
    r['first + joint']=sc(J.alloc(fit.reshape(-1,5),g.ravel()).reshape(448,4,-1))
    for k,v in r.items(): res.setdefault(k,[]).append(v)
    if f==0: print('ladder',(J.alloc(fit.sum(0),cc)*J.BITS).sum(1).round(2),'cost',cc.round(3))
for k,v in res.items(): print(f'{k:36s} {np.mean(v):.3f}  folds {np.round(v,3)}')
