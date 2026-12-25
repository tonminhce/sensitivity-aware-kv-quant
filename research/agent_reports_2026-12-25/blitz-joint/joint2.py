"""Same proxy with narrow bit choices (2,3,4 + first token 8) and head classes with their own ladder."""
import numpy as np, sys, joint as J
d=np.load(sys.path[0]+'/profile.npz'); c=d['c']; Fa=J.fisher('qwen3-1.7b'); ALL=J.BITS.copy(); A=[]
for name,sel in (('bits 2,3,4',[0,1,2]),('bits 2..6',[0,1,2,3,4])):
    J.BITS=ALL[sel]; res={}
    for f,(pa,pb) in ((0,(d['p0'],d['p1'])),(1,(d['p1'],d['p0']))):
        Kf,Ke=Fa[f].reshape(448,6),Fa[1-f].reshape(448,6); pf,pe=pa.reshape(448,11),pb.reshape(448,11)
        n=slice(0,10)                                   # first token at 8 bits in EVERY arm, reference included
        fit=(Kf[:,None]*pf[:,:,None])[:,n][:,:,sel]; ev=(Ke[:,None]*pe[:,:,None])[:,n][:,:,sel]
        const=(Ke[:,5]*pe[:,10]).sum(); cc=c[n]/c[n].sum(); un=np.ones(448)/448; g=np.outer(un,cc)
        sc=lambda X: J.sv((ev[:,:,1].sum()+const)/((ev*X).sum()+const))
        r={'head':sc(J.alloc(fit.sum(1),un)[:,None]),'age':sc(J.alloc(fit.sum(0),cc)[None])}; r['sum']=r['head']+r['age']
        w=fit[:,:,1].sum(1); pbar=fit[:,:,1].sum(0)/w.sum()
        ind=fit.sum(1)[:,None]*pbar[None,:,None]
        r['rule: head offset + one ladder']=sc(J.alloc(ind.reshape(-1,len(sel)),g.ravel()).reshape(448,10,-1))
        far=fit[:,6:,1].sum(1)/w                        # damage share at age>=32
        for G in (2,4):
            cl=np.searchsorted(np.quantile(far,np.arange(1,G)/G),far); pg=np.stack([fit[cl==i][:,:,1].sum(0)/w[cl==i].sum() for i in range(G)])
            r[f'rule: head offset + {G} ladders']=sc(J.alloc((fit.sum(1)[:,None]*pg[cl][:,:,None]).reshape(-1,len(sel)),g.ravel()).reshape(448,10,-1))
        r['joint']=sc(J.alloc(fit.reshape(-1,len(sel)),g.ravel()).reshape(448,10,-1))
        for k,v in r.items(): res.setdefault(k,[]).append(v)
    for k,v in res.items(): print(f'{name:11s} {k:32s} {np.mean(v):.3f}  folds {np.round(v,3)}')
