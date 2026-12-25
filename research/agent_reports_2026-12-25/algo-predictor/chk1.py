import numpy as np
z=np.load('../realdata/moments.npz'); f=np.load('feat_qwen3-1.7b.npz')
dg=lambda n:np.stack([np.diagonal(z[f'L{i:02d}_{n}'],axis1=-2,axis2=-1) for i in range(28)]).astype(float)
q,k,v=dg('q'),dg('k'),dg('v')
sh=lambda a:a+.01*a.mean(-1,keepdims=True)
rk=sh(q)/sh(k)
print('map ratio vs moments (moments use fewer articles): median ratio',np.median(f['rk']/rk), 'corr log',np.corrcoef(np.log(f['rk']).ravel(),np.log(rk).ravel())[0,1])
rv=sh(f['wo'])/sh(v); print('V: ',np.median(f['rv']/rv),np.corrcoef(np.log(f['rv']).ravel(),np.log(rv).ravel())[0,1])
def pair(a): h=(a[...,:64]+a[...,64:])/2; return np.concatenate([h,h],-1)
def rep(n,e,t):
    e=e/e.mean(-1,keepdims=True); t=t/t.mean(-1,keepdims=True)
    lc=[np.corrcoef(np.log(e[i,h]),np.log(t[i,h]))[0,1] for i in range(28) for h in range(8)]
    print(n,'median log-corr per head',np.round(np.median(lc),3),'max-share est/true: L0',np.round(e[0].max(-1)[:3]/128,3),np.round(t[0].max(-1)[:3]/128,3),'spearman layer max share',np.round(sp((e.max(-1)).mean(-1),(t.max(-1)).mean(-1)),3))
def sp(a,b): r=lambda x:np.argsort(np.argsort(x)); return np.corrcoef(r(a),r(b))[0,1]
kh,qh=f['khat'],f['qhat']; 
rep('k weights',kh,k); rep('q weights',qh,q)
ls=np.sqrt(sh(kh/kh.mean(-1,keepdims=True))*sh(qh/qh.mean(-1,keepdims=True))/f['rk']); rep('k LS',ls,k); rep('q LS',ls*f['rk'],q)
# C-S factor
def cs(a,b): return (np.sqrt(a*b).sum(-1))**2/(a.sum(-1)*b.sum(-1))
print('rho true',np.round(cs(k,q).mean(-1),3)); print('rho LS  ',np.round(cs(ls,ls*f['rk']).mean(-1),3))
# V recover: v+eps = wo_sh/rv ; 
vs=sh(f['wo'])/f['rv']; vr=np.maximum(vs-.01/1.01*vs.mean(-1,keepdims=True),1e-9); rep('v from map',vr,v); print('v scale', np.median(vr/v))
print('massive k share by layer true',np.round((k.max(-1)/k.sum(-1)).mean(-1),2))
print('q share at argmax k', np.round(np.take_along_axis(q/q.sum(-1,keepdims=True),k.argmax(-1)[...,None],-1)[...,0].mean(-1)*128,2))
