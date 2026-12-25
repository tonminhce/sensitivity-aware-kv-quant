import numpy as np
from tables import load, MODELS, Q, delta
lg=np.log2
z=np.load('real.npz'); names=[str(x) for x in z['names']]; out,lin,ref=z['out'],z['lin'],z['ref']
T=load('qwen3-1.7b')[1]; qs=['paper','mid','rot','diag']; I=[names.index(q) for q in qs]
KL=np.stack([T[q] for q in qs],2); O=out[:,:,I,:]
print('linearised full/diag', np.round([2**lg(lin[:,s,names.index('full'),2]/lin[:,s,names.index('diag'),2]).mean() for s in (0,1)],2))
r=lg(KL/O)-lg(KL[:,:,3:4,3:4]/O[:,:,3:4,3:4]); 
print('phi drift log2[phi(b,q)/phi(8,diag)] by size of KL')
for lo,hi in ((0,1e-5),(1e-5,1e-4),(1e-4,1e-3),(1e-3,1e-2),(1e-2,1e-1),(1e-1,1),(1,20)):
    for s in (0,1):
        k=(KL[:,s]>=lo)&(KL[:,s]<hi)
        if k.sum()>3: x=r[:,s][k]; e=(O[:,s]/ref[:,None,None])[k]; print(f"KL in [{lo:g},{hi:g}) {'KV'[s]} n={k.sum():3d} median {np.median(x):+.2f} mean {x.mean():+.2f} sd {x.std():.2f}  median relative layer error {np.median(e):.3g}")
print('variance of log2 KL: between K and V / between layers within a side; and K/V AM ratio')
for m in MODELS:
    TT=load(m)[1]
    for q in Q:
        x=lg(TT[q][:,:,2]); g=(x[:,0].mean()-x[:,1].mean()); print(f"{m:11}{q:6} total {x.var():6.2f}  K-V {g*g/4:5.2f}  within K {x[:,0].var():5.2f} within V {x[:,1].var():5.2f} | optimal bit offset K-V = half log2 GM ratio {g/2:.2f}")
