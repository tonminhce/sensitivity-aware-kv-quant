import numpy as np
from tables import load, delta
z=np.load('real.npz'); names=[str(x) for x in z['names']]; out,lin,mse,kap,tr,ref=(z[k] for k in ('out','lin','mse','kap','tr','ref'))
d,T,A=load('qwen3-1.7b')
qs=['paper','mid','rot','diag']; I=[names.index(q) for q in qs]
KL=np.stack([T[q] for q in qs],2)             # [L,side,q,bit]
O=out[:,:,I,:]; Ln=lin[:,:,I,:]
r2=lambda a,b: np.corrcoef(a,b)[0,1]
def rk(a,b): f=lambda x:np.argsort(np.argsort(x)); return np.corrcoef(f(a),f(b))[0,1]
lg=np.log2
print('--- mean rate slope (ratio between bit widths, median tensor): MSE, layer-output error, KL')
for i,q in enumerate(qs):
    for nm,X in (('mse',mse[:,:,I,:]),('out',O),('KL',KL)):
        x=X[:,:,i,:]; print(f"{q:6}{nm:4}", 'K',np.round([np.median(x[:,0,0]/x[:,0,1]),np.median(x[:,0,1]/x[:,0,2]),np.median(x[:,0,2]/x[:,0,3])**.25],2),'V',np.round([np.median(x[:,1,0]/x[:,1,1]),np.median(x[:,1,1]/x[:,1,2]),np.median(x[:,1,2]/x[:,1,3])**.25],2), 'median value b=4', f"{np.median(x[:,0,2]):.3g} {np.median(x[:,1,2]):.3g}")
print('--- crest kappa^2 median/max K, V'); 
for i,q in enumerate(names): print(q, np.round([np.median(kap[:,0,i]),kap[:,0,i].max(),np.median(kap[:,1,i]),kap[:,1,i].max()],1))
print('--- linearised/actual output error (geometric mean, sd of log2) per quantizer, side, bit')
for i,q in enumerate(names):
    for s in (0,1): x=lg(lin[:,s,i,:]/out[:,s,i,:]); print(f"{q:9}{'KV'[s]}",np.round(2**x.mean(0),2),np.round(x.std(0),2))
print('--- T1: Fisher weight phi = KL/out must not depend on the map. residual of log2 phi against the diag quantizer')
phi=lg(KL/O)
for b in (3,2,1,0):
    for i,q in enumerate(qs[:3]):
        for s in (0,1):
            a=lg(KL[:,s,i,b]/KL[:,s,3,b]); p=lg(O[:,s,i,b]/O[:,s,3,b]); print(f"bit{(2,3,4,8)[b]} {q:6}{'KV'[s]} log2 KL ratio to diag: mean {a.mean():.2f} pred {p.mean():.2f} | sd {a.std():.2f} | corr {r2(a,p):.2f} spearman {rk(a,p):.2f} | rms error {np.sqrt(((a-p)**2).mean()):.2f} bias {(a-p).mean():.2f}")
print('--- T2: K/V ratio inside a layer, no free parameter')
for b in (3,2,1,0):
    for i,q in enumerate(qs):
        a=lg(KL[:,0,i,b]/KL[:,1,i,b]); p=lg(O[:,0,i,b]/O[:,1,i,b]); print(f"bit{(2,3,4,8)[b]} {q:6} mean KL ratio {a.mean():.2f} pred {p.mean():.2f} sd {a.std():.2f} corr {r2(a,p):.2f} rms err {np.sqrt(((a-p)**2).mean()):.2f}")
print('--- T3: variance split of log2 KL over 56 tensors')
for b in (3,2):
    for i,q in enumerate(qs):
        k=lg(KL[:,:,i,b]).ravel(); o=lg(O[:,:,i,b]).ravel(); f=k-o; print(f"bit{(2,3,4,8)[b]} {q:6} var KL {k.var():.2f} = var out {o.var():.2f} + var phi {f.var():.2f} + 2cov {2*np.cov(o,f,bias=True)[0,1]:.2f}; Delta KL {delta(2**k):.2f}  Delta out {delta(2**o):.2f} Delta phi {delta(2**f):.2f}")
