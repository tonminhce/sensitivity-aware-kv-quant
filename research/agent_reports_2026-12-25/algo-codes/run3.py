"""The patched harness functions on real tensors. run3.py lam: choice of LAMBDA on tune0; run3.py K|V: tune1, all layers."""
import importlib.util, json, sys, time
from real import *
spec=importlib.util.spec_from_file_location('patched','explore_v8_tcq.py'); X=importlib.util.module_from_spec(spec); spec.loader.exec_module(X)
X.transform.__globals__['hadamard'].__defaults__  # seed 0 as on the GPU
def pair(l,side,kind,lam=None):
    c,w=(l.mom['k'],l.mom['q']) if side==0 else (l.mom['v'],l.w)
    m,inv=X.transform(kind,c,w,1e-2); return tuple(t.float() for t in (m,inv,X.error_root(inv,w,lam)))
def go(l,side,p,code,b):
    X.S.code,X.S.clip=code,code=='mid'; y=X.coded((l.k,l.v)[side][None],b,p,side)[0]
    return l.keys(y) if side==0 else (float('nan'),l.vals(y))
t0=time.time(); res={}; mode=sys.argv[1]
if mode=='lam':
    for L in (0,9,18,27):
        l=Layer(L)
        for side in (0,1):
            base=go(l,side,pair(l,side,'diag'),'tcq',2); print(L,'KV'[side],'tcq %.4f %.5f |'%base,' '.join('%g: %.3f %.3f'%((lam,)+tuple(a/b for a,b in zip(go(l,side,pair(l,side,'diag',lam),'tcqw',2),base))) for lam in (.03,.1,.3,1.)),f'{time.time()-t0:.0f}s',flush=True)
else:
    side='KV'.index(mode)
    arms=[('diag','mid'),('diag','lloyd'),('diag','tcq'),('diag','tcqw'),('full','mid'),('full','tcq'),('full','tcqw')]
    if side: arms.pop()
    for L in range(28):
        l=Layer(L,'tune1')
        for kind in ('diag','full'):
            p=pair(l,side,kind)
            for b in (2,3):
                for k,c in arms:
                    if k==kind: res.setdefault(f'{k}:{c}:{b}',[]).append((L,)+go(l,side,p,c,b))
        json.dump(res,open(f'run3_{mode}.json','w')); print(L,round(time.time()-t0),flush=True)
