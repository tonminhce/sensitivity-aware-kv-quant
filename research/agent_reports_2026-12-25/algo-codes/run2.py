import json,time
from real import *
names=['mid','mid8','lm','lm-unb','tcq8','tcq16','tcq16-unb','tcq64','fb.3','fb1']
res={}; t0=time.time()
for seed,art in ((0,'tune0'),(1,'tune1')):
    for L in range(28):
        a=Layer(L,art); mk,mv=diag(a,0,seed),diag(a,1,seed)
        for b in (2,3):
            for n in names:
                kl,ko=a.keys(apply(CODES[n],a.k,mk,b,a.mom['q'])); vo=a.vals(apply(CODES[n],a.v,mv,b,a.w))
                res.setdefault(f'{n}:{b}',[]).append((L,seed,kl,ko,vo))
        print(art,L,round(time.time()-t0),flush=True)
        json.dump(res,open('run2.json','w'))
