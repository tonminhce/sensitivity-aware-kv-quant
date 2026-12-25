import json,time
from real import *
import real
names=['mid','mid-unb','lm','lm-unb','tcq8','tcq16','tcq16-unb']
res={}
t0=time.time()
for L in range(0,28,int(sys.argv[1])):
    a=Layer(L); mk,mv=a.maps('diag',0),a.maps('diag',1)
    for b in (2,3):
        for n in names:
            c=CODES[n](b); kl,ko=a.keys(apply(c,a.k,mk)); vo=a.vals(apply(c,a.v,mv))
            res.setdefault(f'{n}:{b}',[]).append((L,kl,ko,vo))
    print(L,round(time.time()-t0),' '.join(f"{n}:{res[n+':2'][-1][1]:.4f}/{res[n+':2'][-1][3]:.4f}" for n in names),flush=True)
    json.dump(res,open('run1.json','w'))
