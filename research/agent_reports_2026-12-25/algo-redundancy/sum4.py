import json,numpy as np
r=json.load(open('run4.json')); d={(q['L'],q['te'],q['codec'],q['b']):q for q in r}; Ls=sorted({q['L'] for q in r}); print(len(Ls),'layers')
def row(n,ref):
    s=f'{n:12} / {ref:10}'
    for b in (2,3,4):
        for m in ('kl','errk','err'):
            x=np.array([np.log(d[l,t,n,b][m]/d[l,t,ref,b][m]) for l in Ls for t in ('tune0','tune1')]); s+=f' | b{b} {m} {np.exp(x.mean()):.2f} ({(x<0).sum()})'
    print(s)
for n in ('s1_shaped','mean','mean_shaped','post_shaped'): row(n,'s1')
row('mean_shaped','s1_shaped'); row('post_shaped','s1_shaped'); row('mean_shaped','mean')
