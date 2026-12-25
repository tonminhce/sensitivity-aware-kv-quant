import json,numpy as np
for m in ('qwen3-1.7b','smollm3-3b','qwen3-4b','phi4-mini'):
    r=json.load(open(f'ex6_{m}.json')); print('\n',m,list(r['measured']))
    A={k:np.mean(v) for k,v in r['arms'].items()}; F=A['16,16:none,none']
    for q in ('rot,rot:mid+clip','diag,diag:mid+clip'):
        t=r['measured'].get(q)
        if t: 
            for s in (0,1): print(q,'KV'[s],{b:round(sum(x[s][b] for x in t)*100,2) for b in ('2','3','4','8')})
        print(q,{k.split(':')[0]:round(100*(v-F),2) for k,v in A.items() if k.endswith(':'+q)})
r=json.load(open('ex6_qwen3-1.7b.json'))['measured']['diag,diag:mid+clip']
for i,x in enumerate(r): print(i,[f"{100*x[s][b]:.3f}" for s in (0,1) for b in ('2','3','4','8')])
print(open('ex7_qwen3-1.7b.json').read()[:300])
