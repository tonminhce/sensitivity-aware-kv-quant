"""Token-axis results (ex11) as bits saved per article against uniform at the same mean, whole text and last 64-token block; ex9 next to it."""
import json,numpy as np
D='/private/tmp/claude-501/s/395372284326/scratchpad/'
t=2.201 # t, 11 df
def bits(u,a):
    g=np.log(u/a)/(2*np.log(2)); return f"{g.mean():+.2f} [{g.mean()-t*g.std(ddof=1)/len(g)**.5:+.2f},{g.mean()+t*g.std(ddof=1)/len(g)**.5:+.2f}]"
for m in ('qwen3-1.7b','phi4-mini','smollm3-3b'):
    d=json.load(open(D+f'ex11/tokens_{m}.json')); r=d['rows']
    K={a:np.array([x[a][0] for x in r]) for a in d['arms']}; L={a:np.array([x[a][2][-1] for x in r]) for a in d['arms']}
    E={a:np.array([x[a][2] for x in r]).mean(0) for a in d['arms']}
    print('\n==',m,'mean KL x1000 (whole | last block);  bits saved against the +u uniform and against the better of both uniforms')
    for a in d['arms']:
        b=a[2:].split('-')[0] if a[0]=='t' else None
        ref={'2':'2,2','2.5':'3,2','3':'3,3','4':'4,4'}.get(b)
        s=''
        if ref:
            u=ref+'+u' if K[ref+'+u'].mean()<K[ref].mean() else ref
            ul=ref+'+u' if L[ref+'+u'].mean()<L[ref].mean() else ref
            s=f"vs {u:6} whole {bits(K[u],K[a])}  last {bits(L[ul],L[a])}"
        elif a.endswith('+u'): s=f"length correction: whole {bits(K[a[:-2]],K[a])}"
        print(f"  {a:14} {1e3*K[a].mean():8.1f} | {1e3*L[a].mean():8.1f}  {s}")
    print('  per 64-token block, ladder/uniform+u at 3 bits:',np.round(E['tk3-pos+u']/E['3,3+u'],2),' 4 bits:',np.round(E['tk4-pos+u']/E['4,4+u'],2))
