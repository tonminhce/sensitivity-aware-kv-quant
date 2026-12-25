import json,math,statistics as st,os
B='/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/'
T={11:2.201}
def rows(p):
    d=json.load(open(p)); return d['rows']
def ci(v):
    n=len(v); m=st.mean(v); t={12:2.201,11:2.228,10:2.262,6:2.571}.get(n,2.2); h=t*st.stdev(v)/math.sqrt(n); return f'{m:+.2f} [{m-h:+.2f},{m+h:+.2f}]'
def last(x): return x[0] if isinstance(x,list) else x
def bits(R,a,b):
    # bits per value saved by b against a, per article then mean
    v=[]
    for r in R:
        if a not in r or b not in r: return 'n/a'
        v.append(math.log(last(r[a])/last(r[b]))/(2*math.log(2)))
    return ci(v)
for m in ['qwen3-1.7b','phi4-mini','smollm3-3b','qwen3-4b']:
    p=B+f'ex9_allocation_{m}.json'
    if not os.path.exists(p):
        c=[f'ex9/{m}/'+x for x in os.listdir(f'ex9/{m}')] if os.path.isdir(f'ex9/{m}') else []
        c=[x for x in c if x.endswith('.json')]; p=c[0] if c else None
    print('=====',m,p)
    if p:
        R=rows(p); print('articles',len(R),'sample',R[0].get('paper_3,3'),R[0].get('diag_3,3'))
        for q in ['paper','mid','rot','diag']:
            print(q)
            for lab,a,b in [('K4V2 vs K3V3','3,3','4,2'),('K5V3 vs K4V4','4,4','5,3'),('K4V3 vs... K3V2 at 2.5 vs K2V2+0.5','2,2','3,2'),('first token exact, 3','3,3','3,3_skip1'),('first token exact, 4','4,4','4,4_skip1'),('first 4 exact, 3','3,3','3,3_skip4'),('layer 0 exact, 3','3,3','3,3_layer0'),('layer 0 exact, 4','4,4','4,4_layer0'),('layers kl3 vs 3,3','3,3','kl3'),('layers kl4 vs 4,4','4,4','kl4'),('layers+KV kl2.5 vs 3,2','3,2','kl2.5'),('layers+KV kl3 vs 4,2','4,2','kl3'),('layers+KV kl4 vs 5,3','5,3','kl4'),('layers dp3 vs best3','best3','dp3'),('shuffled3 vs best3','best3','shuffled3_0'),('shuffled3 vs dp3','shuffled3_0','dp3'),('head3 vs headbest3','headbest3','head3')]:
                x=bits(R,f'{q}_{a}',f'{q}_{b}')
                if x!='n/a': print(f'   {lab:36s} {x}')
    p=B+f'ex13_stack_p0_{m}.json'
    if os.path.exists(p):
        R=rows(p)
        for q in ['diag','tdiag_shape','wdiag_shape']:
            for b in (2,3,4): print(f'   ex13 {q} first token exact, {b} bits  {bits(R,f"{q}_{b},{b}",f"{q}_{b},{b}_skip1")}')
R=rows('ex17/long/qwen3-1.7b/arms_4096.json')
print('ex17 texts',len(R))
for i,r in enumerate(R):
    L={k:v[2] for k,v in r.items()}; n=max(len(x) for x in L.values()); m=n//8
    print('text',i,'blocks',n,'last 512 positions = last',m,'blocks; KL x1000 of last / first half')
    for k,x in L.items():
        if x: print(f'   {k:28s} {1000*st.mean(x[-m:]):8.2f} {1000*st.mean(x[:n//2]):8.2f}')
