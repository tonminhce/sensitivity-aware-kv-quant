# Key-heavy minus Value-heavy at the SAME mean bits, for every arm pair stored in ex2..ex6
import json,os,re,statistics as st
B='/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/'
def leaves(v,p=''):
    if isinstance(v,list) and len(v)>4 and all(isinstance(x,(int,float)) for x in v): yield p,v
    elif isinstance(v,dict):
        for k,x in v.items(): yield from leaves(x,p+'/'+str(k))
    elif isinstance(v,list) and v and isinstance(v[0],(list,tuple)):
        for i in range(len(v[0])): yield p+f'[{i}]',[r[i] for r in v if len(r)>i and isinstance(r[i],(int,float))]
for m in ['qwen3-1.7b','phi4-mini','smollm3-3b','qwen3-4b']:
    d=json.load(open(B+f'ex6_{m}.json'))['arms']
    if m=='qwen3-1.7b': print('arms',list(d)); print('value',str(d[list(d)[0]])[:200])
    for k in d:
        for a,b in (('4,3','3,4'),('3,2','2,3'),('4,2','2,4')):
            j=re.sub(rf'(?<!\d){a}(?!\d)',b,k)
            if j!=k and j in d:
                X,Y=dict(leaves(d[k],'x')),dict(leaves(d[j],'x'))
                for p in X:
                    if p in Y and len(X[p])==len(Y[p])>4:
                        v=[100*(s-t) for s,t in zip(X[p],Y[p])]; n=len(v); mm=st.mean(v); h=2.07*st.stdev(v)/n**.5
                        print(f'{m:11s} {k} minus {j} {p} n={n} {mm:+.2f} [{mm-h:+.2f},{mm+h:+.2f}]')
