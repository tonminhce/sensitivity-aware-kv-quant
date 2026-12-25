import json,sys,glob,numpy as np
r=sum((json.load(open(f)) for f in glob.glob(sys.argv[1])),[])
Ls=sorted({q['L'] for q in r}); names=list(dict.fromkeys(q['codec'] for q in r)); d={(q['L'],q['te'],q['codec'],q['b']):q for q in r}
print(len(Ls),'layers; bits saved per stored value at equal bytes (against the diag curve of the same layer and article): mean over layers [min, max], layers with gain>0')
for m in ('err','errk','errv','kl'):
    print('\n'+m)
    for n in names:
        s=f'{n:10}'
        for b in (2,3,4):
            g=[]
            for l in Ls:
                x=[]
                for t in ('tune0','tune1'):
                    if (l,t,n,b) not in d: continue
                    e=np.log2([d[l,t,'diag',i][m] for i in range(2,8)]); y=np.log2(d[l,t,n,b][m]); R=np.arange(2,8)+.125
                    q=np.interp(-y,-e,R) if y<=e[0] else R[0]-(y-e[0])/2   # below 2 bits: 1 bit per factor 4
                    x.append(q-d[l,t,n,b]['rate'])
                if x: g.append(np.mean(x))
            s+=f' | b={b} {np.mean(g):+.2f} [{min(g):+.2f},{max(g):+.2f}] {sum(v>0 for v in g):2}' if g else ' | '+' '*27
        print(s)
