"""How much does the missing 5, 6 and 7-bit code handicap the allocator? Adds them by log-linear interpolation between the measured 4 and 8 bits. ex6 tables."""
import json, numpy as np
M=("qwen3-1.7b","smollm3-3b","qwen3-4b","phi4-mini"); Q={"rot":"rot,rot:mid+clip","diag":"diag,diag:mid+clip"}
def dp(cells,budget):
    B=round(budget*len(cells)); best={0:0.0}
    for c in cells:
        n={}
        for u,v in best.items():
            for b,d in c.items():
                if u+b<=B and v+d<n.get(u+b,1e18): n[u+b]=v+d
        best=n
    return min(best.values())
for m in M:
    d=json.load(open(f"benchmarks/exploratory/ex6_{m}.json"))
    for q,c in Q.items():
        cells=[{int(k):max(v,1e-9) for k,v in x.items()} for r in d["measured"][c] for x in r]
        full=[{**x,**{b:float(np.exp(np.interp(b,(4,8),(np.log(x[4]),np.log(x[8]))))) for b in (5,6,7)}} for x in cells]
        out=[]
        for b,ss in ((2.5,((3,2),(2,3))),(3,((3,3),(4,2))),(3.5,((4,3),(3,4))),(4,((4,4),(5,3)))):
            u=min(sum(x[s[i%2]] for i,x in enumerate(full)) for s in ss)
            a,f=dp(cells,b),dp(full,b)
            out.append(f"{b}: {100*(1-a/u):3.0f}% -> {100*(1-f/u):3.0f}%")
        # split only: K and V each layer-uniform is u; also ideal bound
        k4=np.array([x[4] for x in cells]); out.append(f"ideal at 4 bits {100*(1-np.exp(np.log(k4).mean())/k4.mean()):.0f}%")
        print(f"{m:11}{q:5} predicted KL cut by allocation, ladder 2/3/4/8 -> 2..8 | "+" | ".join(out))
