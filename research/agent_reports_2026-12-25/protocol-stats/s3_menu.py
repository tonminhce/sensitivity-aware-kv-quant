"""How much the bit menu {2,3,4,8} limits the allocation, from the measured KL tables (development, tune[:3])."""
import json, sys, numpy as np
sys.path.insert(0,"/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/research")
R="/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/"
def allocate(cells,mean):  # same dynamic program as explore_kv_transforms.allocate, cost only
    B=round(mean*len(cells)); best={0:0.}
    for c in cells:
        s={}
        for u,x in best.items():
            for b,d in c.items():
                k=u+b
                if k<=B and (k not in s or x+d<s[k]): s[k]=x+d
        best=s
    return best[max(best)]
for m in ("qwen3-1.7b","smollm3-3b","phi4-mini","qwen3-4b"):
    for case in ("none,none","none,none:mid+clip","rot,rot:mid+clip","diag,diag:mid+clip"):
        t=json.load(open(f"{R}ex6_{m}.json"))["measured"][case]
        C=[{int(b):max(v,1e-9) for b,v in side.items()} for row in t for side in row]
        full=[]
        for c in C:
            e=dict(c); 
            for b in (5,6): e[b]=c[4]*(c[8]/c[4])**((b-4)/4) if c[8]<c[4] else c[4]
            full.append(e)
        out=[]
        for X in (4,3.5,3,2.5):
            n=len(C)//2
            us={4:[(4,4)],3.5:[(4,3),(3,4)],3:[(3,3),(4,2)],2.5:[(3,2),(2,3)]}[X]
            u=min(sum(C[2*i][k]+C[2*i+1][v] for i in range(n)) for k,v in us)
            out.append(f"{X}: u {u:.4f} dp/u {allocate(C,X)/u:.2f} dp+5,6bit/u {allocate(full,X)/u:.2f}")
        print(f"{m:11}{case:20}"," | ".join(out))
