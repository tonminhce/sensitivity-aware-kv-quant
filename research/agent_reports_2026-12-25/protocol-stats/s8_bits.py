"""Bits saved by allocation, before (mid, paper) and after (rot, diag) the map, from development data only.
(a) predicted from the single-tensor KL tables of ex6; (b) realised in the NLL of 24 articles, ratio of mean losses, article bootstrap."""
import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
R="/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/"; LN4=2*np.log(2)
Q={"paper":"none,none","mid":"none,none:mid+clip","rot":"rot,rot:mid+clip","diag":"diag,diag:mid+clip"}
US={4:((4,4),),3.5:((4,3),(3,4)),3:((3,3),(4,2)),2.5:((3,2),(2,3))}; rng=np.random.default_rng(0)
def dp(cells,mean):
    B=round(mean*len(cells)); best={0:0.}
    for c in cells:
        s={}
        for u,x in best.items():
            for b,d in c.items():
                k=u+b
                if k<=B and x+d<s.get(k,np.inf): s[k]=x+d
        best=s
    return best[B]
for m in ("qwen3-1.7b","smollm3-3b","phi4-mini","qwen3-4b"):
    J=json.load(open(f"{R}ex6_{m}.json")); A={k:np.array(v) for k,v in J["arms"].items()}; f=A["16,16:none,none"]; print("\n"+m); I=rng.integers(0,24,(4000,24))
    for q,s in Q.items():
        t=J["measured"][s]; C=[{int(b):max(v,1e-9) for b,v in c.items()} for r in t for c in r]; n=len(t); pred=[]; full=[]; real=[]
        E=[c|{b:c[4]*(min(c[8],c[4])/c[4])**((b-4)/4) for b in (5,6)} for c in C]
        for b,us in US.items():
            u=min(sum(C[2*i][k]+C[2*i+1][v] for i in range(n)) for k,v in us); pred.append(np.log(u/dp(C,b))/LN4); full.append(np.log(u/dp(E,b))/LN4)
            un=min((f"{k},{v}:{s}" for k,v in us),key=lambda a:A[a].mean()); x,y=A[un]-f,A[f"dp{b}:{s}"]-f
            bx,by=x[I].mean(1),y[I].mean(1); g=np.log(np.maximum(bx,1e-5)/np.maximum(by,1e-5))/LN4
            real.append(f"{b}: {np.log(x.mean()/y.mean())/LN4 if min(x.mean(),y.mean())>0 else float('nan'):+.2f} [{np.quantile(g,.025):+.2f},{np.quantile(g,.975):+.2f}]")
        print(f"  {q:5} table 2/3/4/8: {np.mean(pred):.2f} ({' '.join(f'{x:.2f}' for x in pred)})  with 5,6 bits: {np.mean(full):.2f} ({' '.join(f'{x:.2f}' for x in full)}) | NLL "+"  ".join(real))
