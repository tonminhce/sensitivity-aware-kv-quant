"""Reads ex6 (development articles) only. Questions a reviewer would ask of the headline table."""
import json, numpy as np
from collections import Counter
M=("qwen3-1.7b","smollm3-3b","qwen3-4b","phi4-mini")
T=2.0687  # t(0.975, 23)
Q={"paper":"none,none","mid":"none,none:mid+clip","rot":"rot,rot:mid+clip","diag":"diag,diag:mid+clip"}
SPL={"2.5":("3,2","2,3"),"3":("3,3","4,2"),"3.5":("4,3","3,4"),"4":("4,4",)}
def ci(d): 
    s=d.std(ddof=1)/np.sqrt(len(d)); return f"{100*d.mean():+8.2f} [{100*(d.mean()-T*s):+8.2f},{100*(d.mean()+T*s):+8.2f}]"
for m in M:
    d=json.load(open(f"benchmarks/exploratory/ex6_{m}.json")); A={k:np.array(v) for k,v in d["arms"].items()}
    F=A["16,16:none,none"]
    print("\n==",m)
    for q in ("rot","diag"):
        t=d["measured"][Q[q]]
        cells=[{int(k):v for k,v in c.items()} for r in t for c in r]
        for b in SPL:
            S=SPL[b]; best=min(S,key=lambda s:A[f"{s}:{Q[q]}"].mean()); u=A[f"{best}:{Q[q]}"]; dp=A[f"dp{b}:{Q[q]}"]
            al=d["allocations"][f"dp{b}:{Q[q]}"]
            bits=[x for p in al for x in p]
            pred_dp=sum(c[x] for c,x in zip(cells,bits))
            ub=[int(x) for x in best.split(",")]*(len(cells)//2)
            pred_u=sum(c[x] for c,x in zip(cells,ub))
            gu=(u-F).mean(); gd=(dp-F).mean()
            print(f"{q:5}{b:>4} best {best} dp-u {ci(dp-u)} u-FP {ci(u-F)} dp-FP {100*gd:+6.2f} removed {100*(1-gd/gu) if gu>0.002 else float('nan'):6.0f}% | addKL u {100*pred_u:7.2f} dp {100*pred_dp:7.2f} pred.removed {100*(1-pred_dp/pred_u):4.0f}% | K {dict(sorted(Counter(p[0] for p in al).items()))} V {dict(sorted(Counter(p[1] for p in al).items()))}")
            for s in S:
                if s!=best: print(f"            dp - {s}: {ci(dp-A[f'{s}:{Q[q]}'])}")
