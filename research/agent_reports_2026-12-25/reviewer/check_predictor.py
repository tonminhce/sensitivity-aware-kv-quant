"""Does the measured spread / additive KL predict the realised gain of the layer-wise allocation? ex6, development articles."""
import json, numpy as np
M=("qwen3-1.7b","smollm3-3b","qwen3-4b","phi4-mini")
Q={"paper":"none,none","mid":"none,none:mid+clip","rot":"rot,rot:mid+clip","diag":"diag,diag:mid+clip"}
SPL={2.5:("3,2","2,3"),3:("3,3","4,2"),3.5:("4,3","3,4"),4:("4,4",)}
rows=[]
def ranks(x): return np.argsort(np.argsort(x)).astype(float)
def sp(a,b): return np.corrcoef(ranks(np.array(a)),ranks(np.array(b)))[0,1]
for m in M:
    d=json.load(open(f"benchmarks/exploratory/ex6_{m}.json")); A={k:np.mean(v) for k,v in d["arms"].items()}; F=A["16,16:none,none"]
    for q,c in Q.items():
        cells=[{int(k):v for k,v in x.items()} for r in d["measured"][c] for x in r]
        k4=np.array([x[4] for x in cells]); spread=.5*np.log2(k4.mean()/np.exp(np.log(np.maximum(k4,1e-9)).mean()))
        for b,S in SPL.items():
            s=min(S,key=lambda s:A[f"{s}:{c}"]); u,g=A[f"{s}:{c}"]-F,A[f"dp{b:g}:{c}"]-F
            bits=[x for p in d["allocations"][f"dp{b:g}:{c}"] for x in p]; ub=[int(x) for x in s.split(",")]*(len(cells)//2)
            pu,pd=sum(x[i] for x,i in zip(cells,ub)),sum(x[i] for x,i in zip(cells,bits))
            rows.append((m,q,b,spread,.5*np.log2(pu/pd),u-g,(.5*np.log2(u/g) if u>.003 and g>.003 else np.nan),pu,u,pd,g))
R=np.array([r[3:] for r in rows],float); q=np.array([r[1] for r in rows]); b=np.array([r[2] for r in rows])
print("all 64 cells: spearman(spread, nats gained)",round(sp(R[:,0],R[:,2]),2)," spearman(additive bits saved, nats gained)",round(sp(R[:,1],R[:,2]),2))
for g in ("paper","mid","rot","diag"):
    k=q==g; ok=k&~np.isnan(R[:,3])
    print(g,"n",k.sum(),"spread->nats",round(sp(R[k,0],R[k,2]),2),"| additive bits saved mean",round(R[k,1].mean(),2),"| realised bits saved, median over",ok.sum(),"cells",round(np.median(R[ok,3]),2),"| spearman(pred bits, realised bits)",round(sp(R[ok,1],R[ok,3]),2))
k=np.isin(q,("rot","diag")); ok=k&~np.isnan(R[:,3])
print("rot+diag: spearman(pred bits, realised bits)",round(sp(R[ok,1],R[ok,3]),2),"n",ok.sum())
# additive KL against realised NLL excess, uniform and dp arms, conditioned only
x=np.r_[R[k,4],R[k,6]]; y=np.r_[R[k,5],R[k,7]]
print("rot+diag: summed single-tensor KL vs realised excess NLL: spearman",round(sp(x,y),2),"median ratio realised/additive",round(np.median(y/x),2))
for r in rows:
    if r[1] in("rot","diag"): print(f"{r[0]:11}{r[1]:5}{r[2]:4} spread {r[3]:.2f} pred bits {r[4]:.2f} realised bits {r[6]:.2f}")
