"""Development per-article differences for every stage 7 contrast; noise from ex5; ceiling; allocations."""
import json, numpy as np, os
os.environ["OMP_NUM_THREADS"]="2"
R="/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/"
M=("qwen3-1.7b","smollm3-3b","phi4-mini","qwen3-4b"); half={"qwen3-1.7b":14,"smollm3-3b":18,"phi4-mini":16,"qwen3-4b":18}
q={"paper":"none,none","mid":"none,none:mid+clip","rot":"rot,rot:mid+clip","diag":"diag,diag:mid+clip"}
def D(f,m): return json.load(open(f"{R}{f}_{m}.json"))
T24=2.0687
def ci(x): h=T24*x.std(ddof=1)/len(x)**.5; return f"{100*x.mean():+8.2f} [{100*(x.mean()-h):+8.2f},{100*(x.mean()+h):+8.2f}] sd {100*x.std(ddof=1):7.2f} skew {((x-x.mean())**3).mean()/x.std()**3:+.2f}"
for m in M:
    d=D("ex6",m); A={k:np.array(v) for k,v in d["arms"].items()}; al=d["allocations"]
    g=lambda a,n:A[f"{a}:{q[n]}"]
    best=lambda n,c:min(c,key=lambda s:g(s,n).mean())
    f=A["16,16:none,none"]
    print("\n##",m)
    for n in q:
        b3,b35=best(n,("3,3","4,2")),best(n,("4,3","3,4"))
        for b,u in (("4","4,4"),("3.5",b35),("3",b3),("2.5","3,2")):
            x=g("dp"+b,n)-g(u,n); loss=(g(u,n)-f).mean()
            print(f" {n:5} dp{b:3}-({u}) {ci(x)} | u-f16 {100*loss:8.2f} share recovered {-x.mean()/loss if abs(loss)>.003 else float('nan'):5.2f}")
    sc=f"8,4*scale*{half[m]}+4,4"
    print(" C4 diag_u4-paper_key", ci(g("4,4","diag")-g(sc,"paper")))
    print(" C5 diag_u4-paper_k8v4", ci(g("4,4","diag")-A["8,4:none,none"]))
    print(" diag u4-f16", ci(g("4,4","diag")-f), "| 4,3-f16", ci(g("4,3","diag")-f))
    print(" diag 4,3-4,4", ci(g("4,3","diag")-g("4,4","diag")), "| u3-4,4", ci(g(best("diag",("3,3","4,2")),"diag")-g("4,4","diag")))
    r=(g(best("diag",("3,3","4,2")),"diag")-g("dp3","diag"))
    for n in ("paper","mid"):
        print(f" C2_removed vs {n}", ci(r-0.1*(g(best(n,("3,3","4,2")),n)-g("dp3",n))))
    for b in ("4","3.5","3","2.5"):
        a=np.array(al[f"dp{b}:{q['diag']}"]); print(f"  diag dp{b} mean {a.mean():.4f} counts K",dict(zip(*[z.tolist() for z in np.unique(a[:,0],return_counts=True)])),"V",dict(zip(*[z.tolist() for z in np.unique(a[:,1],return_counts=True)])))
    for k,v in al.items():
        t=float(k.split(":")[0][2:]); 
        if abs(np.mean(v)-t)>1e-9: print("   budget not met",k,np.mean(v))
print("\n### ex5: article x constant")
for m in M:
    d=D("ex5",m)["arms"]
    for a in ("4,4",f"8,4*scale*{half[m]}+4,4",f"8,8*scale*{half[m]//2}+4,4"):
        X=np.array([d[f"{a}:diag,diag:mid+clip:x{c}"] for c in ("1.0","1.1","0.9","1.3")])  # 4 x 24
        res=X-X.mean(0)-X.mean(1,keepdims=True)+X.mean()
        ms=(res**2).sum()/(3*23); F=24*((X.mean(1)-X.mean())**2).sum()/3/ms
        print(f"{m:11} {a:22} rounding sd per article {100*ms**.5:.3f}  F(3,69) constant main effect {F:.2f}")
    k,j=(np.array([d[f"{a}:diag,diag:mid+clip:x{c}"] for c in ("1.0","1.1","0.9","1.3")]) for a in (f"8,4*scale*{half[m]}+4,4",f"8,8*scale*{half[m]//2}+4,4"))
    print("   C3_after 4 const",ci((k-j).mean(0)),"| 1 const",ci((k-j)[0]))
    u=np.array([d[f"4,4:diag,diag:mid+clip:x{c}"] for c in ("1.0","1.1","0.9","1.3")]); print("   u4-f16 4 const",ci(u.mean(0)-np.array(d["16,16:none,none"])))
