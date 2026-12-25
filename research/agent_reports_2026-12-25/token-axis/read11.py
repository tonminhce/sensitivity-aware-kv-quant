import json,numpy as np
B="/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/"
for m in ("qwen3-1.7b","phi4-mini"):
    d=json.load(open(B+f"ex11_tokens_{m}.json")); print(m,{k:(v if not isinstance(v,(list,dict)) else type(v).__name__+str(len(v))) for k,v in d.items()})
    R=d["rows"]; arms=list(R[0])
    kl={a:np.array([r[a][0] for r in R]) for a in arms}; bl={a:np.array([r[a][2] for r in R]) for a in arms}
    ref=lambda a: ("4,4+u" if a.startswith("tk4") or a.startswith("4,4") else "2,2+u" if a.startswith(("tk2-","2,2")) else "3,3+u")
    for a in arms:
        u=ref(a); r=kl[a].mean()/kl[u].mean(); g=np.log(kl[u]/kl[a])/(2*np.log(2))
        print(f"{a:14} KL*1e3 {1e3*kl[a].mean():8.2f} vs {u} {r:5.2f} geo-bits {g.mean():5.2f} +-{2.2*g.std(ddof=1)/len(g)**.5:4.2f} | ratio by block "+" ".join(f"{x:4.2f}" for x in bl[a].mean(0)/bl[u].mean(0)))
    print("uniform 3 KL by block", (1e3*bl["3,3+u"].mean(0)).round(1))
