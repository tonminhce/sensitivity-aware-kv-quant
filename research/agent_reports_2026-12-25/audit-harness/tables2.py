import json, sys, math
import numpy as np
sys.path.insert(0, "/private/tmp/claude-501/s/395372284326/scratchpad")
import explore_v8 as ex
E = "/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/"
Q=("none,none","none,none:mid+clip","rot,rot:mid+clip","diag,diag:mid+clip")
for m in ("qwen3-1.7b", "smollm3-3b", "qwen3-4b", "phi4-mini"):
    r = json.load(open(E + f"ex6_{m}.json")); A={k:np.array(v) for k,v in r["arms"].items()}; F=A["16,16:none,none"]
    for q in Q:
        tab=ex.number_keys(r["measured"][q]); n=len(tab)
        k4=np.array([[row[s][4] for s in (0,1)] for row in tab]); f=k4.ravel()
        spread=.5*math.log2(f.mean()/math.exp(np.log(f).mean()))
        top=np.unravel_index(k4.argmax(),k4.shape)
        print(f"{m} {q}: spread4 {spread:.2f} top K/V share: layer {top[0]} {'KV'[top[1]]} {100*k4.max()/k4.sum():.0f}%  sumK {100*k4[:,0].sum():.2f} sumV {100*k4[:,1].sum():.2f}")
        ratio=lambda a,b: np.exp(np.mean([math.log(row[s][a]/row[s][b]) for row in tab for s in (0,1)]))
        print("    geo-mean KL ratio 2/3 %.1f 3/4 %.1f 4/8 %.0f"%(ratio(2,3),ratio(3,4),ratio(4,8)))
        out=[]
        for a in ("3,2","2,3","dp2.5","3,3","4,2","dp3","4,3","3,4","dp3.5","4,4","dp4","8,2","dp5"):
            al=r["allocations"][f"{a}:{q}"] if a[0]=="d" else [tuple(map(int,a.split(",")))]*n
            p=100*sum(tab[i][s][b] for i,x in enumerate(al) for s,b in enumerate(x)); out.append(f"{a} {p:.1f}/{100*(A[f'{a}:{q}']-F).mean():.1f}")
        print("    predicted KL / measured NLL excess:", "  ".join(out))
    d=Q[3]
    print("   dp5-u4 diag", round(100*(A["dp5:"+d]-A["4,4:"+d]).mean(),2))
    tab=ex.number_keys(r["measured"][d])
    al=r["allocations"]["dp3:"+d]
    g=sorted(((100*(tab[i][s][3]-tab[i][s][b]),i,"KV"[s],b) for i,x in enumerate(al) for s,b in enumerate(x) if b!=3),reverse=True)
    print("   dp3 diag largest predicted savings vs 3,3:",[(round(a,2),*c) for a,*c in g[:5]],"largest costs",[(round(a,2),*c) for a,*c in g[-4:]])
    from collections import Counter
    print("   dp3",Counter(map(tuple,al)),"dp4",Counter(map(tuple,r["allocations"]["dp4:"+d])))
