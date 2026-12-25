import json, numpy as np
M=("qwen3-1.7b","smollm3-3b","qwen3-4b","phi4-mini")
P="none,none"; D="diag,diag:mid+clip"; R="rot,rot:mid+clip"
print("1. top tensors by share of summed KL at 4 bits (layer, side)")
for m in M:
    d=json.load(open(f"benchmarks/exploratory/ex6_{m}.json"))
    for q in (P,R,D):
        t=d["measured"][q]; c=[(r[s]["4"],i,"KV"[s]) for i,r in enumerate(t) for s in (0,1)]
        tot=sum(x[0] for x in c); c.sort(reverse=True)
        neg=sum(x[0]<=0 for x in c)
        # monotonic in bits?
        bad=sum(not(r[s]["2"]>=r[s]["3"]>=r[s]["4"]>=r[s]["8"]) for r in t for s in (0,1))
        sl=[np.log2(r[s]["3"]/r[s]["4"])/2 for r in t for s in (0,1) if r[s]["4"]>0]
        sl2=[np.log2(r[s]["2"]/r[s]["3"])/2 for r in t for s in (0,1) if r[s]["3"]>0]
        sl8=[np.log2(r[s]["4"]/r[s]["8"])/8 for r in t for s in (0,1) if r[s]["8"]>0]
        print(f"{m:11} {q:20} top3 "+", ".join(f"L{i}{s} {100*v/tot:.0f}%" for v,i,s in c[:3])+f" | nonmono {bad}/{len(c)} | slope vs 4^-b: 2->3 {np.median(sl2):.2f} 3->4 {np.median(sl):.2f} 4->8 {np.median(sl8):.2f}")
print("\n2. margin test: is total loss of the uniform arm larger than the 1.0 margin?  C2_removed threshold = 0.1*(paper u3 - paper dp3)")
for m in M:
    d=json.load(open(f"benchmarks/exploratory/ex6_{m}.json")); A={k:100*np.mean(v) for k,v in d["arms"].items()}; F=A["16,16:none,none"]
    bu=lambda q,s:min(A[f"{x}:{q}"] for x in s)
    pu,pd=bu(P,("3,3","4,2")),A[f"dp3:{P}"]
    print(f"{m:11} loss u4 {A['4,4:'+D]-F:+.2f}  u3.5 {bu(D,('4,3','3,4'))-F:+.2f}  u3 {bu(D,('3,3','4,2'))-F:+.2f}  threshold C2_removed {0.1*(pu-pd):.1f}")
print("\n3. ex5: rounding noise vs article noise (four neutral constants), 100 x NLL")
for m in M:
    d=json.load(open(f"benchmarks/exploratory/ex5_{m}.json")); 
    g={}
    for k,v in d["arms"].items():
        base=":".join(t for t in k.split(":") if not (t.startswith("x"))); 
        g.setdefault(base,[]).append(v)
    if m==M[0]: print(list(d["arms"])[:14])
    F=np.array(g["16,16:none,none"][0]) if "16,16:none,none" in g else None
    for b,v in g.items():
        if len(v)<4: continue
        X=100*(np.array(v)-F); 
        print(f"{m:11} {b:40} sd over constants within article {np.sqrt(X.var(0,ddof=1).mean()):.2f}  sd over articles of the mean {X.mean(0).std(ddof=1):.2f}")
