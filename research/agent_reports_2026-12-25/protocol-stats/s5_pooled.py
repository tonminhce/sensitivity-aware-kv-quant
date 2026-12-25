"""Pooled (mean of the four models per article) gain of allocation on development data, and power at n=60. x100 nats."""
import json, numpy as np
R="/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/"
M=("qwen3-1.7b","smollm3-3b","phi4-mini","qwen3-4b"); Q="diag,diag:mid+clip"
rng=np.random.default_rng(5); T={.05:1.6711,.025:2.0010}; X={}
for b,us in (("4",("4,4",)),("3.5",("4,3","3,4")),("3",("3,3","4,2")),("2.5",("3,2","2,3"))):
    d=[]
    for m in M:
        A={k:100*np.array(v) for k,v in json.load(open(f"{R}ex6_{m}.json"))["arms"].items()}
        u=min(us,key=lambda s:A[f"{s}:{Q}"].mean()); d.append(A[f"dp{b}:{Q}"]-A[f"{u}:{Q}"])
    d=np.array(d); p=d.mean(0); h=2.0687*p.std(ddof=1)/24**.5
    print(f"diag {b}: pooled {p.mean():+.2f} [{p.mean()-h:+.2f},{p.mean()+h:+.2f}] sd {p.std(ddof=1):.2f}; mean corr between models {np.corrcoef(d)[np.triu_indices(4,1)].mean():+.2f}")
    for marg in (.5,.33):
        for mu in (0,p.mean()/2,p.mean(),-.3):
            x=rng.choice(p-p.mean(),size=(20000,60))+mu; me,se=x.mean(1),x.std(1,ddof=1)/60**.5
            print(f"    margin {marg}: truth {mu:+.2f}: power 95% interval inside {((me+T[.025]*se<marg)&(me-T[.025]*se>-marg)).mean():.2f}",end="")
        print()
print("published gains of RateQuant Table 3, 100 ln(uniform/Cal+Sep), Qwen3-8B, Llama3.1-8B, Qwen3-4B")
for k,v in {"QuaRot 4":((9.71,9.62),(10.78,10.68),(13.82,13.68)),"QuaRot 3.5":((10.21,10.08),(11.48,11.32),(14.35,14.15)),"QuaRot 3":((11.90,10.58),(13.86,12.35),(16.42,14.62)),"KIVI 4":((9.65,9.58),(10.71,10.62),(13.72,13.58)),"TurboQuant 4":((9.94,9.59),(10.71,10.38),(13.72,13.35))}.items():
    print(f"  {k:13}",[round(float(100*np.log(a/b)),2) for a,b in v])
