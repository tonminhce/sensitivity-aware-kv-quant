"""Do four neutral constants per article pay for themselves? Paired differences of the ex5 arms: 95% half width with 1 and with 4 constants."""
import json, numpy as np
C=("x1.0","x1.1","x0.9","x1.3")
for m,n in (("qwen3-1.7b",14),("smollm3-3b",18),("qwen3-4b",18),("phi4-mini",16)):
    A={k:100*np.array(v) for k,v in json.load(open(f"benchmarks/exploratory/ex5_{m}.json"))["arms"].items()}
    q=":diag,diag:mid+clip:"; key,u=f"8,4*scale*{n}+4,4","4,4"
    D=np.array([A[key+q+c]-A[u+q+c] for c in C]); h=lambda x:2.069*x.std(ddof=1)/24**.5
    print(f"{m:11} half width, one constant {np.mean([h(d) for d in D]):.2f}  four {h(D.mean(0)):.2f}  ratio {np.mean([h(d) for d in D])/h(D.mean(0)):.2f}  (four times the articles would give 2.00)")
