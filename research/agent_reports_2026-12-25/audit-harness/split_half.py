"""Selection of the best uniform split on the scoring articles (paired6.py) against selection on the other half."""
import json, numpy as np
E="/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/"; rng=np.random.default_rng(0)
for m in ("qwen3-1.7b","smollm3-3b","qwen3-4b","phi4-mini"):
    A={k:100*np.array(v) for k,v in json.load(open(E+f"ex6_{m}.json"))["arms"].items()}
    for q in ("none,none","rot,rot:mid+clip","diag,diag:mid+clip"):
        out=[]
        for X,us in (("2.5",("3,2","2,3")),("3",("3,3","4,2")),("3.5",("4,3","3,4"))):
            d=A[f"dp{X}:{q}"]; U=np.stack([A[f"{u}:{q}"] for u in us]); same=d.mean()-U.mean(1).min(); r=[]
            for _ in range(2000):
                p=rng.permutation(24); a,b=p[:12],p[12:]; j=U[:,a].mean(1).argmin(); r.append((d-U[j])[b].mean())
            out.append(f"{X}: {same:+.2f} -> {np.mean(r):+.2f}")
        print(f"{m:11} {q:20}", "  ".join(out))
