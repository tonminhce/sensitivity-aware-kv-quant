"""Joint power of the headline rule with the SD that four constants give, for several margins and rules."""
import json, numpy as np
R="/Users/tonminh-mac/Documents/GitHub/sensitivity-aware-kv-quant/benchmarks/exploratory/"
M=("qwen3-1.7b","smollm3-3b","phi4-mini","qwen3-4b"); Q="diag,diag:mid+clip"
r4={"qwen3-1.7b":1.06,"smollm3-3b":.50,"phi4-mini":.59,"qwen3-4b":.585}   # ex5, one run, per article (x100)
r3={"qwen3-1.7b":2.11,"smollm3-3b":.88,"phi4-mini":1.52,"qwen3-4b":.90}   # Rust minus PyTorch at 3 bits, SD / sqrt 2 (upper bound)
rng=np.random.default_rng(3); N,S=60,40000
def ttest(sd,mu,k): 
    Z=rng.standard_normal((S,k,N))*sd+mu if k*S*N<3e7 else None
    return Z.mean(2),Z.std(2,ddof=1)/N**.5
T={.05:1.6711,.025:2.0010}
D={}
for m in M:
    A={k:100*np.array(v) for k,v in json.load(open(f"{R}ex6_{m}.json"))["arms"].items()}
    D[m]={"4":A[f"dp4:{Q}"]-A[f"4,4:{Q}"],"3.5":A[f"dp3.5:{Q}"]-A[f"4,3:{Q}"]}
SD={}
for m in M:
    for b,r in (("4",r4[m]),("3.5",(r4[m]*r3[m])**.5)):
        v1=D[m][b].var(ddof=1); art=max(v1-2*r*r,.1*v1); SD[m,b,4]=(art+2*r*r/4)**.5; SD[m,b,1]=v1**.5; SD[m,b,8]=(art+2*r*r/8)**.5
    print(m,{b:[round(SD[m,b,c],2) for c in (1,4,8)] for b in ("4","3.5")},"dev mean",{b:round(D[m][b].mean(),2) for b in D[m]})
for marg in (1.,.75,.5):
  for lab,f in (("truth 0",0.),("half dev mean",.5),("dev mean",1.)):
    for fam,bs in (("layers only",("4","3.5")),("layers and heads",("4","3.5","4","3.5"))):
        P={}
        for a in (.05,.025):
            ok=[]
            for m in M:
                o=np.ones(S,bool)
                for b in bs:
                    sd=SD[m,b,4]; me=D[m][b].mean()*f+sd/N**.5*rng.standard_normal(S); se=sd*np.sqrt(rng.chisquare(N-1,S)/(N-1))/N**.5
                    o&=(me+T[a]*se<marg)&(me-T[a]*se>-marg)
                ok.append(o)
            ok=np.stack(ok,1); P[a]=(ok.mean(0).round(2).tolist(),round(float((ok.sum(1)>=3).mean()),2))
        print(f"margin {marg:.2f} {lab:14}{fam:17} 5%: {P[.05]}  2.5% (95% interval inside): {P[.025]}")
# error rate of 'at least 3 of 4' when two models sit exactly at the margin and two are at 0
for a in (.05,.025):
    ok=[]
    for mu in (0,0,-1,-1):
        me=mu+1.5/N**.5*rng.standard_normal((S,2)); se=1.5*np.sqrt(rng.chisquare(N-1,(S,2))/(N-1))/N**.5
        # least favourable: one budget at the margin, the other at 0
        me[:,1]-=mu; ok.append(((me+T[a]*se<1)&(me-T[a]*se>-1)).all(1))
    print("false claim rate, 2 true + 2 borderline models, level",a,round(float((np.stack(ok,1).sum(1)>=3).mean()),4))
