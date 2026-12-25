"""Headline power with the one-sided rule (lower 95% limit above -margin), SD for four constants from s4."""
import numpy as np
rng=np.random.default_rng(7); S,N=200000,60
SD={"qwen3-1.7b":(1.17,3.29),"smollm3-3b":(.41,1.50),"phi4-mini":(1.13,.76),"qwen3-4b":(.54,1.18)}; MU={"qwen3-1.7b":(-.12,-.39),"smollm3-3b":(-.36,-.25),"phi4-mini":(-.02,.54),"qwen3-4b":(.17,.31)}
for lab,f in (("truth 0",0),("dev mean",1),("dev mean - 0.3 in every contrast",None)):
    for fam,rep in (("layers",1),("4 contrasts in one claim (as written)",2)):
        ok=[]
        for m in SD:
            o=np.ones(S,bool)
            for sd,mu in list(zip(SD[m],MU[m]))*rep:
                mu=mu*f if f is not None else mu-.3
                me=mu+sd/N**.5*rng.standard_normal(S); se=sd*np.sqrt(rng.chisquare(N-1,S)/(N-1))/N**.5; o&=me-2.001*se>-1
            ok.append(o)
        ok=np.stack(ok,1); print(f"{lab:34}{fam:40}",ok.mean(0).round(2),f"at least 3: {(ok.sum(1)>=3).mean():.2f}")
