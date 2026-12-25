import json, numpy as np, itertools
S="/private/tmp/claude-501/s/395372284326/scratchpad/"
def load(f): return json.load(open(S+f+"/qwen3-1.7b.json"))["rows"]["2048"]
for f in ("ex26","ex27"):
    rows=load(f); names=[k for k in rows[0] if k!="f16" and all(k in r for r in rows)]; print("\n",f,len(rows),"texts, arms complete:",len(names), "arms per text",[len(r)-1 for r in rows])
    kl=lambda k,how:np.array([np.mean(r[k]["kl"]) if how=="all" else r[k]["kl"][-1] for r in rows])
    for k in sorted(names,key=lambda k:kl(k,"all").mean()):
        a=kl(k,"all")*1e3; nll=np.array([np.mean(r[k]["nll"])-np.mean(r["f16"]["nll"]) for r in rows])*1e3
        print(f"{k:18} bits {rows[0][k]['bits'][1]:.3f} KL mean {a.mean():6.1f}  per text {np.round(a,1)}  last block {np.round(kl(k,'last')*1e3,1)}  dNLL {np.round(nll,0)}")
rows=load("ex26"); names=[k for k in rows[0] if k!="f16" and all(k in r for r in rows)]
# spread of log ratio of two arms: all blocks of a text, last block
pairs=list(itertools.combinations(names,2)); T=len(rows)
for how in ("all","last"):
    kl=lambda k:np.array([np.mean(r[k]["kl"]) if how=="all" else r[k]["kl"][-1] for r in rows])
    sd=[np.log(kl(a)/kl(b)).std(ddof=1) for a,b in pairs]; close=[s for s,(a,b) in zip(sd,pairs) if abs(np.log(kl(a)/kl(b)).mean())<.35]
    print(how,"sd of log ratio: median all pairs",round(np.median(sd),3),"max",round(max(sd),3),"| close pairs median",round(np.median(close),3),"max",round(max(close),3),len(close))
# blocks as units: article of block b in text m is (m-3+b)%24; the same article appears in several texts at different depths
B=lambda k:np.array([r[k]["kl"] for r in rows]); art=np.array([[(m-3+b)%24 for b in range(4)] for m in range(T)]); print("distinct articles",len(set(art.flat)),"of",art.size)
for a,b in [p for p in pairs if abs(np.log(B(p[0]).mean()/B(p[1]).mean()))<.35][:6]:
    x=np.log(B(a)/B(b)); same=[x[art==t] for t in set(art.flat) if (art==t).sum()>1]; within=np.sqrt(np.mean([v.var(ddof=1) for v in same])); print(a,b,"block log ratio sd",round(x.std(ddof=1),3),"within the same article",round(within,3))
from math import log
z=1.96+.84
for sd in (.05,.1,.15,.2,.3): print("sd",sd,{f"{int(100*d)}%":int(np.ceil((z*sd/log(1+d))**2+2)) for d in (.03,.05,.1,.2)})
