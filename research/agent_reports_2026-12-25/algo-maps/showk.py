import json,sys,numpy as np
base=json.load(open("base.json")); ex6=json.load(open("../../ex6_qwen3-1.7b.json"))["measured"]["diag,diag:mid+clip"]
side=0 if sys.argv[1]=="k" else 1; r={}
for f in sys.argv[2:]: r.update(json.load(open(f)))
Ls=sorted({int(x.split("|")[0]) for x in r}); names=list(dict.fromkeys(x.split("|")[2] for x in r))
bi=0 if side==0 else 2
c={l:np.exp(np.mean([np.log(ex6[l][side][str(b)]/np.mean([base[f"{l}|{d}|diag|{b}"][bi] for d in ("tune0","tune1")])) for b in (2,3,4)])) for l in Ls}
g=lambda n,b,i:np.array([[r[f"{l}|{d}|{n}|{b}"][i] for d in ("tune0","tune1")] for l in Ls])
print(len(Ls),"layers. per bits: geometric-mean ratio of output error to diag | same for attention KL | calibrated sum of KL / diag's | layers better than diag")
for n in names:
    s=f"{n:12}"
    for b in (2,3,4):
        x,y=g(n,b,0),g("diag",b,0); w=np.array([c[l] for l in Ls])[:,None]
        t=np.exp(np.log(g(n,b,1)/g("diag",b,1)).mean()) if side==0 else 0
        s+=f" | b{b} {np.exp(np.log(x/y).mean()):.3f} {t:.3f} {(w*x).sum()/(w*y).sum():.3f} {(x.mean(1)<y.mean(1)).sum():2d}"
    print(s)
