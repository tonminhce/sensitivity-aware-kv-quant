import json,numpy as np
base=json.load(open("base.json")); m=json.load(open("../../ex6_qwen3-1.7b.json"))["measured"]["diag,diag:mid+clip"]
import sys; r={}
for f in sys.argv[1:]: r.update(json.load(open(f)))
Ls=sorted({int(x.split("|")[0]) for x in r}); names=list(dict.fromkeys(x.split("|")[2] for x in r))
g=lambda n,b,i:np.array([[r[f"{l}|{d}|{n}|{b}"][i] for d in ("tune0","tune1")] for l in Ls])
print(len(Ls),"layers; per bits: geo-mean ratio of output error to diag | arithmetic sum weighted by the measured KL of the layer | better layers")
for n in names:
    ref="v_diag" if n[:2]=="v_" else "kv_diag" if n[:3]=="kv_" else "diag"; side=1 if n[:2]=="v_" else 0; s=f"{n:12}"
    for b in (2,3,4):
        x,y=g(n,b,0),g(ref,b,0); w=np.array([m[l][side][str(b)]+(m[l][1][str(b)] if n[:3]=="kv_" else 0) for l in Ls])
        s+=f" | b{b} {np.exp(np.log(x/y).mean()):.3f} {(w*(x.mean(1)/y.mean(1))).sum()/w.sum():.3f} {(x.mean(1)<y.mean(1)).sum():2d}"
    print(s)
